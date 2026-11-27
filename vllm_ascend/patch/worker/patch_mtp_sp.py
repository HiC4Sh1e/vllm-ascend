# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Sequence Parallelism (SP) + early release for the DeepSeek-MTP draft layer.

Three stackable, independently-switched optimizations for GLM-5.2 MTP
(resolved architecture ``DeepseekV32MTPModel`` -> upstream ``DeepSeekMTP``),
which otherwise hits a 57978 MB activation peak where several 93.75 MB
full-token tensors co-reside with the 1168 MB MegaMoE workspace:

Plan-D — ``mtp_memory_release`` (default OFF, zero latency cost):
    The async-lagged *Type-A* peak tensors (``inputs_embeds`` enorm output and
    ``previous_hidden_states`` hnorm output) stay bound to local names in the
    upstream ``DeepSeekMultiTokenPredictorLayer.forward`` until the function
    returns — i.e. AFTER ``self.mtp_block(...)`` runs (which allocates the
    1168 MB MoE workspace). Python drops the ref when the tensor leaves logical
    scope, but the NPU device-side free is enqueued on the same stream and
    fires ~1 ms later — landing after the MoE workspace alloc. Explicitly
    ``del``-ing them right after ``eh_proj`` consumes their concatenation
    enqueues the device frees on the stream BEFORE the MoE workspace alloc,
    giving the ~1 ms lag time to land. The ``torch.cat`` result is anonymous
    and already auto-freed after ``eh_proj``; no ``del`` needed for it.

    DO NOT release the true cross-step read-dep 3a: that tensor is held by the
    Proposer (``self.hidden_states`` buffer, rejection sampling reads it) and
    only a *local* ref is dropped here, so it stays alive — exactly what we
    want. See [[glm52-mtp-sp-peak-analysis]].

Plan-A — ``mtp_moe_sync`` (default OFF, one sync per draft step):
    The *Type-B* tensors (3b MTP-internal all_gather, 1b o_proj output, 4c
    input_layernorm output) are auto-rebound at a read op *before* MoE
    (self_attn / post_attn_norm) — their frees are already enqueued at the
    earliest legal point, so no del can move them earlier; only a device sync
    can force the enqueued frees to execute before the MoE workspace alloc.
    ``mtp_moe_sync`` inserts that sync right before ``mtp_block``'s MoE,
    recovering up to 3 x 93.75 = 281 MB more peak.

    CORRECTNESS NOTE: when ``mtp_sequence_parallel`` is ON, this sync is not
    merely a peak optimization — it is required for correctness. SP shards the
    token dim into the MoE, but the MegaMoe workspace was sized at init for
    full tokens; without the pre-MoE sync, the async-lagged Type-B frees
    interleave with the workspace alloc and the shared-expert SP input
    all_gather, and the all_gather can read a GM address that a delayed free
    has already recycled — producing an intermittent aicore page fault
    (EZ9999, "MTE accesses an invalid GM address") inside HcclAllGather. The
    sync drains those frees first, so the gather reads live memory. See
    [[glm52-mtp-crash-mega-moe-ootbound]].

SP — ``mtp_sequence_parallel`` (default OFF):
    All non-attention MTP ops (enorm, hnorm, eh_proj, RMSNorm, MoE) are
    per-token independent, so the token dim can be sharded across TP ranks and
    gathered only for attention — the same SP shape the backbone MoE layers
    already use. Why the upstream MTP path does NOT already SP even with
    ``use_sequence_parallel_moe=True``: ``DeepSeekMultiTokenPredictorLayer``
    calls ``mtp_block(residual=None)``, and upstream
    ``DeepseekV2DecoderLayer.forward`` gates its pre-attention all_gather on
    ``input_is_sequence_parallel = use_sequence_parallel_moe and residual is
    not None and shape != full``. With ``residual=None`` the gate is always
    False: attention runs on full tokens and the pre-attention tensors stay
    full-sized. The patched forward shards ``inputs_embeds`` +
    ``previous_hidden_states`` (positions are NOT sharded — the mask and the
    attention positions must stay full so the pos-0 boundary never splits
    across ranks), then feeds the block ``residual = torch.zeros_like(h)``.
    This satisfies the upstream gate (residual is not None) so it all_gathers
    before attention and reduce_scatters after.

    Shard site: the pos-0 mask + ``sequence_parallel_chunk`` are applied in
    ``_plan_d_predictor_forward`` (the Predictor frame), NOT in the layer
    forward. Doing it one level up — right after ``embed_tokens`` — means the
    FULL embed tensor (#2, ~93.75 MB) is released *before* the layer's
    ``mtp_block`` allocates its 1168 MB MoE workspace, which is the actual
    peak driver. The layer forward is called with ``_already_sp=True`` and
    skips its own mask + chunk (re-chunking would slice to 1/tp^2). When the
    switch is off, or when the layer is called directly without the flag, the
    layer forward applies the mask + shard itself, preserving the original
    behavior.

SP correctness:
    The zero residual reproduces upstream's ``residual=None`` branch
    bit-identically. Upstream does ``residual = h; h = input_layernorm(h)``.
    The fused ``input_layernorm(h, residual=0)`` returns
    ``(rms_norm(h + 0), h + 0) == (rms_norm(h), h)`` — the addend is zero, so
    the norm input and the carried residual both equal h exactly (NOT a
    scale-invariance argument; a non-zero residual would carry 2h and break
    the post-attention fusion ``norm(attn + residual)``). The post-attention
    path then runs on the SP shard just like any backbone MoE layer, and the
    final ``all_gather`` restores full tokens for shared_head / recycle.

Stackability:
    All three are independent and read their own switch at runtime per call, so
    the monkey-patches are always installed unconditionally and the switches
    gate the actual behavior per call. Plan-D's ``del`` is applied regardless
    of whether SP is on (it is safe in both: in the SP-on path the sharded
    tensors are smaller, but releasing them before MoE still helps the peak).

Future Plan:
    Remove once the async-free lag is handled in CANN or a reorder/sync
    strategy is upstreamed. See [[glm52-mtp-sp-peak-analysis]] and
    [[glm52-mtp-crash-mega-moe-ootbound]].
"""

import logging
import types

import torch
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.models import deepseek_mtp as _upstream_mtp
from vllm.model_executor.models.utils import sequence_parallel_chunk

from vllm_ascend.ascend_config import get_ascend_config

_logger = logging.getLogger(__name__)

_OriginalPredictorLayerInit = _upstream_mtp.DeepSeekMultiTokenPredictorLayer.__init__

# Marker: a DeepseekV2DecoderLayer that is the ``mtp_block`` of an MTP draft
# layer. Only these layers should pay the Plan-A pre-MoE sync; the 77 regular
# decoder layers must not.
_MTP_BLOCK_MARKER = "_vllm_ascend_mtp_block_for_sync"


def _mtp_sp_enabled() -> bool:
    """Read the ``mtp_sequence_parallel`` additional-config switch at runtime.

    AscendConfig may not be initialized yet at patch-import time, so the switch
    is read on each forward call (config is guaranteed ready by then). Falls
    back to False (the default field value) if config is unavailable.
    """
    try:
        return getattr(get_ascend_config(), "mtp_sequence_parallel", False)
    except RuntimeError:
        return False


def _mtp_memory_release_enabled() -> bool:
    """Read the ``mtp_memory_release`` additional-config switch at runtime.

    Falls back to False (the default field value) if config is unavailable,
    matching the AscendConfig field default.
    """
    try:
        return getattr(get_ascend_config(), "mtp_memory_release", False)
    except RuntimeError:
        return False


def _mtp_moe_sync_enabled() -> bool:
    """Read the ``mtp_moe_sync`` additional-config switch at runtime.

    Falls back to False (the default field value) if config is unavailable.
    """
    try:
        return getattr(get_ascend_config(), "mtp_moe_sync", False)
    except RuntimeError:
        return False


def _mtp_sp_applicable(mtp_block) -> bool:
    """Whether the SP-for-MTP path applies to this draft block.

    Requires the block's MoE layer to be SP-aware (``use_sequence_parallel_moe``)
    and a non-trivial TP world size; otherwise the gather/scatter collectives
    would be no-ops or ill-defined and the upstream full-token path must run.
    """
    if not _mtp_sp_enabled():
        return False
    if not getattr(mtp_block, "use_sequence_parallel_moe", False):
        return False
    return get_tensor_model_parallel_world_size() > 1


def _plan_a_sync_and_mlp(self_mlp, *args, **kwargs):
    """Plan-A: synchronize before the MoE workspace alloc, then call mlp.

    Bound per-instance on the MTP draft ``mtp_block.mlp`` only. The
    ``post_attention_layernorm`` upstream call has already returned by the time
    ``mlp`` is entered, so the auto-rebind frees of the Type-B async-lagged
    tensors (3b / 1b / 4c) are enqueued on the stream. A synchronize here
    drains them to the device *before* the 1168 MB MoE workspace is allocated
    inside the original ``mlp.forward``. Gated by ``mtp_moe_sync`` at runtime.

    When ``mtp_sequence_parallel`` is ON this sync is required for correctness
    (see module docstring): it drains the async-lagged frees before the
    shared-expert SP input all_gather, so the gather reads live memory instead
    of a recycled GM address (intermittent aicore page fault otherwise).

    ``orig`` is the bound ``mlp.forward`` captured before Plan-A wrapping, so
    ``self`` is already bound to ``self_mlp``. Passing ``self_mlp`` again would
    shift every argument by one position (the real ``hidden_states`` tensor
    would land in the ``already_sequence_parallel`` slot and collide with the
    explicit keyword). Call it as an already-bound method.
    """
    if _mtp_moe_sync_enabled():
        torch.npu.synchronize()
    return self_mlp._vllm_ascend_plan_a_orig_forward(*args, **kwargs)


def _plan_a_install_on_mtp_block(mtp_block):
    """Tag an MTP draft ``mtp_block`` (a DeepseekV2DecoderLayer) and wrap its
    ``mlp.forward`` with the Plan-A sync-first path. Idempotent.

    Installing the shim when ``mtp_moe_sync`` is off is a no-op pass-through to
    the original mlp.forward (the wrapper only syncs when the live switch is
    on), so it is always safe to install unconditionally.
    """
    if mtp_block is None or getattr(mtp_block, _MTP_BLOCK_MARKER, False):
        return
    setattr(mtp_block, _MTP_BLOCK_MARKER, True)
    mlp = getattr(mtp_block, "mlp", None)
    if mlp is None:
        return
    if not hasattr(mlp, "_vllm_ascend_plan_a_orig_forward"):
        mlp._vllm_ascend_plan_a_orig_forward = mlp.forward
    mlp.forward = types.MethodType(_plan_a_sync_and_mlp, mlp)


def _plan_a_predictor_layer_init(self, *args, **kwargs):
    """Wrap DeepSeekMultiTokenPredictorLayer.__init__ to install Plan-A on its
    ``mtp_block`` once it exists.
    """
    _OriginalPredictorLayerInit(self, *args, **kwargs)
    _plan_a_install_on_mtp_block(getattr(self, "mtp_block", None))


def _sp_predictor_layer_forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    previous_hidden_states: torch.Tensor,
    inputs_embeds: torch.Tensor | None = None,
    spec_step_index: int = 0,
    *,
    _already_sp: bool = False,
) -> torch.Tensor:
    """SP + Plan-D patched forward for DeepSeekMultiTokenPredictorLayer.

    Identical to upstream except:

    - When ``mtp_sequence_parallel`` is on, the token dimension is sharded and
      the block is fed a sharded zero residual so upstream
      ``DeepseekV2DecoderLayer.forward`` runs its pre-attention all_gather /
      post-attention reduce_scatter path — the pre-attention
      enormous/hnorm/eh_proj tensors then live on 1/tp_size shards instead of
      full tokens, lowering the peak that co-resides with the 1168 MB MoE
      workspace. See the module docstring "SP correctness" note.

      The shard is normally performed one level up, in
      ``_plan_d_predictor_forward``, so the FULL embed tensor (#2, ~93.75 MB)
      is released *before* this layer's ``mtp_block`` allocates its MoE
      workspace. In that case ``_already_sp=True`` and this forward skips the
      pos-0 mask + ``sequence_parallel_chunk`` (re-chunking here would slice
      to 1/tp^2). When called directly (``_already_sp=False``) this forward
      applies the mask + shard itself, preserving the original behavior.

    - When ``mtp_memory_release`` is on, the enorm/hnorm outputs are
      explicitly ``del``-ed right after ``eh_proj`` consumes their cat, so the
      NPU device-side frees enqueue on the stream BEFORE the MoE workspace
      allocation inside ``mtp_block`` — recovering the ~1 ms async-free lag.
    """
    assert inputs_embeds is not None
    use_mtp_sp = _mtp_sp_applicable(self.mtp_block)

    if not _already_sp:
        # Masking inputs at position 0 (not needed by MTP). The mask is
        # per-token independent and operates on the FULL token tensor against
        # the (full) positions; keep it on full tokens, then shard, so the
        # pos==0 boundary never splits across ranks (positions are NOT sharded).
        inputs_embeds = torch.where(positions.unsqueeze(-1) == 0, 0, inputs_embeds)
        if use_mtp_sp:
            # Shard the token dim now: enorm / hnorm / eh_proj are per-token
            # independent (RMSNorm + Linear on the hidden dim), so the SP shard
            # is mathematically identical to the full-token result sliced per
            # rank.
            inputs_embeds = sequence_parallel_chunk(inputs_embeds)
            previous_hidden_states = sequence_parallel_chunk(previous_hidden_states)

    inputs_embeds = self.enorm(inputs_embeds)
    previous_hidden_states = self.hnorm(previous_hidden_states)

    hidden_states = self.eh_proj(
        torch.cat([inputs_embeds, previous_hidden_states], dim=-1)
    )

    if _mtp_memory_release_enabled():
        # --- Plan-D (mtp_memory_release): eh_proj has consumed the cat of
        # (inputs_embeds, prev). Both are now dead for the rest of this forward,
        # but upstream keeps them bound until function return (after mtp_block's
        # MoE workspace alloc). Drop them now so their device-side frees enqueue
        # before the 1168 MB workspace alloc.
        # NOTE: previous_hidden_states here is the *hnorm output* (a fresh
        # tensor), not the cross-step 3a held by the Proposer — dropping the
        # local ref is safe; 3a stays alive in the caller.
        del inputs_embeds
        del previous_hidden_states

    if use_mtp_sp:
        # Feed the block a sharded residual instead of None so upstream
        # ``DeepseekV2DecoderLayer.forward`` sets ``input_is_sequence_parallel
        # = True`` (its condition needs residual is not None), which makes it
        # all_gather hidden_states to full tokens before attention and
        # reduce_scatter the attention output afterwards.
        #
        # The residual must be ZEROS, not a copy of hidden_states: the fused
        # ``input_layernorm(h, residual)`` returns ``(norm(h + residual),
        # h + residual)``. Upstream's ``residual=None`` branch sets
        # ``residual = h; h = norm(h)``. Passing ``residual = 0`` reproduces
        # that exactly — ``(norm(h + 0), h + 0) == (norm(h), h)`` — because the
        # addend is zero, NOT because RMSNorm is scale-invariant. Passing a
        # non-zero residual (e.g. h itself) would carry ``2h`` into the residual
        # stream and break the post-attention fusion (the attention term is not
        # scaled, so ``norm(attn + 2h) != norm(attn + h)``).
        hidden_states, residual = self.mtp_block(
            positions=positions,
            hidden_states=hidden_states,
            residual=torch.zeros_like(hidden_states),
        )
    else:
        hidden_states, residual = self.mtp_block(
            positions=positions,
            hidden_states=hidden_states,
            residual=None,
        )
    hidden_states = residual + hidden_states  # pre-final-norm (logits hidden)
    if self.mtp_block.use_sequence_parallel_moe:
        hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        hidden_states = hidden_states[: positions.shape[0]]
    # Recycle the post-final-norm hidden into the next draft step.
    # compute_logits applies shared_head (== final norm) to the pre-norm
    # element, so logits and the recycle each get exactly one final-norm.
    # Matches SGLang's deepseek_nextn.
    return hidden_states, self.shared_head(hidden_states)


def _plan_d_predictor_forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    previous_hidden_states: torch.Tensor,
    inputs_embeds: torch.Tensor | None = None,
    spec_step_idx: int = 0,
) -> torch.Tensor:
    """Plan-D + SP patched forward for DeepSeekMultiTokenPredictor.

    Identical to upstream except:

    - When ``mtp_sequence_parallel`` is on, the pos-0 mask + token-dim shard
      are applied HERE (one level above the layer), right after the embed.
      ``sequence_parallel_chunk`` returns a fresh sharded clone, so rebinding
      ``inputs_embeds`` to it drops the FULL embed tensor (#2, ~93.75 MB) —
      its device-side free enqueues on the stream BEFORE the layer's
      ``mtp_block`` allocates its 1168 MB MoE workspace, recovering the ~1 ms
      async-free lag that Plan-D at the layer return cannot. The layer is then
      called with ``_already_sp=True`` so it skips its own mask + chunk
      (re-chunking would slice to 1/tp^2).

      ``previous_hidden_states`` (3a) is sharded too so the downstream runs on
      1/tp shards, but its FULL copy stays alive in the Proposer's
      ``self.hidden_states`` buffer (a cross-step read-dep for rejection
      sampling) — so sharding 3a here does NOT lower the peak, only #2 does.

    - When ``mtp_memory_release`` is on, the (now sharded) local
      ``inputs_embeds`` ref is also dropped after the layer returns, matching
      the original Plan-D frame-level release.
    """
    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)
    current_step_idx = spec_step_idx % self.num_mtp_layers
    layer = self.layers[str(self.mtp_start_layer_idx + current_step_idx)]
    use_mtp_sp = _mtp_sp_applicable(layer.mtp_block)

    if use_mtp_sp:
        # pos-0 mask on FULL tokens first — the pos==0 boundary must never
        # split across ranks (positions are NOT sharded). torch.where returns a
        # fresh full tensor, so the original embed/view storage is not aliased.
        inputs_embeds = torch.where(positions.unsqueeze(-1) == 0, 0, inputs_embeds)
        # Shard the token dim: enorm / hnorm / eh_proj are per-token independent
        # (RMSNorm + Linear on the hidden dim), so the SP shard is
        # mathematically identical to the full-token result sliced per rank.
        # Rebinding ``inputs_embeds`` to the sharded clone drops the FULL #2
        # (~93.75 MB) NOW — its device free enqueues before the layer's MoE
        # workspace alloc, which is the whole point of doing SP up here rather
        # than only inside the layer.
        inputs_embeds = sequence_parallel_chunk(inputs_embeds)
        previous_hidden_states = sequence_parallel_chunk(previous_hidden_states)

    out = layer(
        input_ids,
        positions,
        previous_hidden_states,
        inputs_embeds,
        current_step_idx,
        _already_sp=use_mtp_sp,
    )
    if _mtp_memory_release_enabled():
        # Plan-D (mtp_memory_release): the local inputs_embeds ref — full when
        # SP is off, sharded when SP is on (the full #2 was already released at
        # chunk time above) — is fully consumed by the layer's enorm and dead
        # now. Drop it so the free enqueues before the next draft step's MoE
        # workspace instead of lingering until this frame returns.
        del inputs_embeds
    return out


def apply_patch() -> None:
    """Install the SP forward + Plan-D early release + Plan-A sync on the MTP
    predictor + layer.

    The patched forwards read the ``mtp_sequence_parallel`` /
    ``mtp_memory_release`` / ``mtp_moe_sync`` AscendConfig switches at runtime,
    so the monkey-patches are always installed unconditionally and the switches
    gate the actual behavior per call. When a switch is off the corresponding
    path is a pass-through to the upstream behavior. Plan-A wraps
    ``DeepSeekMultiTokenPredictorLayer.__init__`` so each draft ``mtp_block``'s
    ``mlp.forward`` gets a sync-first shim (gated at runtime by
    ``mtp_moe_sync``); installing the shim when the switch is off is a no-op
    pass-through to the original mlp.forward.
    """
    _upstream_mtp.DeepSeekMultiTokenPredictorLayer.forward = (
        _sp_predictor_layer_forward
    )
    _upstream_mtp.DeepSeekMultiTokenPredictor.forward = (
        _plan_d_predictor_forward
    )
    _upstream_mtp.DeepSeekMultiTokenPredictorLayer.__init__ = (
        _plan_a_predictor_layer_init
    )
    _logger.info(
        "[MTP-SP/Plan-D/Plan-A] patched DeepSeekMultiTokenPredictor(Layer) "
        "(mtp_sequence_parallel gates token-dim sharding + zero-residual; "
        "mtp_memory_release gates early release of enorm/hnorm/embed outputs "
        "before MoE workspace alloc; mtp_moe_sync gates a pre-MoE synchronize "
        "for Type-B async-lagged tensors)"
    )


apply_patch()

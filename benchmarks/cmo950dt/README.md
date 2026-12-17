# Single-card shared-expert prefetch experiment

This benchmark measures single-request decode latency on Ascend 950DT with
the DeepSeek V4.1 text path. It targets vLLM Ascend v0.32.0rc1. The patch
defaults to off. Enable it with the additional configuration
`{"shared_expert_cmo":"overlap"}` before model initialization and graph capture.

For a one-token forward, a side stream waits for the layer input normalization,
then calls `torch_npu.npu_prefetch` for the current shared expert's packed
gate/up and down projection weights. Attention runs on the main path.
The main stream joins the side stream before the MoE. The experiment
includes stream synchronization costs. The single-token condition also
matches a one-token prefill. The test uses a 32-token prompt.

## Scope

- Load six decoder layers from a local checkpoint, keeping the original
  FP8 shared projections and FP4 routed projections. Omit vision, Engram
  and speculation. Keep the embedding, final normalization and output head.
- Retain the first `384 / EP` routed experts in each layer and the matching
  rows of the gate. EP 8, 16, 32, 64 and 128 correspond to 48, 24, 12, 6
  and 3 local experts. Use top-6 except for the 3-expert case, which uses top-3.
- This changes the local weight footprint and routing. It does not model
  EP communication, real distributed load balance, or full-model accuracy.
- Use separate processes for OFF and ON, batch size one, no async scheduling
  or prefix reuse, and full decode graph capture at size one. Discard one
  warmup request. Each of five measured requests returns 101 token IDs.
  TPOT is the time between the first and last IDs divided by 100. The
  reported statistic is the median of the five request TPOTs.
- The layer check runs after warmup. It verifies that both prefetch calls
  returned in the ON case. It cannot measure L2 hits or replay counts.

## Reproduction

Use a dedicated working directory and a compatible, built vLLM Ascend tree
with the matching native extension, generated version files and custom ops.
Apply the experiment branch changes to the tree. Keep the model read-only.
The example wrapper is specific to A5-03, its local image, and its queue.
Review the privileged Docker configuration and use an authorized ID.
The job waits for the node lock, then exposes only device 0 to the runtime.

```bash
# Set TREE to the built experiment tree and JOB to a new, unique directory name.
# Set JOB_ROOT, MODEL_DIR and NPU_LOCK_ID for the current reservation.
set -eu
export MODEL_DIR="${MODEL_DIR:?}"
mkdir "${JOB_ROOT:?}/${JOB:?}"
cd "$JOB_ROOT/$JOB"
mkdir -p src/benchmarks results
cp -a "$TREE/vllm_ascend" src/
cp -a "$TREE/benchmarks/cmo950dt" src/benchmarks/
npu-lock run --id "${NPU_LOCK_ID:?}" --name "$JOB" --min-idle 8 --timeout 900 -- \
    bash "$PWD/src/benchmarks/cmo950dt/reserved.sh" \
    8:overlap 8:off 128:off 128:overlap 16:off 16:overlap \
    32:overlap 32:off 64:off 64:overlap
python3 src/benchmarks/cmo950dt/compare.py results
```

A positive TPOT reduction means lower latency with prefetch enabled.
Inspect each log for active ACL graph replay and `MODEL_CHECK`. If the
first launch fails before any measurement, the wrapper retries with two
layers in eager mode under `results/eager2`. Compare that entire set
separately. Partial pairs should be excluded. The launcher stops before
the outer reservation expires to allow cleanup.

## References

- [Ascend PyTorch prefetch API](https://www.hiascend.com/doc_center/source/zh/Pytorch/600/apiref/apilist/ptaoplist_000868.html)
- [Ascend op-plugin implementation](https://github.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/PrefetchKernelNpuOpApi.cpp)

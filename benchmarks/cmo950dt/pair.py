# SPDX-License-Identifier: Apache-2.0
"""Replay a single routed MLP and time the subsequent shared expert on the same layer."""

import json
import statistics
from pathlib import Path

import torch
import torch_npu
from micro import PRESSURE_MIB, ROUNDS, WARMUP, capture, prefetch
from routed import RoutedMatmul

from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout


def capture_route(moe, matmul, x, shared, groups, mode):
    layer = moe.experts.routed_experts
    side = torch.npu.Stream()
    top_k = int(x.shape[0])
    q, a = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    end = torch.tensor([top_k], device=x.device, dtype=torch.int64)

    def gmm(xq, scale, w, b):
        return matmul(
            x=[xq],
            weight=[w],
            antiquant_scale=[b],
            per_token_scale=[scale],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_type=0,
            group_list=groups,
            group_list_type=1,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=torch.bfloat16,
        )[0]

    def run():
        if mode != "off":
            side.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(side):
                weights = [] if mode == "empty" else [shared.gate_up_proj.weight]
                if mode == "moe":
                    weights.append(shared.down_proj.weight)
                prefetch(weights, q)
        hidden = gmm(q, a, layer.w13_weight, layer.w13_weight_scale)
        quant, scale, _ = torch.ops._C_ascend.npu_swiglu_group_quant(
            hidden,
            topk_weight=None,
            group_index=end,
            dst_type=torch.float8_e4m3fn,
            quant_mode=2,
            clamp_value=moe.swiglu_limit or 0.0,
        )
        result = gmm(quant, maybe_normalize_mxfp_scale_layout(scale), layer.w2_weight, layer.w2_weight_scale)
        if mode != "off":
            torch.npu.current_stream().wait_stream(side)
        return result

    # Retain the closure so all captured operands and the stream stay alive.
    return (*capture(run), run)


def timed_rows(graphs, expert, pressure):
    events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
    data = {name: [] for name in graphs}
    names = list(graphs)
    for i in range(-WARMUP, ROUNDS):
        order = names[i % len(names) :] + names[: i % len(names)]
        for name in order:
            pressure.add_(1)
            events[0].record()
            graphs[name][0].replay()
            events[1].record()
            expert.replay()
            events[2].record()
            events[2].synchronize()
            if i >= 0:
                a, b, c = events
                data[name].append(
                    dict(
                        routed_us=a.elapsed_time(b) * 1000,
                        shared_us=b.elapsed_time(c) * 1000,
                        total_us=a.elapsed_time(c) * 1000,
                    )
                )
    return {
        key: dict(median={k: statistics.median(row[k] for row in rows) for k in rows[0]}, samples=rows)
        for key, rows in data.items()
    }


@torch.inference_mode()
def benchmark_pair(model, trace=False):
    moe = next(m for m in model.modules() if type(m).__name__ == "DeepseekV41MoE")
    local = moe.n_local_physical_experts
    shared = moe.shared_experts
    gate = shared.gate_up_proj.weight
    x = torch.randn((1, gate.shape[0]), device=gate.device, dtype=torch.bfloat16)
    top_k = min(6, local)
    repeated = x.repeat(top_k, 1)
    groups = torch.tensor([int(i < top_k) for i in range(local)], device=x.device, dtype=torch.int64)
    pressure = torch.zeros(PRESSURE_MIB * 1024 * 1024 // 2, device=x.device, dtype=x.dtype)
    helper = getattr(getattr(moe.experts, "runner", None), "ascend_shared_experts", None)
    if helper is None:
        helper = next(
            (m.ascend_shared_experts for m in model.modules() if getattr(m, "ascend_shared_experts", None) is not None),
            None,
        )

    def run_shared():
        if helper is None:
            return shared(x)
        return helper.forward(PreparedSharedExpertInput(x), RoutedMoEMilestones())

    expert, out = capture(run_shared)
    expected = out.clone()
    graphs = {}
    for hint in ("native", "normal", "bypass"):
        op = torch_npu.npu_grouped_matmul if hint == "native" else RoutedMatmul(hint, local)
        for mode in ("off", "empty", "gate", "moe"):
            key = f"{hint}-{mode}"
            graphs[key] = capture_route(moe, op, repeated, shared, groups, mode)
            output = graphs[key][1].cpu()
            ref = graphs["native-off"][1].cpu()
            print("PAIR_CHECK", key, (ref.float() - output.float()).abs().max().item(), flush=True)
            torch.testing.assert_close(output, ref, atol=0.002, rtol=0.02)
    data = timed_rows(graphs, expert, pressure)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    print("PAIR", {name: d["median"] for name, d in data.items()}, flush=True)
    result = dict(
        layer=moe.layer_idx,
        local=local,
        top_k=top_k,
        pressure_mib=PRESSURE_MIB,
        rounds=ROUNDS,
        shared_path=type(helper).__name__,
        cases=data,
    )
    Path(f"/results/pair-ep{384 // local}.json").write_text(json.dumps(result, indent=2))
    if trace:
        from record_cmo import profile_pairs

        profile_pairs(local, graphs, expert, pressure)
    return True

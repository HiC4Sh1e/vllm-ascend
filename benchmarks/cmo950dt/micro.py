# SPDX-License-Identifier: Apache-2.0
"""Time pre-quantized single-token projections and one shared expert on the NPU."""

import json
import statistics
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones

ROUNDS = 100
WARMUP = 10
PRESSURE_MIB = 512


def capture(call):
    for _ in range(3):
        call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = call()
    graph.replay()
    torch.npu.synchronize()
    return graph, result


def projection(layer, x):
    # Exclude activation quantization from the individual QMM timings.
    q, scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    return lambda: torch_npu.npu_quant_matmul(
        q,
        layer.weight,
        layer.weight_scale,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=scale,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=x.dtype,
        group_sizes=[1, 1, 32],
    )


def prefetch(weights, dependency):
    for w in weights:
        torch_npu.npu_prefetch(w, dependency, w.numel() * w.element_size())


def time_graphs(compute, weights, x, pressure):
    graph, output = capture(compute)
    ref = output.clone()
    prepare, _ = capture(lambda: prefetch(weights, x))
    modes = ("off", "on", "hot")
    data = {m: [] for m in modes}
    events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
    for i in range(-WARMUP, ROUNDS):
        for mode in modes if i % 2 else modes[::-1]:
            # Evict old weights and keep the stream busy during host enqueue.
            # The write/read sweep is outside both timing windows.
            pressure.add_(1)
            if mode == "hot":
                graph.replay()
            events[0].record()
            if mode == "on":
                prepare.replay()
            events[1].record()
            graph.replay()
            events[2].record()
            events[2].synchronize()
            if i >= 0:
                t0, t1, t2 = events
                data[mode].append(
                    dict(
                        prepare_us=t0.elapsed_time(t1) * 1000,
                        compute_us=t1.elapsed_time(t2) * 1000,
                        total_us=t0.elapsed_time(t2) * 1000,
                    )
                )
            if i == 0:
                torch.testing.assert_close(output, ref, rtol=0, atol=0)
    return {
        m: dict(median={k: statistics.median(row[k] for row in rows) for k in rows[0]}, samples=rows)
        for m, rows in data.items()
    }


@torch.inference_mode()
def benchmark(model):
    moe = next(layer for layer in model.modules() if type(layer).__name__ == "DeepseekV41MoE")
    shared = moe.shared_experts
    gate, down = shared.gate_up_proj, shared.down_proj
    x = torch.randn((1, gate.weight.shape[0]), device=gate.weight.device, dtype=torch.bfloat16)
    h = torch.randn((1, down.weight.shape[0]), device=x.device, dtype=x.dtype)
    pressure = torch.zeros(PRESSURE_MIB * 1024 * 1024 // 2, dtype=x.dtype, device=x.device)
    runner = getattr(moe.experts, "runner", None)
    helper = getattr(runner, "ascend_shared_experts", None)
    if helper is None:
        helper = next(
            (m.ascend_shared_experts for m in model.modules() if getattr(m, "ascend_shared_experts", None) is not None),
            None,
        )
    if helper is not None:

        def full():
            return helper.forward(PreparedSharedExpertInput(x), RoutedMoEMilestones())
    else:

        def full():
            return shared(x)

    result = dict(
        layer=moe.layer_idx,
        pressure_mib=PRESSURE_MIB,
        rounds=ROUNDS,
        shared_path=type(helper).__name__,
        weights=[list(w.shape) for w in (gate.weight, down.weight)],
        ops={},
    )
    print("MICRO_SETUP", result, flush=True)
    for key, compute, weights in [
        ("gate_up", projection(gate, x), [gate.weight]),
        ("down", projection(down, h), [down.weight]),
        ("shared", full, [gate.weight, down.weight]),
    ]:
        result["ops"][key] = time_graphs(compute, weights, x, pressure)
        print("MICRO", key, {m: r["median"] for m, r in result["ops"][key].items()}, flush=True)
        Path("/results/micro.json").write_text(json.dumps(result, indent=2))
    return True

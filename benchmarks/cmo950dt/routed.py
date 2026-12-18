# SPDX-License-Identifier: Apache-2.0
"""Opt-in A5 decode harness for a matched MXFP4 GMM cache-hint ablation."""

import ctypes
from pathlib import Path

import torch
import torch_npu

LIB = Path(__file__).resolve().parent / "lib"
CUBE_CORES = 102
DIMENSIONS = {(5120, 4608), (2304, 5120)}


def get_cores():
    count = ctypes.c_int64()
    ret = ctypes.CDLL("libascendcl.so").aclrtGetDeviceInfo(torch.npu.current_device(), CUBE_CORES, ctypes.byref(count))
    if ret or not 0 < count.value <= 128:
        raise RuntimeError(f"Failed to get Cube count: rc={ret}, count={count.value}")
    return count.value


class RoutedMatmul:
    """Limit the experimental kernel to the tested dense count-list decode shapes."""

    def __init__(self, hint, local):
        self.hint = hint
        self.local = local
        self.rows = min(local, 6)
        self.blocks = get_cores()
        self.kernel = ctypes.CDLL(str(LIB / ("routed1.so" if hint == "bypass" else "routed0.so")))
        self.queue = ctypes.CDLL(str(LIB / "queue.so"))
        self.queue.enqueue.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_uint32] * 5
        self.queue.enqueue.restype = ctypes.c_int
        self.seen = set()

    def __call__(self, **kw):
        (x,) = kw["x"]
        if x.shape[0] != self.rows:
            return torch_npu.npu_grouped_matmul(**kw)

        (weight,) = kw["weight"]
        (a,) = kw["per_token_scale"]
        (b,) = kw["antiquant_scale"]
        groups = kw["group_list"]
        rows, k = x.shape
        local, packed_k, n = weight.shape
        kind = kw["group_list_type"]
        if not (
            (k, n) in DIMENSIONS
            and k == packed_k * 2
            and local == self.local
            and kind in (0, 1)
            and groups.dtype == torch.int64
            and groups.numel() == local
            and groups.is_contiguous()
            and weight.element_size() == 1
            # 950DT reports the actual packed layout after npu_format_cast.
            and int(torch_npu.get_npu_format(weight)) == int(torch_npu.Format.FRACTAL_NZ_C0_16)
            and x.element_size() == 1
            and x.is_contiguous()
            and a.numel() * a.element_size() == rows * k // 32
            and a.is_contiguous()
            and b.numel() * b.element_size() == local * n * k // 32
            and b.transpose(-3, -2).is_contiguous()
            and kw["output_dtype"] == torch.bfloat16
            and kw.get("bias") is None
            and kw["weight_dtype"] == torch_npu.float4_e2m1fn_x2
            and kw["x_dtype"] == torch.float8_e4m3fn
        ):
            raise ValueError(
                f"Invalid MXFP4 inputs {x.shape=} {weight.shape=} {a.shape=} {b.shape=} "
                f"{a.stride()=} {b.stride()=} {groups.shape=} {kind=} {torch_npu.get_npu_format(weight)=}"
            )
        output = torch.empty((rows, n), device=x.device, dtype=torch.bfloat16)
        rc = self.queue.enqueue(
            self.kernel.run,
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            weight.data_ptr(),
            a.data_ptr(),
            b.data_ptr(),
            groups.data_ptr(),
            output.data_ptr(),
            k,
            n,
            local,
            kind,
            self.blocks,
        )
        if rc:
            raise RuntimeError(f"Failed to enqueue custom GMM: {rc}")
        self.seen.add((k, n))
        return [output]


def verify(launch, weight, scale):
    # Exercise sparse expert counts with one token assigned per active expert.
    local, packed, n = weight.shape
    k = 2 * packed
    rows = launch.rows
    values = torch.randn((rows, k), device=weight.device, dtype=torch.bfloat16)
    x, a = torch_npu.npu_dynamic_mx_quant(values, dst_type=torch.float8_e4m3fn)
    groups = torch.tensor([int(i >= local - rows) for i in range(local)], device=x.device, dtype=torch.int64)
    kw = dict(
        x=[x],
        weight=[weight],
        antiquant_scale=[scale],
        per_token_scale=[a],
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        split_item=2,
        group_type=0,
        group_list=groups,
        group_list_type=1,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
        output_dtype=torch.bfloat16,
    )
    ref = torch_npu.npu_grouped_matmul(**kw)[0].cpu()
    out = launch(**kw)[0].cpu()
    diff = (out.float() - ref.float()).abs()
    print("GMM_CHECK", launch.hint, launch.blocks, k, n, "max_abs", diff.max().item(), flush=True)
    torch.testing.assert_close(out, ref, atol=0.001, rtol=0.01)


@torch.inference_mode()
def install(model, hint, local):
    first = True
    for layer in model.modules():
        if type(layer).__name__ != "DeepseekV41MoE":
            continue
        routed = layer.experts.routed_experts
        launch = RoutedMatmul(hint, local)
        if first:
            verify(launch, routed.w13_weight, routed.w13_weight_scale)
            verify(launch, routed.w2_weight, routed.w2_weight_scale)
            launch.seen.clear()
            first = False
        routed.cmo_grouped_matmul = launch
    if first:
        raise ValueError("No routed layers")

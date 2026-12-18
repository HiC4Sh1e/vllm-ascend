# SPDX-License-Identifier: Apache-2.0
"""Capture short, labelled replays after the timed samples. Export offline."""

from contextlib import contextmanager
from pathlib import Path

import torch
import torch_npu
from torch_npu.npu.mstx import mstx

REPLAYS = 12


@contextmanager
def recording(label):
    dst = Path("/results/traces") / label
    dst.mkdir(parents=True, exist_ok=False)
    p = torch_npu.profiler
    cfg = p._ExperimentalConfig(
        profiler_level=p.ProfilerLevel.Level1,
        aic_metrics=p.AiCMetrics.AiCoreNone,
        mstx=True,
        data_simplification=False,
    )
    torch.npu.synchronize()
    with p.profile(
        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
        on_trace_ready=p.tensorboard_trace_handler(str(dst), worker_name=label, analyse_flag=False),
        experimental_config=cfg,
    ):
        yield
        torch.npu.synchronize()
    print("TRACE_PATH", dst, list(dst.glob("*/PROF*")), flush=True)


def profile_pairs(local, graphs, expert, pressure):
    with recording(f"pair{384 // local}"):
        for name, (graph, _, _) in graphs.items():
            torch.npu.synchronize()
            rid = mstx.range_start("CASE_" + name, stream=torch.npu.current_stream())
            for _ in range(REPLAYS):
                pressure.add_(1)
                graph.replay()
                expert.replay()
            mstx.range_end(rid)
            torch.npu.synchronize()

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Inside the reserved container. Use one process per condition, never share graphs.
set -euo pipefail
client=/vllm-workspace/vllm-ascend/benchmarks/cmo950dt/decode.py
# The runtime reporter creates ./runtime/report when initializing vLLM.
cd /workspace
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=1
export OMP_NUM_THREADS=10 OMP_PROC_BIND=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
for pair in "$@"; do
    ep=${pair%:*}
    mode=${pair#*:}
    stem=/results/ep$ep-$mode
    printf '%s %s starting\n' "$(date -u +%T)" "$pair"
    python3 -u "$client" --model /model --ep "$ep" --mode "$mode" --out "$stem.json" >"$stem.log" 2>&1 || {
        tail -40 "$stem.log"
        exit 1
    }
    grep MEDIAN_TPOT "$stem.log"
    date -u +%T
done

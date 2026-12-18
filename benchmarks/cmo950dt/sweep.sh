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
flags=()
directory=/results
for pair in "$@"; do
    options=()
    if [[ $pair == *+trace ]]; then
        options+=(--trace)
        pair=${pair%+trace}
    fi
    if [[ $pair == *+pair ]]; then
        options+=(--pair)
        pair=${pair%+pair}
    fi
    if [[ $pair == *+micro ]]; then
        options+=(--micro)
        pair=${pair%+micro}
    fi
    suffix=
    if [[ $pair == *@normal || $pair == *@bypass ]]; then
        suffix=-${pair#*@}
        options+=(--routed-hint "${pair#*@}")
        pair=${pair%@*}
    fi
    ep=${pair%:*}
    mode=${pair#*:}
    stem=$directory/ep$ep-$mode$suffix
    printf '%s %s starting\n' "$(date -u +%T)" "$pair"
    run_case() {
        python3 -u "$client" --model /model --ep "$ep" --mode "$mode" --out "$stem.json" "${flags[@]}" "${options[@]}" >"$stem.log" 2>&1
    }
    if ! run_case; then
        tail -40 "$stem.log"
        if [[ -s $stem.json && ${#options[@]} -gt 0 ]]; then
            echo "Post-decode benchmark failed for $pair" | tee -a /results/errors.txt
            continue
        fi
        if [[ -n $suffix || ${#options[@]} -gt 0 ]]; then exit 1; fi
        # A failure before the first measurement can be isolated using eager
        # execution and SWA-only layers. Never mix modes within a comparison.
        if [[ $pair != "$1" ]] || compgen -G '/results/*.json' >/dev/null; then exit 1; fi
        flags=(--layers 2 --eager)
        directory=/results/eager2
        mkdir "$directory"
        stem=$directory/ep$ep-$mode$suffix
        echo "Retrying entire sweep with two layers in eager mode"
        run_case || { tail -40 "$stem.log"; exit 1; }
    fi
    grep MEDIAN_TPOT "$stem.log"
    date -u +%T
done

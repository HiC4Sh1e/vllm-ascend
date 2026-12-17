#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run ONLY as the foreground child of npu-lock run (900 s).
set -euo pipefail
out=$(pwd -P)
job=${out##*/}
src=$out/src
image=quay.io/ascend/vllm-ascend:v0.32.0rc1-a5-openeuler
model=${MODEL_DIR:?Set MODEL_DIR to a DeepSeek V4.1 model directory}
test "$(hostname)" = A5-03
test -s "$model/config.json"
test -s "$src/vllm_ascend/_build_info.py"
test ! -e "$out/cid"
test -z "$(docker ps -aq --filter "name=^/$job$")"
npu-lock status | grep -F '[RUNNING]' | grep -F "name=$job "
cleanup() {
    rc=$?
    trap - EXIT
    if test -s "$out/cid"; then
        cid=$(cat "$out/cid")
        if [[ $cid =~ ^[a-f0-9]{64}$ ]] && [[ $(docker inspect -f '{{index .Config.Labels "cmo.job"}}' "$cid") == "$job" ]]; then
            docker rm -f "$cid" || rc=98
        else
            rc=99
        fi
    fi
    echo "$rc" > "$out/run.rc"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
timeout -k 6 864 docker run --pull never --name "$job" --label "cmo.job=$job" \
    --cidfile "$out/cid" --privileged --network host --security-opt label=disable --shm-size 12g \
    -e ASCEND_RT_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v "$model:/model:ro" -v "$src:/vllm-workspace/vllm-ascend:ro" \
    -v "$out/results:/results" "$image" \
    bash /vllm-workspace/vllm-ascend/benchmarks/cmo950dt/sweep.sh "$@"

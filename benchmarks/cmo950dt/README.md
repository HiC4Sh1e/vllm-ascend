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

## MoE dispatch experiment

Set `shared_expert_cmo` to `"moe"` for a third timing option.
On DeepSeek V4.1, the auxiliary stream waits for routed TopK, requests the
two FP8 shared projections, then joins the main stream after routed
finalization. Dispatch, the two routed GMMs and combination can overlap
the requests. This path requires a separate, serial shared expert.
Each experiment uses a fresh vLLM process and verifies the observed site
for every layer. The default remains `"off"`.

### Native decode and isolated shared operations

Use the reservation procedure above with a fresh job. Replace the list of
cases following `reserved.sh` with the following cases.

```text
16:off+micro 16:moe 32:moe 32:off 8:off 8:moe 128:moe 128:off 64:off 64:moe
```

`+micro` measures the first layer after the ordinary decode samples. Inputs
are single-token BF16 vectors. The individual quantized matmuls reuse
prequantized activations and the loaded FP8 weights and scales. The complete
shared expert takes an unquantized activation. Its selected execution path
is recorded in the result. Time NPU graph replays with device events.
Before each sample, touch a separate 512 MiB buffer outside the timed
interval to apply cache pressure. This is a repeatable workload, with no
guarantee of a specific miss rate. Compare no preparation, serial CMO and
a warm replay. Report the operation alone and the serial interval including
preparation separately. The warm replay itself is outside the measurement.
The total includes an intermediate event. The no-preparation branch measures
the same event overhead. Keep all 100 observations after 10 warmups.

### Routed weight cache policy

The optional benchmark harness builds two fixed-shape MXFP4 kernels from
the installed CANN 9.2.1 grouped matmul headers. Build in a dedicated,
empty directory in the matching A5 image without exposing any NPU devices.
The build uses the local compiler, PyTorch and torch_npu headers. It reads
the installed CANN templates and specializes a private temporary copy.
The temporary trait edit adapts a preallocation initializer to the installed
Tensor API. Both builds share the same tile schedule, weights and bridge to
the PyTorch NPU task queue. Only the routed weight cache policy is varied.
Keep the resulting libraries with the local experiment. Do not commit them.

```bash
mkdir -p "$TREE/benchmarks/cmo950dt/lib"
cd "$TREE/benchmarks/cmo950dt/lib"
bash ../build_routed.sh
```

The 950DT weight path in the installed Blaze kernel uses a conditional
non-allocating L2 hint when M fits in one tile and K is divisible by 256.
A native operator can choose other templates. Treat native decode as a
separate experiment. Force `normal` and `bypass` within the matched pair
to measure sensitivity to the hint. This hint applies to the packed routed
weight read. It does not flush existing lines or control scales or shared
weights. Use the architecture-specific [Ascend C cache guidance](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_mode_config.html)
for its semantics.

Use the same reservation procedure with another fresh job. The case suffix
selects a forced policy for decode. Ordinary prefill uses native GMM.
Check both custom projections against native GMM before timing and verify
both shapes were submitted on all six layers. This harness assumes TP1,
a count or cumulative group list, BF16 output and the exact FP8/FP4
layouts checked by `routed.py`.

```text
16:off@normal+pair 16:moe@normal 16:moe@bypass 16:off@bypass
128:off@bypass+pair 128:moe@bypass 128:moe@normal 128:off@normal
```

`+pair` captures the first routed MLP with fixed single-row assignments
to the first top-k experts, with and without concurrent prefetch. It
replays the shared expert immediately afterwards. Report the routed
interval including the stream join, the subsequent shared interval and
their total. The rotated test order includes native GMM as a reference.
This isolates competition between the two MLPs. It excludes the router,
dispatch and combination. Record any failure of these supplementary
measurements in `results/errors.txt` and exclude missing cases.

```bash
python3 benchmarks/cmo950dt/compare.py "$NATIVE_RESULTS" --mode moe
for policy in normal bypass; do
    python3 benchmarks/cmo950dt/compare.py "$HINT_RESULTS" --mode moe --hint "$policy" --ep 16 128
done
```

## Gate-only and empty-stream study

The `shared_expert_cmo` setting has four relevant values for this test.
`off` skips the auxiliary stream. `empty` keeps the same two stream waits
and submits no CMO. `gate` prefetches only the packed shared Gate+Up weight.
`moe` prefetches both shared weights. The previous `overlap` mode still
uses the attention window. Use a fresh graph per mode.

The short benchmark now sets a fixed 2 GiB KV cache budget to avoid
depending on the difference between two device-wide memory snapshots.
Both custom libraries and the task queue bridge from the previous section
must be available for the supplementary pair study. With a new job and
the same reservation wrapper, use the following arguments in one command.

```text
16:gate+pair+trace 16:empty+trace 16:off+trace 16:moe+trace
128:moe+pair+trace 128:off+trace 128:empty+trace 128:gate+trace
```

Timing precedes profiling. The paired test rotates 12 conditions with
100 measured repetitions. The independent trace pass uses 12 replays
per labelled case on layer zero. The full decoder trace uses a separate
request with six decode intervals following prefill. The paired graph
starts at GMM1 and omits routing preparation. Actual decode forks after
TopK, before routing preparation. Compare these schedules separately.

The raw data is under `results/traces/<label>/*/PROF_*`. Work on a copy
of each PROF directory for offline export. Use the analysis tools from
the matching CANN 9.2.1 image. For example, set PROF to one copy and
LABEL to its trace label such as pair16 or ep16-gate.

```bash
set -eu
tool="$ASCEND_HOME_PATH/tools/profiler/profiler_tool/analysis/msprof/msprof.py"
python3 "$tool" export summary -dir "$PROF"
python3 "$tool" export timeline -dir "$PROF"
mkdir -p profiles
python3 -m zipfile -c "profiles/$LABEL.zip" \
  "$PROF"/mindstudio_profiler_output/task_time_*.csv \
  "$PROF"/mindstudio_profiler_output/msprof_2*.json \
  "$PROF"/mindstudio_profiler_output/op_summary_*.csv
python3 benchmarks/cmo950dt/analyze_trace.py profiles derived
for mode in empty gate moe; do
    python3 benchmarks/cmo950dt/compare.py "$RESULTS" --mode "$mode" --ep 16 128
done
```

The analyzer joins device MSTX ranges by stream and task ID, uses
decimal timestamps before subtraction, and excludes the initial prefill.
Check `stages.csv` for each CMO start relative to GMM1 and the exact
stage containing that start. `medians.csv` aggregates by condition.
`clips.json` retains task IDs, streams, durations and offsets. CMO task
duration is a scheduler observation. It cannot establish when the last
weight byte arrived in L2. Compare GMM1 duration, the joining stream's
wait, and shared compute separately. Estimate synchronization cost from
empty minus off in the unprofiled runs.

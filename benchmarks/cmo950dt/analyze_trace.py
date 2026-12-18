# SPDX-License-Identifier: Apache-2.0
"""Summarize msprof device intervals. Use decimal timestamps to preserve sub-us resolution."""

import argparse
import csv
import io
import json
import statistics
import zipfile
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

MODES = ("off", "empty", "gate", "moe")
COUNT = {"off": 0, "empty": 0, "gate": 1, "moe": 2}


def read_tasks(src):
    with zipfile.ZipFile(src) as z:
        (tasks,) = [n for n in z.namelist() if Path(n).name.startswith("task_time_")]
        (trace,) = [n for n in z.namelist() if Path(n).name.startswith("msprof_2")]
        js = json.loads(z.read(trace))
        rows = list(csv.DictReader(io.StringIO(z.read(tasks).decode("utf-8-sig"))))
    origin = min(Decimal(r["task_start(us)"]) for r in rows)
    events = []
    for r in rows:
        events.append(
            dict(
                start=float(Decimal(r["task_start(us)"]) - origin),
                end=float(Decimal(r["task_stop(us)"]) - origin),
                dur=float(r["task_time(us)"]),
                name=r["kernel_name"],
                kind=r["kernel_type"],
                stream=int(r["stream_id"]),
                task=int(r["task_id"]),
            )
        )
    events.sort(key=lambda r: r["start"])
    cases = {}
    for r in js:
        if r["name"].startswith("CASE_") and r["ph"] == "X" and "Task Id" in r["args"]:
            markers = [
                e
                for e in events
                if e["kind"] == "PROFILER_TRACE_EX" and e["stream"] == int(r["args"]["Physic Stream Id"])
            ]
            i = next(i for i, m in enumerate(markers) if m["task"] == int(r["args"]["Task Id"]))
            cases[r["name"][5:]] = (markers[i]["start"], markers[i + 1]["end"])
    return events, cases


def split(rows, prefix):
    starts = [i for i, r in enumerate(rows) if r["name"].startswith(prefix)]
    return [rows[i:j] for i, j in zip(starts, starts[1:] + [len(rows)])]


def samples(src):
    rows, cases = read_tasks(src)
    if src.stem.startswith("pair"):
        assert len(cases) == 12
        for name, (begin, end) in cases.items():
            group = [r for r in rows if begin <= r["start"] < end]
            samples = split(group, "Add_BFLOAT16")
            assert len(samples) == 12, (name, len(samples))
            for i, sample in enumerate(samples):
                yield name, i + 1, sample
    else:
        # Six graph replays following the 32-token prefill. Never include prefill.
        starts = [i for i, r in enumerate(rows) if r["kind"] == "MODEL_EXECUTE"]
        assert len(starts) == 6
        layers = split(rows[starts[0] :], "MoeGatingTopK")
        assert len(layers) == 36, len(layers)
        for i, chunk in enumerate(layers):
            stop = next(j for j, r in enumerate(chunk) if r["name"].startswith("HcPost"))
            yield src.stem, i + 1, chunk[:stop]


def summarize(name, index, rows):
    mode = name.split("-")[-1]

    def pick(prefix):
        return [r for r in rows if r["name"].startswith(prefix)]

    g1, g2 = pick(("GroupedMatmul", "routed0", "routed1"))
    gate, down = pick("QuantBatchMatmul")
    swiglu, shared_act = pick("SwigluGroupQuant")
    (quant,) = pick("DynamicMxQuant")
    init = pick("MoeInitRouting")
    finish = pick("MoeFinalizeRouting")
    start = (init or [g1])[0]["start"]
    last = (finish or [g2])[0]
    main = g1["stream"]
    cmo = [r for r in rows if r["kind"] == "CMO"]
    assert len(cmo) == COUNT[mode], (name, index, len(cmo))
    # Ignore unrelated event waits on background streams in the same time window.
    side = {r["stream"] for r in rows if r["kind"] == "EVENT RECORD" and r["stream"] != main}
    assert len(side) == int(mode != "off")
    assert all(r["stream"] in side for r in cmo)
    waits = [
        r
        for r in rows
        if r["kind"] == "EVENT WAIT" and r["stream"] == main and last["end"] <= r["start"] < quant["start"]
    ]

    assert len(waits) == len(side)

    def stage(t):
        for lbl, events in (("init", init), ("GMM1", [g1]), ("activation", [swiglu]), ("GMM2", [g2])):
            if any(r["start"] <= t < r["end"] for r in events):
                return lbl
        return "outside"

    stats = dict(
        case=name,
        sample=index,
        init_us=sum(x["dur"] for x in init),
        gmm1_us=g1["dur"],
        act_us=swiglu["dur"],
        gmm2_us=g2["dur"],
        finalize_us=sum(x["dur"] for x in finish),
        wait_us=sum(x["dur"] for x in waits),
        join_gap_us=quant["start"] - last["end"],
        shared_gate_us=gate["dur"],
        shared_down_us=down["dur"],
        shared_us=down["end"] - quant["start"],
        span_us=down["end"] - start,
        cmo_count=len(cmo),
        cmo_offset_us=cmo[0]["start"] - start if cmo else None,
        cmo_vs_gmm1_us=cmo[0]["start"] - g1["start"] if cmo else None,
        cmo_stage="|".join(stage(r["start"]) for r in cmo),
    )
    labels = {
        id(g1): "GMM1",
        id(g2): "GMM2",
        id(gate): "Gate+Up",
        id(down): "Down",
        id(swiglu): "Activation",
        id(shared_act): "SwiGLU",
        id(quant): "Quant",
    }
    if init:
        labels[id(init[0])] = "Dispatch"
        labels[id(finish[0])] = "Combine"
    view = []
    for r in rows:
        label = labels.get(id(r), r["kind"])
        if id(r) not in labels and label not in ("CMO", "EVENT WAIT", "EVENT RECORD", "EVENT_RESET"):
            continue
        if id(r) not in labels and r["stream"] != main and r["stream"] not in side:
            continue
        view.append(
            dict(
                label=label,
                t=round(r["start"] - start, 3),
                dur=r["dur"],
                stream=r["stream"],
                task=r["task"],
                main=r["stream"] == main,
            )
        )
    return stats, view


def analyze(source, output):
    stages = []
    clips = defaultdict(list)
    medians = []
    for src in sorted(source.glob("*.zip")):
        groups = defaultdict(list)
        for name, i, chunk in samples(src):
            row, view = summarize(name, i, chunk)
            stages.append(dict(source=src.stem, **row))
            clips[src.stem + "/" + name].append(view)
            groups[name].append(row)
        for name, rows in groups.items():
            med = dict(source=src.stem, case=name, count=len(rows))
            for k, v in rows[0].items():
                if k != "sample" and isinstance(v, (int, float)):
                    med[k] = round(statistics.median(r[k] for r in rows), 4)
            med["placements"] = ",".join(sorted({r["cmo_stage"] for r in rows}))
            medians.append(med)
    output.mkdir(exist_ok=True, parents=True)
    for file, items in (("stages", stages), ("medians", medians)):
        keys = list(dict.fromkeys(k for row in items for k in row))
        with (output / f"{file}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(items)
    (output / "clips.json").write_text(json.dumps(clips))
    return medians


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.source, args.output)

# SPDX-License-Identifier: Apache-2.0
"""Compare independent vLLM launches, with a median over 100-interval requests."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


def load(path, ep, mode, hint="native"):
    data = json.loads(path.read_text())
    local = 384 // ep
    if (data["ep"], data["local"], data["top_k"], data["mode"], data["decode_steps"]) != (
        ep,
        local,
        min(local, 6),
        mode,
        100,
    ):
        raise ValueError(f"Unexpected workload: {path}")
    if data.get("routed_hint", "native") != hint:
        raise ValueError(f"Unexpected GMM policy: {path}")
    for layer in data["layers"]:
        if layer.get("routed_hint", "native") != hint:
            raise ValueError(f"Unexpected routed layer: {path}")
        if hint != "native" and layer["routed_seen"] != [[2304, 5120], [5120, 4608]]:
            raise ValueError(f"Missing custom GMM call: {path}")
        if layer["local_experts"] != local or layer["cmo_enabled"] != (mode not in ("off", "empty")):
            raise ValueError(f"Unexpected MoE configuration: {path}")
    for sample in data["samples"]:
        times = sample["intervals_ms"]
        if len(times) != 100 or min(times) <= 0 or not math.isclose(mean(times), sample["tpot_ms"]):
            raise ValueError(f"Invalid decode timing: {path}")
    if not math.isclose(median(s["tpot_ms"] for s in data["samples"]), data["median_ms"]):
        raise ValueError(f"Inconsistent median: {path}")
    return data


def compare(root, ep, mode="overlap", hint="native"):
    suffix = "" if hint == "native" else f"-{hint}"
    a, b = [load(root / f"ep{ep}-{site}{suffix}.json", ep, site, hint) for site in ("off", mode)]
    if any(a[k] != b[k] for k in ("eager", "prompt_length")) or len(a["samples"]) != len(b["samples"]):
        raise ValueError("Inconsistent execution settings")
    if not a["layers"] or len(a["layers"]) != len(b["layers"]):
        raise ValueError("Inconsistent layer count")
    for left, right in zip(a["layers"], b["layers"]):
        if left.get("cmo_site", "off") != "off" or right.get("cmo_site", mode) != mode:
            raise ValueError("Incorrect prefetch site")
        if dict(left, cmo_enabled=mode != "empty", cmo_site=mode) != dict(right, cmo_site=mode):
            raise ValueError("Inconsistent weight layout")
    off, on = [[s["tpot_ms"] for s in item["samples"]] for item in (a, b)]
    return off, on, (1 - median(on) / median(off)) * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=("overlap", "moe", "empty", "gate"), default="overlap")
    parser.add_argument("--hint", choices=("native", "normal", "bypass"), default="native")
    parser.add_argument("--ep", type=int, choices=(8, 16, 32, 64, 128), nargs="+", default=[8, 16, 32, 64, 128])
    args = parser.parse_args()
    print("| EP proxy | local | top-k | OFF ms | ON ms | TPOT reduction |")
    print("|---:|---:|---:|---:|---:|---:|")
    for ep in args.ep:
        off, on, change = compare(args.root, ep, args.mode, args.hint)
        print(f"| {ep} | {384 // ep} | {min(6, 384 // ep)} | {median(off):.4f} | {median(on):.4f} | {change:+.2f}% |")


if __name__ == "__main__":
    main()

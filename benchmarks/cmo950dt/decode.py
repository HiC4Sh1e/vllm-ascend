# SPDX-License-Identifier: Apache-2.0
"""Single-rank DeepSeek V4.1 decode. Use a fresh process for each graph."""

import argparse
import json
import shutil
import statistics
import tempfile
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

from safetensors import safe_open
from vllm import LLM, SamplingParams
from vllm.model_executor.model_loader import DefaultModelLoader, register_model_loader
from vllm.sampling_params import RequestOutputKind

EP_FACTORS = (8, 16, 32, 64, 128)
DECODE_STEPS = 100
KV_CACHE_BYTES = 2 * 1024**3
PROMPT = list(range(1000, 1032))


def select_weights(source, layers, local):
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    for name, shard in index.items():
        parts = name.split(".")
        if parts[0] == "layers":
            if int(parts[1]) >= layers or ".engram." in name or name.endswith(".bias_vl"):
                continue
            if ".ffn.experts." in name and int(parts[4]) >= local:
                continue
        elif name not in ("embed.weight", "head.weight", "norm.weight"):
            continue
        shards[shard].append(name)
    for shard, names in sorted(shards.items()):
        with safe_open(source / shard, framework="pt", device="cpu") as weights:
            for name in names:
                if ".ffn.gate." in name:
                    yield name, weights.get_slice(name)[:local]
                else:
                    yield name, weights.get_tensor(name)


@register_model_loader("shared_cmo_subset")
class SubsetLoader(DefaultModelLoader):
    """Stream real FP8/FP4 tensors and slice only the local router rows."""

    def download_model(self, model_config):
        pass

    def load_model(self, *args, **kwargs):
        model = super().load_model(*args, **kwargs)
        if self.hint != "native":
            from routed import install

            install(model, self.hint, self.local)
        return model

    def get_all_weights(self, model_config, model):
        cfg = model_config.hf_config
        self.hint = cfg.cmo_routed_hint
        self.local = cfg.n_routed_experts
        self.counter_before_loading_weights = time.perf_counter()
        yield from select_weights(Path(cfg.cmo_source), cfg.num_hidden_layers, cfg.n_routed_experts)


def prepare_model(source, target, ep, layers, hint="native"):
    config = json.loads((source / "config.json").read_text())
    text = config["text_config"]
    assert text["n_routed_experts"] == 384 and text["n_shared_experts"] == 1
    local = text["n_routed_experts"] // ep
    text.update(
        cmo_source=str(source.resolve()),
        cmo_routed_hint=hint,
        n_routed_experts=local,
        num_experts_per_tok=min(local, text["num_experts_per_tok"]),
        num_hidden_layers=layers,
        num_hash_layers=0,
        engram_layer_ids=[],
        engram_num_embeddings=[],
        num_nextn_predict_layers=0,
    )
    # No draft model, vision encoder or Engram tables in this text-only proxy.
    config.pop("vision_config", None)
    (target / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(source / name, target / name)
    return local, text["num_experts_per_tok"]


def inspect_model(model):
    records = []
    submitted = {
        layer.layer_idx: getattr(layer, "shared_cmo_submitted", False)
        for layer in model.modules()
        if type(layer).__name__ == "DeepseekV41DecoderLayer"
    }
    for layer in model.modules():
        if type(layer).__name__ != "DeepseekV41MoE":
            continue
        mlp = layer.shared_experts
        weights = [mlp.gate_up_proj.weight, mlp.down_proj.weight]
        launch = getattr(layer.experts.routed_experts, "cmo_grouped_matmul", None)
        records.append(
            dict(
                layer=layer.layer_idx,
                routed_hint=launch.hint if launch else "native",
                routed_seen=sorted(launch.seen) if launch else [],
                blocks=launch.blocks if launch else None,
                cmo_enabled=submitted[layer.layer_idx] or getattr(mlp, "moe_cmo_submitted", False),
                cmo_site=getattr(mlp, "moe_cmo_site", "overlap" if submitted[layer.layer_idx] else "off"),
                local_experts=layer.n_local_physical_experts,
                shapes=[list(w.shape) for w in weights],
                dtype=[str(w.dtype) for w in weights],
                sizes=[w.numel() * w.element_size() for w in weights],
                routed_shapes={
                    k: list(v.shape) for k, v in layer.named_parameters() if k.endswith(("w13_weight", "w2_weight"))
                },
            )
        )
    return records


def generate(engine, index, steps):
    params = SamplingParams(
        temperature=0,
        ignore_eos=True,
        max_tokens=steps + 1,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )
    engine.add_request(str(index), {"prompt_token_ids": PROMPT}, params)
    stamps = []
    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = time.perf_counter_ns()
        for output in outputs:
            token_ids = output.outputs[0].token_ids
            if token_ids:
                if len(token_ids) != 1:
                    raise RuntimeError("Expected one token per decode step")
                stamps.append(now)
    if len(stamps) != steps + 1:
        raise RuntimeError(f"Received {len(stamps)} tokens, expected {steps + 1}")
    intervals = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
    return dict(tpot_ms=(stamps[-1] - stamps[0]) / 1e6 / steps, intervals_ms=intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ep", type=int, choices=EP_FACTORS, required=True)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--mode", choices=("off", "overlap", "moe", "gate", "empty"), default="off")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--micro", action="store_true")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--routed-hint", choices=("native", "normal", "bypass"), default="native")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory() as directory:
        local, top_k = prepare_model(args.model, Path(directory), args.ep, args.layers, args.routed_hint)
        graph = (
            {}
            if args.eager
            else dict(
                compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]}
            )
        )
        llm = LLM(
            model=directory,
            load_format="shared_cmo_subset",
            tokenizer_mode="deepseek_v41",
            language_model_only=True,
            skip_mm_profiling=True,
            quantization="deepseek_v4_fp8",
            tensor_parallel_size=1,
            seed=42,
            max_model_len=1024,
            max_num_seqs=1,
            max_num_batched_tokens=256,
            block_size=128,
            enable_prefix_caching=False,
            async_scheduling=False,
            swa_bounded_replay=False,
            # Bound the short single-request cache independently of device memory deltas.
            kv_cache_memory_bytes=KV_CACHE_BYTES,
            gpu_memory_utilization=0.35,
            enforce_eager=args.eager,
            disable_log_stats=True,
            additional_config={"shared_expert_cmo": args.mode},
            **graph,
        )
        generate(llm.llm_engine, 0, DECODE_STEPS)
        layers = llm.apply_model(inspect_model)[0]
        print("MODEL_CHECK", layers[:1], len(layers), flush=True)
        assert all(r["routed_hint"] == args.routed_hint for r in layers)
        if args.routed_hint != "native":
            assert all(r["routed_seen"] == [(2304, 5120), (5120, 4608)] for r in layers)
        assert all(r["cmo_site"] == args.mode for r in layers)
        assert all(r["cmo_enabled"] == (args.mode not in ("off", "empty")) for r in layers)
        assert len(layers) == args.layers and all(r["local_experts"] == local for r in layers)
        if any(shape[0] != local for r in layers for shape in r["routed_shapes"].values()):
            raise ValueError("Routed parameter count differs from the requested local EP proxy")
        samples = [generate(llm.llm_engine, i + 1, DECODE_STEPS) for i in range(args.repeats)]
        result = dict(
            ep=args.ep,
            local=local,
            top_k=top_k,
            mode=args.mode,
            routed_hint=args.routed_hint,
            eager=args.eager,
            kv_cache_bytes=KV_CACHE_BYTES,
            prompt_length=len(PROMPT),
            decode_steps=DECODE_STEPS,
            layers=layers,
            samples=samples,
            median_ms=statistics.median(r["tpot_ms"] for r in samples),
        )
        args.out.write_text(json.dumps(result, indent=2))
        print("MEDIAN_TPOT_MS", result["median_ms"], flush=True)
        if args.micro:
            from micro import benchmark

            llm.apply_model(benchmark)
        if args.pair:
            from pair import benchmark_pair

            llm.apply_model(partial(benchmark_pair, trace=args.trace))
        if args.trace:
            from record_cmo import recording

            with recording(args.out.stem):
                generate(llm.llm_engine, args.repeats + 1, 6)


if __name__ == "__main__":
    main()

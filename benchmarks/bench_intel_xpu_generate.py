"""End-to-end generation throughput on the Intel-XPU Triton fallback path
(docs/intel-port/README.md, Milestone 3), via the same freetoken.llm.LLM
offline API bench_decode_moe.py uses through the served path.

No real checkpoint needed: builds a synthetic dense Llama config (default:
TinyLlama-1.1B-shaped -- hidden_size=2048, 22 layers, GQA 32/4 heads,
head_dim=64 -- large enough that per-step time is dominated by real compute,
not kernel-launch overhead) and runs it with --dummy-weight, since only
throughput is being measured here, not output correctness (that's what
tests/kernels/*_xpu.py check, against real references).

Prefill throughput is measured as prompt_len / latency of a max_tokens=1 call
(the decode step's cost is negligible next to a long prefill). Decode
throughput is measured as (max_tokens - 1) / latency of a short-prompt,
long-max_tokens call (prefill cost is negligible next to a long decode run) --
the standard approximation local-inference benchmarks use when the engine
doesn't expose a per-token timestamp.

Run: PYTHONPATH=python python benchmarks/bench_intel_xpu_generate.py
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass(frozen=True)
class ModelShape:
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 22
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    vocab_size: int = 32000
    max_position_embeddings: int = 4096


def _write_config(model_dir: Path, shape: ModelShape) -> None:
    config = {
        "_name_or_path": "intel-port-bench-dense-llama",
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "hidden_act": "silu",
        "hidden_size": shape.hidden_size,
        "initializer_range": 0.02,
        "intermediate_size": shape.intermediate_size,
        "max_position_embeddings": shape.max_position_embeddings,
        "model_type": "llama",
        "num_attention_heads": shape.num_attention_heads,
        "num_hidden_layers": shape.num_hidden_layers,
        "num_key_value_heads": shape.num_key_value_heads,
        "pad_token_id": 0,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-06,
        "rope_scaling": None,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.38.0.dev0",
        "use_cache": True,
        "vocab_size": shape.vocab_size,
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))


def _tokenizer_source() -> Path:
    """A real HF tokenizer's files, downloaded once for Milestone 3 -- vocab_size
    doesn't need to match the model config's, only how many ids are ever sampled;
    dummy-weight generation samples uniformly, well inside this tokenizer's 32000."""
    import huggingface_hub

    snapshot = huggingface_hub.snapshot_download(
        "hf-internal-testing/tiny-random-LlamaForCausalLM",
        allow_patterns=["tokenizer*", "special_tokens_map.json", "generation_config.json"],
    )
    return Path(snapshot)


def _build_model_dir(shape: ModelShape, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_config(out_dir, shape)
    src = _tokenizer_source()
    for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json",
                 "special_tokens_map.json", "generation_config.json"):
        f = src / name
        if f.exists():
            (out_dir / name).write_bytes(f.read_bytes())
    return out_dir


def _time_call(llm, prompt_ids: list[int], max_tokens: int, sampling_params) -> float:
    start = time.perf_counter()
    llm.generate([prompt_ids], sampling_params)
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=None, help="Reuse an existing model dir instead of building one")
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--intermediate-size", type=int, default=5632)
    parser.add_argument("--num-layers", type=int, default=22)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--prefill-len", type=int, default=1024, help="Prompt length for the prefill-throughput measurement")
    parser.add_argument("--decode-steps", type=int, default=128, help="max_tokens for the decode-throughput measurement")
    parser.add_argument("--warmup-tokens", type=int, default=8, help="max_tokens for a throwaway warmup call")
    parser.add_argument("--json-out", default=None,
                         help="Also write {prefill_tok_s, decode_tok_s, ...shape} as JSON to this path, "
                              "for tools (e.g. web/launcher.py's benchmark job) that want structured results "
                              "instead of scraping stdout.")
    args = parser.parse_args()

    from freetoken.core import SamplingParams
    from freetoken.llm import LLM

    if args.model_dir:
        model_dir = Path(args.model_dir)
    else:
        shape = ModelShape(
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_hidden_layers=args.num_layers,
            num_attention_heads=args.num_heads,
            num_key_value_heads=args.num_kv_heads,
        )
        model_dir = _build_model_dir(shape, Path("benchmarks") / ".bench_dense_llama")
        print(f"Built synthetic dense Llama config at {model_dir} "
              f"(hidden={shape.hidden_size}, layers={shape.num_hidden_layers}, "
              f"heads={shape.num_attention_heads}/{shape.num_key_value_heads})")

    llm = LLM(model_path=str(model_dir), dtype=torch.bfloat16, cuda_graph_max_bs=0, use_dummy_weight=True)
    print(f"Engine booted on device: {llm.device}")

    greedy = SamplingParams(max_tokens=args.warmup_tokens, temperature=0.0)
    warmup_prompt = list(range(2, 2 + 16))
    _time_call(llm, warmup_prompt, args.warmup_tokens, greedy)
    print("Warmup done.")

    prefill_prompt = list(range(2, 2 + args.prefill_len))
    prefill_params = SamplingParams(max_tokens=1, temperature=0.0)
    prefill_time = _time_call(llm, prefill_prompt, 1, prefill_params)
    prefill_tok_s = args.prefill_len / prefill_time
    print(f"Prefill: {args.prefill_len} tokens in {prefill_time * 1000:.1f} ms "
          f"-> {prefill_tok_s:.0f} tok/s")

    decode_prompt = list(range(2, 2 + 8))
    decode_params = SamplingParams(max_tokens=args.decode_steps, temperature=0.0)
    decode_time = _time_call(llm, decode_prompt, args.decode_steps, decode_params)
    decode_tok_s = (args.decode_steps - 1) / decode_time
    print(f"Decode: ~{args.decode_steps} tokens in {decode_time * 1000:.1f} ms "
          f"-> {decode_tok_s:.1f} tok/s (bs=1)")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "prefill_tok_s": round(prefill_tok_s, 1),
            "decode_tok_s": round(decode_tok_s, 1),
            "hidden_size": args.hidden_size,
            "intermediate_size": args.intermediate_size,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "num_kv_heads": args.num_kv_heads,
        }))

    llm.shutdown()


if __name__ == "__main__":
    main()

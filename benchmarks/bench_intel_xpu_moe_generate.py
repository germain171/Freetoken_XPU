"""MoE correctness + throughput check on the Intel-XPU Triton fallback path
(docs/intel-port/README.md), using the REAL Qwen3-Coder-30B-A3B-Instruct
architecture shape (Qwen/Qwen3-Coder-30B-A3B-Instruct's config.json:
hidden_size=2048, moe_intermediate_size=768, num_experts_per_tok=8,
head_dim=128, 32/4 GQA heads, vocab_size=151936), scaled down in DEPTH and
EXPERT COUNT ONLY (num_hidden_layers, num_experts) so the dummy bf16 weights
fit on a single Arc B60 without the CPU/host expert-offload backend --
kernel-level correctness (routing, moe_align, the fused-expert GEMM) doesn't
depend on how many layers or experts there are, only on real per-expert
tensor shapes and a real top-8-of-N routing decision, both of which this
config keeps genuine.

--moe-strategy defaults to "fused" (GPU-resident experts, the exact code path
kernel/triton/moe_router.py + moe_align.py + fused_moe.py were verified on in
Milestone 2). --moe-strategy hybrid/offload/cpu exercise the CPU-executor +
host expert-cache path via its Milestone 7 plain-copy fallback (correctness
only -- no async CPU/GPU overlap on XPU yet, see docs/intel-port/README.md).
Don't pass "auto": its GPU-identity/UMA auto-detection helpers (engine.py's
_profile_gpu/_is_unified_memory_gpu) have no XPU branch yet and will silently
resolve to whatever their CUDA-only probes default to, not a real decision.

This is a correctness/plumbing check first, a throughput number second: the
real Qwen3-Coder-30B-A3B-Instruct model (48 layers, 128 experts, Q4_K_M GGUF)
was separately benchmarked directly with llama.cpp/llama-bench on the same
GPU for comparison -- see docs/intel-port/README.md. The two numbers are
NOT a fair apples-to-apples comparison (different depth, expert count,
weight values, and crucially quantization: this script's weights are random
bf16, llama.cpp's are real Q4_K_M) -- this script's throughput number exists
to characterize where FreeToken's fused-MoE path sits at a proportionate
scale, not to claim parity or superiority against llama.cpp's number.

Run: PYTHONPATH=python python benchmarks/bench_intel_xpu_moe_generate.py
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class MoeShape:
    hidden_size: int = 2048
    moe_intermediate_size: int = 768
    num_hidden_layers: int = 8
    num_experts: int = 16
    num_experts_per_tok: int = 8  # real value -- exercises real top-8 routing
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 151936  # real value -- matches the real tokenizer
    # NOT the real model's 262144: RotaryEmbedding precomputes a cos/sin cache
    # sized to this directly (kernel/../layers/rotary.py), and other context-length-
    # proportional buffers may too -- there's no reason this correctness/throughput
    # check needs anywhere near a 256K context, so keep it modest deliberately.
    max_position_embeddings: int = 8192


def _write_config(model_dir: Path, shape: MoeShape) -> None:
    config = {
        "_name_or_path": "intel-port-bench-qwen3-moe-scaled",
        "architectures": ["Qwen3MoeForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "decoder_sparse_step": 1,
        "eos_token_id": 151645,
        "head_dim": shape.head_dim,
        "hidden_act": "silu",
        "hidden_size": shape.hidden_size,
        "initializer_range": 0.02,
        "intermediate_size": shape.moe_intermediate_size,
        "max_position_embeddings": shape.max_position_embeddings,
        "max_window_layers": shape.num_hidden_layers,
        "mlp_only_layers": [],
        "model_type": "qwen3_moe",
        "moe_intermediate_size": shape.moe_intermediate_size,
        "norm_topk_prob": True,
        "num_attention_heads": shape.num_attention_heads,
        "num_experts": shape.num_experts,
        "num_experts_per_tok": shape.num_experts_per_tok,
        "num_hidden_layers": shape.num_hidden_layers,
        "num_key_value_heads": shape.num_key_value_heads,
        "output_router_logits": False,
        "rms_norm_eps": 1e-06,
        "rope_scaling": None,
        "rope_theta": 10000000,
        "router_aux_loss_coef": 0.001,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.52.3",
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": shape.vocab_size,
    }
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))


_TOKENIZER_FILENAMES = (
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
    "vocab.json", "merges.txt", "special_tokens_map.json", "generation_config.json",
)


def _build_model_dir(shape: MoeShape, out_dir: Path) -> Path:
    import huggingface_hub

    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot = Path(huggingface_hub.snapshot_download(
        "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        allow_patterns=["tokenizer*", "vocab.json", "merges.txt", "generation_config.json"],
    ))
    # Copy only the exact tokenizer filenames -- snapshot_download's allow_patterns only
    # controls what it FETCHES, not what's already sitting in that shared HF cache
    # directory from an unrelated earlier download (e.g. a manual config.json fetch for
    # inspection). Blindly iterating the snapshot dir and copying every file it contains
    # copies that too, silently overwriting the synthetic config written below.
    for name in _TOKENIZER_FILENAMES:
        f = snapshot / name
        if f.is_file():
            (out_dir / name).write_bytes(f.read_bytes())
    _write_config(out_dir, shape)  # after the tokenizer copy, so nothing can overwrite it
    return out_dir


def _time_call(llm, prompt_ids: list[int], sampling_params) -> float:
    start = time.perf_counter()
    llm.generate([prompt_ids], sampling_params)
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-experts", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--moe-intermediate-size", type=int, default=768)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--prefill-len", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--moe-strategy", default="fused",
                         help="Default 'fused' is the GPU-resident path this script's docstring "
                              "describes (the only one verified correct/at-speed on Intel XPU so far). "
                              "'hybrid'/'offload'/'cpu' exercise the CPU-executor/expert-cache plain-copy "
                              "fallback (docs/intel-port/README.md, Milestone 7) -- correctness-only on "
                              "XPU right now, no async CPU/GPU overlap.")
    parser.add_argument("--moe-cpu-layers", default=None,
                         help="With --moe-strategy offload/hybrid: which layers compute on the CPU "
                              "executor -- a count ('8'), a fraction ('0.5'), an explicit id list "
                              "('3,7,11'), or 'auto'. Unset leaves it to the engine's own default. "
                              "See web/launcher.py's offload-sweep job, which iterates this.")
    parser.add_argument("--moe-cache-size", type=int, default=None,
                         help="With --moe-strategy offload/hybrid: GPU-resident expert slot count. "
                              "Unset falls back to moe_cache_auto=True (sized from free VRAM).")
    parser.add_argument("--moe-cpu-threads", type=int, default=None,
                         help="Worker thread count for --moe-strategy cpu/hybrid's CPU executor. "
                              "0 = one thread per physical core (the engine's own auto sizing). "
                              "Unset leaves it to the engine's own default.")
    parser.add_argument("--json-out", default=None,
                         help="Also write {prefill_tok_s, decode_tok_s, moe_strategy, moe_cpu_layers, "
                              "moe_cache_size} as JSON to this path (web/launcher.py's offload sweep "
                              "reads this instead of scraping stdout).")
    args = parser.parse_args()

    from freetoken.core import SamplingParams
    from freetoken.llm import LLM

    shape = MoeShape(
        num_hidden_layers=args.num_layers, num_experts=args.num_experts,
        num_experts_per_tok=args.top_k, hidden_size=args.hidden_size,
        moe_intermediate_size=args.moe_intermediate_size, vocab_size=args.vocab_size,
        num_attention_heads=args.num_heads, num_key_value_heads=args.num_kv_heads,
        head_dim=args.head_dim,
    )
    model_dir = _build_model_dir(shape, Path("benchmarks") / ".bench_qwen3_moe")
    print(f"Built synthetic Qwen3-MoE config at {model_dir} "
          f"(layers={shape.num_hidden_layers}, experts={shape.num_experts}, "
          f"top-{shape.num_experts_per_tok}, hidden={shape.hidden_size}, "
          f"moe_intermediate={shape.moe_intermediate_size})")

    llm_kwargs = dict(
        model_path=str(model_dir), dtype=torch.bfloat16, cuda_graph_max_bs=0,
        use_dummy_weight=True, moe_strategy=args.moe_strategy,
    )
    if args.moe_cpu_layers is not None:
        llm_kwargs["moe_cpu_layers"] = args.moe_cpu_layers
    if args.moe_cpu_threads is not None:
        llm_kwargs["moe_cpu_threads"] = args.moe_cpu_threads
    if args.moe_cache_size is not None:
        llm_kwargs["moe_cache_size"] = args.moe_cache_size
    else:
        # offload/hybrid need a sized expert cache (moe_cache_size=0 raises); "cpu" sizes
        # its own fixed buffer and ignores this, "fused" doesn't use a cache at all -- auto
        # is a safe default across all four strategies when no explicit size is swept.
        llm_kwargs["moe_cache_auto"] = True
    llm = LLM(**llm_kwargs)
    print(f"Engine booted on device: {llm.device} -- MoE routing/align/fused-GEMM "
          f"kernels all live on the real forward path now, not just kernel unit tests.")

    greedy = SamplingParams(max_tokens=8, temperature=0.0)
    warmup_prompt = list(range(2, 2 + 16))
    _time_call(llm, warmup_prompt, greedy)
    print("Warmup done -- MoE routing executed without error.")

    prefill_prompt = list(range(2, 2 + args.prefill_len))
    prefill_time = _time_call(llm, prefill_prompt, SamplingParams(max_tokens=1, temperature=0.0))
    prefill_tok_s = args.prefill_len / prefill_time
    print(f"Prefill: {args.prefill_len} tokens in {prefill_time * 1000:.1f} ms "
          f"-> {prefill_tok_s:.0f} tok/s")

    decode_prompt = list(range(2, 2 + 8))
    decode_time = _time_call(llm, decode_prompt, SamplingParams(max_tokens=args.decode_steps, temperature=0.0))
    decode_tok_s = (args.decode_steps - 1) / decode_time
    print(f"Decode: ~{args.decode_steps} tokens in {decode_time * 1000:.1f} ms "
          f"-> {decode_tok_s:.1f} tok/s (bs=1)")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "prefill_tok_s": round(prefill_tok_s, 1),
            "decode_tok_s": round(decode_tok_s, 1),
            "moe_strategy": args.moe_strategy,
            "moe_cpu_layers": args.moe_cpu_layers,
            "moe_cache_size": args.moe_cache_size,
            "moe_cpu_threads": args.moe_cpu_threads,
        }))

    llm.shutdown()
    print("Shutdown OK -- no crash across load, routing, prefill, and decode.")


if __name__ == "__main__":
    main()

```
┌────────────────────────────────────────────────────────────────┐
│                                                                  │
│                   F R E E T O K E N _ X P U                     │
│           Intel Arc  ·  Triton  ·  no CUDA required             │
│                                                                  │
│ $ ft serve --model-path <hf-repo-id> --cuda-graph-max-bs 0      │
│                                                                  │
└────────────────────────────────────────────────────────────────┘
```

**Freetoken_XPU** is a private fork of
[FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken), an
edge-native MoE serving engine, adapted to run on Intel Arc GPUs (XPU)
instead of only NVIDIA CUDA. All of the underlying engine design is the
original FreeToken team's work — see [Citation](#citation),
[Acknowledgment](#acknowledgment), and [License](#license) below, and
[Original_readme.md](Original_readme.md) for the upstream project's own
README (including its logo, which stays there and isn't reused here — see
[Logo](#logo)). Nothing in this fork should be read as a claim of
authorship over the upstream project.

The Intel-port work itself — everything under `docs/intel-port/`, the
device-generic engine/Triton fixes, and the web tooling in `web/` — was
built with [Claude Code](https://claude.com/claude-code) (model: Claude
Sonnet 5), directed by the repo owner. See
[docs/intel-port/README.md](docs/intel-port/README.md) for the full
attribution note and a running technical log of every bug found and fixed
on this hardware, with each claim verified by actually running it on a
real Arc Pro B60.

## New here?

- **[GETTING_STARTED.md](GETTING_STARTED.md)** — this fork's actual
  install/run instructions: hardware/software requirements, the
  project-local virtualenv setup, and how to run the web app or the CLI
  directly.
- **[docs/intel-port/README.md](docs/intel-port/README.md)** — the
  milestone-by-milestone technical journal: every real bug hit porting
  this engine to Intel XPU, its fix, benchmarks, and open TODOs.
- **[web/README.md](web/README.md)** — how the web tooling
  (`launcher.py`, `chat.html`, `index.html`) fits together.

## What this fork adds

- **Device-generic engine fixes** so the core serving path (attention,
  norm, RoPE, activations, single-GPU binding) runs on Intel XPU through
  its existing Triton fallback path, verified kernel-by-kernel against
  real hardware.
- **A web UI** (`web/index.html` + `web/chat.html`, served by
  `web/launcher.py`): detects your GPU, benchmarks real catalog models on
  it, recommends a size with a measured tok/s number and a copy-paste
  `ft serve` command, downloads the checkpoint, and opens a chat page —
  all without touching a terminal.
- **A real-hardware benchmark loop**: `web/launcher.py`'s benchmark run
  and the verified-models feedback loop both persist their results
  (`docs/intel-port/benchmark_results.json`,
  `docs/intel-port/verified_models.json`) and auto-push them, so the
  recommendation gets more accurate for whoever runs this next, not just
  one machine's session.
- **In-progress**: porting the MoE CPU-offload/hybrid strategy to XPU —
  see Milestone 7 in the technical journal for exactly how far that's
  gotten and what's left.

## Logo

This fork does not reuse FreeToken's own logo (the SVG assets referenced
from `flashml.ai`/the upstream repo) — reusing another project's brand
mark on a fork with materially different (and unofficial) hardware support
isn't something this fork wants to risk, so the banner above is plain
text instead. The original logo is still visible in
[Original_readme.md](Original_readme.md), exactly as upstream published
it.

## Citation

If you use FreeToken for your research, please cite the original paper:

```bibtex
@article{yang2026freetoken,
  title={FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution},
  author={Yang, Shuo and Fan, Xiaoze and Pan, Melissa and Xi, Haocheng and Wang, Zhe and Sun, Shanlin and Keutzer, Kurt and Han, Song and Zaharia, Matei and Xu, Chenfeng and Stoica, Ion},
  journal={arXiv preprint arXiv:2608.16157},
  year={2026}
}
```

## Acknowledgment

FreeToken was deeply inspired by [mini-sglang](https://github.com/sgl-project/mini-sglang), and
learned the design and reused code from the following projects:
[SGLang](https://github.com/sgl-project/sglang),
[vLLM](https://github.com/vllm-project/vllm),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
[LightLLM](https://github.com/ModelTC/lightllm) and [llama.cpp](https://github.com/ggml-org/llama.cpp).

## License

[Apache License 2.0](https://github.com/FlashML-org/FreeToken/blob/main/LICENSE),
same as upstream.

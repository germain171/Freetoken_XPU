# Getting started with Freetoken_XPU

This is the practical "how do I run this" guide for this fork's Intel-XPU work.
For what this fork *is* and isn't, and attribution to the original FreeToken team,
see the main [README.md](README.md) — that file (and its Citation/Acknowledgment
sections) is the original FreeToken project's own work and is left untouched.
For the full technical investigation log (every bug found and fixed, benchmarks,
open TODOs), see [docs/intel-port/README.md](docs/intel-port/README.md).

## What you need

- **Windows 11** (this port's fixes target Windows specifically; see the ZMQ/uvicorn
  fixes in `docs/intel-port/README.md`'s Milestone 4 for why).
- **An Intel Arc GPU** (developed against an Arc Pro B60) with a recent driver.
- **Python 3.11**, with `torch==2.14.0+xpu` and its bundled `triton-xpu==3.8.0`
  already installed (from `https://download.pytorch.org/whl/xpu`).
- **MSVC Build Tools** (any recent Visual Studio Build Tools install with the
  "Desktop development with C++" workload) -- Triton's Intel driver JIT-compiles a
  native helper the first time it runs and needs a real C compiler on `PATH`.

## Install

From this repo's root, into the Python environment described above:

```bash
pip install -e ".[accel]"
```

A handful of dependencies this fork's testing surfaced as needed but not always
already present (the exact set depends on what's already in your environment):

```bash
pip install uvicorn fastapi huggingface_hub transformers pyzmq partial-json-parser \
            einops gguf modelscope openai pillow prompt_toolkit pydantic safetensors \
            apache-tvm-ffi==0.1.13.post3 flashlib==0.3.0
```

## Run the web app (recommended first step)

```bash
python web/launcher.py
```

Then open **http://127.0.0.1:8900/** in a browser. This:

1. Detects your Intel XPU (or CUDA) hardware and shows VRAM headroom.
2. Recommends a real, small, dense chat model sized to what actually fits
   (or search Hugging Face for any other text-generation model).
3. Downloads the checkpoint you pick and starts `ft serve` against it --
   automatically loading the MSVC build environment first, so you don't have to
   run `vcvars64.bat` by hand.
4. Redirects to a chat UI once the server is ready, with a live decode/prefill
   tok/s readout at the bottom.

See [web/README.md](web/README.md) for how the pieces (`launcher.py`,
`chat.html`) fit together, and to run the chat page against a `ft serve`
instance you started yourself instead.

## Run `ft serve` / benchmarks directly

```bash
ft serve --model-path <path-or-hf-id> --cuda-graph-max-bs 0 --cors-origins "*"
```

`--cuda-graph-max-bs 0` disables CUDA graph capture, which has no Intel-XPU
equivalent yet (see `docs/intel-port/README.md`). The included throughput/
correctness benchmarks:

```bash
python benchmarks/bench_intel_xpu_generate.py       # dense model, synthetic weights
python benchmarks/bench_intel_xpu_moe_generate.py   # MoE model, synthetic weights
```

Both build a synthetic checkpoint at the given (or default) size and dtype --
no download needed -- to measure throughput and exercise the MoE routing/align/
fused-GEMM path without needing a multi-GB real MoE checkpoint.

## If something breaks

Read [docs/intel-port/README.md](docs/intel-port/README.md) first -- it's a
running log of every real bug hit on this hardware/OS combination so far
(several genuine upstream PyTorch-XPU and Windows-serving bugs, each with the
exact fix and, where relevant, the upstream issue it's tracked against), not
just a changelog.

# Getting started with Freetoken_XPU

This is the practical "how do I run this" guide for this fork's Intel-XPU work.
For what this fork *is* and isn't, and attribution to the original FreeToken team,
see the main [README.md](README.md). The upstream project's own original README
(including its logo, not reused here) is preserved untouched at
[Original_readme.md](Original_readme.md).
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

Everything this fork needs lives in a project-local virtualenv at `.venv/` (not
system/global site-packages -- keeps this multi-GB dependency set contained to
the project folder and out of the way of unrelated Python work on the machine):

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/xpu torch torchvision torchaudio
.venv\Scripts\python.exe -m pip install uvicorn fastapi huggingface_hub "transformers>=5.16,<5.17" pyzmq partial-json-parser \
            einops gguf modelscope openai pillow prompt_toolkit pydantic safetensors "msgpack>=1.1,<2" \
            apache-tvm-ffi==0.1.13.post3 flashlib==0.3.0
```

**Do not run these two installs concurrently** -- both write into the same
`.venv`, and a real collision was hit doing this: `flashlib` pulls in
`triton-windows` as a dependency, which installs into the same `triton`
top-level package as `triton-xpu` and silently clobbers its Intel backend
files (`ImportError: cannot import name 'intel' from
triton._C.libtriton`). If that happens, fix it with:

```bash
.venv\Scripts\python.exe -m pip uninstall -y triton-windows
.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/xpu triton-xpu==3.8.0
```

`pip install -e ".[accel]"` (the normal way to install the package itself)
does **not** work on this fork as-is: `setup.py` unconditionally requires
`CUDA_HOME` to build a CUDA-only native extension
(`freetoken.kernel._pinned_tensor`) that this Intel port doesn't need. This
isn't a blocker in practice -- `web/launcher.py` runs `ft serve` via
`python -m freetoken.cli serve` with `PYTHONPATH` pointing straight at the
`python/` source tree, bypassing the build/install step entirely. Only the
direct `ft serve` CLI usage in the next section needs the package actually
installed (via the `ft` console-script entry point), so use the
`PYTHONPATH`-based invocation shown there instead if you hit the `CUDA_HOME`
error.

## Run the web app (recommended first step)

```bash
.venv\Scripts\python.exe web/launcher.py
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

Without an installed `ft` console script (see the `CUDA_HOME` note above), run
the CLI module directly with `PYTHONPATH` set to the source tree, same as
`launcher.py` does:

```bash
PYTHONPATH=python .venv/Scripts/python.exe -m freetoken.cli serve --model-path <path-or-hf-id> --cuda-graph-max-bs 0 --cors-origins "*"
```

`--cuda-graph-max-bs 0` disables CUDA graph capture, which has no Intel-XPU
equivalent yet (see `docs/intel-port/README.md`). The included throughput/
correctness benchmarks:

```bash
PYTHONPATH=python .venv/Scripts/python.exe benchmarks/bench_intel_xpu_generate.py       # dense model, synthetic weights
PYTHONPATH=python .venv/Scripts/python.exe benchmarks/bench_intel_xpu_moe_generate.py   # MoE model, synthetic weights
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

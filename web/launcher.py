"""Local launcher backend for the FreeToken_XPU web UI (docs/intel-port/README.md).

Bridges the browser (which can't query GPU hardware or spawn processes) and
the actual `ft serve` process: reports detected Intel XPU hardware, recommends
a model sized to it, downloads the chosen checkpoint from Hugging Face, and
launches `ft serve` against it -- the "benchmark tool -> recommended model ->
download -> chat" flow index.html drives.

Also does the vcvars64.bat dance this whole session has done by hand before
every `ft serve`/benchmark run: Triton's Intel driver JIT-compiles a native
helper the first time it's used and needs a real C compiler on PATH (see
docs/intel-port/README.md, Milestone 0). Applied once, here, to this
process's own environment, so every child it spawns inherits it -- no more
manually loading vcvars in a shell before each run.

Run: PYTHONPATH=python python web/launcher.py
Then open http://127.0.0.1:8900/
"""

from __future__ import annotations

import ctypes
import functools
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from pydantic import BaseModel


class DownloadRequest(BaseModel):
    model_id: str


class StorageRequest(BaseModel):
    cache_dir: str | None = None  # None (or "") resets to huggingface_hub's own default


class LaunchRequest(BaseModel):
    model_id: str
    model_path: str


class GgufDownloadRequest(BaseModel):
    model_id: str
    files: list[str]  # one quant's worth of sibling filenames (>1 for a split GGUF)


class GgufLaunchRequest(BaseModel):
    model_id: str
    gguf_path: str  # local path to the quant's first (or only) part
    draft_gguf_path: str | None = None


class SpecDecodeCandidate(BaseModel):
    model_id: str
    gguf_path: str
    label: str


class SpecDecodeSweepRequest(BaseModel):
    target_model_id: str
    target_gguf_path: str
    draft_candidates: list[SpecDecodeCandidate]


class BenchmarkRequest(BaseModel):
    model_ids: list[str] | None = None


class OffloadSweepRequest(BaseModel):
    configs: list[dict] | None = None


class FindOptimalRequest(BaseModel):
    model_id: str

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent
LAUNCHER_PORT = 8900
FT_SERVE_PORT = 8811
VERIFIED_MODELS_PATH = REPO_ROOT / "docs" / "intel-port" / "verified_models.json"
BENCHMARK_RESULTS_PATH = REPO_ROOT / "docs" / "intel-port" / "benchmark_results.json"
BENCHMARK_SCRIPT = REPO_ROOT / "benchmarks" / "bench_intel_xpu_generate.py"
OFFLOAD_SWEEP_SCRIPT = REPO_ROOT / "benchmarks" / "bench_intel_xpu_moe_generate.py"
OPTIMAL_CONFIGS_PATH = REPO_ROOT / "docs" / "intel-port" / "optimal_configs.json"
# Machine-local, gitignored: which disk to download models to is a per-machine
# choice (a laptop's C: is small, a NAS mount is huge), not something to share
# via the repo like the *_PATH files above.
STORAGE_SETTINGS_PATH = WEB_DIR / "storage_settings.json"

# Decode throughput thresholds (tok/s, bs=1) used to turn a *measured* benchmark
# result into the same comfortable/tight/too_large fit label the static
# weights_gb heuristic produces -- chosen as rough interactive-chat usability
# bands (streaming reads comfortably above ~8 tok/s; below ~3 tok/s each word
# visibly lags), not a hard engine limit.
BENCH_COMFORTABLE_TOK_S = 8.0
BENCH_TIGHT_TOK_S = 3.0


def _find_vcvars64() -> str | None:
    patterns = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\*\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for pattern in patterns:
        hits = glob.glob(pattern)
        if hits:
            return hits[0]
    return None


def _apply_vcvars_env() -> bool:
    if sys.platform != "win32":
        return True
    vcvars = _find_vcvars64()
    if vcvars is None:
        print("WARNING: vcvars64.bat not found -- Triton's first JIT compile on Intel XPU will fail. "
              "Install MSVC Build Tools or set PATH/INCLUDE/LIB yourself before running this.")
        return False
    out = subprocess.run(f'"{vcvars}" && set', shell=True, capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.upper() in ("PATH", "INCLUDE", "LIB", "LIBPATH"):
            os.environ[key.upper()] = value
    return True


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------

def _host_ram_gb() -> tuple[float | None, float | None]:
    """(total_gb, available_gb) physical RAM -- what an offload/hybrid MoE strategy has
    to spend on CPU-resident expert banks and the host-RAM slot cache, alongside whatever
    the GPU's own VRAM can't hold."""
    if sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None, None
        return round(stat.ullTotalPhys / (1 << 30), 1), round(stat.ullAvailPhys / (1 << 30), 1)
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        return round(total / (1 << 30), 1), round(avail / (1 << 30), 1)
    except (ValueError, OSError, AttributeError):
        return None, None


@functools.lru_cache(maxsize=1)
def _disk_read_mb_s() -> float | None:
    """Quick sequential write+read throughput probe against the Hugging Face cache's
    drive (or the repo's own drive if the cache doesn't exist yet) -- that's the disk any
    checkpoint download or CPU-offloaded expert bank actually streams through, so it's the
    number that matters for "is this box's storage the bottleneck," not an abstract
    fio-style figure. Approximate: doesn't defeat the OS page cache (needs unaligned reads
    the standard library can't easily do portably), so this trends optimistic on repeated
    runs against the same file within one process's uptime -- fine for "is this a spinning
    HDD or an NVMe," not meant as a rigorous storage benchmark. Cached per-process (one real
    disk write+read is enough; this is meant to characterize the drive, not be re-measured
    on every /api/hardware poll)."""
    try:
        from huggingface_hub import constants as hf_constants
        target_dir = Path(hf_constants.HF_HUB_CACHE)
    except Exception:  # noqa: BLE001 -- best-effort location choice, never fatal
        target_dir = REPO_ROOT
    size_mb = 256
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        probe = target_dir / f".ft_disk_probe_{uuid.uuid4().hex[:8]}.tmp"
        chunk = os.urandom(1 << 20)  # incompressible, defeats transparent filesystem compression
        try:
            with open(probe, "wb") as f:
                for _ in range(size_mb):
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            start = time.perf_counter()
            with open(probe, "rb") as f:
                while f.read(1 << 20):
                    pass
            elapsed = time.perf_counter() - start
            return round(size_mb / elapsed, 1) if elapsed > 0 else None
        finally:
            probe.unlink(missing_ok=True)
    except OSError:
        return None


def _detect_host_resources() -> dict:
    ram_total_gb, ram_free_gb = _host_ram_gb()
    return {
        "cpu_logical_cores": os.cpu_count(),
        "host_ram_total_gb": ram_total_gb,
        "host_ram_free_gb": ram_free_gb,
        "disk_read_mb_s": _disk_read_mb_s(),
    }


def detect_hardware() -> dict:
    host = _detect_host_resources()
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch not importable in this Python", **host}

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        props = torch.xpu.get_device_properties(0)
        free_bytes, total_bytes = torch.xpu.mem_get_info(0)
        return {
            "available": True,
            "backend": "xpu",
            "name": props.name,
            "total_vram_gb": round(total_bytes / (1 << 30), 1),
            "free_vram_gb": round(free_bytes / (1 << 30), 1),
            "subslices": getattr(props, "gpu_subslice_count", None),
            "driver_version": getattr(props, "driver_version", None),
            **host,
        }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        return {
            "available": True,
            "backend": "cuda",
            "name": props.name,
            "total_vram_gb": round(total_bytes / (1 << 30), 1),
            "free_vram_gb": round(free_bytes / (1 << 30), 1),
            **host,
        }
    return {"available": False, "reason": "no CUDA or XPU device found", **host}


# ---------------------------------------------------------------------------
# Model catalog + recommendations
# ---------------------------------------------------------------------------
# Approximate bf16 weight size (GB); real HF Instruct checkpoints, all
# dense (Qwen2/Qwen2.5) so they run on this port's already-verified Triton
# attention/norm/rope/activation path with no MoE-offload dependency.
MODEL_CATALOG = [
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5 0.5B Instruct", "weights_gb": 1.0,
     "note": "Fastest, least capable. Good for a first smoke test."},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "Qwen2.5 1.5B Instruct", "weights_gb": 3.1,
     "note": "Noticeably more coherent, still fast."},
    {"id": "Qwen/Qwen2.5-3B-Instruct", "label": "Qwen2.5 3B Instruct", "weights_gb": 6.2,
     "note": "Good general-purpose balance for a single consumer/workstation GPU."},
    {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5 7B Instruct", "weights_gb": 15.2,
     "note": "Strongest quality here, leaves less VRAM for long-context KV cache."},
]

# MoE models: weights_gb here is the FULL expert-weights footprint at bf16 (all
# experts), which is the wrong number to compare against VRAM once
# --moe-strategy cpu keeps most of it in host RAM instead -- so these get no
# fit badge from the plain VRAM heuristic recommend() uses for the dense
# catalog above. "Find optimal settings" (docs/intel-port/README.md,
# Milestone 9) is how you find out whether one of these actually runs on
# this machine, and at what real throughput.
MOE_MODEL_CATALOG = [
    {"id": "openai/gpt-oss-20b", "label": "GPT-OSS 20B", "weights_gb": 12.8, "is_moe": True,
     "note": "32 local experts, top-4 routed, 24 layers, native MXFP4 -- the real "
             "downloadable weight size (~12.8 GB) is far smaller than the bf16 catalog "
             "entry below despite similar total parameter count, and the CPU executor "
             "supports mxfp4_triton natively, so this is the more realistically "
             "testable MoE model here."},
    {"id": "Qwen/Qwen3-Coder-30B-A3B-Instruct", "label": "Qwen3-Coder 30B-A3B Instruct",
     "weights_gb": 58.0, "is_moe": True,
     "note": "128 experts, top-8 routed, 48 layers. Too large for most single-GPU VRAM "
             "budgets fully resident -- viable at all only via CPU-offload strategies, "
             "if this host's RAM can hold the expert banks."},
]


def supported_architectures() -> set[str]:
    """This fork's actual registered model architectures (freetoken.models.register's
    private _MODEL_REGISTRY, imported live rather than duplicated here so this can't
    silently go stale as new architectures land) -- used to warn on a search result
    before a download, not to guess: a real, current 'ft serve would refuse this'
    check, the same registry lookup the engine itself does at load time."""
    from freetoken.models.register import _MODEL_REGISTRY

    return set(_MODEL_REGISTRY.keys())


# Hub repos whose weights aren't in a format this transformers-based `ft serve` can
# load -- GGUF is carved out separately below (llama-server, a completely different
# runtime, loads it directly), everything else here (MLX, the old pre-GGUF ggml
# format) has no local runtime on this box at all. `library_name` is a reliable
# signal for this Hub-wide (confirmed against real GGUF and MLX repos), unlike
# per-architecture heuristics -- a GGUF-only repo has no "architectures" field at
# all, so without this it read as "unknown" rather than "unsupported".
_UNSUPPORTED_LIBRARIES = {"mlx", "mlx-lm", "ggml"}


def _unsupported_reason(architecture: str | None, library_name: str | None, known: set[str]) -> str | None:
    """None means "go ahead" or "unknown, can't rule it out" -- see the `supported`
    field's own docstring in search_hub_models for why those two share a value."""
    if library_name and library_name.lower() == "gguf":
        return None  # handled by the llama.cpp engine path, not ft serve
    if library_name and library_name.lower() in _UNSUPPORTED_LIBRARIES:
        return (f"this is a {library_name.upper()} checkpoint (not a transformers/safetensors "
                f"one) -- neither engine this app manages can load that format.")
    if architecture and architecture not in known:
        return f"{architecture} isn't a supported architecture -- ft serve would refuse to load it."
    return None


def llama_cpp_available() -> str | None:
    """Path to llama-server if installed, else None -- the GGUF engine is entirely
    optional and only offered when it's actually on PATH."""
    return shutil.which("llama-server")


# A split GGUF checkpoint is named "<quant>-00001-of-00004.gguf", "...-00002-...", etc.
# -- llama.cpp loads it by being pointed at part 1 and finding the rest itself, as long
# as every part landed in the same folder, so a user should pick one quant, not one file.
_GGUF_PART_RE = re.compile(r"^(?P<base>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)

# Established llama.cpp community ordering, worst to best: quality rises with the
# number here (and with K/I-quant sophistication at a given number), plummets below
# ~4 bits, and flattens out above ~6 -- there's no live perplexity eval in this tool
# (that needs a full dataset pass per quant, per model, which is exactly the kind of
# hand-testing this project is trying to avoid doing per model), so this ranking
# stands in for "quality" the same way _QUANT_BYTES_PER_PARAM stands in for "size".
_GGUF_QUANT_QUALITY_ORDER = [
    "IQ1_S", "IQ1_M",
    "IQ2_XXS", "IQ2_XS", "Q2_K_S", "IQ2_S", "IQ2_M", "Q2_K",
    "IQ3_XXS", "IQ3_XS", "Q3_K_S", "IQ3_S", "IQ3_M", "Q3_K_M", "Q3_K_L", "Q3_K",
    "IQ4_XS", "IQ4_NL", "Q4_0", "Q4_1", "Q4_K_S", "Q4_K_M", "Q4_K",
    "Q5_0", "Q5_1", "Q5_K_S", "Q5_K_M", "Q5_K",
    "Q6_K",
    "Q8_0",
    "F16", "FP16", "BF16", "F32", "FP32",
]
# Longest token first, so "Q4_K_M" matches before the "Q4_K" substring inside it.
_GGUF_QUANT_TOKEN_RE = re.compile(
    "|".join(sorted((re.escape(t) for t in _GGUF_QUANT_QUALITY_ORDER), key=len, reverse=True)),
    re.IGNORECASE,
)


def _gguf_quant_info(label: str) -> tuple[str | None, int]:
    """(quant token, quality_rank) parsed from a variant's filename -- rank is the
    token's index in _GGUF_QUANT_QUALITY_ORDER (higher = better), or -1 for a quant
    naming scheme not in that list (still shown, just never auto-recommended over a
    known one)."""
    m = _GGUF_QUANT_TOKEN_RE.search(label)
    if not m:
        return None, -1
    token = m.group(0).upper()
    try:
        return token, _GGUF_QUANT_QUALITY_ORDER.index(token)
    except ValueError:
        return token, -1


def recommend_gguf_variant(variants: list[dict], hw: dict) -> str | None:
    """The label of the variant to pre-select in the "choose a quant" picker: the
    highest-quality quant (see _GGUF_QUANT_QUALITY_ORDER) whose size still leaves
    headroom in this machine's combined free VRAM + free RAM -- llama-server's
    -ngl auto/--fit on will split a model across both, unlike ft serve's VRAM-only
    KV allocation, so the budget to check against is the sum, not VRAM alone. A 15%
    margin covers the KV cache and llama-server's own overhead. Falls back to the
    smallest variant (best-effort) if nothing fits, since refusing to recommend
    anything isn't more useful than a guess that might still run via CPU spillover."""
    if not variants:
        return None
    free_vram_gb = hw.get("free_vram_gb", 0) if hw.get("available") else 0
    free_ram_gb = hw.get("host_ram_free_gb") or 0
    budget_gb = (free_vram_gb + free_ram_gb) * 0.85
    fitting = [v for v in variants if v["size_gb"] <= budget_gb]
    if not fitting:
        # Nothing fits the budget at all -- smallest is the least-bad guess, not
        # "highest quality regardless of size" (that would recommend the biggest,
        # worst-fitting file of the bunch, the opposite of a fallback).
        return min(variants, key=lambda v: v["size_gb"])["label"]
    best = max(fitting, key=lambda v: (v["quality_rank"], v["size_gb"]))
    return best["label"]


def list_gguf_variants(model_id: str) -> list[dict]:
    """Every downloadable quantization in a GGUF repo, one entry per quant (grouping
    multi-part splits together) -- what the "choose a quant" picker on the search page
    offers instead of a single "Download & Chat" button, since a GGUF repo is really a
    menu of differently-sized re-quantizations of the same model, not one checkpoint."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(model_id, files_metadata=True)
    groups: dict[str, list] = {}
    for s in info.siblings:
        name = s.rfilename
        if not name.lower().endswith(".gguf"):
            continue
        m = _GGUF_PART_RE.match(name)
        key = m.group("base") if m else name[: -len(".gguf")]
        groups.setdefault(key, []).append(s)

    variants = []
    for key, files in groups.items():
        files.sort(key=lambda s: s.rfilename)
        total_bytes = sum((s.size or 0) for s in files)
        quant, quality_rank = _gguf_quant_info(key)
        variants.append({
            "label": key,
            "files": [s.rfilename for s in files],
            "size_gb": round(total_bytes / (1 << 30), 2),
            "quant": quant,
            "quality_rank": quality_rank,
        })
    variants.sort(key=lambda v: v["size_gb"])
    return variants


def search_hub_models(query: str, hw: dict) -> list[dict]:
    """Text-generation models on the Hub matching ``query``. No known weight size (the
    Hub's list API doesn't report it), so these carry no fit badge -- only the curated
    catalog above gets a hardware-fit estimate.

    ``expand=["config"]`` gets each result's declared architecture in the same list
    call (no per-model fetch needed for that part) -- checked against this fork's real
    supported-architecture registry so an incompatible model (e.g. PhiMoEForCausalLM,
    which this engine doesn't register at all) is flagged *before* a multi-GB
    download, not after `ft serve` fails on it. GGUF detection deliberately does *not*
    use ``expand=["library_name"]`` -- confirmed unreliable the same way
    ``expand=config`` already was: re-running this exact search returned `None` or
    even `"transformers"` for repos that are genuinely, entirely GGUF (verified
    against real bartowski/lmstudio-community GGUF repos). A repo's real file listing
    (a direct per-repo ``model_info`` call, not the list endpoint's projection) is
    authoritative instead, folded into the same per-result probe pass that already
    exists for MoE detection below, so it costs no extra network round trip. Every
    result also gets a copy-paste command (merging any already-found optimal
    settings, same as the curated catalogs) -- so "Find optimal settings" isn't
    limited to the two hand-picked MOE_MODEL_CATALOG entries, it works on whatever a
    user finds here too."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi

    api = HfApi()
    hits = list(api.list_models(
        search=query, pipeline_tag="text-generation", sort="downloads", limit=15, expand=["config"],
    ))
    known = supported_architectures()
    have_llama_cpp = llama_cpp_available() is not None

    entries = []
    for m in hits:
        config = getattr(m, "config", None) or {}
        architectures = config.get("architectures") or []
        arch = architectures[0] if architectures else None
        entries.append({"id": m.id, "label": m.id.split("/")[-1], "downloads": getattr(m, "downloads", None), "architecture": arch})

    def probe_entry(entry: dict) -> dict:
        """One real per-repo call doing triple duty: its own ``library_name`` (a
        direct model_info call is accurate -- confirmed against the same
        genuinely-MLX repo the list endpoint's expand=library_name got wrong, see
        docstring above) settles GGUF/MLX detection, its file listing is a second
        confirmation for GGUF specifically, and -- only when neither of those already
        rules the result out -- fetch_moe_shape's own real config.json fetch settles
        is_moe the same accurate way used everywhere else in this file, rather than
        trusting the list API's partial config projection for that either."""
        library_name = None
        is_gguf = False
        try:
            info = HfApi().model_info(entry["id"])
            library_name = info.library_name
            is_gguf = (library_name and library_name.lower() == "gguf") or \
                any(s.rfilename.lower().endswith(".gguf") for s in (info.siblings or []))
        except Exception:  # noqa: BLE001 -- best-effort; falls through to "unknown format"
            pass
        is_moe = False
        blocked = is_gguf or (library_name and library_name.lower() in _UNSUPPORTED_LIBRARIES)
        if not blocked and (entry["architecture"] in known if entry["architecture"] else True):
            try:
                fetch_moe_shape(entry["id"])
                is_moe = True
            except Exception:  # noqa: BLE001 -- most models are dense; this is expected, not an error
                pass
        return {"is_gguf": is_gguf, "library_name": library_name, "is_moe": is_moe}

    # Parallelized: sequential took ~11s for 15 results, this is I/O-bound HTTP with
    # no shared state to race on.
    with ThreadPoolExecutor(max_workers=8) as pool:
        probes = list(pool.map(probe_entry, entries))

    out = []
    for entry, probe in zip(entries, probes):
        is_gguf = probe["is_gguf"]
        library_name = probe["library_name"]
        arch = entry["architecture"]
        reason = _unsupported_reason(arch, "gguf" if is_gguf else library_name, known)
        if is_gguf and not have_llama_cpp:
            reason = "this is a GGUF checkpoint, but llama-server isn't installed/on PATH on this machine."
        supported = False if reason else (True if (arch or is_gguf) else None)
        out.append({
            **entry,
            "format": "gguf" if is_gguf else library_name,
            "engine": "llama_cpp" if is_gguf else "ft",
            "unsupported_reason": reason,
            "supported": supported,
            "weights_gb": None,
            "note": None,
            "fit": "unknown",
            "recommended": False,
            "is_moe": probe["is_moe"],
            # A GGUF result's real command depends on which quant gets picked (a
            # per-repo choice, made after search via /api/gguf_variants) -- shown once
            # that's chosen, not here.
            "command": model_run_command(entry["id"], hw)
                if supported is not False and not is_gguf else None,
            "optimal": get_optimal_config(hw.get("name"), entry["id"]) if probe["is_moe"] else None,
            "optimal_draft": get_optimal_draft(hw.get("name"), entry["id"]) if is_gguf else None,
        })
    return out


def load_optimal_configs() -> dict:
    """{gpu_name: {model_id: {extra_args, decode_tok_s, ...}}} -- extra CLI flags found by
    "Find optimal settings" to actually beat the plain default launch on this GPU."""
    try:
        return json.loads(OPTIMAL_CONFIGS_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def get_optimal_config(gpu_name: str | None, model_id: str) -> dict | None:
    return load_optimal_configs().get(gpu_name or "", {}).get(model_id)


def get_optimal_draft(gpu_name: str | None, model_id: str) -> dict | None:
    """A persisted best speculative-decoding draft for this GGUF model on this GPU --
    same optimal_configs.json store as the ft-serve extra_args entries, distinguished
    by "engine": "llama_cpp" so the two shapes (CLI flags vs. a draft model) never get
    confused for each other."""
    entry = get_optimal_config(gpu_name, model_id)
    return entry if entry and entry.get("engine") == "llama_cpp" else None


def model_run_command(model_id: str, hw: dict | None = None) -> str:
    """The exact command that boots this model with ft serve, meant to be copy-pasted
    into a terminal (this fork's own or someone else's runner). ``--model-path`` takes a
    bare HF repo id directly -- freetoken.server.args auto-resolves it via modelscope's
    snapshot_download if it isn't already a local directory -- so no local path is needed.
    Appends whatever extra flags "Find optimal settings" (Milestone 9) found for this
    model on this GPU, if any -- the same flags launch_ft_serve() actually launches with."""
    base = f'ft serve --model-path {model_id} --cuda-graph-max-bs 0 --cors-origins "*"'
    optimal = get_optimal_config((hw or {}).get("name"), model_id) if hw else None
    if optimal and optimal.get("extra_args"):
        base += " " + " ".join(optimal["extra_args"])
    return base


def recommend(hw: dict) -> list[dict]:
    free_gb = hw.get("free_vram_gb", 0) if hw.get("available") else 0
    bench = load_benchmark_results().get(hw.get("name") or "", {})
    out = []
    for entry in MODEL_CATALOG:
        need = entry["weights_gb"]
        measured = bench.get(entry["id"])
        if measured:
            fit = measured["fit"]
            tok_s = measured["decode_tok_s"]
            benchmarked = True
        else:
            if need * 2.5 <= free_gb:
                fit = "comfortable"
            elif need * 1.3 <= free_gb:
                fit = "tight"
            else:
                fit = "too_large"
            tok_s = None
            benchmarked = False
        out.append({
            **entry, "fit": fit, "tok_s": tok_s, "benchmarked": benchmarked,
            "command": model_run_command(entry["id"], hw),
        })
    # first "comfortable" (or, failing that, first "tight") entry is the headline pick --
    # prefer benchmarked entries over the heuristic when both exist for the same tier
    recommended_id = None
    for level in ("comfortable", "tight"):
        candidates = [e for e in out if e["fit"] == level]
        if candidates:
            benchmarked_candidates = [e for e in candidates if e["benchmarked"]]
            pool = benchmarked_candidates or candidates
            recommended_id = max(pool, key=lambda e: e["weights_gb"])["id"]
            break
    for e in out:
        e["recommended"] = e["id"] == recommended_id
    return out


def generate_benchmark_report(hw: dict) -> str:
    """A standalone HTML page explaining *why* each model got its fit badge and why one
    is recommended -- the same reasoning recommend() applies, spelled out in prose instead
    of just a badge, so someone deciding what to run can see the numbers behind the pick."""
    import html as html_mod

    models = recommend(hw)
    free_gb = hw.get("free_vram_gb", 0) if hw.get("available") else 0
    any_benchmarked = any(m["benchmarked"] for m in models)
    generated_at = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    def esc(s):
        return html_mod.escape(str(s)) if s is not None else ""

    def reason_for(m: dict) -> str:
        if m["benchmarked"]:
            if m["fit"] == "comfortable":
                return (f"Measured {m['tok_s']} tok/s decode on this exact GPU -- comfortably above the "
                        f"~{BENCH_COMFORTABLE_TOK_S:.0f} tok/s streaming-reads-smoothly threshold.")
            if m["fit"] == "tight":
                return (f"Measured {m['tok_s']} tok/s decode -- above the ~{BENCH_TIGHT_TOK_S:.0f} tok/s floor "
                        f"but below the {BENCH_COMFORTABLE_TOK_S:.0f} tok/s comfortable threshold, so replies "
                        f"will visibly lag word-by-word.")
            return (f"Measured {m['tok_s']} tok/s decode -- below the ~{BENCH_TIGHT_TOK_S:.0f} tok/s floor this "
                    f"port treats as usable at all.")
        need = m["weights_gb"]
        if m["fit"] == "comfortable":
            return (f"Not yet benchmarked -- estimated from weight size alone: {need} GB needs about "
                    f"{need * 2.5:.1f} GB free for comfortable headroom (KV cache, activations), and this "
                    f"GPU has {free_gb} GB free.")
        if m["fit"] == "tight":
            return (f"Not yet benchmarked -- estimated from weight size alone: {need} GB clears the "
                    f"~{need * 1.3:.1f} GB minimum-headroom bar but not the {need * 2.5:.1f} GB comfortable "
                    f"one, against {free_gb} GB free.")
        return (f"Not yet benchmarked -- estimated from weight size alone: {need} GB needs at least "
                f"~{need * 1.3:.1f} GB free, more than this GPU's {free_gb} GB.")

    recommended = next((m for m in models if m["recommended"]), None)
    rows = "\n".join(f"""
      <tr>
        <td>{esc(m['label'])}{' <span class="pill pill-rec">Recommended</span>' if m['recommended'] else ''}</td>
        <td><span class="pill pill-{esc(m['fit'])}">{esc(m['fit'].replace('_', ' '))}</span></td>
        <td class="mono">{esc(m['weights_gb'])} GB</td>
        <td class="mono">{esc(m['tok_s']) + ' tok/s' if m['tok_s'] is not None else '&mdash;'}</td>
        <td>{esc(reason_for(m))}</td>
        <td><code class="mono">{esc(m['command'])}</code></td>
      </tr>""" for m in models)

    recommendation_summary = (
        f"<strong>{esc(recommended['label'])}</strong> is the recommendation: it's the largest catalog model "
        f"classified \"comfortable\" on this GPU{' (using real benchmark data)' if recommended['benchmarked'] else ' (estimated -- run the benchmark for a measured number)'}, "
        f"balancing capability against headroom for the KV cache and activation memory a real chat session needs "
        f"beyond just the model weights."
        if recommended else
        "No catalog model classified as comfortable or tight on this GPU -- every size here is estimated too "
        "large for its free VRAM."
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>FreeToken_XPU -- Benchmark Report</title>
<style>
  body {{ background: #0b0d16; color: #e7e9f5; font: 14px/1.5 -apple-system, Segoe UI, sans-serif; margin: 0; padding: 32px 24px 64px; }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  .sub {{ color: #9aa0c0; font-size: 12.5px; margin-bottom: 28px; }}
  .mono {{ font-family: "JetBrains Mono", Consolas, monospace; }}
  .banner {{ background: rgba(255,180,84,0.12); border: 1px solid rgba(255,180,84,0.3); border-radius: 8px; padding: 12px 16px; margin-bottom: 24px; font-size: 13px; }}
  .summary {{ background: linear-gradient(150deg, rgba(53,211,153,0.10), rgba(111,146,255,0.06)); border: 1px solid rgba(53,211,153,0.3); border-radius: 10px; padding: 16px 20px; margin-bottom: 28px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid rgba(255,255,255,0.08); vertical-align: top; }}
  th {{ color: #9aa0c0; font-weight: 600; text-transform: uppercase; font-size: 10.5px; letter-spacing: 0.04em; }}
  code {{ background: rgba(0,0,0,0.35); padding: 3px 6px; border-radius: 4px; display: inline-block; }}
  .pill {{ font-size: 10px; padding: 2px 8px; border-radius: 999px; font-weight: 600; white-space: nowrap; }}
  .pill-comfortable {{ background: rgba(53,211,153,0.16); color: #35d399; border: 1px solid rgba(53,211,153,0.3); }}
  .pill-tight {{ background: rgba(255,180,84,0.16); color: #ffb454; border: 1px solid rgba(255,180,84,0.3); }}
  .pill-too_large {{ background: rgba(255,107,107,0.14); color: #ff6b6b; border: 1px solid rgba(255,107,107,0.28); }}
  .pill-rec {{ background: rgba(144,170,255,0.22); color: #c7d3ff; border: 1px solid rgba(144,170,255,0.4); margin-left: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Benchmark report -- {esc(hw.get('name') or 'no GPU detected')}</h1>
  <div class="sub">Generated {generated_at} &middot; backend {esc(hw.get('backend'))} &middot;
    {esc(hw.get('total_vram_gb'))} GB total / {esc(free_gb)} GB free VRAM</div>

  {'' if any_benchmarked else '''<div class="banner">No benchmark has been run yet on this GPU -- every fit badge and tok/s
    figure below is estimated from weight size alone, not measured. Run the benchmark from the landing page for real
    numbers.</div>'''}

  <div class="summary">{recommendation_summary}</div>

  <table>
    <thead><tr><th>Model</th><th>Fit</th><th>Weights</th><th>Decode tok/s</th><th>Why</th><th>Run it yourself</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Storage location -- where downloaded models land on disk
# ---------------------------------------------------------------------------
# huggingface_hub always has a real default (HF_HOME env var, else
# ~/.cache/huggingface/hub) -- "no override" is represented as cache_dir=None
# everywhere below and passed straight to hf_hub_download/scan_cache_dir, which
# already know how to fall back to that default themselves.

def load_storage_settings() -> dict:
    try:
        return json.loads(STORAGE_SETTINGS_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"cache_dir": None, "known_cache_dirs": []}


def save_storage_settings(settings: dict) -> None:
    STORAGE_SETTINGS_PATH.write_text(json.dumps(settings, indent=2))


def get_active_cache_dir() -> str | None:
    """Where the next download should go. None means huggingface_hub's own default."""
    return load_storage_settings().get("cache_dir")


def set_active_cache_dir(path: str | None) -> dict:
    """Switch where future downloads land. Doesn't move anything already on disk --
    get_cached_models()/delete_cached_model() keep scanning every directory this app
    has ever pointed at (see _all_cache_dirs) so switching locations doesn't make
    older downloads vanish from the UI."""
    settings = load_storage_settings()
    if path:
        p = Path(path).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        path = str(p)
        known = set(settings.get("known_cache_dirs", []))
        known.add(path)
        settings["known_cache_dirs"] = sorted(known)
    else:
        path = None
    settings["cache_dir"] = path
    save_storage_settings(settings)
    return settings


def _all_cache_dirs() -> list[str | None]:
    """Every location that might hold models this app downloaded: the default HF
    cache (None, so scan_cache_dir() resolves it itself) plus every custom directory
    ever selected via set_active_cache_dir()."""
    settings = load_storage_settings()
    dirs: list[str | None] = [None]
    for d in settings.get("known_cache_dirs", []):
        if d not in dirs:
            dirs.append(d)
    return dirs


def default_cache_dir() -> str:
    from huggingface_hub.constants import HF_HUB_CACHE

    return HF_HUB_CACHE


# ---------------------------------------------------------------------------
# Locally cached models -- already downloaded, no need to fetch again
# ---------------------------------------------------------------------------

def _group_gguf_files(paths: list[Path]) -> list[dict]:
    """Same grouping as list_gguf_variants, but over local cached file paths instead
    of Hub siblings -- used so a repo with several quants already downloaded (someone
    ran "Choose a quant" more than once) offers each one, not just an arbitrary pick."""
    groups: dict[str, list[Path]] = {}
    for p in paths:
        m = _GGUF_PART_RE.match(p.name)
        key = m.group("base") if m else p.stem
        groups.setdefault(key, []).append(p)
    variants = []
    for key, files in groups.items():
        files.sort(key=lambda p: p.name)
        quant, quality_rank = _gguf_quant_info(key)
        variants.append({
            "label": key,
            "path": str(files[0]),
            "size_gb": round(sum(f.stat().st_size for f in files) / (1 << 30), 2),
            "quant": quant,
            "quality_rank": quality_rank,
        })
    variants.sort(key=lambda v: v["size_gb"])
    return variants


def get_cached_models(hw: dict | None = None) -> dict[str, dict]:
    """model_id -> {path, size_gb, cache_dir, engine, [gguf_variants]} for every model
    already downloaded, across every storage location this app has ever used, so the
    UI can offer "Open chat" / "Delete model" instead of re-downloading."""
    from huggingface_hub import scan_cache_dir

    out: dict[str, dict] = {}
    for cache_dir in _all_cache_dirs():
        try:
            info = scan_cache_dir(cache_dir=cache_dir)
        except Exception:
            continue
        for repo in info.repos:
            if repo.repo_type != "model" or not repo.revisions:
                continue
            # last_modified revision is the one actually resolved by "main" in practice
            revision = max(repo.revisions, key=lambda r: r.last_modified)
            gguf_files = [f for f in revision.files if f.file_name.lower().endswith(".gguf")]
            # Benchmarking only fetches a model's config.json (see fetch_model_shape) to size
            # the synthetic test, which otherwise makes scan_cache_dir() report it as "cached"
            # with no weights actually present -- require a real weight file before offering
            # "Open chat" for it.
            has_weights = gguf_files or any(f.file_name.endswith((".safetensors", ".bin")) for f in revision.files)
            if not has_weights:
                continue
            if gguf_files:
                variants = _group_gguf_files([f.file_path for f in gguf_files])
                hw = hw or detect_hardware()
                default = recommend_gguf_variant(variants, hw)
                default_variant = next((v for v in variants if v["label"] == default), variants[0])
                out[repo.repo_id] = {
                    # The best-fitting already-downloaded quant (see recommend_gguf_variant)
                    # -- gguf_variants lists every other one downloaded for this repo so the
                    # UI can offer a choice instead.
                    "path": default_variant["path"],
                    "size_gb": default_variant["size_gb"],
                    "cache_dir": cache_dir or default_cache_dir(),
                    "engine": "llama_cpp",
                    "gguf_variants": variants,
                    "optimal_draft": get_optimal_draft(hw.get("name"), repo.repo_id),
                }
            else:
                out[repo.repo_id] = {
                    "path": str(revision.snapshot_path),
                    "size_gb": round(repo.size_on_disk / (1 << 30), 2),
                    "cache_dir": cache_dir or default_cache_dir(),
                    "engine": "ft",
                }
    return out


def delete_cached_model(model_id: str) -> bool:
    from huggingface_hub import scan_cache_dir

    for cache_dir in _all_cache_dirs():
        try:
            info = scan_cache_dir(cache_dir=cache_dir)
        except Exception:
            continue
        matches = [r for r in info.repos if r.repo_id == model_id and r.repo_type == "model"]
        if not matches:
            continue
        revision_hashes = [rev.commit_hash for repo in matches for rev in repo.revisions]
        info.delete_revisions(*revision_hashes).execute()
        return True
    return False


# ---------------------------------------------------------------------------
# Download jobs
# ---------------------------------------------------------------------------
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_cancel_events: dict[str, threading.Event] = {}


_SKIP_SUFFIXES = (".bin", ".gguf", ".msgpack", ".h5", ".onnx", ".ot")
# Some repos (e.g. openai/gpt-oss-20b) ship the same weights again under a subdirectory
# in a different runtime's format (Apple Metal, a "original"/consolidated reference
# checkpoint) alongside the root-level safetensors shards transformers/this engine
# actually loads -- same .safetensors suffix, so _SKIP_SUFFIXES alone can't tell them
# apart. Skipping these prefixes avoids ~doubling the download for no reason (verified
# against gpt-oss-20b's real file listing: root shards 12.81GB, "original/" duplicate
# another 12.82GB never read by from_pretrained).
_SKIP_PATH_PREFIXES = ("original/", "metal/")


class _DownloadCancelled(Exception):
    pass


def _tqdm_class_for(job_id: str, bytes_before_this_file: int, cancel_event: threading.Event):
    """A tqdm subclass hf_hub_download drives as a single file streams in, so
    progress updates continuously within one large file (e.g. model.safetensors)
    instead of only jumping at file boundaries -- a multi-GB weight file would
    otherwise look hung for the entire time it downloads. Also the cancellation
    check point: raising here mid-transfer is what makes "stop download" actually
    interrupt the file currently in flight, not just skip files not yet started."""
    from tqdm import tqdm as _tqdm

    class _JobTqdm(_tqdm):
        def update(self, n=1):
            result = super().update(n)
            with _jobs_lock:
                job = _jobs.get(job_id)
                if job is not None:
                    job["downloaded_bytes"] = bytes_before_this_file + self.n
            if cancel_event.is_set():
                raise _DownloadCancelled()
            return result

    return _JobTqdm


def _run_download(job_id: str, model_id: str) -> None:
    cancel_event = _cancel_events[job_id]
    cache_dir = get_active_cache_dir()
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        info = api.model_info(model_id, files_metadata=True)
        siblings = [
            s for s in info.siblings
            if s.rfilename and not s.rfilename.lower().endswith(_SKIP_SUFFIXES) and "onnx" not in s.rfilename.lower()
            and not s.rfilename.lower().startswith(_SKIP_PATH_PREFIXES)
        ]
        # Defense in depth against the same failure the search-page warning is meant to
        # head off (see _unsupported_reason): a repo whose only weight files are in a
        # format this engine can't load (GGUF, MLX, ...) still passes the suffix filter
        # above -- those files just all get skipped, leaving only docs/tokenizer files
        # to "successfully" download, which then crashes `ft serve` far more confusingly
        # than a clear error here.
        if not any(s.rfilename.lower().endswith((".safetensors", ".bin")) for s in siblings):
            raise ValueError(
                f"{model_id} has no .safetensors/.bin weight files this engine can load "
                f"(likely GGUF, MLX, or another quantized export this fork's engine doesn't "
                f"support) -- nothing worth downloading."
            )
        total_bytes = sum((s.size or 0) for s in siblings)
        with _jobs_lock:
            _jobs[job_id].update(
                status="downloading", total_bytes=total_bytes, downloaded_bytes=0,
                total_files=len(siblings), done_files=0, current_file=None,
            )

        downloaded = 0
        last_local_path = None
        for s in siblings:
            if cancel_event.is_set():
                raise _DownloadCancelled()
            with _jobs_lock:
                _jobs[job_id]["current_file"] = s.rfilename
            last_local_path = hf_hub_download(
                model_id, s.rfilename, cache_dir=cache_dir,
                tqdm_class=_tqdm_class_for(job_id, downloaded, cancel_event),
            )
            downloaded += s.size or 0
            with _jobs_lock:
                _jobs[job_id]["downloaded_bytes"] = downloaded
                _jobs[job_id]["done_files"] += 1

        path = str(Path(last_local_path).parent) if last_local_path else None
        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["path"] = path
    except _DownloadCancelled:
        with _jobs_lock:
            _jobs[job_id]["status"] = "cancelled"
    except Exception as exc:  # noqa: BLE001 -- surfaced to the UI, not swallowed
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(exc)
    finally:
        _cancel_events.pop(job_id, None)


def start_download(model_id: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _jobs_lock:
        _jobs[job_id] = {"status": "queued", "model_id": model_id}
    _cancel_events[job_id] = threading.Event()
    threading.Thread(target=_run_download, args=(job_id, model_id), daemon=True).start()
    return job_id


def _run_gguf_download(job_id: str, model_id: str, files: list[str]) -> None:
    """Downloads exactly the given sibling filenames -- one chosen quant's worth (see
    list_gguf_variants), not the whole repo, since a GGUF repo is a menu of several
    independent re-quantizations and downloading all of them would be wasted
    bandwidth. Shares _jobs/_cancel_events with _run_download so the existing
    /api/download/{job_id} polling and cancel endpoints work unchanged."""
    cancel_event = _cancel_events[job_id]
    cache_dir = get_active_cache_dir()
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        info = api.model_info(model_id, files_metadata=True)
        siblings = [s for s in info.siblings if s.rfilename in files]
        total_bytes = sum((s.size or 0) for s in siblings)
        with _jobs_lock:
            _jobs[job_id].update(
                status="downloading", total_bytes=total_bytes, downloaded_bytes=0,
                total_files=len(siblings), done_files=0, current_file=None,
            )

        downloaded = 0
        local_paths: dict[str, str] = {}
        for s in siblings:
            if cancel_event.is_set():
                raise _DownloadCancelled()
            with _jobs_lock:
                _jobs[job_id]["current_file"] = s.rfilename
            local_paths[s.rfilename] = hf_hub_download(
                model_id, s.rfilename, cache_dir=cache_dir,
                tqdm_class=_tqdm_class_for(job_id, downloaded, cancel_event),
            )
            downloaded += s.size or 0
            with _jobs_lock:
                _jobs[job_id]["downloaded_bytes"] = downloaded
                _jobs[job_id]["done_files"] += 1

        # llama.cpp loads a split GGUF by being pointed at its first part and finding
        # the rest itself, as long as every part is in the same folder -- guaranteed
        # here (same repo, same cache_dir).
        first_part = sorted(files)[0]
        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["path"] = local_paths[first_part]
    except _DownloadCancelled:
        with _jobs_lock:
            _jobs[job_id]["status"] = "cancelled"
    except Exception as exc:  # noqa: BLE001 -- surfaced to the UI, not swallowed
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(exc)
    finally:
        _cancel_events.pop(job_id, None)


def start_gguf_download(model_id: str, files: list[str]) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _jobs_lock:
        _jobs[job_id] = {"status": "queued", "model_id": model_id}
    _cancel_events[job_id] = threading.Event()
    threading.Thread(target=_run_gguf_download, args=(job_id, model_id, files), daemon=True).start()
    return job_id


def cancel_download(job_id: str) -> bool:
    event = _cancel_events.get(job_id)
    if event is None:
        return False
    event.set()
    return True


# ---------------------------------------------------------------------------
# Verified-model feedback loop
# ---------------------------------------------------------------------------
# A model reaching "ft serve is ready" is real evidence it loads and runs on
# whatever hardware detect_hardware() sees right now -- worth recording so the
# next person (or the next run) doesn't have to guess "fit unverified" again.
# Recorded to a plain JSON file under docs/intel-port/, committed and pushed
# automatically (best-effort; never fatal to the app if git/network isn't
# available) so the recommendation list gets more accurate over time across
# whoever runs this on real hardware, not just this one machine's session.

_verified_lock = threading.Lock()


def _measure_weights_gb(model_path: str) -> float:
    p = Path(model_path)
    if p.is_file():
        # A single checkpoint file (e.g. a GGUF quant) rather than a directory of
        # shards -- its own size is the whole answer (multi-part splits undercount
        # slightly here, a minor inaccuracy not worth a second directory scan for).
        return round(p.stat().st_size / (1 << 30), 2)
    total = 0
    for pattern in ("*.safetensors", "*.bin"):
        for f in p.glob(pattern):
            total += f.stat().st_size
    return round(total / (1 << 30), 2)


def _classify_fit(weights_gb: float, free_vram_gb: float) -> str:
    if weights_gb * 2.5 <= free_vram_gb:
        return "comfortable"
    if weights_gb * 1.3 <= free_vram_gb:
        return "tight"
    return "too_large"


def load_verified_models() -> list[dict]:
    try:
        return json.loads(VERIFIED_MODELS_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)


def _commit_and_push_verified(model_id: str) -> str:
    rel_path = str(VERIFIED_MODELS_PATH.relative_to(REPO_ROOT))
    _git("add", rel_path)
    diff = _git("diff", "--cached", "--quiet", rel_path)
    if diff.returncode == 0:
        return "no change to push (already recorded identically)"
    commit = _git("commit", "-m", f"chore(verified-models): {model_id} confirmed working\n\nAuto-recorded by web/launcher.py after ft serve reported ready.")
    if commit.returncode != 0:
        return f"commit failed: {commit.stderr.strip()}"
    push = _git("push")
    if push.returncode != 0:
        return f"committed locally, but push failed (offline? no remote access?): {push.stderr.strip()}"
    return "committed and pushed to GitHub"


def record_verified_model(model_id: str, model_path: str, hw: dict) -> str:
    """Returns a one-line status message, meant to be appended to the launch log."""
    try:
        weights_gb = _measure_weights_gb(model_path)
        free_vram_gb = hw.get("free_vram_gb", 0) if hw.get("available") else 0
        fit = _classify_fit(weights_gb, free_vram_gb) if free_vram_gb else "unknown"
        gpu = hw.get("name")
        backend = hw.get("backend")
        with _verified_lock:
            entries = load_verified_models()
            existing = next((e for e in entries if e.get("id") == model_id), None)
            # verified_at is expected to differ on every single relaunch of an
            # already-verified model -- bumping it (and rewriting/committing the file)
            # every time it does, even though nothing about the verification actually
            # changed, was producing a duplicate "confirmed working" commit per launch.
            # Reuse the existing entry (old timestamp included) when the facts that
            # actually matter are unchanged, so _commit_and_push_verified's own
            # byte-identical-diff check has something real to skip.
            if existing and (existing.get("weights_gb"), existing.get("fit"), existing.get("gpu"), existing.get("backend")) == (weights_gb, fit, gpu, backend):
                entry = existing
            else:
                entry = {
                    "id": model_id,
                    "weights_gb": weights_gb,
                    "fit": fit,
                    "gpu": gpu,
                    "backend": backend,
                    "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                entries = [e for e in entries if e.get("id") != model_id]
                entries.append(entry)
                entries.sort(key=lambda e: e["id"])
                VERIFIED_MODELS_PATH.write_text(json.dumps(entries, indent=2) + "\n")
        push_result = _commit_and_push_verified(model_id)
        return f"Recorded {model_id} as verified ({entry['fit']}, {weights_gb} GB) -- {push_result}"
    except Exception as exc:  # noqa: BLE001 -- this must never take down a working server
        return f"Verified-models recording failed (non-fatal): {exc}"


# ---------------------------------------------------------------------------
# Hardware benchmarking -- the same real-workload throughput measurement done
# by hand throughout this project's development (benchmarks/bench_intel_xpu_
# generate.py), run from the web UI against each catalog model's real
# architecture shape (fetched from its HF config, no checkpoint download
# needed) so the fit badges and headline recommendation reflect this exact
# machine's measured tok/s instead of only the weights_gb*k heuristic. Results
# persist to BENCHMARK_RESULTS_PATH, keyed by GPU name, and are committed and
# pushed the same best-effort way verified_models.json is.
# ---------------------------------------------------------------------------
_bench_jobs: dict[str, dict] = {}
_bench_jobs_lock = threading.Lock()
_bench_shape_cache: dict[str, dict] = {}


def fetch_model_shape(model_id: str) -> dict:
    """Pulls just config.json (a few KB, no weights) so the synthetic benchmark
    model can be built with this model's real hidden/layer/head dimensions --
    accurate per-size throughput without downloading its checkpoint."""
    if model_id in _bench_shape_cache:
        return _bench_shape_cache[model_id]
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(model_id, "config.json")
    cfg = json.loads(Path(path).read_text())
    shape = {
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["intermediate_size"],
        "num_layers": cfg["num_hidden_layers"],
        "num_heads": cfg["num_attention_heads"],
        "num_kv_heads": cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
    }
    _bench_shape_cache[model_id] = shape
    return shape


def _classify_bench_fit(decode_tok_s: float) -> str:
    if decode_tok_s >= BENCH_COMFORTABLE_TOK_S:
        return "comfortable"
    if decode_tok_s >= BENCH_TIGHT_TOK_S:
        return "tight"
    return "too_large"


def load_benchmark_results() -> dict:
    """{gpu_name: {model_id: {decode_tok_s, prefill_tok_s, fit, weights_gb, benchmarked_at}}}"""
    try:
        return json.loads(BENCHMARK_RESULTS_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


_benchmark_lock = threading.Lock()


def _commit_and_push_benchmarks(gpu_name: str) -> str:
    rel_path = str(BENCHMARK_RESULTS_PATH.relative_to(REPO_ROOT))
    _git("add", rel_path)
    diff = _git("diff", "--cached", "--quiet", rel_path)
    if diff.returncode == 0:
        return "no change to push (already recorded identically)"
    commit = _git("commit", "-m", f"chore(benchmarks): refresh results for {gpu_name}\n\nAuto-recorded by web/launcher.py's benchmark run.")
    if commit.returncode != 0:
        return f"commit failed: {commit.stderr.strip()}"
    push = _git("push")
    if push.returncode != 0:
        return f"committed locally, but push failed (offline? no remote access?): {push.stderr.strip()}"
    return "committed and pushed to GitHub"


def _run_benchmark(job_id: str, model_ids: list[str]) -> None:
    import tempfile

    hw = detect_hardware()
    gpu_name = hw.get("name") or "unknown-gpu"
    entries_by_id = {e["id"]: e for e in MODEL_CATALOG}
    results: list[dict] = []
    try:
        for model_id in model_ids:
            with _bench_jobs_lock:
                _bench_jobs[job_id]["current_model"] = model_id
                _bench_jobs[job_id]["log"].append(f"Benchmarking {model_id}...")

            entry = entries_by_id.get(model_id, {"weights_gb": None})
            result = {"id": model_id, "weights_gb": entry.get("weights_gb")}
            try:
                shape = fetch_model_shape(model_id)
                json_out = Path(tempfile.gettempdir()) / f"ft_bench_{job_id}_{uuid.uuid4().hex[:8]}.json"
                env = dict(os.environ)
                env["PYTHONPATH"] = str(REPO_ROOT / "python")
                proc = subprocess.run(
                    [sys.executable, str(BENCHMARK_SCRIPT),
                     "--hidden-size", str(shape["hidden_size"]),
                     "--intermediate-size", str(shape["intermediate_size"]),
                     "--num-layers", str(shape["num_layers"]),
                     "--num-heads", str(shape["num_heads"]),
                     "--num-kv-heads", str(shape["num_kv_heads"]),
                     "--prefill-len", "512", "--decode-steps", "64", "--warmup-tokens", "8",
                     "--json-out", str(json_out)],
                    cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=240,
                )
                if proc.returncode != 0:
                    tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-6:])
                    result.update(fit="too_large", decode_tok_s=None, prefill_tok_s=None, error=tail)
                    with _bench_jobs_lock:
                        _bench_jobs[job_id]["log"].append(f"{model_id}: failed to run -- {tail.splitlines()[-1] if tail else 'unknown error'}")
                    results.append(result)
                    # A size that fails to even boot means every larger catalog size will too
                    # (VRAM need only grows) -- stop instead of burning time confirming that.
                    break
                data = json.loads(json_out.read_text())
                json_out.unlink(missing_ok=True)
                fit = _classify_bench_fit(data["decode_tok_s"])
                result.update(fit=fit, decode_tok_s=data["decode_tok_s"], prefill_tok_s=data["prefill_tok_s"], error=None)
                with _bench_jobs_lock:
                    _bench_jobs[job_id]["log"].append(
                        f"{model_id}: {data['decode_tok_s']:.1f} tok/s decode, {data['prefill_tok_s']:.0f} tok/s prefill -> {fit}")
                results.append(result)
            except subprocess.TimeoutExpired:
                result.update(fit="too_large", decode_tok_s=None, prefill_tok_s=None, error="timed out")
                with _bench_jobs_lock:
                    _bench_jobs[job_id]["log"].append(f"{model_id}: timed out")
                results.append(result)
                break
            with _bench_jobs_lock:
                _bench_jobs[job_id]["results"] = list(results)

        with _benchmark_lock:
            all_results = load_benchmark_results()
            gpu_results = all_results.setdefault(gpu_name, {})
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            for r in results:
                if r.get("decode_tok_s") is None:
                    continue  # don't persist a failed/timed-out run as if it were measured
                gpu_results[r["id"]] = {
                    "decode_tok_s": r["decode_tok_s"], "prefill_tok_s": r["prefill_tok_s"],
                    "fit": r["fit"], "weights_gb": r["weights_gb"], "benchmarked_at": now,
                }
            BENCHMARK_RESULTS_PATH.write_text(json.dumps(all_results, indent=2) + "\n")
        push_result = _commit_and_push_benchmarks(gpu_name)
        with _bench_jobs_lock:
            _bench_jobs[job_id]["log"].append(f"Saved results for {gpu_name} -- {push_result}")
            _bench_jobs[job_id]["status"] = "done"
    except Exception as exc:  # noqa: BLE001 -- surfaced to the UI, not swallowed
        with _bench_jobs_lock:
            _bench_jobs[job_id]["status"] = "error"
            _bench_jobs[job_id]["error"] = str(exc)


def start_benchmark(model_ids: list[str] | None) -> str:
    ids = model_ids or [e["id"] for e in MODEL_CATALOG]
    job_id = uuid.uuid4().hex[:12]
    with _bench_jobs_lock:
        _bench_jobs[job_id] = {"status": "running", "model_ids": ids, "current_model": None, "results": [], "log": []}
    threading.Thread(target=_run_benchmark, args=(job_id, ids), daemon=True).start()
    return job_id


# ---------------------------------------------------------------------------
# MoE CPU-offload sweep (docs/intel-port/README.md, Milestone 7+) -- exercises
# --moe-strategy cpu/offload/hybrid across a small matrix using
# bench_intel_xpu_moe_generate.py, sized from this machine's real CPU core
# count. As of Milestone 7, only "cpu" (every MoE layer computed on the CPU
# executor) actually completes: it never calls OffloadMoeCache.copy_missing(),
# so it doesn't need the zero-copy gather kernel that blocks offload/hybrid.
# This sweep exists to report that clearly per config, not to claim every
# strategy works -- each failure is classified against the known blocker so
# the UI can tell "known gap" apart from "something new broke."
# ---------------------------------------------------------------------------
_offload_sweep_jobs: dict[str, dict] = {}
_offload_sweep_jobs_lock = threading.Lock()

_ZERO_COPY_BLOCKER_MARKERS = ("fast_index_copy", "Could not find CUDA installation")


def _classify_offload_failure(stderr_tail: str) -> str:
    if any(marker in stderr_tail for marker in _ZERO_COPY_BLOCKER_MARKERS):
        return "blocked: zero-copy gather kernel not ported yet (docs/intel-port/README.md, Milestone 7)"
    if "_cpu_moe" in stderr_tail and ("ImportError" in stderr_tail or "DLL load failed" in stderr_tail):
        return "blocked: native _cpu_moe extension not built for this Python (see Milestone 7's experimental build recipe)"
    return "error"


def default_offload_sweep_configs(hw: dict) -> list[dict]:
    """cpu-strategy thread-count sweep (the one lever that's actually meaningful for the
    only offload-family strategy that works today) sized to this machine's real core
    count, plus one offload and one hybrid config included specifically to demonstrate
    -- with a real, current error, not a guess -- that partial-layer configs still hit
    the Milestone 7 blocker."""
    cores = hw.get("cpu_logical_cores") or 4
    thread_points = sorted({max(1, cores // 4), max(1, cores // 2), cores})
    configs = [{"moe_strategy": "cpu", "moe_cpu_threads": t} for t in thread_points]
    configs.append({"moe_strategy": "offload", "moe_cpu_layers": "0.5"})
    configs.append({"moe_strategy": "hybrid", "moe_cpu_layers": "0.5"})
    return configs


def _run_offload_sweep(job_id: str, configs: list[dict]) -> None:
    import tempfile

    results: list[dict] = []
    try:
        for cfg in configs:
            label = ", ".join(f"{k}={v}" for k, v in cfg.items())
            with _offload_sweep_jobs_lock:
                _offload_sweep_jobs[job_id]["current_config"] = cfg
                _offload_sweep_jobs[job_id]["log"].append(f"Running {label}...")

            result = {"config": cfg}
            json_out = Path(tempfile.gettempdir()) / f"ft_offload_sweep_{job_id}_{uuid.uuid4().hex[:8]}.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT / "python")
            args = [
                sys.executable, str(OFFLOAD_SWEEP_SCRIPT),
                "--num-layers", "4", "--num-experts", "8",
                "--prefill-len", "64", "--decode-steps", "16",
                "--json-out", str(json_out),
            ]
            for key, value in cfg.items():
                args += [f"--{key.replace('_', '-')}", str(value)]
            try:
                proc = subprocess.run(
                    args, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=180,
                )
                if proc.returncode != 0:
                    tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
                    reason = _classify_offload_failure(tail)
                    result.update(status=reason, decode_tok_s=None, prefill_tok_s=None, error=tail)
                    with _offload_sweep_jobs_lock:
                        _offload_sweep_jobs[job_id]["log"].append(f"{label}: {reason}")
                else:
                    data = json.loads(json_out.read_text())
                    json_out.unlink(missing_ok=True)
                    result.update(
                        status="ok", decode_tok_s=data["decode_tok_s"],
                        prefill_tok_s=data["prefill_tok_s"], error=None,
                    )
                    with _offload_sweep_jobs_lock:
                        _offload_sweep_jobs[job_id]["log"].append(f"{label}: {data['decode_tok_s']:.1f} tok/s decode")
            except subprocess.TimeoutExpired:
                result.update(status="timed out", decode_tok_s=None, prefill_tok_s=None, error="timed out")
                with _offload_sweep_jobs_lock:
                    _offload_sweep_jobs[job_id]["log"].append(f"{label}: timed out")
            results.append(result)
            with _offload_sweep_jobs_lock:
                _offload_sweep_jobs[job_id]["results"] = list(results)

        with _offload_sweep_jobs_lock:
            _offload_sweep_jobs[job_id]["status"] = "done"
    except Exception as exc:  # noqa: BLE001 -- surfaced to the UI, not swallowed
        with _offload_sweep_jobs_lock:
            _offload_sweep_jobs[job_id]["status"] = "error"
            _offload_sweep_jobs[job_id]["error"] = str(exc)


def start_offload_sweep(configs: list[dict] | None) -> str:
    cfgs = configs or default_offload_sweep_configs(detect_hardware())
    job_id = uuid.uuid4().hex[:12]
    with _offload_sweep_jobs_lock:
        _offload_sweep_jobs[job_id] = {
            "status": "running", "configs": cfgs, "current_config": None, "results": [], "log": [],
        }
    threading.Thread(target=_run_offload_sweep, args=(job_id, cfgs), daemon=True).start()
    return job_id


# ---------------------------------------------------------------------------
# "Find optimal settings" (docs/intel-port/README.md, Milestone 9) -- the
# missing link between a benchmark and the command that actually launches a
# model. For a MoE catalog entry, plain defaults may not even boot (offload/
# hybrid are still blocked -- see Milestone 7) or may run far slower than
# --moe-strategy cpu at the right thread count. This runs a small real-shape
# sweep (fetched from the model's own HF config, same technique as Milestone
# 6/8) and persists the winning flags so model_run_command() and
# launch_ft_serve() both pick them up automatically from then on -- "run as
# -is" stays available (it's just the base command with no persisted config),
# "find optimal settings" is opt-in per model.
# ---------------------------------------------------------------------------
_find_optimal_jobs: dict[str, dict] = {}
_find_optimal_jobs_lock = threading.Lock()
_moe_shape_cache: dict[str, dict] = {}


# Field-name variants seen across this fork's actually-supported MoE architectures'
# HF configs (confirmed by fetching each family's real config, not guessed): adding
# support for a new architecture's config should mean adding one alias to one of
# these tuples, not writing a new one-off extraction function. Order matters within a
# tuple -- more specific/accurate names first, generic fallbacks last (e.g. MiniMax's
# plain "intermediate_size" is its DENSE-path width, not the expert width, so it must
# lose to "mlp_intermediate_size" when both are present).
_MOE_EXPERT_COUNT_FIELDS = ("num_experts", "num_local_experts", "n_routed_experts")
_MOE_SHARED_EXPERT_FIELDS = ("num_shared_experts", "n_shared_experts")
_MOE_INTERMEDIATE_FIELDS = ("moe_intermediate_size", "mlp_intermediate_size", "intermediate_size")
_MOE_TOPK_FIELDS = ("num_experts_per_tok", "num_selected_experts", "moe_topk", "top_k")

# Bytes/param for a checkpoint's own declared quantization_config.quant_method --
# CpuMoeExecutor natively supports several of these formats (_WFMT_IDS in
# moe/cpu_executor.py), so a quantized checkpoint needs far less host RAM than a bf16
# estimate would claim. Missing or unrecognized quant_method falls back to bf16 (2.0)
# -- an intentionally conservative default over silently underestimating.
_QUANT_BYTES_PER_PARAM = {
    "mxfp4": 0.53, "nvfp4": 0.53,
    "fp8": 1.0, "float8_e4m3fn": 1.0, "e4m3": 1.0,
    "int8": 1.0,
    "int4": 0.5, "q4_0": 0.5,
}


def _resolve_field(cfg: dict, aliases: tuple[str, ...], model_id: str, what: str):
    for name in aliases:
        if name in cfg:
            return cfg[name]
    raise ValueError(f"{model_id}: could not find {what} in config.json "
                      f"(looked for {', '.join(aliases)}) -- this architecture's config "
                      f"uses a field name not yet in this fork's alias table (see "
                      f"_MOE_EXPERT_COUNT_FIELDS etc. in web/launcher.py)")


def fetch_moe_shape(model_id: str) -> dict:
    """Real MoE architecture dims from the model's own HF config.json (a few KB, no
    checkpoint download) -- same rationale as fetch_model_shape() for the dense
    benchmark: accurate per-expert GEMV cost without downloading a multi-GB checkpoint.
    Works for any of this fork's supported MoE architectures via the alias tables
    above, not just the ones already in MOE_MODEL_CATALOG -- this is what lets "Find
    optimal settings" run against whatever a user finds through search."""
    if model_id in _moe_shape_cache:
        return _moe_shape_cache[model_id]
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(model_id, "config.json")
    cfg = json.loads(Path(path).read_text())
    num_experts = _resolve_field(cfg, _MOE_EXPERT_COUNT_FIELDS, model_id, "an expert count")
    num_shared_experts = next((cfg[f] for f in _MOE_SHARED_EXPERT_FIELDS if f in cfg), 0)
    quant_method = (cfg.get("quantization_config") or {}).get("quant_method")
    shape = {
        "hidden_size": cfg["hidden_size"],
        "moe_intermediate_size": _resolve_field(cfg, _MOE_INTERMEDIATE_FIELDS, model_id, "an expert intermediate size"),
        "num_hidden_layers": cfg["num_hidden_layers"],
        "num_experts": num_experts,
        "num_shared_experts": num_shared_experts,
        "num_experts_per_tok": _resolve_field(cfg, _MOE_TOPK_FIELDS, model_id, "a routed top-k"),
        "num_heads": cfg.get("num_attention_heads", 32),
        "num_kv_heads": cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 32)),
        "head_dim": cfg.get("head_dim", cfg["hidden_size"] // cfg.get("num_attention_heads", 32)),
        "vocab_size": cfg.get("vocab_size", 151936),
        "bytes_per_param": _QUANT_BYTES_PER_PARAM.get(quant_method, 2.0),
    }
    _moe_shape_cache[model_id] = shape
    return shape


def _estimate_moe_expert_weights_gb(shape: dict) -> float:
    """Approximate total expert-bank size across every layer -- gate_up (2 x
    moe_intermediate x hidden) + down (hidden x moe_intermediate) per expert, the same
    ~3 x I x H per-expert rule of thumb the bank schema uses, at the checkpoint's own
    native bit-width (bf16 unless it declares a supported lower-precision quantization --
    see fetch_moe_shape's bytes_per_param). Shared experts (always active, so always
    resident regardless of strategy) are counted alongside the routed ones since they
    cost the same host RAM. This is the number that matters for --moe-strategy cpu,
    since that's what has to fit in *host RAM*, not VRAM -- deliberately not routed
    through recommend()'s VRAM-based fit heuristic."""
    per_expert_params = 3 * shape["moe_intermediate_size"] * shape["hidden_size"]
    total_experts = shape["num_experts"] + shape.get("num_shared_experts", 0)
    total_params = shape["num_hidden_layers"] * total_experts * per_expert_params
    return round(total_params * shape.get("bytes_per_param", 2.0) / (1 << 30), 1)


def _commit_and_push_optimal(model_id: str) -> str:
    rel_path = str(OPTIMAL_CONFIGS_PATH.relative_to(REPO_ROOT))
    _git("add", rel_path)
    diff = _git("diff", "--cached", "--quiet", rel_path)
    if diff.returncode == 0:
        return "no change to push (already recorded identically)"
    commit = _git("commit", "-m", f"chore(optimal-configs): {model_id} tuned\n\nAuto-recorded by web/launcher.py's find-optimal-settings run.")
    if commit.returncode != 0:
        return f"commit failed: {commit.stderr.strip()}"
    push = _git("push")
    if push.returncode != 0:
        return f"committed locally, but push failed (offline? no remote access?): {push.stderr.strip()}"
    return "committed and pushed to GitHub"


def _run_find_optimal(job_id: str, model_id: str) -> None:
    import tempfile

    hw = detect_hardware()
    gpu_name = hw.get("name") or "unknown-gpu"
    with _find_optimal_jobs_lock:
        _find_optimal_jobs[job_id]["log"].append(f"Fetching {model_id}'s real architecture from its HF config...")
    try:
        shape = fetch_moe_shape(model_id)
        expert_weights_gb = _estimate_moe_expert_weights_gb(shape)
        precision_label = "bf16" if shape.get("bytes_per_param", 2.0) >= 2.0 else "its native quantization"
        host_ram_free_gb = hw.get("host_ram_free_gb")
        fits_host_ram = host_ram_free_gb is not None and expert_weights_gb * 1.1 <= host_ram_free_gb
        with _find_optimal_jobs_lock:
            _find_optimal_jobs[job_id]["log"].append(
                f"Real shape: {shape['num_hidden_layers']} layers x {shape['num_experts']} experts "
                f"(top-{shape['num_experts_per_tok']}) -- ~{expert_weights_gb} GB of expert weights at "
                f"{precision_label}, {'fits' if fits_host_ram else 'does NOT fit'} in this host's "
                f"{host_ram_free_gb if host_ram_free_gb is not None else '?'} GB free RAM."
            )

        # Sweep a scaled-down version of the real shape (same depth/expert-count
        # reduction bench_intel_xpu_moe_generate.py's own docstring justifies: per-expert
        # GEMV cost -- what --moe-cpu-threads actually changes -- doesn't depend on how
        # many layers or experts exist, only on real per-expert dimensions, which stay
        # real here). Keeps the sweep itself safely within this machine's RAM regardless
        # of whether the full real model would fit.
        sweep_layers = min(shape["num_hidden_layers"], 4)
        sweep_experts = min(shape["num_experts"], 8)
        cores = hw.get("cpu_logical_cores") or 4
        thread_points = sorted({max(1, cores // 4), max(1, cores // 2), cores})

        results = []
        for threads in thread_points:
            label = f"moe_cpu_threads={threads}"
            with _find_optimal_jobs_lock:
                _find_optimal_jobs[job_id]["log"].append(f"Running {label}...")
            json_out = Path(tempfile.gettempdir()) / f"ft_find_optimal_{job_id}_{uuid.uuid4().hex[:8]}.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT / "python")
            args = [
                sys.executable, str(OFFLOAD_SWEEP_SCRIPT),
                "--num-layers", str(sweep_layers), "--num-experts", str(sweep_experts),
                "--top-k", str(min(shape["num_experts_per_tok"], sweep_experts)),
                "--hidden-size", str(shape["hidden_size"]),
                "--moe-intermediate-size", str(shape["moe_intermediate_size"]),
                "--vocab-size", str(shape["vocab_size"]),
                "--num-heads", str(shape["num_heads"]), "--num-kv-heads", str(shape["num_kv_heads"]),
                "--head-dim", str(shape["head_dim"]),
                "--prefill-len", "64", "--decode-steps", "16",
                "--moe-strategy", "cpu", "--moe-cpu-threads", str(threads),
                "--json-out", str(json_out),
            ]
            try:
                proc = subprocess.run(args, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=180)
                if proc.returncode != 0:
                    tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-6:])
                    with _find_optimal_jobs_lock:
                        _find_optimal_jobs[job_id]["log"].append(f"{label}: failed -- {tail.splitlines()[-1] if tail else 'unknown error'}")
                    continue
                data = json.loads(json_out.read_text())
                json_out.unlink(missing_ok=True)
                results.append({"threads": threads, "decode_tok_s": data["decode_tok_s"]})
                with _find_optimal_jobs_lock:
                    _find_optimal_jobs[job_id]["log"].append(f"{label}: {data['decode_tok_s']:.1f} tok/s decode")
            except subprocess.TimeoutExpired:
                with _find_optimal_jobs_lock:
                    _find_optimal_jobs[job_id]["log"].append(f"{label}: timed out")

        if not results:
            with _find_optimal_jobs_lock:
                _find_optimal_jobs[job_id]["status"] = "error"
                _find_optimal_jobs[job_id]["error"] = "every --moe-strategy cpu thread count failed -- see log"
            return

        best = max(results, key=lambda r: r["decode_tok_s"])
        entry = {
            "extra_args": ["--moe-strategy", "cpu", "--moe-cpu-threads", str(best["threads"])],
            "decode_tok_s": best["decode_tok_s"],
            "expert_weights_gb": expert_weights_gb,
            "fits_host_ram": fits_host_ram,
            "swept_shape": {"layers": sweep_layers, "experts": sweep_experts},
            "found_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        all_configs = load_optimal_configs()
        all_configs.setdefault(gpu_name, {})[model_id] = entry
        OPTIMAL_CONFIGS_PATH.write_text(json.dumps(all_configs, indent=2) + "\n")
        push_result = _commit_and_push_optimal(model_id)
        with _find_optimal_jobs_lock:
            _find_optimal_jobs[job_id]["log"].append(
                f"Best: --moe-cpu-threads {best['threads']} ({best['decode_tok_s']:.1f} tok/s) -- {push_result}"
            )
            _find_optimal_jobs[job_id]["result"] = entry
            _find_optimal_jobs[job_id]["status"] = "done"
    except Exception as exc:  # noqa: BLE001 -- surfaced to the UI, not swallowed
        with _find_optimal_jobs_lock:
            _find_optimal_jobs[job_id]["status"] = "error"
            _find_optimal_jobs[job_id]["error"] = str(exc)


def start_find_optimal(model_id: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _find_optimal_jobs_lock:
        _find_optimal_jobs[job_id] = {"status": "running", "model_id": model_id, "log": [], "result": None}
    threading.Thread(target=_run_find_optimal, args=(job_id, model_id), daemon=True).start()
    return job_id


def moe_catalog_with_status(hw: dict) -> list[dict]:
    optimal_for_gpu = load_optimal_configs().get(hw.get("name") or "", {})
    cached = get_cached_models()
    out = []
    for entry in MOE_MODEL_CATALOG:
        optimal = optimal_for_gpu.get(entry["id"])
        out.append({
            **entry,
            "command": model_run_command(entry["id"], hw),
            "optimal": optimal,
            "cached": entry["id"] in cached,
        })
    return out


# ---------------------------------------------------------------------------
# ft serve process management
# ---------------------------------------------------------------------------
_serve_lock = threading.Lock()
_serve_state = {
    "status": "idle", "model_id": None, "port": FT_SERVE_PORT, "process": None,
    "log_tail": [], "engine": None,
}


def _append_log(text: str) -> None:
    with _serve_lock:
        _serve_state["log_tail"].append(text)
        _serve_state["log_tail"] = _serve_state["log_tail"][-200:]


def _tail_reader(proc: subprocess.Popen, model_id: str, model_path: str, hw_before_load: dict) -> None:
    already_recorded = False
    for line in proc.stdout:  # type: ignore[union-attr]
        text = line.decode("utf-8", errors="replace").rstrip()
        _append_log(text)
        if "API server is ready to serve" in text:
            with _serve_lock:
                _serve_state["status"] = "ready"
            if not already_recorded:
                already_recorded = True
                # hw_before_load, not a fresh detect_hardware() here: by the time the
                # server reports ready, ft serve's own KV cache has already claimed
                # nearly all free VRAM (it sizes greedily by default), so a snapshot
                # taken now would make every model look "tight" regardless of its
                # actual size relative to the real pre-load headroom.
                _append_log(record_verified_model(model_id, model_path, hw_before_load))
        if "Traceback" in text or "ERROR" in text:
            with _serve_lock:
                _serve_state["status"] = "error"


def _kill_process_tree(pid: int) -> None:
    """ft serve's frontend process spawns its own scheduler/tokenizer/detokenizer
    workers via Python multiprocessing -- terminating just the top-level process
    (proc.terminate()) leaves those children running as orphans, each still
    holding the GPU context alive, so the VRAM they used never actually comes
    back (confirmed directly: torch.xpu.mem_get_info() stayed near-zero free
    after a plain terminate(), and jumped back to ~22 GB free only once the
    orphaned workers were killed too). taskkill /T kills the whole tree -- also
    correct for llama-server, a single process with no children to worry about,
    since /T on a childless tree is a no-op."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True, text=True,
        )
    else:
        try:
            import signal

            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def _stop_current_serve_locked() -> None:
    """Caller must hold _serve_lock. Kills whatever's currently running (ft serve or
    llama-server, either one), and waits for the top-level process to actually exit --
    starting a new one while the old one is still mid-teardown would make the "free
    VRAM" a fresh detect_hardware() sees untrustworthy for sizing the new one. This is
    the one place that makes "only load what's needed, unload the rest" true across
    both engines: every launch path below calls this first, so there's never more than
    one server process running regardless of which engine either model needs."""
    old = _serve_state.get("process")
    if old is not None and old.poll() is None:
        _kill_process_tree(old.pid)
        try:
            old.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def unload_ft_serve() -> bool:
    """Stops whatever's running (if any) and frees its VRAM, without starting a
    replacement. Returns False if nothing was running."""
    with _serve_lock:
        was_running = _serve_state.get("process") is not None and _serve_state["status"] != "idle"
        _stop_current_serve_locked()
        _serve_state["status"] = "idle"
        _serve_state["model_id"] = None
        _serve_state["process"] = None
        _serve_state["engine"] = None
        _serve_state["log_tail"] = []
    return was_running


def _note_engine_switch_locked(new_engine: str) -> None:
    """Caller must hold _serve_lock, before overwriting _serve_state["engine"]. Purely
    informational -- a switch between ft serve and llama-server means a cold process
    start either way (there's no warm handoff), so the first load after switching
    takes a bit longer than reloading the same engine with a different model does."""
    old_engine = _serve_state.get("engine")
    if old_engine and old_engine != new_engine:
        _serve_state["log_tail"].append(
            f"Switching from {old_engine} to {new_engine} -- first load after a "
            f"backend switch takes a little longer while it starts up fresh."
        )


def launch_ft_serve(model_id: str, model_path: str) -> None:
    hw_before_load = detect_hardware()
    optimal = get_optimal_config(hw_before_load.get("name"), model_id)
    extra_args = optimal["extra_args"] if optimal else []
    with _serve_lock:
        _stop_current_serve_locked()
        _serve_state["status"] = "loading"
        _serve_state["model_id"] = model_id
        _serve_state["log_tail"] = []
        _note_engine_switch_locked("ft")
        _serve_state["engine"] = "ft"
        if extra_args:
            # Direct append, not _append_log() -- see launch_llama_server's identical
            # note; that non-reentrant-lock deadlock existed here first (any model with
            # persisted optimal settings, e.g. gpt-oss-20b, hit it on every launch), just
            # never triggered until a real speculative-decoding test exercised the
            # equivalent draft-model logging path and made the hang obvious.
            _serve_state["log_tail"].append(f"Using settings found by a previous benchmark: {' '.join(extra_args)}")

        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "python")
        popen_kwargs = {} if sys.platform == "win32" else {"start_new_session": True}
        proc = subprocess.Popen(
            [sys.executable, "-m", "freetoken.cli", "serve",
             "--model-path", model_path,
             "--cuda-graph-max-bs", "0",
             "--cors-origins", "*",
             "--port", str(FT_SERVE_PORT),
             *extra_args],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
        _serve_state["process"] = proc
    threading.Thread(target=_tail_reader, args=(proc, model_id, model_path, hw_before_load), daemon=True).start()


def _llama_server_monitor(proc: subprocess.Popen, model_id: str, gguf_path: str, hw_before_load: dict) -> None:
    """llama-server's own stdout doesn't have one clean "ready" line worth grepping
    for across versions, so readiness is polled via its /health endpoint instead --
    the same signal a real client would use, and version-independent."""
    def _pipe_stdout() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            _append_log(line.decode("utf-8", errors="replace").rstrip())

    threading.Thread(target=_pipe_stdout, daemon=True).start()

    already_recorded = False
    while proc.poll() is None:
        with _serve_lock:
            if _serve_state.get("process") is not proc:
                return  # superseded by a newer launch/unload; stop watching this one
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{FT_SERVE_PORT}/health", timeout=1) as resp:
                if resp.status == 200:
                    with _serve_lock:
                        _serve_state["status"] = "ready"
                    if not already_recorded:
                        already_recorded = True
                        _append_log(record_verified_model(model_id, gguf_path, hw_before_load))
                    return
        except Exception:  # noqa: BLE001 -- not up yet, keep polling
            pass
        time.sleep(0.5)

    with _serve_lock:
        if _serve_state.get("process") is proc and _serve_state["status"] != "ready":
            _serve_state["status"] = "error"


def launch_llama_server(
    model_id: str, gguf_path: str, draft_gguf_path: str | None = None, use_persisted_draft: bool = True,
) -> None:
    """use_persisted_draft=False is for run_spec_decode_sweep's own baseline launch --
    the whole point of that measurement is "no draft", so it must not silently apply a
    previously-found one. Every other caller (opening chat, /api/gguf_launch with no
    explicit draft) wants the persisted best draft auto-applied, the same way
    launch_ft_serve auto-applies a persisted extra_args."""
    llama_server_exe = llama_cpp_available()
    if not llama_server_exe:
        raise RuntimeError("llama-server isn't installed/on PATH on this machine.")
    hw_before_load = detect_hardware()
    persisted_draft = None
    if draft_gguf_path is None and use_persisted_draft:
        candidate = get_optimal_draft(hw_before_load.get("name"), model_id)
        # The draft file may have been deleted since it was found -- fall back to no
        # draft rather than crashing llama-server with a missing --model-draft path.
        if candidate and Path(candidate.get("draft_gguf_path", "")).is_file():
            draft_gguf_path = candidate["draft_gguf_path"]
            persisted_draft = candidate
    with _serve_lock:
        _stop_current_serve_locked()
        _serve_state["status"] = "loading"
        _serve_state["model_id"] = model_id
        _serve_state["log_tail"] = []
        _note_engine_switch_locked("llama_cpp")
        _serve_state["engine"] = "llama_cpp"

        args = [llama_server_exe, "--model", gguf_path, "--host", "127.0.0.1", "--port", str(FT_SERVE_PORT)]
        if draft_gguf_path:
            # -md/--model-draft: llama-server proposes tokens with this smaller model
            # and verifies them with the main one, accepting runs of correct guesses in
            # one forward pass -- a real throughput win when the draft is fast and
            # right often enough, worthless or a net loss otherwise (see
            # run_spec_decode_sweep, which measures rather than assumes either way).
            args += ["--model-draft", draft_gguf_path]
            # Appended directly, not via _append_log() -- that takes _serve_lock itself,
            # and this block already holds it (non-reentrant: calling _append_log() here
            # deadlocked every draft-model launch on the first real test of this path).
            if persisted_draft:
                _serve_state["log_tail"].append(
                    f"Using the draft model found by a previous speculative-decoding sweep "
                    f"({persisted_draft.get('draft_model_id')}, {persisted_draft.get('speedup_pct')}% vs baseline)."
                )
            else:
                _serve_state["log_tail"].append(f"Using {draft_gguf_path} as a speculative-decoding draft model.")
        proc = subprocess.Popen(
            args,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        _serve_state["process"] = proc
    threading.Thread(
        target=_llama_server_monitor, args=(proc, model_id, gguf_path, hw_before_load), daemon=True,
    ).start()


# ---------------------------------------------------------------------------
# Speculative decoding -- find the best draft model for a GGUF target, the same
# "measure, don't guess" answer draftbench (github.com/alexziskind1/draftbench) gives
# for llama.cpp generally, wired into this app's own launch/unload machinery instead
# of a separate CLI: draft candidates are whatever the user already has cached, no
# config file, and results show up right where the quant picker already lives.
# ---------------------------------------------------------------------------
_spec_decode_jobs: dict[str, dict] = {}
_spec_decode_jobs_lock = threading.Lock()

_SPEC_DECODE_PROMPT = (
    "Write a short paragraph about the history of computing, covering at least "
    "three major milestones."
)
_SPEC_DECODE_MAX_TOKENS = 128


def _bench_llama_completion(prompt: str, max_tokens: int, retries: int = 3) -> dict:
    """One real generation request against whatever llama-server is currently
    running, reading its own /completion timings -- llama-server already reports
    tok/s and, when a draft model is attached, the raw accepted/proposed draft-token
    counts, so there's no separate benchmark tool to write here.

    Retries on a connection error: confirmed live that /health can report ready a
    moment before llama-server's listener is actually settled enough for a real
    generation request, which surfaced as a real "[WinError 10054] An existing
    connection was forcibly closed" failing the whole sweep on its very first
    request. A transient reset right after startup, not a real failure worth
    aborting for."""
    body = json.dumps({"prompt": prompt, "n_predict": max_tokens, "temperature": 0.0}).encode()
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{FT_SERVE_PORT}/completion", data=body,
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode())
            timings = data.get("timings", {}) or {}
            return {
                "tok_s": timings.get("predicted_per_second"),
                "draft_n": timings.get("draft_n"),
                "draft_n_accepted": timings.get("draft_n_accepted"),
            }
        except OSError as exc:  # URLError and ConnectionResetError are both OSError subclasses
            last_exc = exc
            if attempt < retries - 1:
                _append_log(f"/completion request failed ({exc}) -- retrying ({attempt + 2}/{retries})...")
                time.sleep(2)
    raise last_exc


def _wait_llama_ready(timeout: float = 120) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with _serve_lock:
            status = _serve_state["status"]
        if status == "ready":
            return True
        if status == "error":
            return False
        time.sleep(0.5)
    return False


def _run_spec_decode_sweep(job_id: str, target_model_id: str, target_gguf_path: str, candidates: list[dict]) -> None:
    def log(text: str) -> None:
        with _spec_decode_jobs_lock:
            _spec_decode_jobs[job_id]["log"].append(text)

    hw = detect_hardware()
    gpu_name = hw.get("name") or "unknown-gpu"
    try:
        results = []
        log(f"Baseline: {target_model_id}, no draft...")
        # use_persisted_draft=False: this measurement's entire point is "no draft" --
        # auto-applying an earlier sweep's winning draft here would corrupt the very
        # baseline every subsequent speedup_pct in this run is computed against.
        launch_llama_server(target_model_id, target_gguf_path, use_persisted_draft=False)
        if not _wait_llama_ready():
            raise RuntimeError("target model failed to start on its own -- can't benchmark a draft against it")
        baseline = _bench_llama_completion(_SPEC_DECODE_PROMPT, _SPEC_DECODE_MAX_TOKENS)
        baseline_tok_s = baseline["tok_s"]
        results.append({"draft": None, "label": "Baseline (no draft)", "tok_s": baseline_tok_s,
                         "speedup_pct": 0.0, "acceptance_rate": None})
        log(f"Baseline: {baseline_tok_s} tok/s")
        unload_ft_serve()

        for cand in candidates:
            log(f"Testing draft: {cand['label']}...")
            try:
                launch_llama_server(target_model_id, target_gguf_path, draft_gguf_path=cand["gguf_path"])
                if not _wait_llama_ready():
                    log(f"  {cand['label']}: failed to start with this draft (likely a tokenizer/family mismatch) -- skipping")
                    continue
                bench = _bench_llama_completion(_SPEC_DECODE_PROMPT, _SPEC_DECODE_MAX_TOKENS)
                tok_s = bench["tok_s"]
                speedup = round((tok_s / baseline_tok_s - 1) * 100, 1) if baseline_tok_s and tok_s else None
                accept_rate = (
                    round(bench["draft_n_accepted"] / bench["draft_n"], 3)
                    if bench.get("draft_n") else None
                )
                results.append({
                    "draft": cand["model_id"], "label": cand["label"], "tok_s": tok_s,
                    "speedup_pct": speedup, "acceptance_rate": accept_rate, "gguf_path": cand["gguf_path"],
                })
                suffix = f" ({speedup:+.1f}% vs baseline, {accept_rate:.0%} accepted)" if speedup is not None and accept_rate is not None else ""
                log(f"  {cand['label']}: {tok_s} tok/s{suffix}")
            finally:
                unload_ft_serve()

        with_draft = [r for r in results if r["draft"]]
        fastest = max(with_draft, key=lambda r: r["tok_s"] or 0) if with_draft else None
        # "best" means "worth using" -- the fastest candidate tried, but only if it
        # actually beat doing nothing. Returning the fastest-of-the-losers here would
        # read as a recommendation when the real answer is "don't use a draft model
        # for this target" (draftbench's own finding: fast targets gain little to
        # nothing, exactly what a fast local test target like a 1.5B model shows).
        best = fastest if fastest and (fastest["speedup_pct"] or 0) > 0 else None
        with _spec_decode_jobs_lock:
            _spec_decode_jobs[job_id]["status"] = "done"
            _spec_decode_jobs[job_id]["results"] = results
            _spec_decode_jobs[job_id]["best"] = best
        if best:
            # Persisted the same way ft serve's CPU-thread sweep is (optimal_configs.json,
            # keyed by gpu name -> model_id) so this result feeds the same "found once,
            # applied automatically from then on" loop -- launch_llama_server picks this
            # up on its own the next time this model opens, and the search page can show
            # it inline instead of requiring a re-run every visit.
            entry = {
                "engine": "llama_cpp",
                "draft_model_id": best["draft"],
                "draft_gguf_path": best["gguf_path"],
                "draft_label": best["label"],
                "decode_tok_s": best["tok_s"],
                "speedup_pct": best["speedup_pct"],
                "acceptance_rate": best["acceptance_rate"],
                "found_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            all_configs = load_optimal_configs()
            all_configs.setdefault(gpu_name, {})[target_model_id] = entry
            OPTIMAL_CONFIGS_PATH.write_text(json.dumps(all_configs, indent=2) + "\n")
            push_result = _commit_and_push_optimal(target_model_id)
            log(f"Best: {best['label']} ({best['speedup_pct']:+.1f}%) -- {push_result}")
        else:
            log("No draft model beat the baseline on this hardware -- speculative decoding isn't worth it here.")
    except Exception as exc:  # noqa: BLE001 -- surfaced to the UI, not swallowed
        log(f"ERROR: {exc}")
        with _spec_decode_jobs_lock:
            _spec_decode_jobs[job_id]["status"] = "error"
            _spec_decode_jobs[job_id]["error"] = str(exc)
    finally:
        unload_ft_serve()


def start_spec_decode_sweep(target_model_id: str, target_gguf_path: str, candidates: list[dict]) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _spec_decode_jobs_lock:
        _spec_decode_jobs[job_id] = {"status": "running", "log": [], "results": None, "best": None}
    threading.Thread(
        target=_run_spec_decode_sweep, args=(job_id, target_model_id, target_gguf_path, candidates), daemon=True,
    ).start()
    return job_id


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

def main() -> None:
    _apply_vcvars_env()

    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn

    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/hardware")
    def api_hardware():
        return detect_hardware()

    @app.get("/api/recommendations")
    def api_recommendations():
        return {"models": recommend(detect_hardware())}

    @app.get("/api/verified")
    def api_verified():
        return {"models": load_verified_models()}

    @app.get("/api/benchmark/results")
    def api_benchmark_results():
        hw = detect_hardware()
        return {"gpu": hw.get("name"), "models": load_benchmark_results().get(hw.get("name") or "", {})}

    @app.post("/api/benchmark/start")
    def api_benchmark_start(req: BenchmarkRequest):
        job_id = start_benchmark(req.model_ids)
        return {"job_id": job_id}

    @app.get("/api/benchmark/report")
    def api_benchmark_report():
        return HTMLResponse(generate_benchmark_report(detect_hardware()))

    @app.get("/api/benchmark/{job_id}")
    def api_benchmark_status(job_id: str):
        with _bench_jobs_lock:
            job = _bench_jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "unknown job_id"}, status_code=404)
        return job

    @app.post("/api/offload_sweep/start")
    def api_offload_sweep_start(req: OffloadSweepRequest):
        job_id = start_offload_sweep(req.configs)
        return {"job_id": job_id}

    @app.get("/api/offload_sweep/{job_id}")
    def api_offload_sweep_status(job_id: str):
        with _offload_sweep_jobs_lock:
            job = _offload_sweep_jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "unknown job_id"}, status_code=404)
        return job

    @app.get("/api/moe_models")
    def api_moe_models():
        return {"models": moe_catalog_with_status(detect_hardware())}

    @app.post("/api/find_optimal/start")
    def api_find_optimal_start(req: FindOptimalRequest):
        job_id = start_find_optimal(req.model_id)
        return {"job_id": job_id}

    @app.get("/api/find_optimal/{job_id}")
    def api_find_optimal_status(job_id: str):
        with _find_optimal_jobs_lock:
            job = _find_optimal_jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "unknown job_id"}, status_code=404)
        return job

    @app.get("/api/cached")
    def api_cached():
        return {"models": get_cached_models(detect_hardware())}

    @app.get("/api/storage")
    def api_storage_get():
        settings = load_storage_settings()
        return {
            "cache_dir": settings.get("cache_dir"),
            "effective_dir": settings.get("cache_dir") or default_cache_dir(),
            "default_dir": default_cache_dir(),
            "known_cache_dirs": settings.get("known_cache_dirs", []),
        }

    @app.post("/api/storage")
    def api_storage_set(req: StorageRequest):
        # Strip accidental wrapping quotes -- a path copied from a terminal (where
        # quoting a path with spaces is normal) is a real WinError 123 otherwise,
        # since quote characters aren't legal in a Windows path at all.
        path = (req.cache_dir or "").strip().strip("'\"") or None
        if path:
            try:
                Path(path).expanduser().mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                return JSONResponse({"error": f"can't use that folder: {exc}"}, status_code=400)
        settings = set_active_cache_dir(path)
        return {
            "cache_dir": settings.get("cache_dir"),
            "effective_dir": settings.get("cache_dir") or default_cache_dir(),
            "default_dir": default_cache_dir(),
            "known_cache_dirs": settings.get("known_cache_dirs", []),
        }

    @app.post("/api/delete_model")
    def api_delete_model(req: DownloadRequest):  # same shape: just {model_id}
        deleted = delete_cached_model(req.model_id)
        if not deleted:
            return JSONResponse({"error": "model not found in local cache"}, status_code=404)
        return {"status": "deleted"}

    @app.get("/api/search")
    def api_search(q: str):
        try:
            return {"models": search_hub_models(q, detect_hardware())}
        except Exception as exc:  # noqa: BLE001 -- surfaced to the UI
            return JSONResponse({"error": str(exc)}, status_code=502)

    @app.post("/api/download")
    def api_download(req: DownloadRequest):
        job_id = start_download(req.model_id)
        return {"job_id": job_id}

    @app.get("/api/download/{job_id}")
    def api_download_status(job_id: str):
        with _jobs_lock:
            job = _jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "unknown job_id"}, status_code=404)
        return job

    @app.post("/api/download/{job_id}/cancel")
    def api_download_cancel(job_id: str):
        if not cancel_download(job_id):
            return JSONResponse({"error": "job not found or already finished"}, status_code=404)
        return {"status": "cancelling"}

    @app.get("/api/gguf_variants")
    def api_gguf_variants(model_id: str):
        try:
            variants = list_gguf_variants(model_id)
            return {"variants": variants, "recommended": recommend_gguf_variant(variants, detect_hardware())}
        except Exception as exc:  # noqa: BLE001 -- surfaced to the UI
            return JSONResponse({"error": str(exc)}, status_code=502)

    @app.post("/api/gguf_download")
    def api_gguf_download(req: GgufDownloadRequest):
        job_id = start_gguf_download(req.model_id, req.files)
        return {"job_id": job_id}

    @app.post("/api/gguf_launch")
    def api_gguf_launch(req: GgufLaunchRequest):
        if not llama_cpp_available():
            return JSONResponse({"error": "llama-server isn't installed/on PATH on this machine."}, status_code=400)
        launch_llama_server(req.model_id, req.gguf_path, req.draft_gguf_path)
        return {"status": "launching", "port": FT_SERVE_PORT}

    @app.post("/api/spec_decode/start")
    def api_spec_decode_start(req: SpecDecodeSweepRequest):
        if not llama_cpp_available():
            return JSONResponse({"error": "llama-server isn't installed/on PATH on this machine."}, status_code=400)
        job_id = start_spec_decode_sweep(
            req.target_model_id, req.target_gguf_path, [c.model_dump() for c in req.draft_candidates],
        )
        return {"job_id": job_id}

    @app.get("/api/spec_decode/{job_id}")
    def api_spec_decode_status(job_id: str):
        with _spec_decode_jobs_lock:
            job = _spec_decode_jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "unknown job_id"}, status_code=404)
        return job

    @app.post("/api/launch")
    def api_launch(req: LaunchRequest):
        launch_ft_serve(req.model_id, req.model_path)
        return {"status": "launching", "port": FT_SERVE_PORT}

    @app.get("/api/launch/status")
    def api_launch_status():
        with _serve_lock:
            return {
                "status": _serve_state["status"],
                "model_id": _serve_state["model_id"],
                "port": _serve_state["port"],
                "engine": _serve_state["engine"],
                "log_tail": _serve_state["log_tail"][-20:],
            }

    @app.post("/api/unload")
    def api_unload():
        was_running = unload_ft_serve()
        return {"status": "idle", "was_running": was_running}

    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="static")

    print(f"Launcher ready: http://127.0.0.1:{LAUNCHER_PORT}/")
    uvicorn.run(app, host="127.0.0.1", port=LAUNCHER_PORT)


if __name__ == "__main__":
    main()

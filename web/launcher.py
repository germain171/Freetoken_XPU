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

import glob
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from pydantic import BaseModel


class DownloadRequest(BaseModel):
    model_id: str


class LaunchRequest(BaseModel):
    model_id: str
    model_path: str

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent
LAUNCHER_PORT = 8900
FT_SERVE_PORT = 8811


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

def detect_hardware() -> dict:
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch not importable in this Python"}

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
        }
    return {"available": False, "reason": "no CUDA or XPU device found"}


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


def search_hub_models(query: str, hw: dict) -> list[dict]:
    """Text-generation models on the Hub matching ``query``. No known weight size (the
    Hub's list API doesn't report it), so these carry no fit badge -- only the curated
    catalog above gets a hardware-fit estimate; search results are launched as-is."""
    from huggingface_hub import HfApi

    api = HfApi()
    hits = api.list_models(search=query, pipeline_tag="text-generation", sort="downloads", direction=-1, limit=15)
    out = []
    for m in hits:
        out.append({
            "id": m.id,
            "label": m.id.split("/")[-1],
            "downloads": getattr(m, "downloads", None),
            "weights_gb": None,
            "note": None,
            "fit": "unknown",
            "recommended": False,
        })
    return out


def recommend(hw: dict) -> list[dict]:
    free_gb = hw.get("free_vram_gb", 0) if hw.get("available") else 0
    out = []
    for entry in MODEL_CATALOG:
        need = entry["weights_gb"]
        if need * 2.5 <= free_gb:
            fit = "comfortable"
        elif need * 1.3 <= free_gb:
            fit = "tight"
        else:
            fit = "too_large"
        out.append({**entry, "fit": fit})
    # first "comfortable" (or, failing that, first "tight") entry is the headline pick
    recommended_id = None
    for level in ("comfortable", "tight"):
        candidates = [e for e in out if e["fit"] == level]
        if candidates:
            recommended_id = max(candidates, key=lambda e: e["weights_gb"])["id"]
            break
    for e in out:
        e["recommended"] = e["id"] == recommended_id
    return out


# ---------------------------------------------------------------------------
# Download jobs
# ---------------------------------------------------------------------------
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _run_download(job_id: str, model_id: str) -> None:
    try:
        import huggingface_hub

        with _jobs_lock:
            _jobs[job_id]["status"] = "downloading"
        path = huggingface_hub.snapshot_download(model_id, ignore_patterns=["*.bin", "*.gguf", "*onnx*"])
        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["path"] = path
    except Exception as exc:  # noqa: BLE001 -- surfaced to the UI, not swallowed
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["error"] = str(exc)


def start_download(model_id: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _jobs_lock:
        _jobs[job_id] = {"status": "queued", "model_id": model_id}
    threading.Thread(target=_run_download, args=(job_id, model_id), daemon=True).start()
    return job_id


# ---------------------------------------------------------------------------
# ft serve process management
# ---------------------------------------------------------------------------
_serve_lock = threading.Lock()
_serve_state = {"status": "idle", "model_id": None, "port": FT_SERVE_PORT, "process": None, "log_tail": []}


def _tail_reader(proc: subprocess.Popen) -> None:
    for line in proc.stdout:  # type: ignore[union-attr]
        text = line.decode("utf-8", errors="replace").rstrip()
        with _serve_lock:
            _serve_state["log_tail"].append(text)
            _serve_state["log_tail"] = _serve_state["log_tail"][-200:]
            if "API server is ready to serve" in text:
                _serve_state["status"] = "ready"
            if "Traceback" in text or "ERROR" in text:
                _serve_state["status"] = "error"


def launch_ft_serve(model_id: str, model_path: str) -> None:
    with _serve_lock:
        old = _serve_state.get("process")
        if old is not None and old.poll() is None:
            old.terminate()
            try:
                old.wait(timeout=10)
            except subprocess.TimeoutExpired:
                old.kill()
        _serve_state["status"] = "loading"
        _serve_state["model_id"] = model_id
        _serve_state["log_tail"] = []

        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "python")
        proc = subprocess.Popen(
            [sys.executable, "-m", "freetoken.cli", "serve",
             "--model-path", model_path,
             "--cuda-graph-max-bs", "0",
             "--cors-origins", "*",
             "--port", str(FT_SERVE_PORT)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        _serve_state["process"] = proc
    threading.Thread(target=_tail_reader, args=(proc,), daemon=True).start()


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

def main() -> None:
    _apply_vcvars_env()

    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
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
                "log_tail": _serve_state["log_tail"][-20:],
            }

    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="static")

    print(f"Launcher ready: http://127.0.0.1:{LAUNCHER_PORT}/")
    uvicorn.run(app, host="127.0.0.1", port=LAUNCHER_PORT)


if __name__ == "__main__":
    main()

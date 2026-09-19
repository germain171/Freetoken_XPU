# web/

Three pages, one shared backend (`launcher.py`), linked by a nav bar on each:

- **`benchmark.html`** — detect hardware, run the real-workload throughput benchmark,
  the CPU-offload sweep, and "Find optimal settings" per MoE model
  (docs/intel-port/README.md, Milestones 6-9). Measurement only, no launching.
- **`search.html`** — the recommended-models catalog (filterable by fit), Hugging Face
  search, the MoE model list, and the actual download/launch flow. `index.html`
  redirects here. A search result whose repo is GGUF-only gets a "Choose a quant"
  picker instead of a single download button, and is served by `llama-server`
  (installed separately, docs/intel-port/README.md Milestone 14) rather than
  `ft serve` -- `launcher.py` runs exactly one of the two at a time, whichever
  the currently-open model needs, and tears the other down first.
- **`chat.html`** — a self-contained chat UI (no build step, no dependencies) that talks
  directly to `ft serve`'s OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`,
  streaming). Built as the first GUI front end for this Intel-port fork; see
  `docs/intel-port/README.md`'s Milestone 4/5 for the server-side fixes that make
  `ft serve` work on Windows at all.

`common.js` holds the hardware-card and running-banner logic shared between
`benchmark.html` and `search.html` (both use the same element ids for that markup).
`chat.html`'s layout is different enough that it keeps its own inline script.

## Run it

The normal path is `web/launcher.py` (see the repo root's `GETTING_STARTED.md`) --
it serves all three pages, detects hardware, runs benchmarks, and manages the actual
`ft serve` process for you. The rest of this section is for running `chat.html` standalone
against a `ft serve` you started yourself.

## Run it

1. Start `ft serve` with a real (non-dummy-weight) checkpoint, Triton path, CORS open
   to the page's own origin:

   ```bash
   ft serve --model-path <path-to-model> --cuda-graph-max-bs 0 --cors-origins "*"
   ```

2. Serve this file over HTTP (opening it as a bare `file://` page works in most
   browsers too, but a real origin is more representative and avoids browser-specific
   `file://` fetch quirks):

   ```bash
   python -m http.server 8910 --directory web
   ```

3. Open `http://127.0.0.1:8910/chat.html`. It auto-detects the server at
   `http://127.0.0.1:8811` (ft serve's default); use the "Server settings" link in the
   composer bar to point it elsewhere (saved in `localStorage`).

Nothing here is Intel/XPU-specific -- it's a plain OpenAI-compatible client and works
against `ft serve` on any backend. The point of building it here was to have a real,
usable way to talk to a model actually running on this port, not just curl/benchmarks.

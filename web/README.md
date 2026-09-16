# web/

`chat.html` — a self-contained chat UI (no build step, no dependencies) that talks
directly to `ft serve`'s OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`,
streaming). Built as the first GUI front end for this Intel-port fork; see
`docs/intel-port/README.md`'s Milestone 4/5 for the server-side fixes that make
`ft serve` work on Windows at all.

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

"""
Hugging Face Space entry point (Gradio SDK).

Runs the normal Vaani AI FastAPI backend (main.py) inside the Gradio server
that Hugging Face starts, so the Vercel website can call /api/... and
/files/... on this Space.

ZeroGPU (if that hardware is selected) needs `spaces` imported first and at
least one @spaces.GPU function used by the Gradio page, so a tiny one is
included. On CPU hardware it does nothing.
"""
try:
    import spaces
except ImportError:  # CPU hardware without the spaces package
    spaces = None

import gradio as gr

from main import app as api


def _gpu_check():
    return "Vaani AI backend is running. API health check: /api/health"


if spaces is not None:
    _gpu_check = spaces.GPU(_gpu_check)

with gr.Blocks(title="Vaani AI backend") as demo:
    gr.Markdown(
        "# Vaani AI backend\n"
        "This Space serves the API for the Vaani AI website. "
        "Health check: [/api/health](/api/health)"
    )
    status = gr.Textbox(label="Status", interactive=False)
    gr.Button("Check").click(_gpu_check, None, status)

# Start Gradio's own server (port 7860), then add the Vaani API routes to it.
demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    prevent_thread_lock=True,
)

added = []
for route in api.router.routes:
    path = getattr(route, "path", "")
    if path.startswith("/api") or path.startswith("/files"):
        demo.app.router.routes.insert(0, route)
        added.append(path)

print("VAANI: routes added ->", added, flush=True)
print(
    "VAANI: first routes now ->",
    [getattr(r, "path", "?") for r in demo.app.router.routes[:8]],
    flush=True,
)

demo.block_thread()

"""MeowCare AI - Application Launcher."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

def launch(api_key=None, share=False, auth=None):

    api_key = api_key or os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("Please provide GROQ_API_KEY.")

    import adaptive_agent

    adaptive_agent.initialize_agent(
        project_root=ROOT,
        api_key=api_key,
        device="auto",
        initialize_rag=True,
        verbose=True
    )

    from application import create_app

    app = create_app()

    app.launch(
        share=share,
        auth=auth,
        debug=False,
        show_error=False,
        prevent_thread_lock=True
    )

    return app

if __name__ == "__main__":
    app = launch()
    app.block_thread()

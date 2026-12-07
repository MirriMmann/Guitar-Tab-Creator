import os
from pathlib import Path

from .runtime import configure_logging, configure_threads

configure_threads()

if __name__ == "__main__":
    import uvicorn

    from .api import create_app

    port = int(os.environ.get("TAB_REFINER_PORT", "8765"))
    os.environ["TAB_REFINER_ORIGIN"] = f"http://127.0.0.1:{port}"
    from .gp import ROOT

    data = Path(os.environ.get("TAB_REFINER_DATA", ROOT / ".local/projects"))
    configure_logging(data)
    app = create_app(data)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, log_config=None)
    )
    app.state.shutdown = lambda: setattr(server, "should_exit", True)
    server.run()

import os
import sys
from contextlib import suppress
from pathlib import Path

from .runtime import configure_logging, configure_threads
from .session import browser_url, clear_session, publish_session, read_session

configure_threads()

if __name__ == "__main__":
    port = int(os.environ.get("TAB_REFINER_PORT", "8765"))
    origin = os.environ["TAB_REFINER_ORIGIN"] = f"http://127.0.0.1:{port}"
    from .gp import ROOT

    data = Path(os.environ.get("TAB_REFINER_DATA", ROOT / ".local/projects")).resolve()
    if sys.argv[1:] == ["--browser-url"]:
        saved = read_session(data)
        try:
            if not saved or saved["url"] != origin:
                raise ValueError("Не найден запущенный экземпляр для этой библиотеки")
            print(browser_url(origin, saved["token"]))
        except (OSError, ValueError) as error:
            sys.exit(f"Не удалось открыть рабочее место: {error}")
        sys.exit(0)

    import uvicorn

    from .api import create_app

    configure_logging(data)
    app = create_app(data)

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if not self.started:
                return
            try:
                publish_session(data, origin, app.state.token)
            except OSError:
                if sys.stdout is None:
                    raise
                # A locked profile must not prevent a console-only launch.
                print("Не удалось сохранить данные повторного входа. Используйте ссылку ниже.", flush=True)
            if sys.stdout is not None and not os.environ.get("TAB_REFINER_SESSION"):
                ticket = app.state.issue_browser_ticket()
                print(f"Откройте рабочее место в течение 2 минут: {origin}/#session={ticket}", flush=True)

    server = LocalServer(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, proxy_headers=False, access_log=False, log_config=None
        )
    )
    app.state.shutdown = lambda: setattr(server, "should_exit", True)
    try:
        server.run()
    finally:
        if server.started:
            with suppress(OSError):
                clear_session(data, origin, app.state.token)

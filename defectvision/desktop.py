"""The Windows app: the web page in a window of its own, with the server running inside."""
from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser

from . import __version__, config


def _log_to_file():
    """A windowed program has nowhere to print, and libraries that try would crash."""
    if sys.stdout is None or sys.stderr is None:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        log = open(config.DATA_DIR / "log.txt", "w", encoding="utf-8", buffering=1)
        sys.stdout, sys.stderr = sys.stdout or log, sys.stderr or log


def _message(text: str):
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, "DefectVision", 0x40)


def start_server(port: int = 0):
    """Run the server on a free port. Returns it with its address once it answers."""
    import uvicorn
    from .server import app
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        if server.should_exit:
            raise RuntimeError("The server stopped while starting.")
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"


def main():
    _log_to_file()
    server, url = start_server(int(os.environ.get("DEFECTVISION_PORT", 0)))
    print(f"DefectVision {__version__} at {url}")
    try:
        import webview
        from webview.platforms import winforms
        modern = winforms.renderer == "edgechromium"
    except Exception as e:
        print("No window:", e)
        modern = False
    if modern:
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.create_window("DefectVision", url, width=1360, height=860, min_size=(420, 560))
        webview.start()
    else:  # older Windows 10 without the WebView2 runtime
        webbrowser.open(url)
        _message(f"DefectVision is open in your browser at {url}\n\nClick OK to stop it.")
    server.should_exit = True


if __name__ == "__main__":
    main()

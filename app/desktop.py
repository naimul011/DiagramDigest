"""Desktop launcher (the packaged DiagramDigest.exe starts here).

Starts the local web server on the first free port from 8000 and opens the browser.
If no OpenRouter API key is set, the web page asks for it first and saves it to .env
next to the executable.
"""
import socket
import sys
import threading
import webbrowser

from . import config


def _free_port(start=8000):
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port in 8000-8049")


def main():
    import uvicorn
    from .server import app

    port = _free_port()
    url = f"http://127.0.0.1:{port}/"
    print(f"\nDiagramDigest running at {url}  (close this window to stop)", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()

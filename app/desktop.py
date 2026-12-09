"""Desktop launcher (the packaged DiagramDigest.exe starts here).

Starts the local web server on the first free port from 8000 and opens the browser.
On first run it asks for an OpenRouter API key and saves it to .env next to the executable.
"""
import getpass
import socket
import sys
import threading
import webbrowser

from . import config


def _ensure_key():
    if config.OPENROUTER_API_KEY or "--no-prompt" in sys.argv or not (sys.stdin and sys.stdin.isatty()):
        return
    print("DiagramDigest needs an OpenRouter API key for its vision/LLM agents.")
    print("Get one at https://openrouter.ai/keys - it is saved to", config.HOME / ".env")
    key = getpass.getpass("OpenRouter API key (input hidden, Enter to skip): ").strip()
    if not key:
        print("No key given: the interface will open, but analyses will fail until a key is set.")
        return
    env = config.HOME / ".env"
    lines = [l for l in (env.read_text(encoding="utf-8").splitlines() if env.exists() else [])
             if not l.startswith("OPENROUTER_API_KEY=")]
    env.write_text("\n".join(lines + [f"OPENROUTER_API_KEY={key}"]) + "\n", encoding="utf-8")
    config.OPENROUTER_API_KEY = key


def _free_port(start=8000):
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port in 8000-8049")


def main():
    _ensure_key()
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

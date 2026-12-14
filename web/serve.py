"""One-command launcher for the APEX-1 console.

    python web/serve.py [--port 8000] [--no-open]

Regenerates web/data.js from the repo's reports, serves web/ on localhost and opens
the browser. Standard library only.
"""
import argparse
import functools
import http.server
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    subprocess.run([sys.executable, str(HERE / "build_data.py")], check=True)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(HERE))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as srv:
        url = f"http://127.0.0.1:{args.port}/index.html"
        print(f"APEX-1 console: {url}   (Ctrl+C to stop)")
        if not args.no_open:
            threading.Timer(0.6, webbrowser.open, args=(url,)).start()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")


if __name__ == "__main__":
    main()

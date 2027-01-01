"""
serve_game.py - One-command local web launcher for 天元智弈.
Binds IPv4 127.0.0.1, prints a clickable URL (Ctrl+Click in Windows Terminal),
and opens the default browser automatically. Pure browser JS engine (no C++ needed).
"""
import os
import socket
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


class GameHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()


def pick_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    preferred = 8088
    no_browser = "--no-browser" in sys.argv
    for i, arg in enumerate(sys.argv):
        if arg == "--port" and i + 1 < len(sys.argv):
            preferred = int(sys.argv[i + 1])

    port = pick_port(preferred)
    url = f"http://127.0.0.1:{port}/index.html"
    server = ThreadingHTTPServer(("127.0.0.1", port), GameHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print("=" * 62)
    print("  天元智弈 · 本地网页版已启动（纯浏览器 JS 引擎）")
    print(f"  地址: {url}")
    print("  可直接 Ctrl+左键 点击上面的地址，或等待浏览器自动打开")
    print("  关闭此窗口（或 Ctrl+C）即可停止本地服务")
    print("=" * 62)
    sys.stdout.flush()

    if not no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        while True:
            threading.Event().wait(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()

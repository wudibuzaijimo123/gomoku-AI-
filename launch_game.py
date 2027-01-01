"""
launch_game.py - Standalone Local Desktop App + Native C++17 16-Thread Pro Engine Server
Serves the playable Gomoku AI game AND bridges /api/search directly to gomoku_pro_engine.exe
(4,000+ neural CNN evals + 58,000+ UCB sims + 13-ply VCT / 24-ply VCF + RIF forbidden moves in ~1.3s!).
Falls back cleanly to pure-JS browser Web Worker if the C++ binary is absent.
"""
import os
import sys
import json
import time
import socket
import shutil
import threading
import subprocess
import webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CPP_EXE = os.path.join(ROOT_DIR, "training", "gomoku_pro_engine.exe")
MODEL_BIN = os.path.join(ROOT_DIR, "models", "gomoku_az_v1.bin")


class NativeEngineBridge:
    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()
        self.ready = False
        self.params = 0
        self.threads = 0
        self.model_mtime = 0.0
        self._start()

    def _start(self):
        if not (os.path.exists(CPP_EXE) and os.path.exists(MODEL_BIN)):
            return
        try:
            self.proc = subprocess.Popen(
                [CPP_EXE, "serve", MODEL_BIN],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            line = self.proc.stdout.readline()
            info = json.loads(line)
            self.ready = bool(info.get("ready"))
            self.params = int(info.get("params", 0))
            self.threads = int(info.get("threads", 1))
            self.model_mtime = os.path.getmtime(MODEL_BIN)
            print(f"  [C++ 引擎] 已就绪: {self.params:,} 参 | {self.threads} 线程 OpenMP AVX2+FMA")
        except Exception as e:
            print(f"  [C++ 引擎] 启动失败，将自动回退浏览器 JS 引擎: {e}")
            self.ready = False

    def _maybe_reload(self):
        if not self.ready or not os.path.exists(MODEL_BIN):
            return
        mt = os.path.getmtime(MODEL_BIN)
        if mt > self.model_mtime + 0.5:
            try:
                self.proc.stdin.write(f"RELOAD {MODEL_BIN}\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
                info = json.loads(line)
                if info.get("reloaded"):
                    self.params = int(info.get("params", self.params))
                    self.model_mtime = mt
                    print(f"  [C++ 引擎] 已热更新权重: {self.params:,} 参")
            except Exception:
                pass

    def search(self, board, player, last_move, difficulty, renju_mode, time_ms):
        with self.lock:
            if not self.ready or self.proc is None or self.proc.poll() is not None:
                return None
            self._maybe_reload()
            bstr = "".join(str(int(x)) for x in board[:225])
            cmd = f"SEARCH {int(player)} {int(last_move)} {difficulty} {1 if renju_mode else 0} {int(time_ms)} {bstr}\n"
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            out = self.proc.stdout.readline()
            return json.loads(out) if out else None

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass


ENGINE = NativeEngineBridge()


class ProGameHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def log_message(self, format, *args):
        pass

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.split("?")[0] == "/api/status":
            self._send_json({
                "native": ENGINE.ready,
                "params": ENGINE.params,
                "threads": ENGINE.threads,
            })
            return
        super().do_GET()

    def do_POST(self):
        if self.path.split("?")[0] == "/api/search":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                res = ENGINE.search(
                    body["board"],
                    body.get("player", 1),
                    body.get("lastMove", -1),
                    body.get("difficulty", "hard"),
                    bool(body.get("renjuMode", True)),
                    int(body.get("timeMs", 2000)),
                )
                if res is None:
                    self._send_json({"error": "Native engine unavailable"}, status=503)
                else:
                    self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return
        self.send_error(404)


def find_free_port(preferred=18555):
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 18556


def find_app_browser():
    for p in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ):
        if os.path.exists(p):
            return p
    for cmd in ("msedge", "chrome"):
        found = shutil.which(cmd)
        if found:
            return found
    return None


def main():
    no_open = "--no-browser" in sys.argv
    port = find_free_port(18555)
    url = f"http://127.0.0.1:{port}/index.html"
    server = ThreadingHTTPServer(("127.0.0.1", port), ProGameHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    print("============================================================")
    print("  天元智弈 · AlphaZero UCB 宗师级五子棋 AI 桌面版已启动")
    print(f"  本地地址: {url}")
    print(f"  推理模式: {'C++17 16线程原生宗师引擎 + 浏览器双模' if ENGINE.ready else '浏览器纯 JS Web Worker'}")
    print("  关闭此窗口即可退出本地服务")
    print("============================================================")

    if not no_open:
        browser = find_app_browser()
        opened = False
        if browser:
            try:
                # Do not wait on this process: if Edge/Chrome is already running, the new
                # launcher process hands the URL to the existing browser and exits at once.
                # Waiting here would shut the server down before the page even loads.
                subprocess.Popen([browser, f"--app={url}", "--window-size=1260,860"])
                opened = True
            except Exception:
                opened = False
        if not opened:
            try:
                webbrowser.open(url)
            except Exception:
                pass

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.close()
        server.shutdown()


if __name__ == "__main__":
    main()

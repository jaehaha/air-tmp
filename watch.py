#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """학습이 진행되는 모습을 브라우저에 실시간 그래프로 보여줍니다.

    ./watch.py models/grasp_wrist        http://127.0.0.1:8766

./train.py를 실행하면 자동으로 켜집니다. 끝난 학습의 기록을 다시 볼 때는 따로 실행하세요."""
import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT, PAGE = 8766, Path(__file__).resolve().with_name("watch.html")


def read(folder):
    """log.jsonl 전체. 쓰는 중이라 덜 써진 마지막 줄은 건너뜀."""
    f, rows = Path(folder) / "log.jsonl", []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return {"name": Path(folder).resolve().name, "rows": rows, "age": time.time() - f.stat().st_mtime if f.exists() else None}


def server(folder, port=PORT):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = self.path.startswith("/data")
            body = json.dumps(read(folder)).encode() if data else PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if data else "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def start(folder, port=PORT):
    """train.py에서 부름: 뒤에서 화면을 켬. 포트를 이미 쓰고 있으면 그냥 넘어감."""
    try:
        s = server(folder, port)
    except OSError:
        print(f"[참고] 포트 {port}를 이미 쓰고 있어 그래프 화면을 새로 켜지 않았어요", flush=True)
        return
    threading.Thread(target=s.serve_forever, daemon=True).start()
    print(f"실시간 그래프: http://127.0.0.1:{port}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-open", action="store_true", help="브라우저를 자동으로 열지 않음")
    a = ap.parse_args()
    s = server(a.folder, a.port)
    print(f"실시간 그래프: http://127.0.0.1:{a.port}   (Ctrl-C = 끝)", flush=True)
    if not a.no_open:
        webbrowser.open(f"http://127.0.0.1:{a.port}")
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass

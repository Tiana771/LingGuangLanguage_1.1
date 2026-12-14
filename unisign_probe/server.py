from __future__ import annotations

import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from unisign_runtime import get_runtime, inspect_configuration


ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = int(os.environ.get("UNISIGN_PROBE_PORT", "8765"))
MAX_UPLOAD_BYTES = 120 * 1024 * 1024


class ProbeHandler(BaseHTTPRequestHandler):
    server_version = "UniSignProbe/1.0"

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/health":
            self.send_json(200, inspect_configuration())
            return
        if route != "/":
            self.send_json(404, {"error": "not found"})
            return

        body = (ROOT / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/translate":
            self.send_json(404, {"error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(411, {"error": "missing content length"})
            return
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self.send_json(413, {"error": "video must be under 120 MB"})
            return

        content_type = self.headers.get("Content-Type", "video/webm").lower()
        suffix = ".mp4" if "mp4" in content_type else ".webm"
        temp_path = None
        try:
            payload = self.rfile.read(length)
            if len(payload) != length:
                self.send_json(400, {"error": "incomplete video upload"})
                return
            with tempfile.NamedTemporaryFile(prefix="unisign-", suffix=suffix, delete=False) as temp_file:
                temp_path = Path(temp_file.name)
                temp_file.write(payload)

            result = get_runtime().translate(temp_path)
            self.send_json(200, result)
        except Exception as error:
            self.send_json(500, {"error": str(error)})
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def log_message(self, format: str, *args) -> None:
        print("[probe] " + (format % args))


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), ProbeHandler)
    server.daemon_threads = True
    print("Uni-Sign local probe at http://127.0.0.1:" + str(PORT))
    print("Only this computer can connect to the probe server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()



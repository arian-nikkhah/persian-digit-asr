#!/usr/bin/env python3
"""
ASR.AI Interactive Web Simulator — Local Zero-Dependency Launcher.

Serves the Interactive Simulation directory via Python's built-in http.server
with proper ES Module / JSON / WAV MIME types, no-cache headers for smooth
local updates, automatic free-port selection (default 8765), and automatic
browser launch.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import mimetypes
import socket
import socketserver
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class SimulatorRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Static file handler with strict MIME types and no-cache dev headers."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".htm": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".ico": "image/x-icon",
        ".woff2": "font/woff2",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def guess_type(self, path: str) -> str:
        ext = Path(urllib.parse.urlsplit(path).path).suffix.lower()
        if ext in self.extensions_map:
            return self.extensions_map[ext]
        guessed, _ = mimetypes.guess_type(path)
        return guessed or "application/octet-stream"

    def log_message(self, format: str, *args: object) -> None:
        # Concise, clean server log
        sys.stdout.write(f"[HTTP] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()


def find_free_port(host: str, preferred_port: int, max_attempts: int = 50) -> int:
    """Return preferred_port if free, otherwise scan upward for an available port."""
    for port in range(preferred_port, preferred_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    # Fallback: OS-assigned ephemeral port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def open_browser_delayed(url: str, delay_sec: float = 0.6) -> None:
    def _open() -> None:
        time.sleep(delay_sec)
        try:
            webbrowser.open(url, new=2)
        except Exception as exc:
            print(f"[INFO] Could not auto-open browser ({exc}). Open manually: {url}")

    threading.Thread(target=_open, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the ASR.AI Interactive Web Simulator locally."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind address (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Preferred port (default: {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args()

    port = find_free_port(args.host, args.port)
    handler = functools.partial(SimulatorRequestHandler, directory=str(ROOT_DIR))

    try:
        server = ThreadingHTTPServer((args.host, port), handler)
    except OSError as exc:
        print(f"[ERROR] Failed to start server on {args.host}:{port}: {exc}", file=sys.stderr)
        return 1

    url = f"http://{args.host}:{port}/index.html"
    print("=" * 64)
    print("  ASR.AI — Persian Digit Speech Recognition Simulator")
    print("=" * 64)
    print(f"  Serving : {ROOT_DIR}")
    print(f"  URL     : {url}")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 64)

    if not args.no_browser:
        open_browser_delayed(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down simulator server...")
    finally:
        server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

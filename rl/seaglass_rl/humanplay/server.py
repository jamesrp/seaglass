"""The local web server: the page, the long-polled state, the human's commands and the exports.

    GET  /                the page (`play.html`)
    GET  /api/state?since=V   the snapshot once its version is above V (a long poll, 20 s)
    POST /api/act {"id", "version"}   take an action; answers with the next snapshot
    POST /api/next        start the next game (after a game is over)
    POST /api/quit        save what exists and stop
    GET  /files/NAME      a file of the output directory (the exports), nothing else

Standard library only. The handlers read the `Session`'s snapshot and queue commands; they never
touch a `LobbyGame`.
"""

from __future__ import annotations

import json
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .session import LONG_POLL, Session

PAGE = Path(__file__).with_name("play.html")
TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json", ".pb": "application/octet-stream"}
MAX_BODY = 64 * 1024
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], session: Session, out_dir: str | Path, page: str | Path | None = None) -> None:
        super().__init__(address, Handler)
        self.session = session
        self.out_dir = Path(out_dir).resolve()
        self.page = Path(page) if page else PAGE

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/"


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    # -- Replies ----------------------------------------------------------------------------------

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, code: int = 200) -> None:
        self._send(code, json.dumps(data).encode(), "application/json")

    def _error(self, code: int, text: str) -> None:
        self._json({"error": text}, code)

    # -- Routes -----------------------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._page()
        if url.path == "/api/state":
            query = parse_qs(url.query)
            try:
                since = int(query.get("since", ["-1"])[0])
            except ValueError:
                return self._error(400, "since is a number")
            return self._json(self.server.session.wait_for(since, LONG_POLL))
        if url.path.startswith("/files/"):
            return self._file(url.path[len("/files/") :])
        self._error(404, "not found")

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if not self._same_origin():
            return self._error(403, "cross-origin request")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= MAX_BODY:
                return self._error(413, "body too large")
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("not an object")
        except ValueError:
            return self._error(400, "the body is a JSON object")
        session = self.server.session
        if url.path == "/api/act":
            version = body.get("version")
            ok, why = session.submit(body.get("id"), version)
            if not ok:
                return self._json({**session.current(), "message": why}, 409)
            return self._json(session.wait_for(version, LONG_POLL))
        if url.path == "/api/next":
            version = session.current()["version"]
            ok, why = session.request("next")
            if not ok:
                return self._json({**session.current(), "message": why}, 409)
            return self._json(session.wait_for(version, LONG_POLL))
        if url.path == "/api/quit":
            session.request("quit")
            return self._json({"ok": True})
        self._error(404, "not found")

    def _same_origin(self) -> bool:
        """Refuse a POST from a page of another site (the request's Origin must be this server)."""
        origin = self.headers.get("Origin")
        return origin is None or urlparse(origin).netloc == self.headers.get("Host")

    def _page(self) -> None:
        try:
            body = self.server.page.read_bytes()
        except OSError:
            return self._send(404, f"{self.server.page} is missing".encode(), "text/plain; charset=utf-8")
        self._send(200, body, TYPES[".html"])

    def _file(self, raw: str) -> None:
        """A file directly inside the output directory, by a plain name."""
        name = unquote(raw)
        if not SAFE_NAME.match(name) or ".." in name:
            return self._error(HTTPStatus.FORBIDDEN, "not a file name")
        path = (self.server.out_dir / name).resolve()
        if path.parent != self.server.out_dir or not path.is_file():
            return self._error(404, "no such file")
        self._send(200, path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"))


def serve(server: Server) -> threading.Thread:
    """Run `server` in a daemon thread."""
    thread = threading.Thread(target=server.serve_forever, name="humanplay-http", daemon=True)
    thread.start()
    return thread

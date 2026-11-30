#!/usr/bin/env python3
"""Serve one review page and only its referenced media on 127.0.0.1."""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAGE = ROOT / "artifacts/event-acceptance-20261126/review-current-ready/review.html"


def prepare(page_path: Path, port: int) -> tuple[bytes, dict[str, Path]]:
    page_path = page_path.resolve()
    if not page_path.is_relative_to(ROOT) or not page_path.is_file():
        raise ValueError("Review page must be an existing project file")
    html = page_path.read_text(encoding="utf-8")
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    if match is None:
        raise ValueError("Review data block missing")
    payload = json.loads(match.group(1))
    assets: dict[str, Path] = {}
    uris: set[str] = set()
    for row in payload["rows"]:
        uris.add(row["video_url"])
        for member in row["members"]:
            uris.update(view["url"] for view in member["views"])
    for index, uri in enumerate(sorted(uris)):
        parsed = urlparse(uri)
        if parsed.scheme != "file" or parsed.netloc:
            raise ValueError(f"Unexpected media URI: {uri}")
        path = Path(url2pathname(unquote(parsed.path))).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Media unavailable: {path}")
        route = f"/media/{index}"
        assets[route] = path
        html = html.replace(uri, f"http://127.0.0.1:{port}{route}")
    if "file:///" in html:
        raise ValueError("Untranslated file URI remains")
    # A video deep link can select a row outside the default formal scoring scope.
    html = html.replace(
        "</html>",
        """<script>
const requestedVideo = new URLSearchParams(location.search).get('video');
if (requestedVideo && /^\\d+$/.test(requestedVideo)) {
  const scope = document.querySelector('#scope');
  const pick = document.querySelector('#pick');
  if (scope && pick) {
    scope.value = 'all';
    scope.dispatchEvent(new Event('change'));
    const option = [...pick.options].find(item =>
      item.textContent.startsWith(`视频${requestedVideo} ·`));
    if (option) {
      pick.value = option.value;
      pick.dispatchEvent(new Event('change'));
    }
  }
}
</script></html>""",
    )
    return html.encode("utf-8"), assets


def make_handler(page: bytes, assets: dict[str, Path]) -> type[BaseHTTPRequestHandler]:
    class ReviewHandler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self._respond(head_only=True)

        def do_GET(self) -> None:
            self._respond(head_only=False)

        def _respond(self, *, head_only: bool) -> None:
            route = urlparse(self.path).path
            if route in ("/", "/review"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head_only:
                    self.wfile.write(page)
                return
            path = assets.get(route)
            if path is None:
                self.send_error(404)
                return
            size = path.stat().st_size
            first, last = 0, size - 1
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header.strip())
                if match is None:
                    self.send_error(416)
                    return
                first = int(match.group(1))
                last = int(match.group(2)) if match.group(2) else size - 1
                if first >= size or last < first or last >= size:
                    self.send_error(416)
                    return
            length = last - first + 1
            self.send_response(206 if range_header else 200)
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            if range_header:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            if head_only:
                return
            with path.open("rb") as stream:
                stream.seek(first)
                remaining = length
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                        # Browsers routinely cancel a range request while seeking video.
                        return
                    remaining -= len(chunk)

    return ReviewHandler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=DEFAULT_PAGE)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        raise ValueError("Port out of range")
    page, assets = prepare(args.page, args.port)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(page, assets))
    print(f"http://127.0.0.1:{args.port}/review ({len(assets)} media files)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

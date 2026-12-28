"""Fetch a random cute cat gif from Cataas, and cache it on disk.

Pure standard library with no Hermes imports, so the tests load this file directly. The only
I/O path is the injected ``http`` callable: this module never opens a socket itself, never
follows a redirect, and only accepts a body that really starts with the GIF magic bytes.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_URL = "https://cataas.com/cat/gif?width=200&height=200"
MAX_BYTES = 8 * 1024 * 1024  # refuse anything larger than this
DEFAULT_REFRESH_SECONDS = 600  # refetch when the cached cat is older than this
RETRY_SECONDS = 60  # do not retry a failed fetch more often than this

_GIF_MAGIC = (b"GIF87a", b"GIF89a")
_HTTPS = "https://"


def safe_url(url: object) -> str:
    """The configured URL when it is an https URL, else "" (no remote cat).

    Only the first line is kept, and surrounding whitespace and quotes are stripped, so a
    padded or multi-line config value cannot smuggle text into the request or the reply.
    """
    if not isinstance(url, str):
        return ""
    text = url.strip()
    if not text:
        return ""
    first = text.splitlines()[0].strip().strip("\"'").strip()
    if not first.lower().startswith(_HTTPS):
        return ""
    authority = first[len(_HTTPS):].split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if not authority or any(ch.isspace() for ch in authority):
        return ""
    return first


def is_gif(data: object) -> bool:
    """True only for a GIF87a/GIF89a body with something after the six-byte magic."""
    if not isinstance(data, (bytes, bytearray)):
        return False
    return len(data) > 6 and bytes(data[:6]) in _GIF_MAGIC


def fetch(http, url: str, *, timeout: float = 10.0, max_bytes: int = MAX_BYTES) -> bytes:
    """One GET through the injected ``http`` callable; the verified gif bytes or ValueError.

    ``http`` is called like ``services.http.request``: ``http("GET", url, timeout=timeout)``
    and returns an object with ``.status``, ``.headers`` and ``.body``. A redirect (or any
    other non-200) is a failed fetch, never something we follow.
    """
    response = http("GET", url, timeout=timeout)
    status = getattr(response, "status", None)
    if status != 200:
        raise ValueError(f"cat fetch failed: status {status!r}")
    body = getattr(response, "body", b"")
    if not isinstance(body, (bytes, bytearray)):
        # ValueError on purpose: the caller treats every failed fetch as one kind of failure.
        raise ValueError("cat fetch failed: body is not bytes")  # noqa: TRY004
    body = bytes(body)
    if len(body) > max_bytes:
        raise ValueError(f"cat fetch failed: {len(body)} bytes over the {max_bytes} cap")
    if not is_gif(body):
        raise ValueError("cat fetch failed: body is not a gif")
    return body


def cat_path(directory: Path) -> Path:
    """Where the cached cat lives: ``directory / "cat-200.gif"``."""
    return Path(directory) / "cat-200.gif"


def fresh(path: Path, refresh_seconds: float, now: float) -> bool:
    """True when ``path`` is a file whose mtime is no older than ``refresh_seconds`` before now."""
    try:
        if not path.is_file():
            return False
        age = now - path.stat().st_mtime
    except OSError:
        return False
    return age <= refresh_seconds


def write_atomic(path: Path, data: bytes) -> Path:
    """Write ``data`` to a sibling ``.tmp`` file and swap it in, so a reader never sees half a gif."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except Exception:  # remove the partial file, then let the caller see the reason
        tmp.unlink(missing_ok=True)
        raise
    return path

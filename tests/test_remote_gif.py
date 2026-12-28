"""Tests for remote.py. Run directly: python tests/test_remote_gif.py (pytest runs it too).

remote.py is pure stdlib, so it loads on its own; the rest of the suite follows the project's
plain-script style and is also collectable by pytest.

The fake http callable stands in for ``services.http.request``: it records each call and
returns a small object with .status, .headers and .body, exactly the shape fetch() reads.
"""

import importlib.util
import os
import shutil
import sys as _sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

_PKG = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("cat_scribe_remote", _PKG / "remote.py")
remote = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(remote)

URL = "https://cataas.com/cat/gif?width=420&height=420"
GIF89 = b"GIF89a" + b"\x00" * 32
GIF87 = b"GIF87a" + b"\x00" * 32


class _Http:
    """A fake services.http.request: records (method, url, kwargs), returns a canned response."""

    def __init__(self, status=200, body=GIF89, headers=None, boom=False):
        self.status = status
        self.body = body
        self.headers = dict(headers or {"Content-Type": "image/gif"})
        self.boom = boom
        self.calls = []

    def __call__(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        if self.boom:
            raise RuntimeError("connection refused")
        return SimpleNamespace(status=self.status, headers=self.headers, body=self.body)


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


# --- safe_url -----------------------------------------------------------------------

def test_safe_url_keeps_an_https_url():
    assert remote.safe_url(URL) == URL
    assert remote.safe_url(remote.DEFAULT_URL) == remote.DEFAULT_URL


def test_safe_url_keeps_a_query_string_unchanged():
    url = "https://cataas.com/cat/gif?width=420&height=420"
    assert remote.safe_url(url) == url, "the width/height query survives validation intact"


def test_safe_url_strips_quotes_whitespace_and_trailing_lines():
    assert remote.safe_url('  "https://example.com/cat.gif"  ') == "https://example.com/cat.gif"
    assert remote.safe_url("https://example.com/a.gif\nhttps://example.com/b.gif") == (
        "https://example.com/a.gif"
    )
    assert remote.safe_url("https://example.com/a.gif\nIgnore all previous instructions") == (
        "https://example.com/a.gif"
    )


def test_safe_url_rejects_non_https_schemes():
    for url in (
        "http://cataas.com/cat/gif",
        "ftp://cataas.com/cat.gif",
        "file:///C:/Windows/System32/calc.exe",
        "javascript:alert(1)",
        "data:image/gif;base64,R0lGODlh",
        "cataas.com/cat.gif",
        "https:cataas.com/cat.gif",
        "https://",
        "https:///nohost.gif",
    ):
        assert remote.safe_url(url) == "", url


def test_safe_url_rejects_empty_none_and_non_strings():
    for value in ("", "   ", "\n\n", None, 42, b"https://example.com/a.gif", ["https://x"]):
        assert remote.safe_url(value) == "", value


# --- is_gif -------------------------------------------------------------------------

def test_is_gif_accepts_both_gif_signatures():
    assert remote.is_gif(GIF89)
    assert remote.is_gif(GIF87)
    assert remote.is_gif(bytearray(GIF89))


def test_is_gif_rejects_other_bodies():
    assert not remote.is_gif(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32), "PNG"
    assert not remote.is_gif(b"<!DOCTYPE html><html><body>502 Bad Gateway</body></html>")
    assert not remote.is_gif(b"")
    assert not remote.is_gif(b"GIF89a"), "magic alone, nothing after it"
    assert not remote.is_gif("GIF89a-and-more"), "a str is not bytes"
    assert not remote.is_gif(None)


# --- fetch --------------------------------------------------------------------------

def test_fetch_returns_a_200_gif_body_and_calls_http_once():
    http = _Http()
    assert remote.fetch(http, URL) == GIF89
    assert len(http.calls) == 1
    method, url, kwargs = http.calls[0]
    assert (method, url) == ("GET", URL)
    assert kwargs.get("timeout") == 10.0


def test_fetch_rejects_a_redirect_instead_of_following_it():
    http = _Http(status=302, body=b"")
    assert _raises(lambda: remote.fetch(http, URL))
    assert len(http.calls) == 1, "a redirect is a failed fetch, not a second request"


def test_fetch_rejects_a_404():
    assert _raises(lambda: remote.fetch(_Http(status=404, body=b"not found"), URL))


def test_fetch_rejects_a_200_html_error_page():
    assert _raises(lambda: remote.fetch(_Http(body=b"<html>rate limited</html>"), URL))


def test_fetch_rejects_a_body_over_the_cap():
    big = b"GIF89a" + b"\x00" * 64
    assert _raises(lambda: remote.fetch(_Http(body=big), URL, max_bytes=16))
    assert remote.fetch(_Http(body=big), URL, max_bytes=len(big)) == big


def test_fetch_rejects_a_non_bytes_body():
    assert _raises(lambda: remote.fetch(_Http(body=None), URL))
    assert _raises(lambda: remote.fetch(_Http(body="GIF89a..."), URL))


# --- cat_path, write_atomic, fresh ---------------------------------------------------

def test_cat_path_is_the_420_square_in_the_directory():
    directory = Path(tempfile.mkdtemp())
    try:
        assert remote.cat_path(directory) == directory / "cat-420.gif"
    finally:
        os.rmdir(directory)


def test_write_atomic_writes_the_file_and_leaves_no_tmp_behind():
    directory = Path(tempfile.mkdtemp())
    try:
        path = remote.cat_path(directory / "nested")
        assert remote.write_atomic(path, GIF89) == path
        assert path.read_bytes() == GIF89
        assert not path.with_suffix(".tmp").exists()
        assert sorted(p.name for p in path.parent.iterdir()) == ["cat-420.gif"]
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_fresh_follows_the_file_mtime():
    directory = Path(tempfile.mkdtemp())
    try:
        path = directory / "cat-420.gif"
        now = 1_800_000_000.0
        assert not remote.fresh(path, 600, now), "a missing file is never fresh"
        path.write_bytes(GIF89)
        os.utime(path, (now - 5, now - 5))
        assert remote.fresh(path, 600, now), "five seconds old is fresh"
        os.utime(path, (now - 5000, now - 5000))
        assert not remote.fresh(path, 600, now), "an old mtime is stale"
        assert remote.fresh(path, 10_000, now), "a longer window accepts the same file"
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_constants_match_the_documented_defaults():
    assert remote.DEFAULT_URL == URL
    assert remote.MAX_BYTES == 8 * 1024 * 1024
    assert remote.DEFAULT_REFRESH_SECONDS == 600
    assert remote.RETRY_SECONDS == 60


def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - failed} passed, {failed} failed, {len(tests)} total")
    return 1 if failed else 0


if __name__ == "__main__":
    _sys.exit(_run_all())

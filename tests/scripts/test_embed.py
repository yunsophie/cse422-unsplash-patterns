"""Tests for the download-host check in scripts/05_embed_clip.py (no network access)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("embed", ROOT / "scripts" / "05_embed_clip.py")
embed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(embed)


@pytest.mark.parametrize("url", [
    "https://images.unsplash.com/photo-1416138782774-a2149bc6d102",
    "https://images.unsplash.com/photo-123?ixid=abc",
])
def test_allowed_urls(url):
    assert embed.is_allowed_url(url)
    assert embed.download_url(url).startswith(url)


@pytest.mark.parametrize("url", [
    # the three malformed URLs in the real photos.tsv000
    "https://images.unsplash.company",
    "https://images.unsplash.com-grass-sun.jpg",
    "https://images.unsplash.com_TheBeach.jpg",
    # wrong scheme, port, user name, look-alike or different host
    "http://images.unsplash.com/photo-1",
    "ftp://images.unsplash.com/photo-1",
    "https://images.unsplash.com:8443/photo-1",
    "https://images.unsplash.com@evil.example/photo-1",
    "https://evil.example/images.unsplash.com/photo-1",
    "https://unsplash.com/photos/abc",
    "javascript:alert(1)",
    "",
])
def test_rejected_urls(url):
    assert not embed.is_allowed_url(url)
    with pytest.raises(ValueError, match="skipped: unexpected host"):
        embed.download_url(url)


def test_download_one_skips_without_network(tmp_path, monkeypatch):
    def no_network():
        raise AssertionError("tried to download a disallowed URL")

    monkeypatch.setattr(embed, "_session", no_network)
    (tmp_path / "abc.jpg").write_bytes(b"cached")  # even a cached file is not used
    err = embed.download_one("abc", "https://images.unsplash.company", tmp_path, 20, 2)
    assert err == "skipped: unexpected host"

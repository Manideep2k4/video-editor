"""Tests for the static showcase page in site/ (stdlib only)."""
from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "site" / "index.html"
README = ROOT / "site" / "README.md"
REPO_URL = "https://github.com/Manideep2k4/video-editor"

EXPECTED_FRONTMATTER = """---
title: Video Editor Demo
emoji: 🎬
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
short_description: Intent-driven video editor for Hindi, Telugu and English
---"""


class PageInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.h1_texts: list[str] = []
        self.headings: list[str] = []
        self.tbody_row_count = 0
        self.header_cells: list[str] = []
        self._capture: str | None = None
        self._buf: list[str] = []
        self._in_thead = False
        self._in_tbody = False
        self.li_counts: dict[str, int] = {}
        self._section_id: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        self.tags.append((tag, attr))
        if tag == "h1":
            self._capture = "h1"
            self._buf = []
        elif tag == "h2":
            self._capture = "h2"
            self._buf = []
        elif tag == "section":
            labelled = attr.get("aria-labelledby")
            self._section_id = labelled
            if labelled:
                self.li_counts.setdefault(labelled, 0)
        elif tag == "li" and self._section_id:
            self.li_counts[self._section_id] = self.li_counts.get(self._section_id, 0) + 1
        elif tag == "thead":
            self._in_thead = True
        elif tag == "tbody":
            self._in_tbody = True
        elif tag == "tr" and self._in_tbody:
            self.tbody_row_count += 1
        elif tag == "th" and self._in_thead:
            self._capture = "th"
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "h1" and self._capture == "h1":
            self.h1_texts.append("".join(self._buf).strip())
            self._capture = None
        elif tag == "h2" and self._capture == "h2":
            self.headings.append("".join(self._buf).strip())
            self._capture = None
        elif tag == "th" and self._capture == "th":
            self.header_cells.append("".join(self._buf).strip())
            self._capture = None
        elif tag == "section":
            self._section_id = None
        elif tag == "thead":
            self._in_thead = False
        elif tag == "tbody":
            self._in_tbody = False

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buf.append(data)


def _html() -> str:
    assert INDEX.is_file(), "site/index.html must exist"
    return INDEX.read_text(encoding="utf-8")


def test_files_exist() -> None:
    assert INDEX.is_file()
    assert README.is_file()


def test_readme_frontmatter_and_repo_link() -> None:
    text = README.read_text(encoding="utf-8")
    assert text.startswith(EXPECTED_FRONTMATTER)
    assert REPO_URL in text[len(EXPECTED_FRONTMATTER):]


def test_video_repo_url_and_title() -> None:
    html = _html()
    assert "demo.mp4" in html
    assert REPO_URL in html
    assert "<title>Intent-driven video editor</title>" in html
    assert re.search(r'<meta\s+name="description"\s+content="[^"]+"', html)


def test_no_scripts_or_external_loads_or_secrets() -> None:
    html = _html()
    assert "<script" not in html.lower()
    urls = re.findall(r"https?://[^\s\"'<>)\]]+", html)
    assert urls, "repo URL expected"
    for url in urls:
        assert url == REPO_URL, f"unexpected URL: {url}"

    inspector = PageInspector()
    inspector.feed(html)
    for tag, attrs in inspector.tags:
        for key in ("src", "href", "srcset", "action", "data"):
            val = attrs.get(key)
            if val and (val.startswith("http://") or val.startswith("https://")):
                assert val == REPO_URL
            if key == "src" and tag == "video":
                assert val == "demo.mp4"
        if tag in ("script", "link", "iframe", "object", "embed"):
            assert tag != "script"
            assert tag != "link", "no external stylesheets/fonts allowed"

    for forbidden in ("gsk_", "api_key", "WER", "lorem ipsum"):
        assert forbidden not in html, f"forbidden text found: {forbidden}"


def test_css_and_layout_requirements() -> None:
    html = _html()
    assert ":root" in html
    assert "@media (prefers-color-scheme: dark)" in html
    assert re.search(r"body\s*\{[^}]*background:\s*var\(--bg\)", html)
    assert re.search(r"max-width:\s*760px", html)
    assert re.search(r"padding:\s*24px\s+16px", html)
    assert re.search(r"overflow-x:\s*auto", html)
    assert 'font-family: system-ui, "Noto Sans Telugu", "Noto Sans Devanagari", sans-serif;' in html


def test_sections_order_and_content() -> None:
    html = _html()
    inspector = PageInspector()
    inspector.feed(html)

    assert inspector.h1_texts == ["Edit video by saying what you want"]
    assert inspector.headings == ["Demo", "How it works", "What has been measured", "In progress", "Limits"]

    # Order of key sections in document source
    positions = [
        html.index("Edit video by saying what you want"),
        html.index("Research prototype. Runs on your own computer. No hosted app yet, nothing here uploads your footage."),
        html.index('href="https://github.com/Manideep2k4/video-editor"'),
        html.index('src="demo.mp4"'),
        html.index('id="how-heading"'),
        html.index('id="measured-heading"'),
        html.index('id="progress-heading"'),
        html.index('id="limits-heading"'),
        html.index("Built by Manideep"),
    ]
    assert positions == sorted(positions)

    assert "Instruction used: 'cut the pauses and add captions'. My own footage." in html

    video_attrs = [a for t, a in inspector.tags if t == "video"]
    assert len(video_attrs) == 1
    va = video_attrs[0]
    assert "controls" in va
    assert va.get("preload") == "metadata"
    assert "playsinline" in va
    assert va.get("src") == "demo.mp4"

    assert inspector.li_counts["how-heading"] == 5
    assert inspector.li_counts["progress-heading"] == 3
    assert inspector.li_counts["limits-heading"] == 4

    assert inspector.header_cells == ["Component", "Result", "Caveat"]
    assert inspector.tbody_row_count == 3

    # Measured numbers verified against README.md, research/highlight_model/README.md
    # and research/audio_classifier/eval_quiet_guard.py on its saved indexes.
    for number in ("0.955", "0.976", "5.06", "0.13", "0.003", "39.42", "65.56", "36.68", "61.28", "135", "29.095", "9.700", "9.695"):
        assert number in html

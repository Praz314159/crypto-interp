"""Tests for the zero-dependency Markdown Research Board static site builder."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_site", REPO / "scripts" / "build_site.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_builder = _load_builder()
build_site = _builder.build_site
markdown_to_html = _builder.markdown_to_html
parse_frontmatter = _builder.parse_frontmatter


def test_markdown_preserves_latex_underscores_and_viz_embeds():
    md = (
        "In $\\mathbb{F}_{23}$ we inspect $W_E$ and $a_i \\cdot b_j$ with **bold**.\n\n"
        "![Caption for $W_U$](viz:voronoi-bridge@02-basis-clash-voronoi.json)\n"
    )
    rendered = markdown_to_html(md)
    assert "<em>" not in rendered
    assert "$W_E$" in rendered
    assert "<strong>bold</strong>" in rendered
    assert 'data-viz="voronoi-bridge"' in rendered
    assert 'data-src="../data/02-basis-clash-voronoi.json"' in rendered


def test_frontmatter_folded_and_literal_multiline():
    raw = (
        '---\ntitle: "Hello"\nlesson: >\n  Line one\n  line two.\n'
        "repro: |\n  cmd1 --flag\n  cmd2 \\\n    --out foo.png\n---\nBody text.\n"
    )
    meta, body = parse_frontmatter(raw)
    assert meta["title"] == "Hello"
    assert meta["lesson"] == "Line one line two."
    assert meta["repro"] == "cmd1 --flag\ncmd2 \\\n  --out foo.png"
    assert body.strip() == "Body text."


def test_full_site_build_assets_and_og_integrity(tmp_path):
    res = build_site(
        site_dir=REPO / "site",
        out_dir=tmp_path,
        base_url="https://example.github.io/crypto-interp",
    )
    assert res["n_notes"] == 6
    assert (tmp_path / "index.html").is_file()
    assert (tmp_path / ".nojekyll").is_file()

    charts_js = (tmp_path / "assets" / "charts.js").read_text(encoding="utf-8")
    index_html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'property="og:image" content="https://example.github.io/crypto-interp/og/board.png"' in (
        index_html
    )
    assert (tmp_path / "og" / "board.png").is_file()

    # Cross-lab graph linking: Lab 5 builds on Lab 1, Lab 1 automatically shows Lab 5 backlink,
    # and inline "Lab 1" mentions in Lab 5 prose are auto-linked.
    lab1_html = (tmp_path / "notes" / "01-cyclic-clocks-and-helpers.html").read_text(
        encoding="utf-8"
    )
    lab5_html = (tmp_path / "notes" / "05-platonic-clocks-circuit-migration.html").read_text(
        encoding="utf-8"
    )
    assert "Built on by" in lab1_html
    assert 'href="05-platonic-clocks-circuit-migration.html"' in lab1_html
    assert "Builds on" in lab5_html
    assert 'class="lab-ref" href="01-cyclic-clocks-and-helpers.html"' in lab5_html
    lab3_html = (tmp_path / "notes" / "03-vernier-corkscrew-rns.html").read_text(encoding="utf-8")
    assert (
        'href="https://arxiv.org/abs/2502.00873" target="_blank" rel="noopener"'
        ">Kantamneni &amp; Tegmark, 2025</a>"
    ) in lab3_html
    lab6_html = (tmp_path / "notes" / "06-inside-the-vernier-corkscrew.html").read_text(
        encoding="utf-8"
    )
    assert 'data-viz="helix-circuit-player"' in lab6_html
    assert 'data-viz="helix-surgery-harmonics"' in lab6_html
    assert 'href="03-vernier-corkscrew-rns.html"' in lab6_html
    assert 'href="https://arxiv.org/abs/2502.00873" target="_blank" rel="noopener"' in lab6_html
    assert 'class="sidenote"' in lab5_html
    assert 'class="margin-toc"' in lab5_html
    assert 'data-parents="01-cyclic-clocks-and-helpers"' in index_html

    for idx, slug in enumerate(res["slugs"], start=1):
        note_path = tmp_path / "notes" / f"{slug}.html"
        assert note_path.is_file()
        assert f"notes/{slug}.html" in index_html
        assert f"Lab {idx}" in index_html
        body = note_path.read_text(encoding="utf-8")
        assert 'name="twitter:card" content="summary_large_image"' in body

        og_m = re.search(
            r'property="og:image" content="https://example\.github\.io/crypto-interp/([^"]+)"',
            body,
        )
        assert og_m is not None, f"missing og:image in {slug}"
        assert (tmp_path / og_m.group(1)).is_file(), f"missing OG image {og_m.group(1)}"

        # Every embedded viz widget must reference an existing JSON file and JS renderer
        for viz_m in re.finditer(r'data-viz="([^"]+)"\s+data-src="\.\./([^"]+)"', body):
            widget, rel_data = viz_m.groups()
            assert f'"{widget}":' in charts_js, f"unregistered widget {widget}"
            data_file = tmp_path / rel_data
            assert data_file.is_file(), f"missing data file {rel_data}"
            json.loads(data_file.read_text(encoding="utf-8"))


def test_minimal_three_minute_static_lab_builds_without_custom_js_or_og(tmp_path):
    site = tmp_path / "site"
    (site / "notes").mkdir(parents=True)
    (site / "img").mkdir()
    (site / "og").mkdir()
    (site / "og" / "board.png").write_bytes(b"png")
    (site / "img" / "quick_plot.png").write_bytes(b"png")
    (site / "notes" / "05-quick-check.md").write_text(
        "---\ntitle: Quick Negative Check\ndomain: Toy LWE\n"
        "lesson: Doubling heads alone does not cross h=5.\n---\n\n"
        "Single experiment result.\n\n![Accuracy](../img/quick_plot.png)\n",
        encoding="utf-8",
    )
    out = tmp_path / "dist"
    res = build_site(site_dir=site, out_dir=out, base_url="https://example.org/ci")
    assert res["n_notes"] == 1
    assert (out / "img" / "quick_plot.png").is_file()
    index_html = (out / "index.html").read_text(encoding="utf-8")
    assert "Lab 5" in index_html
    assert "tile-glyph" in index_html
    note_html = (out / "notes" / "05-quick-check.html").read_text(encoding="utf-8")
    assert 'og/board.png"' in note_html
    assert 'src="../img/quick_plot.png"' in note_html

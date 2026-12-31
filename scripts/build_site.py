"""Zero-dependency static site builder for the crypto-interp Research Board.

Compiles pure-Markdown notes in ``site/notes/*.md`` (frontmatter + standard
Markdown + KaTeX ``$...$`` / ``$$...$$`` math + ``![caption](viz:widget@file.json)``
interactive chart embeds) into a self-contained static site under ``site/dist/``
ready for GitHub Pages and clean Twitter/X social card unfurling.

Uses only the Python standard library so CI / GitHub Pages deploys in seconds
with no npm or third-party build dependencies.
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "https://praz314159.github.io/crypto-interp"
GITHUB_URL = "https://github.com/Praz314159/crypto-interp"

GOOGLE_FONTS_URL = (
    "https://fonts.googleapis.com/css2?"
    "family=Inter:wght@400;500;600"
    "&family=JetBrains+Mono:wght@400;500;600"
    "&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400"
    "&display=swap"
)
KATEX_CDN = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
KATEX_HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    f'<link href="{GOOGLE_FONTS_URL}" rel="stylesheet">\n'
    f'<link rel="stylesheet" href="{KATEX_CDN}/katex.min.css" crossorigin="anonymous">\n'
    f'<script defer src="{KATEX_CDN}/katex.min.js" crossorigin="anonymous"></script>\n'
    f'<script defer src="{KATEX_CDN}/contrib/auto-render.min.js" crossorigin="anonymous"\n'
    '  onload="renderMathInElement(document.body, {delimiters: '
    "[{left: '$$', right: '$$', display: true}, "
    "{left: '$', right: '$', display: false}], throwOnError: false});\"></script>"
)

BOARD_TITLE = "Algorithmic Primitives in Small Transformers"
BOARD_SUBTITLE = (
    "A visual research board on mechanistic interpretability of computational number theory "
    "and cryptography—tracing how small neural networks discover cyclic clocks, field bridges, "
    "Vernier corkscrews, residue number systems, and sparse LWE circuits."
)


@dataclass
class Note:
    slug: str
    order: int
    number: str
    title: str
    subtitle: str
    date: str
    domain: str
    lesson: str
    metric: str
    experiments: list[str]
    builds_on: list[str]
    thumb: str
    og: str
    repro: str
    body_md: str
    body_html: str


# ---------------------------------------------------------------------------
# Frontmatter parser (tiny YAML subset: scalar lines & folded multiline)
# ---------------------------------------------------------------------------


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse ``---`` frontmatter from a Markdown file."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    raw_meta = text[4:end]
    body = text[end + 5 :].lstrip("\n")

    meta: dict[str, str] = {}
    literal_lines: dict[str, list[str]] = {}
    current_key: str | None = None
    current_style: str | None = None
    for line in raw_meta.splitlines():
        if not line.strip():
            if current_key is not None and current_style == "literal":
                literal_lines[current_key].append("")
            continue
        if line.lstrip().startswith("#") and current_style != "literal":
            continue
        if line.startswith((" ", "\t")) and current_key is not None:
            if current_style == "literal":
                literal_lines[current_key].append(line)
            else:
                meta[current_key] = (meta[current_key] + " " + line.strip()).strip()
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            val = v.strip()
            if val in ("|", "|-"):
                val = ""
                current_style = "literal"
                literal_lines[key] = []
            elif val in (">", ">-"):
                val = ""
                current_style = "folded"
            else:
                current_style = None
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                    val = val[1:-1]
            meta[key] = val
            current_key = key

    for key, lines in literal_lines.items():
        meta[key] = textwrap.dedent("\n".join(lines)).strip("\n")
    return meta, body


# ---------------------------------------------------------------------------
# Pure-stdlib Markdown -> HTML converter (LaTeX-safe + viz: embeds + tables)
# ---------------------------------------------------------------------------

_VIZ_RE = re.compile(r"^!\[([^\]]*)\]\(viz:([a-zA-Z0-9_-]+)@([^)?]+)(?:\?([^)]*))?\)\s*$")
_IMG_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_UL_RE = re.compile(r"^\s*[-*]\s+(.*)$")
_OL_RE = re.compile(r"^\s*\d+\.\s+(.*)$")
_HR_RE = re.compile(r"^\s*(?:---|\*\*\*|___)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_FN_DEF_RE = re.compile(r"^\[\^([a-zA-Z0-9_-]+)\]:\s*(.*)$")
_FN_REF_RE = re.compile(r"\[\^([a-zA-Z0-9_-]+)\]")


def _extract_footnotes(md: str) -> tuple[str, dict[str, str]]:
    """Strip standard Markdown footnote definitions ``[^id]: ...`` for Tufte sidenotes."""
    lines = md.splitlines()
    kept: list[str] = []
    defs: dict[str, str] = {}
    i = 0
    n = len(lines)
    in_fence = False
    while i < n:
        line = lines[i]
        if line.strip().startswith("```"):
            in_fence = not in_fence
            kept.append(line)
            i += 1
            continue
        if not in_fence:
            m = _FN_DEF_RE.match(line)
            if m:
                fid = m.group(1)
                parts = [m.group(2).strip()] if m.group(2).strip() else []
                i += 1
                while i < n and (lines[i].startswith(("  ", "\t")) or not lines[i].strip()):
                    if not lines[i].strip():
                        # Stop if next non-blank line isn't an indented continuation
                        if i + 1 < n and lines[i + 1].startswith(("  ", "\t")):
                            i += 1
                            continue
                        break
                    parts.append(lines[i].strip())
                    i += 1
                defs[fid] = " ".join(parts)
                continue
        kept.append(line)
        i += 1
    return "\n".join(kept), defs


def _slugify(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9\s-]", "", text).strip().lower()
    return re.sub(r"[\s-]+", "-", clean) or "section"


def _render_inline(text: str) -> str:
    """Render inline Markdown while preserving KaTeX ``$...$`` and `` `code` `` verbatim."""
    tokens: list[str] = []

    def _stash(rendered: str) -> str:
        idx = len(tokens)
        tokens.append(rendered)
        return f"\x00TOK{idx}\x00"

    # 1. Inline code spans
    text = re.sub(
        r"`([^`]+)`",
        lambda m: _stash(f"<code>{html.escape(m.group(1))}</code>"),
        text,
    )
    # 2. Inline math $...$ (avoid matching $$ or lone currency $5)
    text = re.sub(
        r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$",
        lambda m: _stash(f"${html.escape(m.group(1))}$"),
        text,
    )
    # 3. Escape remaining HTML characters
    text = html.escape(text)
    # 4. Links [label](url) (text is already html.escape()'d above)
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: (
            f'<a href="{m.group(2)}"'
            + (
                ' target="_blank" rel="noopener"'
                if m.group(2).startswith(("http://", "https://"))
                else ""
            )
            + f">{m.group(1)}</a>"
        ),
        text,
    )
    # 5. Bold + italic, bold, italic
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(r"(?<!\w)_([^_]+?)_(?!\w)", r"<em>\1</em>", text)

    # Restore stashed code/math tokens
    for idx, val in enumerate(tokens):
        text = text.replace(f"\x00TOK{idx}\x00", val)
    return text


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [c.strip() for c in stripped.split("|")]


def markdown_to_html(md: str, *, _footnotes: dict[str, str] | None = None) -> str:
    """Convert standard Markdown with LaTeX math, Tufte sidenotes, and ``viz:`` embeds to HTML."""
    if _footnotes is None:
        md, footnotes = _extract_footnotes(md)
    else:
        footnotes = _footnotes
    sn_numbers: dict[str, int] = {}

    def _attach_sidenotes(block_html: str) -> str:
        if not footnotes or "[^" not in block_html:
            return block_html
        found_ids: list[str] = []

        def _repl(m: re.Match[str]) -> str:
            fid = m.group(1)
            if fid not in footnotes:
                return m.group(0)
            if fid not in sn_numbers:
                sn_numbers[fid] = len(sn_numbers) + 1
            num = sn_numbers[fid]
            if fid not in found_ids:
                found_ids.append(fid)
            return f'<sup class="sn-ref" id="snref-{num}">{num}</sup>'

        updated = _FN_REF_RE.sub(_repl, block_html)
        if not found_ids:
            return block_html
        notes_html = "".join(
            f'<aside class="sidenote" id="sn-{sn_numbers[fid]}">'
            f'<span class="sn-num">{sn_numbers[fid]}.</span> '
            f"{_render_inline(footnotes[fid])}</aside>"
            for fid in found_ids
        )
        return (
            '<div class="tufte-row">'
            f'<div class="tufte-main">{updated}</div>'
            f'<div class="tufte-margin">{notes_html}</div>'
            "</div>"
        )

    lines = md.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block ```lang
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            cls = f' class="language-{html.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Display math block $$ ... $$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_body = stripped[2:-2].strip()
                out.append(f'<div class="math-block">$${html.escape(math_body)}$$</div>')
                i += 1
                continue
            math_lines = [stripped[2:]] if len(stripped) > 2 else []
            i += 1
            while i < n and not lines[i].strip().endswith("$$"):
                math_lines.append(lines[i])
                i += 1
            if i < n:
                tail = lines[i].strip()[:-2]
                if tail:
                    math_lines.append(tail)
                i += 1
            out.append(
                '<div class="math-block">$$\n'
                + html.escape("\n".join(math_lines).strip())
                + "\n$$</div>"
            )
            continue

        # Interactive visualization directive: ![Caption](viz:widget@file.json?params)
        viz_m = _VIZ_RE.match(stripped)
        if viz_m:
            caption, widget, datafile, params = viz_m.groups()
            src = f"../data/{datafile.lstrip('/')}"
            params_attr = f' data-params="{html.escape(params, quote=True)}"' if params else ""
            cap_html = f"<figcaption>{_render_inline(caption)}</figcaption>" if caption else ""
            out.append(
                f'<figure class="viz-figure" data-viz="{html.escape(widget, quote=True)}" '
                f'data-src="{html.escape(src, quote=True)}"{params_attr}>'
                f'<div class="viz-stage"><div class="viz-loading">Loading interactive figure…</div>'
                f"</div>{cap_html}</figure>"
            )
            i += 1
            continue

        # Standalone image ![Caption](path)
        img_m = _IMG_RE.match(stripped)
        if img_m:
            alt, src = img_m.groups()
            cap_html = f"<figcaption>{_render_inline(alt)}</figcaption>" if alt else ""
            out.append(
                f'<figure class="img-figure">'
                f'<img src="{html.escape(src, quote=True)}" alt="{html.escape(alt, quote=True)}" '
                f'loading="lazy">{cap_html}</figure>'
            )
            i += 1
            continue

        # Horizontal rule
        if _HR_RE.match(line):
            out.append("<hr>")
            i += 1
            continue

        # Headings
        hm = _HEADING_RE.match(line)
        if hm:
            lvl = len(hm.group(1))
            raw_title = hm.group(2).strip()
            hid = _slugify(raw_title)
            out.append(f'<h{lvl} id="{hid}">{_render_inline(raw_title)}</h{lvl}>')
            i += 1
            continue

        # Blockquote (supports consecutive > lines)
        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                content = lines[i].strip()[1:]
                bq_lines.append(content[1:] if content.startswith(" ") else content)
                i += 1
            inner = markdown_to_html("\n".join(bq_lines), _footnotes={})
            out.append(_attach_sidenotes(f"<blockquote>{inner}</blockquote>"))
            continue

        # GFM Table
        if "|" in line and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_table_row(line)
            sep_cells = _split_table_row(lines[i + 1])
            aligns = []
            for sc in sep_cells:
                if sc.startswith(":") and sc.endswith(":"):
                    aligns.append("center")
                elif sc.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            body_rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                body_rows.append(_split_table_row(lines[i]))
                i += 1
            thead = "".join(
                f'<th style="text-align:{aligns[c] if c < len(aligns) else "left"}">'
                f"{_render_inline(h)}</th>"
                for c, h in enumerate(headers)
            )
            tbody_rows = []
            for row in body_rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[c] if c < len(aligns) else "left"}">'
                    f"{_render_inline(val)}</td>"
                    for c, val in enumerate(row)
                )
                tbody_rows.append(f"<tr>{tds}</tr>")
            out.append(
                '<div class="table-wrap"><table>'
                f"<thead><tr>{thead}</tr></thead>"
                f"<tbody>{''.join(tbody_rows)}</tbody>"
                "</table></div>"
            )
            continue

        # Unordered list
        if _UL_RE.match(line):
            items: list[str] = []
            while i < n and _UL_RE.match(lines[i]):
                item_parts = [_UL_RE.match(lines[i]).group(1)]  # type: ignore[union-attr]
                i += 1
                while (
                    i < n
                    and lines[i].strip()
                    and not _UL_RE.match(lines[i])
                    and not _OL_RE.match(lines[i])
                    and not _HEADING_RE.match(lines[i])
                    and lines[i].startswith(("  ", "\t"))
                ):
                    item_parts.append(lines[i].strip())
                    i += 1
                items.append(f"<li>{_render_inline(' '.join(item_parts))}</li>")
            out.append(_attach_sidenotes(f"<ul>{''.join(items)}</ul>"))
            continue

        # Ordered list
        if _OL_RE.match(line):
            items = []
            while i < n and _OL_RE.match(lines[i]):
                item_parts = [_OL_RE.match(lines[i]).group(1)]  # type: ignore[union-attr]
                i += 1
                while (
                    i < n
                    and lines[i].strip()
                    and not _OL_RE.match(lines[i])
                    and not _UL_RE.match(lines[i])
                    and not _HEADING_RE.match(lines[i])
                    and lines[i].startswith(("  ", "\t"))
                ):
                    item_parts.append(lines[i].strip())
                    i += 1
                items.append(f"<li>{_render_inline(' '.join(item_parts))}</li>")
            out.append(_attach_sidenotes(f"<ol>{''.join(items)}</ol>"))
            continue

        # Paragraph
        para_lines: list[str] = []
        while i < n:
            cur = lines[i]
            s = cur.strip()
            if (
                not s
                or s.startswith(("```", "$$", ">"))
                or _HEADING_RE.match(cur)
                or _UL_RE.match(cur)
                or _OL_RE.match(cur)
                or _HR_RE.match(cur)
                or _VIZ_RE.match(s)
                or _IMG_RE.match(s)
                or ("|" in cur and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(s)
            i += 1
        out.append(_attach_sidenotes(f"<p>{_render_inline(' '.join(para_lines))}</p>"))

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Bespoke crisp inline SVG thumbnails for Board cards (4-color palette)
# ---------------------------------------------------------------------------


def _thumb_svg(kind: str) -> str:
    """Crisp, text-free minimalist 100x100 square glyph built for dense 100-tile boards."""
    import math

    if kind == "clocks":
        dots = []
        for k in range(12):
            a = 2 * math.pi * k / 12 - math.pi / 2
            x = 50 + 30 * math.cos(a)
            y = 50 + 30 * math.sin(a)
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="#0F766E"/>')
        inner = []
        for k in range(6):
            a = 2 * math.pi * k / 6 - math.pi / 2
            inner.append((50 + 18 * math.cos(a), 50 + 18 * math.sin(a)))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in inner)
        return (
            '<svg viewBox="0 0 100 100" class="tile-glyph" aria-hidden="true">'
            '<circle cx="50" cy="50" r="30" fill="none" stroke="#0F766E" '
            'stroke-width="1.4" opacity="0.4"/>'
            f'<polygon points="{poly}" fill="none" stroke="#B45309" '
            'stroke-width="1.4" opacity="0.85"/>'
            f"{''.join(dots)}"
            "</svg>"
        )
    if kind == "voronoi":
        mults = [3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]
        bars = []
        for idx, m in enumerate(mults):
            h = m * 17
            x = 13 + idx * 5.0
            y = 76 - h
            fill = "#0F766E" if m == 3 else ("#B45309" if m == 2 else "#D97706")
            bars.append(
                f'<rect x="{x:.1f}" y="{y}" width="3.6" height="{h}" '
                f'rx="0.8" fill="{fill}" opacity="0.9"/>'
            )
        guides = "".join(
            f'<line x1="11" y1="{y}" x2="89" y2="{y}" stroke="#0F766E" '
            'stroke-width="0.75" stroke-dasharray="2 2" opacity="0.4"/>'
            for y in (59, 42, 25)
        )
        return (
            '<svg viewBox="0 0 100 100" class="tile-glyph" aria-hidden="true">'
            f"{guides}"
            '<line x1="11" y1="76" x2="89" y2="76" stroke="#C9C3B6" stroke-width="1"/>'
            f"{''.join(bars)}"
            "</svg>"
        )
    if kind == "vernier":
        pts = []
        for t in range(36):
            ang = 2 * math.pi * t / 14.0
            pts.append((50 + 24 * math.cos(ang), 82 - t * 1.85 + 6 * math.sin(ang)))
        path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        hold = {11, 17, 23, 29}
        dots = "".join(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{"2.8" if i in hold else "1.6"}" '
            f'fill="{"#B45309" if i in hold else "#0F766E"}"/>'
            for i, (x, y) in enumerate(pts)
        )
        return (
            '<svg viewBox="0 0 100 100" class="tile-glyph" aria-hidden="true">'
            f'<path d="{path}" fill="none" stroke="#0F766E" stroke-width="1.6" opacity="0.6"/>'
            f"{dots}"
            "</svg>"
        )
    if kind == "lwe":
        cells = []
        cw, ch, ox, oy = 13.5, 13.5, 14, 21
        for r in range(4):
            for c in range(5):
                if r < 3:
                    fill, op = ("#0F766E", "0.86") if c < 3 else ("#6D28D9", "0.8")
                elif r == 3 and c == 1:
                    fill, op = "#6D28D9", "0.45"
                else:
                    fill, op = "#EAE6DC", "1"
                cells.append(
                    f'<rect x="{ox + c * (cw + 1.5):.1f}" y="{oy + r * (ch + 1.5):.1f}" '
                    f'width="{cw}" height="{ch}" rx="1.8" fill="{fill}" opacity="{op}"/>'
                )
        wall_x = ox + 3 * (cw + 1.5) - 0.75
        return (
            '<svg viewBox="0 0 100 100" class="tile-glyph" aria-hidden="true">'
            f"{''.join(cells)}"
            f'<line x1="{wall_x:.1f}" y1="16" x2="{wall_x:.1f}" y2="84" stroke="#BE123C" '
            'stroke-width="1.6" stroke-dasharray="2.5 2"/>'
            "</svg>"
        )
    if kind == "migrate":
        # Two stacked blocks (Attn top, MLP bottom) with crimson arrow routing × upward
        return (
            '<svg viewBox="0 0 100 100" class="tile-glyph" aria-hidden="true">'
            '<rect x="18" y="18" width="64" height="22" rx="4" fill="#FFE4E6" '
            'stroke="#BE123C" stroke-width="1.4"/>'
            '<rect x="18" y="60" width="64" height="22" rx="4" fill="#E6F4F1" '
            'stroke="#0F766E" stroke-width="1.4"/>'
            '<line x1="50" y1="58" x2="50" y2="44" stroke="#BE123C" stroke-width="2"/>'
            '<polygon points="50,41 45,48 55,48" fill="#BE123C"/>'
            '<circle cx="34" cy="29" r="3" fill="#BE123C"/>'
            '<circle cx="66" cy="71" r="3" fill="#0F766E"/>'
            "</svg>"
        )
    if kind == "helix-circuit":
        # Corkscrew sliced by an amber modulus threshold with teal no-wrap / crimson wrap halves
        pts_lo, pts_hi = [], []
        for t in range(36):
            ang = 2 * math.pi * t / 15.0
            pt = (50 + 22 * math.cos(ang), 82 - t * 1.85 + 5 * math.sin(ang))
            if t <= 18:
                pts_lo.append(pt)
            if t >= 18:
                pts_hi.append(pt)
        p_lo = " ".join(
            f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_lo)
        )
        p_hi = " ".join(
            f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_hi)
        )
        cx, cy = pts_lo[-1]
        return (
            '<svg viewBox="0 0 100 100" class="tile-glyph" aria-hidden="true">'
            f'<line x1="18" y1="{cy:.1f}" x2="82" y2="{cy:.1f}" stroke="#B45309" '
            'stroke-width="1.3" stroke-dasharray="3 2.5"/>'
            f'<path d="{p_lo}" fill="none" stroke="#0F766E" stroke-width="2"/>'
            f'<path d="{p_hi}" fill="none" stroke="#6D28D9" stroke-width="2"/>'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="#B45309"/>'
            "</svg>"
        )
    # Clean minimalist fallback specimen glyph for quick 3-minute labs without custom SVG
    return (
        '<svg viewBox="0 0 100 100" class="tile-glyph" aria-hidden="true">'
        '<rect x="20" y="20" width="60" height="60" rx="4" fill="none" stroke="#C9C3B6" '
        'stroke-width="1.2"/>'
        '<path d="M26,68 Q44,64 52,42 T74,28" fill="none" stroke="#0F766E" stroke-width="1.8"/>'
        '<circle cx="52" cy="42" r="2.6" fill="#B45309"/>'
        "</svg>"
    )


def _domain_color(domain: str) -> str:
    d = domain.lower()
    if "field" in d:
        return "#B45309"
    if "architecture" in d:
        return "#BE123C"
    if "helix" in d:
        return "#6D28D9"
    if "variable" in d:
        return "#0F766E"
    if "lwe" in d:
        return "#6D28D9"
    return "#0F766E"


# ---------------------------------------------------------------------------
# HTML page templates (Board index + Note page)
# ---------------------------------------------------------------------------


def _og_meta(title: str, description: str, url: str, image_url: str, page_type: str) -> str:
    t = html.escape(title, quote=True)
    d = html.escape(description, quote=True)
    u = html.escape(url, quote=True)
    img = html.escape(image_url, quote=True)
    return f"""\
<meta name="description" content="{d}">
<meta property="og:type" content="{page_type}">
<meta property="og:site_name" content="crypto-interp · Research Board">
<meta property="og:title" content="{t}">
<meta property="og:description" content="{d}">
<meta property="og:url" content="{u}">
<meta property="og:image" content="{img}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{t}">
<meta name="twitter:description" content="{d}">
<meta name="twitter:image" content="{img}">"""


_PROTECTED_HTML_RE = re.compile(
    r"(<a\b[^>]*>.*?</a>|<pre\b[^>]*>.*?</pre>|<code\b[^>]*>.*?</code>|"
    r"<[^>]+>|\$\$[\s\S]*?\$\$|\$[^$\n]+\$)",
    re.S | re.I,
)
_LAB_REF_RE = re.compile(r"\bLab\s+(\d+)\b")


def _plain_title(title: str) -> str:
    return re.sub(r"\$([^$]+)\$", r"\1", title)


def resolve_lab_graph(
    notes: list[Note],
) -> tuple[dict[int, Note], dict[str, list[Note]], dict[str, list[Note]]]:
    """Build ``by_num``, ``parents[slug]`` (builds_on), and ``children[slug]`` (built_on_by)."""
    by_num: dict[int, Note] = {}
    by_slug: dict[str, Note] = {}
    for idx, note in enumerate(notes, start=1):
        lab_num = int(note.order) if note.order < 999 else idx
        by_num[lab_num] = note
        by_slug[note.slug] = note

    parents: dict[str, list[Note]] = {n.slug: [] for n in notes}
    children: dict[str, list[Note]] = {n.slug: [] for n in notes}
    for note in notes:
        seen_p: set[str] = set()
        for ref in note.builds_on:
            target: Note | None = None
            clean = ref.strip()
            if clean.isdigit():
                target = by_num.get(int(clean))
            else:
                m_lab = re.match(r"^(?:lab\s*)?(\d+)$", clean, re.I)
                if m_lab:
                    target = by_num.get(int(m_lab.group(1)))
                else:
                    target = by_slug.get(clean)
            if target is not None and target.slug != note.slug and target.slug not in seen_p:
                seen_p.add(target.slug)
                parents[note.slug].append(target)
                children[target.slug].append(note)
    return by_num, parents, children


def autolink_lab_refs(html_text: str, current: Note, by_num: dict[int, Note]) -> str:
    """Turn plain ``Lab N`` mentions in prose into clickable links to that lab."""
    parts = _PROTECTED_HTML_RE.split(html_text)
    for i in range(0, len(parts), 2):
        seg = parts[i]
        if "Lab " not in seg:
            continue

        def _sub(m: re.Match[str]) -> str:
            num = int(m.group(1))
            target = by_num.get(num)
            if target is None or target.slug == current.slug:
                return m.group(0)
            tip = html.escape(f"Lab {num}: {_plain_title(target.title)}", quote=True)
            href = html.escape(f"{target.slug}.html", quote=True)
            return f'<a class="lab-ref" href="{href}" title="{tip}">Lab {num}</a>'

        parts[i] = _LAB_REF_RE.sub(_sub, seg)
    return "".join(parts)


def render_board(
    notes: list[Note],
    base_url: str,
    parents: dict[str, list[Note]] | None = None,
    children: dict[str, list[Note]] | None = None,
) -> str:
    if parents is None or children is None:
        _, parents, children = resolve_lab_graph(notes)
    domains: list[str] = []
    for note in notes:
        if note.domain and note.domain not in domains:
            domains.append(note.domain)

    filter_pills = ['<button class="filter-pill is-active" data-domain="all">All</button>']
    for dom in domains:
        filter_pills.append(
            f'<button class="filter-pill" data-domain="{html.escape(dom, quote=True)}">'
            f"{html.escape(dom)}</button>"
        )

    lab_num_of = {
        n.slug: (int(n.order) if n.order < 999 else idx) for idx, n in enumerate(notes, start=1)
    }

    tiles_html: list[str] = []
    for note in notes:
        lab_num = lab_num_of[note.slug]
        lab_label = f"Lab {lab_num}"
        slug_esc = html.escape(note.slug)
        dom_esc = html.escape(note.domain, quote=True)
        title_esc = html.escape(_plain_title(note.title), quote=True)
        dot_col = _domain_color(note.domain)
        p_slugs = ",".join(p.slug for p in parents.get(note.slug, []))
        c_slugs = ",".join(c.slug for c in children.get(note.slug, []))
        p_labels = ", ".join(f"Lab {lab_num_of[p.slug]}" for p in parents.get(note.slug, []))
        tiles_html.append(
            f'<a class="board-tile" href="notes/{slug_esc}.html" '
            f'data-slug="{slug_esc}" data-domain="{dom_esc}" '
            f'data-lab="{lab_label}" data-title="{title_esc}" '
            f'data-parents="{html.escape(p_slugs, quote=True)}" '
            f'data-children="{html.escape(c_slugs, quote=True)}" '
            f'data-parent-labels="{html.escape(p_labels, quote=True)}" '
            f'aria-label="{lab_label}: {title_esc}">\n'
            f'  <span class="tile-dot" style="background:{dot_col}"></span>\n'
            f'  <div class="tile-glyph-wrap">{_thumb_svg(note.thumb)}</div>\n'
            f'  <span class="tile-label">{lab_label}</span>\n'
            f"</a>"
        )

    base = base_url.rstrip("/")
    og = _og_meta(
        title=BOARD_TITLE,
        description=BOARD_SUBTITLE,
        url=f"{base}/",
        image_url=f"{base}/og/board.png",
        page_type="website",
    )
    docs_url = f"{GITHUB_URL}/blob/main/docs"
    n_labs = len(notes)

    return f"""\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(BOARD_TITLE)} · crypto-interp</title>
{og}
{KATEX_HEAD}
<link rel="stylesheet" href="assets/style.css">
</head>
<body class="page-board">
  <header class="site-header">
    <div class="container board-container">
      <div class="header-top">
        <span class="eyebrow">CRYPTO-INTERP · RESEARCH BOARD</span>
        <nav class="header-links">
          <a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub</a>
          <a href="{docs_url}/library.md" target="_blank" rel="noopener">Library Docs</a>
          <a href="{docs_url}/measures.md" target="_blank" rel="noopener">Measures</a>
        </nav>
      </div>
      <h1 class="site-title">{html.escape(BOARD_TITLE)}</h1>
      <p class="site-subtitle">{html.escape(BOARD_SUBTITLE)}</p>
      <div class="board-toolbar">
        <div class="filter-bar" role="tablist" aria-label="Filter labs by domain">
          {"".join(filter_pills)}
        </div>
        <div class="tile-preview-bar" id="tile-preview" aria-live="polite">
          {n_labs} labs · hover a tile to trace connections, click to open
        </div>
      </div>
    </div>
  </header>

  <main class="container board-container">
    <section class="tile-grid" aria-label="Research labs">
      {"".join(tiles_html)}
    </section>
  </main>

  <footer class="site-footer">
    <div class="container board-container footer-inner">
      <span>Built from Markdown &amp; verified checkpoints in <code>crypto-interp</code>.</span>
      <span>Hover highlights: teal = builds on · amber = built on by.</span>
    </div>
  </footer>

  <script>
  const preview = document.getElementById('tile-preview');
  const defaultPreview = preview ? preview.textContent.trim() : '';
  const allTiles = Array.from(document.querySelectorAll('.board-tile'));
  allTiles.forEach(tile => {{
    const show = () => {{
      const pSet = new Set((tile.dataset.parents || '').split(',').filter(Boolean));
      const cSet = new Set((tile.dataset.children || '').split(',').filter(Boolean));
      const hasLinks = pSet.size > 0 || cSet.size > 0;
      allTiles.forEach(other => {{
        other.classList.remove('is-parent', 'is-child', 'is-dimmed');
        if (!hasLinks || other === tile) return;
        if (pSet.has(other.dataset.slug)) other.classList.add('is-parent');
        else if (cSet.has(other.dataset.slug)) other.classList.add('is-child');
        else other.classList.add('is-dimmed');
      }});
      if (preview) {{
        const pLbl = tile.dataset.parentLabels;
        preview.textContent = tile.dataset.lab + ' — ' + tile.dataset.title +
          (pLbl ? '  ·  builds on ' + pLbl : '');
      }}
    }};
    const hide = () => {{
      allTiles.forEach(other => other.classList.remove('is-parent', 'is-child', 'is-dimmed'));
      if (preview) preview.textContent = defaultPreview;
    }};
    tile.addEventListener('mouseenter', show);
    tile.addEventListener('focus', show);
    tile.addEventListener('mouseleave', hide);
    tile.addEventListener('blur', hide);
  }});
  document.querySelectorAll('.filter-pill').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('.filter-pill').forEach(b => b.classList.remove('is-active'));
      btn.classList.add('is-active');
      const dom = btn.dataset.domain;
      allTiles.forEach(tile => {{
        const vis = dom === 'all' || tile.dataset.domain === dom;
        tile.style.display = vis ? '' : 'none';
      }});
    }});
  }});
  </script>
</body>
</html>
"""


def render_note(
    note: Note,
    prev_note: Note | None,
    next_note: Note | None,
    base_url: str,
    *,
    by_num: dict[int, Note] | None = None,
    parent_notes: list[Note] | None = None,
    child_notes: list[Note] | None = None,
) -> str:
    base = base_url.rstrip("/")
    og_img = note.og or f"{note.slug}.png"
    og = _og_meta(
        title=f"{note.title} · crypto-interp",
        description=note.lesson,
        url=f"{base}/notes/{note.slug}.html",
        image_url=f"{base}/og/{og_img}",
        page_type="article",
    )

    repro_block = ""
    if note.repro:
        repro_block = f"""\
<aside class="repro-box">
  <div class="repro-head">Reproduce from the repository</div>
  <pre><code>{html.escape(note.repro)}</code></pre>
</aside>"""

    def _lab_prefix(n: Note) -> str:
        return f"Lab {n.order}" if n.order < 999 else f"Note {html.escape(n.number)}"

    def _conn_chips(items: list[Note], cls: str) -> str:
        chips = []
        for item in items:
            lbl = _lab_prefix(item)
            t_html = _render_inline(item.title)
            chips.append(
                f'<a class="conn-chip {cls}" href="{html.escape(item.slug)}.html">'
                f'<span class="conn-num">{lbl}</span>'
                f'<span class="conn-title">{t_html}</span></a>'
            )
        return "".join(chips)

    p_list = parent_notes or []
    c_list = child_notes or []
    conn_rows: list[str] = []
    if p_list:
        conn_rows.append(
            '<div class="conn-row">'
            '<span class="conn-label">Builds on</span>'
            f'<div class="conn-chips">{_conn_chips(p_list, "is-parent")}</div>'
            "</div>"
        )
    if c_list:
        conn_rows.append(
            '<div class="conn-row">'
            '<span class="conn-label">Built on by</span>'
            f'<div class="conn-chips">{_conn_chips(c_list, "is-child")}</div>'
            "</div>"
        )
    connections_html = (
        f'<div class="note-connections">{"".join(conn_rows)}</div>' if conn_rows else ""
    )

    def _pager(n: Note | None, cls: str, label: str) -> str:
        if n is None:
            return "<span></span>"
        title_html = f"{_lab_prefix(n)} · {_render_inline(n.title)}"
        return (
            f'<a class="pager-link {cls}" href="{html.escape(n.slug)}.html">'
            f'<span class="pager-dir">{label}</span>'
            f'<span class="pager-title">{title_html}</span>'
            f"</a>"
        )

    prev_link = _pager(prev_note, "pager-prev", "← Previous")
    next_link = _pager(next_note, "pager-next", "Next →")
    exp_badges = "".join(
        f'<span class="meta-chip">{html.escape(e)}</span>' for e in note.experiments
    )
    lab_heading = f"LAB {note.order}" if note.order < 999 else f"NOTE {html.escape(note.number)}"
    lesson_html = _render_inline(note.lesson)
    body_html = note.body_html
    if by_num:
        lesson_html = autolink_lab_refs(lesson_html, note, by_num)
        body_html = autolink_lab_refs(body_html, note, by_num)

    # Extract h2 section headings for a quiet margin outline ("On this lab")
    toc_items = []
    for m_h2 in re.finditer(r'<h2 id="([^"]+)">(.*?)</h2>', body_html):
        hid, htitle = m_h2.groups()
        toc_items.append(f'<a class="margin-toc-link" href="#{hid}">{htitle}</a>')
    toc_html = (
        '<div class="margin-card">'
        '<div class="margin-card-head">On this lab</div>'
        f'<nav class="margin-toc">{"".join(toc_items)}</nav>'
        "</div>"
        if toc_items
        else ""
    )

    margin_rail = (
        f'<aside class="note-header-margin" aria-label="Lab connections and outline">'
        f"{connections_html}{toc_html}</aside>"
        if (connections_html or toc_html)
        else ""
    )

    return f"""\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(note.title)} · crypto-interp</title>
{og}
{KATEX_HEAD}
<link rel="stylesheet" href="../assets/style.css">
</head>
<body class="page-note">
  <nav class="note-topbar">
    <div class="topbar-inner">
      <a class="back-link" href="../index.html">← Research Board</a>
      <span class="topbar-crumb">{lab_heading} · {html.escape(note.domain)}</span>
      <div class="topbar-actions">
        <button class="copy-link-btn" type="button" data-copy-url>Copy link</button>
        <a class="topbar-gh" href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub</a>
      </div>
    </div>
  </nav>

  <article class="note-article">
    <header class="note-header-grid">
      <div class="note-header-main">
        <div class="note-kicker-row">
          <span class="note-num">{lab_heading}</span>
          <span class="note-domain">{html.escape(note.domain)}</span>
          <span class="note-date">{html.escape(note.date)}</span>
        </div>
        <h1 class="note-title">{_render_inline(note.title)}</h1>
        {f'<p class="note-subtitle">{_render_inline(note.subtitle)}</p>' if note.subtitle else ""}
        <div class="note-lesson-box">
          <div class="lesson-label">The Lesson</div>
          <p class="lesson-text">{lesson_html}</p>
        </div>
        <div class="note-meta-bar">
          <span class="meta-metric">{html.escape(note.metric)}</span>
          <div class="meta-chips">{exp_badges}</div>
        </div>
      </div>
      {margin_rail}
    </header>

    <div class="note-body">
      {body_html}
      {repro_block}
    </div>

    <nav class="note-pager" aria-label="Adjacent notes">
      {prev_link}
      {next_link}
    </nav>
  </article>

  <footer class="site-footer">
    <div class="container note-footer-inner">
      <a href="../index.html">← All labs on the Research Board</a>
      <a href="{GITHUB_URL}" target="_blank" rel="noopener">crypto-interp on GitHub</a>
    </div>
  </footer>

  <script src="../assets/charts.js"></script>
  <script>
  document.querySelectorAll('[data-copy-url]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const url = window.location.href;
      if (navigator.clipboard) {{
        navigator.clipboard.writeText(url).then(() => {{
          const orig = btn.textContent;
          btn.textContent = 'Copied!';
          setTimeout(() => (btn.textContent = orig), 1400);
        }});
      }}
    }});
  }});
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Build orchestration
# ---------------------------------------------------------------------------


def load_notes(notes_dir: Path) -> list[Note]:
    notes: list[Note] = []
    for path in sorted(notes_dir.glob("*.md")):
        if path.name.startswith("_"):
            continue
        raw = path.read_text(encoding="utf-8")
        meta, body_md = parse_frontmatter(raw)
        slug = meta.get("slug") or path.stem
        m_num = re.match(r"^(\d+)", slug)
        default_order = int(m_num.group(1)) if m_num else 999
        order = int(meta.get("order", default_order))
        number = meta.get("number") or (f"{default_order:02d}" if m_num else "—")
        exps = [x.strip() for x in meta.get("experiments", "").split(",") if x.strip()]
        builds_on = [x.strip() for x in meta.get("builds_on", "").split(",") if x.strip()]
        notes.append(
            Note(
                slug=slug,
                order=order,
                number=number,
                title=meta.get("title", slug),
                subtitle=meta.get("subtitle", ""),
                date=meta.get("date", ""),
                domain=meta.get("domain", "Research Note"),
                lesson=meta.get("lesson", ""),
                metric=meta.get("metric", ""),
                experiments=exps,
                builds_on=builds_on,
                thumb=meta.get("thumb", ""),
                og=meta.get("og", f"{slug}.png"),
                repro=meta.get("repro", ""),
                body_md=body_md,
                body_html=markdown_to_html(body_md),
            )
        )
    notes.sort(key=lambda x: (x.order, x.slug))
    return notes


def build_site(
    site_dir: Path = REPO / "site",
    out_dir: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> dict[str, Any]:
    out = out_dir or (site_dir / "dist")
    if out.exists():
        shutil.rmtree(out)
    (out / "notes").mkdir(parents=True, exist_ok=True)

    # Copy static assets, exported JSON data, optional static figures, and social OG PNGs
    for sub in ("assets", "data", "img", "og"):
        src = site_dir / sub
        if src.exists():
            shutil.copytree(src, out / sub)

    notes = load_notes(site_dir / "notes")
    og_dir = site_dir / "og"
    for note in notes:
        if not (og_dir / note.og).is_file():
            note.og = "board.png"
    by_num, parents, children = resolve_lab_graph(notes)
    (out / "index.html").write_text(
        render_board(notes, base_url, parents=parents, children=children), encoding="utf-8"
    )

    for idx, note in enumerate(notes):
        prev_n = notes[idx - 1] if idx > 0 else None
        next_n = notes[idx + 1] if idx + 1 < len(notes) else None
        html_str = render_note(
            note,
            prev_n,
            next_n,
            base_url,
            by_num=by_num,
            parent_notes=parents[note.slug],
            child_notes=children[note.slug],
        )
        (out / "notes" / f"{note.slug}.html").write_text(html_str, encoding="utf-8")

    # Add .nojekyll so GitHub Pages serves everything cleanly as raw static HTML
    (out / ".nojekyll").write_text("", encoding="utf-8")

    return {"out_dir": str(out), "n_notes": len(notes), "slugs": [n.slug for n in notes]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the crypto-interp static Research Board site.")
    ap.add_argument("--site-dir", type=Path, default=REPO / "site")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL)
    args = ap.parse_args()
    res = build_site(site_dir=args.site_dir, out_dir=args.out_dir, base_url=args.base_url)
    print(f"Built {res['n_notes']} notes into {res['out_dir']} ({', '.join(res['slugs'])})")


if __name__ == "__main__":
    main()

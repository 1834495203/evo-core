"""Strongly-typed literature full-text fetcher and semantic document parser (zero untyped dicts)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import html
import io
from pathlib import Path
import re
import time
from urllib.parse import quote
import xml.etree.ElementTree as ET

import httpx

from ..config import LiteraturePolicyConfig
from ..domain.models import FetchedPaper, ReadingDepth

_USER_AGENT = "EvoCore-Research-Agent/0.2"
_TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/)?(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)(?:\.pdf)?",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "by", "do", "does", "for", "how", "in", "is", "of",
        "on", "or", "the", "to", "use", "what", "when", "where", "which", "with",
    }
)


class BlockKind(StrEnum):
    HEADING = "heading"
    EQUATION = "equation"
    TABLE = "table"
    TEXT = "text"


@dataclass(frozen=True)
class CharSpan:
    start: int
    end: int


@dataclass(frozen=True)
class SemanticBlock:
    id: int
    kind: BlockKind
    section: str
    start: int
    end: int
    text: str
    heading_level: int = 0
    heading_title: str = ""


@dataclass(frozen=True)
class DocumentSection:
    title: str
    level: int
    start: int
    end: int
    chars: int


@dataclass(frozen=True)
class DocumentTable:
    index: int
    section: str
    caption: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class DocumentEquation:
    index: int
    section: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class DocumentStructure:
    blocks: tuple[SemanticBlock, ...]
    sections: tuple[DocumentSection, ...]
    tables: tuple[DocumentTable, ...]
    equations: tuple[DocumentEquation, ...]


@dataclass(frozen=True)
class ExcerptSlice:
    text: str
    locator: str
    next_offset: int | None
    spans: tuple[CharSpan, ...]


@dataclass(frozen=True)
class _LatexPlaceholder:
    token: str
    latex: str


def extract_arxiv_id(raw: str) -> str | None:
    text = raw.strip()
    if text.lower().startswith("arxiv:"):
        text = text.split(":", 1)[1].strip()
    m = _ARXIV_ID_RE.search(text)
    return m.group(1) if m else None


def _clean_latex(raw_tex: str) -> str:
    tex = " ".join(str(raw_tex or "").split()).strip()
    if tex.startswith("$$") and tex.endswith("$$") and len(tex) > 4:
        tex = tex[2:-2].strip()
    elif tex.startswith("$") and tex.endswith("$") and len(tex) > 2:
        tex = tex[1:-1].strip()
    return tex


def strip_html(raw: str) -> str:
    try:
        from bs4 import BeautifulSoup  # type: ignore[import-not-found]
    except Exception:
        BeautifulSoup = None

    if BeautifulSoup is not None:
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup.find_all(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "button", "svg", "dialog"]):
            tag.decompose()
        for selector in (
            ".ltx_page_navbar",
            ".ltx_page_footer",
            ".ar5iv-footer",
            "#header",
            "#footer",
            ".mobile-header",
            ".desktop_header",
            "[role='navigation']",
            "[role='banner']",
            "[role='contentinfo']",
            ".ltx_ERROR",
        ):
            for el in soup.select(selector):
                el.decompose()

        root = soup
        for candidate_sel in ("article", "main", ".ltx_page_content", ".ltx_document"):
            cand = soup.select_one(candidate_sel)
            if cand is not None and len(cand.get_text(" ", strip=True)) >= 300:
                root = cand
                break

        placeholders: list[_LatexPlaceholder] = []
        for idx, math_el in enumerate(list(root.find_all("math"))):
            tex = str(math_el.get("alttext") or "").strip()
            if not tex:
                ann = math_el.find("annotation", encoding=re.compile(r"x-tex|latex", re.I))
                if ann is not None:
                    tex = ann.get_text(" ", strip=True)
            tex = _clean_latex(tex)
            if not tex:
                continue
            parent_classes = " ".join(
                cls for p in math_el.parents if getattr(p, "get", None) for cls in (p.get("class") or ())
            )
            is_display = (
                str(math_el.get("display") or "").lower() == "block"
                or "ltx_equation" in parent_classes
                or "ltx_eqn_table" in parent_classes
            )
            token = f"EVOLATEXPH{idx}END"
            latex_str = f"\n$$\n{tex}\n$$\n" if is_display else f"${tex}$"
            placeholders.append(_LatexPlaceholder(token=token, latex=latex_str))
            math_el.replace_with(soup.new_string(f" {token} " if is_display else token))

        for eq_tbl in list(root.select("table.ltx_equation, table.ltx_eqn_table, table.ltx_equationgroup")):
            eq_text = " ".join(eq_tbl.get_text(" ", strip=True).split())
            if eq_text:
                p_tag = soup.new_tag("p")
                p_tag.string = eq_text
                eq_tbl.replace_with(p_tag)

        html_str = str(root)
        try:
            from markdownify import markdownify

            text = markdownify(html_str, heading_style="ATX")
        except Exception:
            text = root.get_text("\n", strip=True)
        for ph in placeholders:
            text = text.replace(ph.token, ph.latex)
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    try:
        from markdownify import markdownify

        return markdownify(raw)
    except Exception:
        cleaned = _TAG_RE.sub(" ", raw)
        cleaned = _HTML_RE.sub(" ", cleaned)
        cleaned = html.unescape(cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()


def _strip_repeated_headers_footers(pages_lines: list[list[str]]) -> list[list[str]]:
    if len(pages_lines) < 3:
        return pages_lines
    top_counts: Counter[str] = Counter()
    bot_counts: Counter[str] = Counter()
    for lines in pages_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if non_empty:
            top_counts[non_empty[0]] += 1
            if len(non_empty) > 1:
                bot_counts[non_empty[-1]] += 1
    threshold = max(2, len(pages_lines) // 2)
    bad_tops = {ln for ln, c in top_counts.items() if c >= threshold and len(ln) <= 120}
    bad_bots = {ln for ln, c in bot_counts.items() if c >= threshold and len(ln) <= 120}
    cleaned_pages: list[list[str]] = []
    for lines in pages_lines:
        out: list[str] = []
        non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
        first_idx = non_empty_indices[0] if non_empty_indices else -1
        last_idx = non_empty_indices[-1] if non_empty_indices else -1
        for i, ln in enumerate(lines):
            s = ln.strip()
            if i == first_idx and s in bad_tops:
                continue
            if i == last_idx and s in bad_bots:
                continue
            out.append(ln)
        cleaned_pages.append(out)
    return cleaned_pages


def _format_markdown_table(rows: list[list[object]]) -> str:
    if not rows:
        return ""
    norm_rows = [
        [(" ".join(str(c or "").split())).replace("|", "\\|") for c in row]
        for row in rows
        if any(c is not None and str(c).strip() for c in row)
    ]
    if not norm_rows:
        return ""
    ncols = max(len(r) for r in norm_rows)
    padded = [r + [""] * (ncols - len(r)) for r in norm_rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _sort_pdf_blocks_two_column(blocks: list[tuple[float, float, float, float, str]], page_width: float) -> list[str]:
    if not blocks:
        return []
    mid = page_width * 0.5
    left = [b for b in blocks if b[2] <= mid + page_width * 0.06]
    right = [b for b in blocks if b[0] >= mid - page_width * 0.06 and b not in left]
    spanning = [b for b in blocks if b not in left and b not in right]
    if len(left) >= 2 and len(right) >= 2:
        left_top = min(b[1] for b in left)
        top_span = sorted([b for b in spanning if b[3] <= left_top + 10], key=lambda b: (b[1], b[0]))
        bot_span = sorted([b for b in spanning if b not in top_span], key=lambda b: (b[1], b[0]))
        ordered = (
            top_span
            + sorted(left, key=lambda b: (b[1], b[0]))
            + sorted(right, key=lambda b: (b[1], b[0]))
            + bot_span
        )
    else:
        ordered = sorted(blocks, key=lambda b: (b[1], b[0]))
    return [b[4].strip() for b in ordered if b[4].strip()]


def extract_pdf_text(data: bytes) -> str:
    """Extract page-indexed text (with tables and two-column ordering) from PDF bytes."""
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(stream=data, filetype="pdf")
        raw_pages: list[list[str]] = []
        for page in doc:
            table_texts: list[str] = []
            table_rects: list[tuple[float, float, float, float]] = []
            if hasattr(page, "find_tables"):
                try:
                    found = page.find_tables()
                    for tbl in getattr(found, "tables", ()) or ():
                        md_tbl = _format_markdown_table(tbl.extract())
                        if md_tbl:
                            table_texts.append(md_tbl)
                            bx = tbl.bbox
                            table_rects.append((float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])))
                except Exception:
                    pass
            blocks_raw = page.get_text("blocks") or []
            text_blocks: list[tuple[float, float, float, float, str]] = []
            for blk in blocks_raw:
                if len(blk) >= 7 and blk[6] != 0:
                    continue
                x0, y0, x1, y1, btxt = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), str(blk[4] or "")
                if any(
                    x0 >= r[0] - 4 and y0 >= r[1] - 4 and x1 <= r[2] + 4 and y1 <= r[3] + 4
                    for r in table_rects
                ):
                    continue
                if btxt.strip():
                    text_blocks.append((x0, y0, x1, y1, btxt))
            sorted_blocks = _sort_pdf_blocks_two_column(text_blocks, float(page.rect.width or 600.0))
            combined = "\n\n".join(sorted_blocks + table_texts)
            raw_pages.append(combined.splitlines())

        cleaned_pages = _strip_repeated_headers_footers(raw_pages)
        pages: list[str] = []
        for idx, lines in enumerate(cleaned_pages, start=1):
            txt = re.sub(r"(\w)-\n(\w)", r"\1\2", "\n".join(lines)).strip()
            if txt:
                pages.append(f"[Page {idx}]\n{txt}")
        if pages:
            return "\n\n".join(pages)
    except Exception:
        pass

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        raw_pages = []
        for page in reader.pages:
            try:
                txt = (page.extract_text(extraction_mode="layout") or "").strip()
            except Exception:
                txt = (page.extract_text() or "").strip()
            raw_pages.append(txt.splitlines())
        cleaned_pages = _strip_repeated_headers_footers(raw_pages)
        pages = []
        for idx, lines in enumerate(cleaned_pages, start=1):
            txt = re.sub(r"(\w)-\n(\w)", r"\1\2", "\n".join(lines)).strip()
            txt = re.sub(r"\n{3,}", "\n\n", txt)
            if txt:
                pages.append(f"[Page {idx}]\n{txt}")
        return "\n\n".join(pages)
    except Exception:
        return ""


def split_semantic_blocks(full_text: str) -> tuple[SemanticBlock, ...]:
    blocks: list[SemanticBlock] = []
    lines = full_text.splitlines(keepends=True)
    n = len(lines)
    pos = 0
    i = 0
    current_section = ""

    def _push(
        kind: BlockKind,
        start: int,
        end: int,
        buf: list[str],
        *,
        heading_level: int = 0,
        heading_title: str = "",
    ) -> None:
        raw_txt = "".join(buf)
        stripped = raw_txt.strip()
        if not stripped:
            return
        lead_ws = len(raw_txt) - len(raw_txt.lstrip())
        trail_ws = len(raw_txt) - len(raw_txt.rstrip())
        b_start = start + lead_ws
        b_end = max(b_start, end - trail_ws)
        blocks.append(
            SemanticBlock(
                id=len(blocks) + 1,
                kind=kind,
                section=current_section,
                start=b_start,
                end=b_end,
                text=stripped,
                heading_level=heading_level,
                heading_title=heading_title,
            )
        )

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            pos += len(line)
            i += 1
            continue

        hm = _HEADING_RE.match(stripped)
        if hm:
            current_section = hm.group(2).strip()
            b_start = pos
            pos += len(line)
            i += 1
            _push(
                BlockKind.HEADING,
                b_start,
                pos,
                [line],
                heading_level=len(hm.group(1)),
                heading_title=current_section,
            )
            continue

        if stripped.startswith("$$"):
            b_start = pos
            buf = [line]
            pos += len(line)
            i += 1
            if not (stripped.endswith("$$") and len(stripped) > 2):
                while i < n:
                    nxt = lines[i]
                    buf.append(nxt)
                    pos += len(nxt)
                    i += 1
                    if "$$" in nxt:
                        break
            _push(BlockKind.EQUATION, b_start, pos, buf)
            continue

        if _TABLE_LINE_RE.match(line):
            b_start = pos
            buf = [line]
            pos += len(line)
            i += 1
            while i < n and _TABLE_LINE_RE.match(lines[i]):
                buf.append(lines[i])
                pos += len(lines[i])
                i += 1
            _push(BlockKind.TABLE, b_start, pos, buf)
            continue

        b_start = pos
        buf = [line]
        pos += len(line)
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if not nxt_s or _HEADING_RE.match(nxt_s) or nxt_s.startswith("$$") or _TABLE_LINE_RE.match(nxt):
                break
            buf.append(nxt)
            pos += len(nxt)
            i += 1
        _push(BlockKind.TEXT, b_start, pos, buf)

    return tuple(blocks)


def parse_document_structure(full_text: str) -> DocumentStructure:
    blocks = split_semantic_blocks(full_text)
    sections: list[DocumentSection] = []
    heading_indices = [idx for idx, b in enumerate(blocks) if b.kind == BlockKind.HEADING]
    total_len = len(full_text)
    for pos_idx, b_idx in enumerate(heading_indices):
        hb = blocks[b_idx]
        next_start = blocks[heading_indices[pos_idx + 1]].start if pos_idx + 1 < len(heading_indices) else total_len
        sections.append(
            DocumentSection(
                title=hb.heading_title or hb.text,
                level=hb.heading_level or 1,
                start=hb.start,
                end=next_start,
                chars=max(0, next_start - hb.start),
            )
        )

    tables: list[DocumentTable] = []
    for idx, b in enumerate(blocks):
        if b.kind != BlockKind.TABLE:
            continue
        caption = ""
        if idx > 0 and re.search(r"\btable\s+\d+", blocks[idx - 1].text, re.I):
            caption = blocks[idx - 1].text[:200]
        elif idx + 1 < len(blocks) and re.search(r"\btable\s+\d+", blocks[idx + 1].text, re.I):
            caption = blocks[idx + 1].text[:200]
        tables.append(
            DocumentTable(
                index=len(tables) + 1,
                section=b.section,
                caption=caption,
                start=b.start,
                end=b.end,
                text=b.text,
            )
        )

    equations: list[DocumentEquation] = [
        DocumentEquation(
            index=eq_idx,
            section=b.section,
            start=b.start,
            end=b.end,
            text=b.text,
        )
        for eq_idx, b in enumerate((blk for blk in blocks if blk.kind == BlockKind.EQUATION), start=1)
    ]

    return DocumentStructure(
        blocks=blocks,
        sections=tuple(sections),
        tables=tuple(tables),
        equations=tuple(equations),
    )


def format_outline(full_text: str, *, max_chars: int = 8000) -> str:
    struct = parse_document_structure(full_text)
    lines = [f"# Document Outline (total_chars={len(full_text)})", "", "## Sections"]
    if struct.sections:
        for s in struct.sections[:60]:
            indent = "  " * max(0, s.level - 1)
            lines.append(f"{indent}- {s.title} (chars {s.start}–{s.end}, {s.chars} chars)")
    else:
        lines.append("- (no markdown headings detected)")
    lines.extend(["", f"## Tables ({len(struct.tables)})"])
    for t in struct.tables[:25]:
        cap = f" — {t.caption}" if t.caption else ""
        lines.append(f"- Table #{t.index} [{t.section or 'root'}] (chars {t.start}–{t.end}){cap}")
    lines.extend(["", f"## Display Equations ({len(struct.equations)})"])
    for eq in struct.equations[:30]:
        preview = " ".join(eq.text.split())[:100]
        lines.append(f"- Eq #{eq.index} [{eq.section or 'root'}] (chars {eq.start}–{eq.end}): {preview}")
    return "\n".join(lines)[:max_chars]


def _paginate_items(items: list[str], *, offset: int = 0, cap: int = 8000, empty_msg: str) -> tuple[str, int | None]:
    if not items:
        return empty_msg, None
    start_idx = max(0, min(len(items), int(offset)))
    chosen: list[str] = []
    used = 0
    next_idx: int | None = None
    for idx in range(start_idx, len(items)):
        chunk = items[idx]
        if chosen and used + len(chunk) + 2 > cap:
            next_idx = idx
            break
        chosen.append(chunk[:cap] if not chosen and len(chunk) > cap else chunk)
        used += len(chosen[-1]) + 2
    return "\n\n".join(chosen), next_idx


def format_tables(full_text: str, *, offset: int = 0, cap: int = 8000) -> tuple[str, int | None]:
    struct = parse_document_structure(full_text)
    items: list[str] = []
    for t in struct.tables:
        hdr = f"### Table #{t.index} [{t.section or 'root'}] (chars {t.start}–{t.end})"
        if t.caption:
            hdr += f"\nCaption: {t.caption}"
        items.append(f"{hdr}\n\n{t.text}")
    return _paginate_items(items, offset=offset, cap=cap, empty_msg="No markdown tables detected in this paper.")


def format_equations(full_text: str, *, offset: int = 0, cap: int = 8000) -> tuple[str, int | None]:
    struct = parse_document_structure(full_text)
    items = [
        f"### Eq #{eq.index} [{eq.section or 'root'}] (chars {eq.start}–{eq.end})\n{eq.text}"
        for eq in struct.equations
    ]
    return _paginate_items(items, offset=offset, cap=cap, empty_msg="No display equations detected in this paper.")


def extract_section_text(
    full_text: str,
    section_query: str,
    *,
    offset: int = 0,
    cap: int = 8000,
) -> ExcerptSlice:
    struct = parse_document_structure(full_text)
    q = section_query.strip().lower()
    matched = [s for s in struct.sections if q in s.title.lower()]
    if not matched:
        return ExcerptSlice(
            text=f"No section matching '{section_query}'.",
            locator="section not found",
            next_offset=None,
            spans=(),
        )
    sec = matched[0]
    rel_off = max(0, int(offset))
    slice_start = sec.start + rel_off if rel_off < (sec.end - sec.start) else sec.start
    slice_end = min(sec.end, slice_start + cap)
    next_off = (slice_end - sec.start) if slice_end < sec.end else None
    return ExcerptSlice(
        text=full_text[slice_start:slice_end],
        locator=f"section '{sec.title}' (chars {slice_start}–{slice_end})",
        next_offset=next_off,
        spans=(CharSpan(start=slice_start, end=slice_end),),
    )


def select_focused_excerpt(
    full_text: str,
    focus_query: str,
    cap: int,
    *,
    offset: int = 0,
    policy: LiteraturePolicyConfig | None = None,
) -> ExcerptSlice:
    pol = policy or LiteraturePolicyConfig()
    cleaned = full_text.strip()
    if not cleaned:
        return ExcerptSlice(text="", locator="empty", next_offset=None, spans=())
    if not focus_query.strip():
        start = max(0, min(len(cleaned), int(offset)))
        snippet = cleaned[start : start + cap]
        end = start + len(snippet)
        next_off = end if end < len(cleaned) else None
        if next_off is not None:
            snippet += f"\n\n... [truncated at {end} of {len(cleaned)} chars]"
        return ExcerptSlice(
            text=snippet,
            locator=f"chars {start}–{end}",
            next_offset=next_off,
            spans=(CharSpan(start=start, end=end),),
        )

    terms: list[str] = []
    for tok in re.split(r"\W+", focus_query.lower()):
        if len(tok) >= 2 and tok not in _STOPWORDS and tok not in terms:
            terms.append(tok)

    blocks = split_semantic_blocks(full_text)
    scored: list[tuple[int, int, SemanticBlock]] = []
    for idx, blk in enumerate(blocks):
        low = blk.text.lower()
        counts = [low.count(t) for t in terms]
        score = sum(4 + min(count, 3) for count in counts if count)
        if score > 0:
            scored.append((score, idx, blk))
    scored.sort(key=lambda x: (-x[0], x[1]))

    if not scored:
        start = max(0, min(len(cleaned), int(offset)))
        snippet = cleaned[start : start + cap]
        end = start + len(snippet)
        next_off = end if end < len(cleaned) else None
        if next_off is not None:
            snippet += f"\n\n... [no exact keyword matches for '{focus_query}'; showing chars {start}–{end}]"
        return ExcerptSlice(
            text=snippet,
            locator=f"no query hit (chars {start}–{end})",
            next_offset=next_off,
            spans=(CharSpan(start=start, end=end),),
        )

    cursor = max(0, int(offset))
    if 0 < cursor < len(scored):
        remaining_hits = scored[cursor:]
    elif cursor >= len(scored):
        remaining_hits = [s for s in scored if s[2].start >= cursor] or scored
    else:
        remaining_hits = scored

    parts: list[str] = []
    spans: list[CharSpan] = []
    if cursor == 0:
        lead_len = min(pol.opening_context_max_chars, cap // 4)
        lead = cleaned[:lead_len]
        parts.append(f"## Opening Context\n{lead}")
        if lead_len > 0:
            spans.append(CharSpan(start=0, end=lead_len))
    parts.append("## Focused Excerpts")
    used_len = len("\n\n".join(parts))
    hit_locs: list[str] = []
    returned_count = 0
    for _, _, blk in remaining_hits:
        chunk = blk.text
        page_match = re.search(r"\[Page \d+\]", chunk)
        sec_tag = f" | {blk.section}" if blk.section else ""
        loc = (page_match.group(0) if page_match else f"block#{blk.id}") + sec_tag
        header = f"### Match ({loc})\n"
        is_rich = blk.kind in {BlockKind.TABLE, BlockKind.EQUATION}
        per_block_cap = pol.table_block_char_cap if is_rich else pol.text_block_char_cap
        remaining = min(per_block_cap, cap - used_len - len(header) - 2)
        if remaining <= 0:
            break
        if is_rich and len(chunk) <= remaining:
            piece = chunk
            piece_start, piece_end = blk.start, blk.end
        else:
            low = chunk.lower()
            target = max((t for t in terms if t in low), key=len, default="")
            hit = low.find(target) if target else 0
            local_start = max(0, hit - remaining // 4)
            piece = chunk[local_start : local_start + remaining]
            piece_start = blk.start + local_start
            piece_end = min(blk.end, piece_start + len(piece))
        block_str = header + piece
        parts.append(block_str)
        used_len += len(block_str) + 2
        hit_locs.append(loc)
        spans.append(CharSpan(start=piece_start, end=piece_end))
        returned_count += 1

    base_idx = cursor if (0 < cursor < len(scored)) else 0
    next_cursor = base_idx + returned_count
    next_off = next_cursor if next_cursor < len(scored) and returned_count > 0 else None
    return ExcerptSlice(
        text="\n\n".join(parts),
        locator=", ".join(hit_locs[:5]) or "matched blocks",
        next_offset=next_off,
        spans=tuple(spans),
    )


class PaperContentFetcher:
    """Injectable paper content fetcher governed by LiteraturePolicyConfig."""

    def __init__(self, policy: LiteraturePolicyConfig | None = None) -> None:
        self._policy = policy or LiteraturePolicyConfig()

    def _http_get(self, url: str, *, timeout: float) -> httpx.Response:
        last_exc: Exception | None = None
        max_attempts = self._policy.http_max_attempts
        for attempt in range(max_attempts):
            try:
                with httpx.Client(
                    timeout=timeout,
                    follow_redirects=True,
                    headers=[("User-Agent", _USER_AGENT)],
                ) as client:
                    resp = client.get(url)
                    if resp.status_code in {429, 503} and attempt + 1 < max_attempts:
                        time.sleep(self._policy.rate_limit_backoff_seconds * (attempt + 1))
                        continue
                    return resp
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    time.sleep(self._policy.transport_backoff_seconds * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def fetch(self, identifier_or_url: str, *, workspace: Path | None = None) -> FetchedPaper:
        raw = identifier_or_url.strip()
        is_remote = raw.startswith(("http://", "https://"))
        arxiv_id = extract_arxiv_id(raw)
        timeout = self._policy.fetch_timeout_seconds
        min_chars = self._policy.fulltext_min_chars

        # 1. Local file lookup
        if workspace is not None and not is_remote:
            ws = Path(workspace).resolve()
            for cand in (ws / raw.lstrip("/"), ws / "literature_db" / raw):
                try:
                    resolved = cand.resolve()
                    resolved.relative_to(ws)
                except Exception:
                    continue
                if resolved.is_file():
                    suffix = resolved.suffix.lower()
                    if suffix == ".pdf":
                        text = extract_pdf_text(resolved.read_bytes())
                    elif suffix in {".html", ".htm"}:
                        text = strip_html(resolved.read_text(encoding="utf-8", errors="replace"))
                    else:
                        text = resolved.read_text(encoding="utf-8", errors="replace")
                    depth = ReadingDepth.FULLTEXT_READ if len(text.strip()) >= min_chars else ReadingDepth.ABSTRACT_ONLY
                    rel_posix = resolved.relative_to(ws).as_posix()
                    return FetchedPaper(
                        paper_key=resolved.stem,
                        title=resolved.stem,
                        url=f"local://{rel_posix}",
                        text=text,
                        reading_depth=depth,
                        locator=f"local:{rel_posix}",
                    )

        # 2. arXiv ID resolution
        if arxiv_id and (not is_remote or "arxiv.org" in raw.lower() or "ar5iv" in raw.lower()):
            abs_url = f"https://arxiv.org/abs/{arxiv_id}"
            title = f"arXiv:{arxiv_id}"
            abstract = ""
            try:
                meta_url = f"https://export.arxiv.org/api/query?id_list={quote(arxiv_id)}"
                meta_resp = self._http_get(meta_url, timeout=timeout)
                if meta_resp.status_code == 200:
                    atom_ns = "{http://www.w3.org/2005/Atom}"
                    root = ET.fromstring(meta_resp.text)
                    entry = root.find(f"{atom_ns}entry")
                    if entry is not None:
                        title = " ".join((entry.findtext(f"{atom_ns}title", "") or title).split())
                        abstract = " ".join((entry.findtext(f"{atom_ns}summary", "") or "").split())
            except Exception:
                pass

            paper_key = f"arxiv_{arxiv_id.replace('/', '_')}"
            for html_url in (f"https://arxiv.org/html/{arxiv_id}", f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}"):
                try:
                    hresp = self._http_get(html_url, timeout=timeout)
                    if hresp.status_code == 200 and "<html" in hresp.text[:2000].lower():
                        body = strip_html(hresp.text)
                        if len(body.strip()) >= min_chars:
                            return FetchedPaper(
                                paper_key=paper_key,
                                title=title,
                                url=abs_url,
                                text=f"# {title}\nURL: {abs_url}\n\n{body}",
                                reading_depth=ReadingDepth.FULLTEXT_READ,
                                locator=f"fulltext HTML ({html_url})",
                            )
                except Exception:
                    continue

            try:
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                presp = self._http_get(pdf_url, timeout=max(timeout, self._policy.pdf_fetch_min_timeout_seconds))
                if presp.status_code == 200 and presp.content.startswith(b"%PDF"):
                    pdf_text = extract_pdf_text(presp.content)
                    if len(pdf_text.strip()) >= min_chars:
                        return FetchedPaper(
                            paper_key=paper_key,
                            title=title,
                            url=abs_url,
                            text=f"# {title}\nURL: {abs_url}\n\n{pdf_text}",
                            reading_depth=ReadingDepth.FULLTEXT_READ,
                            locator=f"fulltext PDF ({pdf_url})",
                        )
            except Exception:
                pass

            if abstract:
                return FetchedPaper(
                    paper_key=paper_key,
                    title=title,
                    url=abs_url,
                    text=f"# {title}\nURL: {abs_url}\n\n[reading_depth=abstract_only: full HTML/PDF unavailable]\n\n{abstract}",
                    reading_depth=ReadingDepth.ABSTRACT_ONLY,
                    locator="arXiv abstract",
                )
            raise RuntimeError(f"Could not retrieve arXiv paper '{arxiv_id}'.")

        # 3. Direct HTTP/HTTPS URL
        if is_remote:
            resp = self._http_get(raw, timeout=max(timeout, self._policy.url_fetch_min_timeout_seconds))
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            if "pdf" in ctype or raw.lower().endswith(".pdf") or resp.content[:4] == b"%PDF":
                text = extract_pdf_text(resp.content)
                if not text.strip():
                    raise RuntimeError(f"Downloaded PDF from {raw} but could not extract readable text.")
            elif "text/plain" in ctype or "json" in ctype or "markdown" in ctype:
                text = resp.text
            else:
                text = strip_html(resp.text)
            depth = ReadingDepth.FULLTEXT_READ if len(text.strip()) >= min_chars else ReadingDepth.ABSTRACT_ONLY
            safe_id = "url_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
            return FetchedPaper(
                paper_key=safe_id,
                title=raw,
                url=raw,
                text=text,
                reading_depth=depth,
                locator=f"{depth.value} ({raw})",
            )

        raise FileNotFoundError(f"Neither a local file nor a valid arXiv ID / URL: {identifier_or_url}")

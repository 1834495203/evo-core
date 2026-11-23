"""Resilient literature & codebase discovery plugin (arXiv, OpenAlex, GitHub, Semantic Scholar, full-text reader)."""

from __future__ import annotations

import hashlib
import html
import io
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from ..protocol import BasePlugin, HookContext, RunState, ToolDef

_USER_AGENT = "EvoCore-Research-Agent/0.1 (mailto:research@example.org)"
_TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/)?(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)(?:\.pdf)?",
    re.IGNORECASE,
)


def _http_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 25.0,
) -> httpx.Response:
    merged_headers = {"User-Agent": _USER_AGENT, **(headers or {})}
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True, headers=merged_headers) as client:
                resp = client.get(url, params=params)
                if resp.status_code in {429, 503} and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return resp
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _clean_latex(raw_tex: str) -> str:
    tex = " ".join(str(raw_tex or "").split()).strip()
    if tex.startswith("$$") and tex.endswith("$$") and len(tex) > 4:
        tex = tex[2:-2].strip()
    elif tex.startswith("$") and tex.endswith("$") and len(tex) > 2:
        tex = tex[1:-1].strip()
    return tex


def _strip_html(raw: str) -> str:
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

        placeholders: dict[str, str] = {}
        for idx, math_el in enumerate(list(root.find_all("math"))):
            tex = (math_el.get("alttext") or "").strip()
            if not tex:
                ann = math_el.find("annotation", attrs={"encoding": re.compile(r"x-tex|latex", re.I)})
                if ann is not None:
                    tex = ann.get_text(" ", strip=True)
            tex = _clean_latex(tex)
            if not tex:
                continue
            parent_classes = " ".join(
                cls for p in math_el.parents if getattr(p, "get", None) for cls in (p.get("class") or [])
            )
            is_display = (
                str(math_el.get("display") or "").lower() == "block"
                or "ltx_equation" in parent_classes
                or "ltx_eqn_table" in parent_classes
            )
            token = f"EVOLATEXPH{idx}END"
            placeholders[token] = f"\n$$\n{tex}\n$$\n" if is_display else f"${tex}$"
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
        for token, latex_str in placeholders.items():
            text = text.replace(token, latex_str)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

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
    from collections import Counter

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
        out = []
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


def _format_markdown_table(rows: list[list[Any]]) -> str:
    if not rows:
        return ""
    norm_rows = [[(" ".join(str(c or "").split())).replace("|", "\\|") for c in row] for row in rows if any(c is not None and str(c).strip() for c in row)]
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
        # Preserve top spanning blocks (e.g. title/abstract), then left col, then right col, then bottom spanning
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


def _extract_pdf_text(data: bytes) -> str:
    """Extract page-indexed text (with tables and column order when supported) from PDF bytes."""
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(stream=data, filetype="pdf")
        raw_pages: list[list[str]] = []
        for page in doc:
            table_texts: list[str] = []
            table_rects: list[Any] = []
            if hasattr(page, "find_tables"):
                try:
                    found = page.find_tables()
                    for tbl in getattr(found, "tables", ()) or ():
                        md_tbl = _format_markdown_table(tbl.extract())
                        if md_tbl:
                            table_texts.append(md_tbl)
                            table_rects.append(tbl.bbox)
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
        pages = []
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
            txt = ""
            try:
                txt = (page.extract_text(extraction_mode="layout") or "").strip()
            except TypeError:
                txt = (page.extract_text() or "").strip()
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


def _reconstruct_openalex_abstract(inv_index: dict[str, list[int]] | None) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""
    max_pos = 0
    for positions in inv_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    words = [""] * (max_pos + 1)
    for word, positions in inv_index.items():
        for pos in positions:
            if 0 <= pos < len(words):
                words[pos] = word
    return " ".join(w for w in words if w).strip()


def _extract_arxiv_id(raw: str) -> str | None:
    text = raw.strip()
    if text.lower().startswith("arxiv:"):
        text = text.split(":", 1)[1].strip()
    m = _ARXIV_ID_RE.search(text)
    if m:
        return m.group(1)
    return None


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")


def _split_semantic_blocks(full_text: str) -> list[dict[str, Any]]:
    """Split markdown/text into blocks with exact character offsets, keeping tables and $$ blocks intact."""
    blocks: list[dict[str, Any]] = []
    lines = full_text.splitlines(keepends=True)
    n = len(lines)
    pos = 0
    i = 0
    current_section = ""

    def _push(kind: str, start: int, end: int, buf: list[str], extra: dict[str, Any] | None = None) -> None:
        raw_txt = "".join(buf)
        stripped = raw_txt.strip()
        if not stripped:
            return
        lead_ws = len(raw_txt) - len(raw_txt.lstrip())
        trail_ws = len(raw_txt) - len(raw_txt.rstrip())
        b_start = start + lead_ws
        b_end = max(b_start, end - trail_ws)
        rec: dict[str, Any] = {
            "id": len(blocks) + 1,
            "kind": kind,
            "section": current_section,
            "start": b_start,
            "end": b_end,
            "text": stripped,
        }
        if extra:
            rec.update(extra)
        blocks.append(rec)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            pos += len(line)
            i += 1
            continue

        # Heading block
        hm = _HEADING_RE.match(stripped)
        if hm:
            current_section = hm.group(2).strip()
            b_start = pos
            pos += len(line)
            i += 1
            _push("heading", b_start, pos, [line], {"level": len(hm.group(1)), "title": current_section})
            continue

        # Display math block $$...$$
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
            _push("equation", b_start, pos, buf)
            continue

        # Markdown table block
        if _TABLE_LINE_RE.match(line):
            b_start = pos
            buf = [line]
            pos += len(line)
            i += 1
            while i < n and _TABLE_LINE_RE.match(lines[i]):
                buf.append(lines[i])
                pos += len(lines[i])
                i += 1
            _push("table", b_start, pos, buf)
            continue

        # Regular paragraph block (split on blank lines, stop before heading/table/$$)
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
        _push("text", b_start, pos, buf)

    return blocks


def parse_document_structure(full_text: str) -> dict[str, Any]:
    """Return sections, tables, and display equations extracted from *full_text*."""
    blocks = _split_semantic_blocks(full_text)
    sections: list[dict[str, Any]] = []
    heading_indices = [idx for idx, b in enumerate(blocks) if b["kind"] == "heading"]
    total_len = len(full_text)
    for pos_idx, b_idx in enumerate(heading_indices):
        hb = blocks[b_idx]
        next_start = blocks[heading_indices[pos_idx + 1]]["start"] if pos_idx + 1 < len(heading_indices) else total_len
        sections.append({
            "title": hb.get("title") or hb["text"],
            "level": hb.get("level", 1),
            "start": hb["start"],
            "end": next_start,
            "chars": max(0, next_start - hb["start"]),
        })

    tables: list[dict[str, Any]] = []
    for idx, b in enumerate(blocks):
        if b["kind"] != "table":
            continue
        caption = ""
        if idx > 0 and re.search(r"\btable\s+\d+", blocks[idx - 1]["text"], re.I):
            caption = blocks[idx - 1]["text"][:200]
        elif idx + 1 < len(blocks) and re.search(r"\btable\s+\d+", blocks[idx + 1]["text"], re.I):
            caption = blocks[idx + 1]["text"][:200]
        tables.append({
            "index": len(tables) + 1,
            "section": b["section"],
            "caption": caption,
            "start": b["start"],
            "end": b["end"],
            "text": b["text"],
        })

    equations: list[dict[str, Any]] = []
    for b in blocks:
        if b["kind"] != "equation":
            continue
        equations.append({
            "index": len(equations) + 1,
            "section": b["section"],
            "start": b["start"],
            "end": b["end"],
            "text": b["text"],
        })

    return {"blocks": blocks, "sections": sections, "tables": tables, "equations": equations}


def format_outline(full_text: str, *, max_chars: int = 8000) -> str:
    struct = parse_document_structure(full_text)
    lines = [f"# Document Outline (total_chars={len(full_text)})", "", "## Sections"]
    if struct["sections"]:
        for s in struct["sections"][:60]:
            indent = "  " * max(0, int(s["level"]) - 1)
            lines.append(f"{indent}- {s['title']} (chars {s['start']}–{s['end']}, {s['chars']} chars)")
    else:
        lines.append("- (no markdown headings detected)")
    lines.extend(["", f"## Tables ({len(struct['tables'])})"])
    for t in struct["tables"][:25]:
        cap = f" — {t['caption']}" if t["caption"] else ""
        lines.append(f"- Table #{t['index']} [{t['section'] or 'root'}] (chars {t['start']}–{t['end']}){cap}")
    lines.extend(["", f"## Display Equations ({len(struct['equations'])})"])
    for eq in struct["equations"][:30]:
        preview = " ".join(eq["text"].split())[:100]
        lines.append(f"- Eq #{eq['index']} [{eq['section'] or 'root'}] (chars {eq['start']}–{eq['end']}): {preview}")
    out = "\n".join(lines)
    return out[:max_chars]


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
    items = []
    for t in struct["tables"]:
        hdr = f"### Table #{t['index']} [{t['section'] or 'root'}] (chars {t['start']}–{t['end']})"
        if t["caption"]:
            hdr += f"\nCaption: {t['caption']}"
        items.append(f"{hdr}\n\n{t['text']}")
    return _paginate_items(items, offset=offset, cap=cap, empty_msg="No markdown tables detected in this paper.")


def format_equations(full_text: str, *, offset: int = 0, cap: int = 8000) -> tuple[str, int | None]:
    struct = parse_document_structure(full_text)
    items = [
        f"### Eq #{eq['index']} [{eq['section'] or 'root'}] (chars {eq['start']}–{eq['end']})\n{eq['text']}"
        for eq in struct["equations"]
    ]
    return _paginate_items(items, offset=offset, cap=cap, empty_msg="No display equations detected in this paper.")


def extract_section_text(
    full_text: str,
    section_query: str,
    *,
    offset: int = 0,
    cap: int = 8000,
) -> tuple[str, str, int | None, list[list[int]]]:
    struct = parse_document_structure(full_text)
    q = section_query.strip().lower()
    matched = [s for s in struct["sections"] if q in s["title"].lower()]
    if not matched:
        return f"No section matching '{section_query}'.", "section not found", None, []
    sec = matched[0]
    sec_start, sec_end = sec["start"], sec["end"]
    rel_off = max(0, int(offset))
    slice_start = sec_start + rel_off if rel_off < (sec_end - sec_start) else sec_start
    slice_end = min(sec_end, slice_start + cap)
    next_off = (slice_end - sec_start) if slice_end < sec_end else None
    return (
        full_text[slice_start:slice_end],
        f"section '{sec['title']}' (chars {slice_start}–{slice_end})",
        next_off,
        [[slice_start, slice_end]],
    )


def _select_focused_excerpt_with_spans(
    full_text: str,
    focus_query: str,
    cap: int,
    *,
    offset: int = 0,
) -> tuple[str, str, int | None, list[list[int]]]:
    """Return (excerpt, locator_summary, next_offset, spans) prioritizing blocks matching *focus_query*."""
    cleaned = full_text.strip()
    if not cleaned:
        return "", "empty", None, []
    if not focus_query.strip():
        start = max(0, min(len(cleaned), int(offset)))
        snippet = cleaned[start:start + cap]
        end = start + len(snippet)
        next_off = end if end < len(cleaned) else None
        if next_off is not None:
            snippet += f"\n\n... [truncated at {end} of {len(cleaned)} chars]"
        return snippet, f"chars {start}–{end}", next_off, [[start, end]]

    common = {"a", "an", "and", "are", "by", "do", "does", "for", "how", "in", "is", "of", "on",
              "or", "the", "to", "use", "what", "when", "where", "which", "with"}
    terms = list(dict.fromkeys(t for t in re.split(r"\W+", focus_query.lower()) if len(t) >= 2 and t not in common))
    blocks = _split_semantic_blocks(full_text)
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, blk in enumerate(blocks):
        low = blk["text"].lower()
        counts = [low.count(t) for t in terms]
        score = sum(4 + min(count, 3) for count in counts if count)
        if score > 0:
            scored.append((score, idx, blk))
    scored.sort(key=lambda x: (-x[0], x[1]))

    if not scored:
        start = max(0, min(len(cleaned), int(offset)))
        snippet = cleaned[start:start + cap]
        end = start + len(snippet)
        next_off = end if end < len(cleaned) else None
        if next_off is not None:
            snippet += f"\n\n... [no exact keyword matches for '{focus_query}'; showing chars {start}–{end}]"
        return snippet, f"no query hit (chars {start}–{end})", next_off, [[start, end]]

    # Support cursor pagination via offset (matches are indexed 0..N-1 when offset is small, or char cursor)
    cursor = max(0, int(offset))
    if cursor > 0 and cursor < len(scored):
        remaining_hits = scored[cursor:]
    elif cursor >= len(scored):
        remaining_hits = [s for s in scored if s[2]["start"] >= cursor]
        if not remaining_hits:
            remaining_hits = scored
    else:
        remaining_hits = scored

    parts: list[str] = []
    spans: list[list[int]] = []
    if cursor == 0:
        lead_len = min(1500, cap // 4)
        lead = cleaned[:lead_len]
        parts.append(f"## Opening Context\n{lead}")
        if lead_len > 0:
            spans.append([0, lead_len])
    parts.append("## Focused Excerpts")
    used_len = len("\n\n".join(parts))
    hit_locs: list[str] = []
    returned_count = 0
    for _, idx, blk in remaining_hits:
        chunk = blk["text"]
        page_match = re.search(r"\[Page \d+\]", chunk)
        sec_tag = f" | {blk['section']}" if blk.get("section") else ""
        loc = (page_match.group(0) if page_match else f"block#{blk['id']}") + sec_tag
        header = f"### Match ({loc})\n"
        # Keep tables and equations intact when possible
        per_block_cap = 2600 if blk["kind"] in {"table", "equation"} else 1800
        remaining = min(per_block_cap, cap - used_len - len(header) - 2)
        if remaining <= 0:
            break
        if blk["kind"] in {"table", "equation"} and len(chunk) <= remaining:
            piece = chunk
            piece_start, piece_end = blk["start"], blk["end"]
        else:
            low = chunk.lower()
            target = max((t for t in terms if t in low), key=len, default="")
            hit = low.find(target) if target else 0
            local_start = max(0, hit - remaining // 4)
            piece = chunk[local_start:local_start + remaining]
            piece_start = blk["start"] + local_start
            piece_end = min(blk["end"], piece_start + len(piece))
        block = header + piece
        parts.append(block)
        used_len += len(block) + 2
        hit_locs.append(loc)
        spans.append([piece_start, piece_end])
        returned_count += 1

    base_idx = cursor if (0 < cursor < len(scored)) else 0
    next_cursor = base_idx + returned_count
    next_off = next_cursor if next_cursor < len(scored) and returned_count > 0 else None
    return "\n\n".join(parts), ", ".join(hit_locs[:5]) or "matched blocks", next_off, spans


def _select_focused_excerpt(full_text: str, focus_query: str, cap: int) -> tuple[str, str]:
    """Return (excerpt, locator_summary) prioritizing paragraphs matching *focus_query*."""
    text, loc, _, _ = _select_focused_excerpt_with_spans(full_text, focus_query, cap, offset=0)
    return text, loc


def fetch_paper_content(
    identifier_or_url: str,
    *,
    workspace: Path | None = None,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Retrieve full text or abstract from local file, arXiv ID, or HTTP/HTTPS PDF/HTML URL."""
    raw = identifier_or_url.strip()
    is_remote = raw.startswith(("http://", "https://"))
    arxiv_id = _extract_arxiv_id(raw)

    # 1. Local file lookup when workspace is provided and input is not a remote URL/bare arXiv ID
    if workspace is not None and not is_remote:
        ws = Path(workspace).resolve()
        candidates = [ws / raw.lstrip("/"), ws / "literature_db" / raw]
        for cand in candidates:
            try:
                resolved = cand.resolve()
                resolved.relative_to(ws)
            except Exception:
                continue
            if resolved.is_file():
                suffix = resolved.suffix.lower()
                if suffix == ".pdf":
                    text = _extract_pdf_text(resolved.read_bytes())
                elif suffix in {".html", ".htm"}:
                    text = _strip_html(resolved.read_text(encoding="utf-8", errors="replace"))
                else:
                    text = resolved.read_text(encoding="utf-8", errors="replace")
                depth = "fulltext_read" if len(text.strip()) >= 1500 else "abstract_only"
                return {
                    "id": resolved.stem,
                    "title": resolved.stem,
                    "url": f"local://{resolved.relative_to(ws).as_posix()}",
                    "text": text,
                    "reading_depth": depth,
                    "locator": f"local:{resolved.relative_to(ws).as_posix()}",
                }

    # 2. arXiv ID resolution (API metadata + HTML / ar5iv / PDF)
    if arxiv_id and (not is_remote or "arxiv.org" in raw.lower() or "ar5iv" in raw.lower()):
        abs_url = f"https://arxiv.org/abs/{arxiv_id}"
        title = f"arXiv:{arxiv_id}"
        abstract = ""
        try:
            meta_resp = _http_get(
                "https://export.arxiv.org/api/query",
                params={"id_list": arxiv_id},
                timeout=timeout,
            )
            if meta_resp.status_code == 200:
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                root = ET.fromstring(meta_resp.text)
                entry = root.find("atom:entry", ns)
                if entry is not None:
                    title = " ".join((entry.findtext("atom:title", "", ns) or title).split())
                    abstract = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
        except Exception:
            pass

        for html_url in (f"https://arxiv.org/html/{arxiv_id}", f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}"):
            try:
                hresp = _http_get(html_url, timeout=timeout)
                if hresp.status_code == 200 and "<html" in hresp.text[:2000].lower():
                    body = _strip_html(hresp.text)
                    if len(body.strip()) >= 1500:
                        return {
                            "id": f"arxiv_{arxiv_id.replace('/', '_')}",
                            "title": title,
                            "url": abs_url,
                            "text": f"# {title}\nURL: {abs_url}\n\n{body}",
                            "reading_depth": "fulltext_read",
                            "locator": f"fulltext HTML ({html_url})",
                        }
            except Exception:
                continue

        try:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            presp = _http_get(pdf_url, timeout=max(timeout, 45.0))
            if presp.status_code == 200 and presp.content.startswith(b"%PDF"):
                pdf_text = _extract_pdf_text(presp.content)
                if len(pdf_text.strip()) >= 1500:
                    return {
                        "id": f"arxiv_{arxiv_id.replace('/', '_')}",
                        "title": title,
                        "url": abs_url,
                        "text": f"# {title}\nURL: {abs_url}\n\n{pdf_text}",
                        "reading_depth": "fulltext_read",
                        "locator": f"fulltext PDF ({pdf_url})",
                    }
        except Exception:
            pass

        if abstract:
            return {
                "id": f"arxiv_{arxiv_id.replace('/', '_')}",
                "title": title,
                "url": abs_url,
                "text": f"# {title}\nURL: {abs_url}\n\n[reading_depth=abstract_only: full HTML/PDF unavailable]\n\n{abstract}",
                "reading_depth": "abstract_only",
                "locator": "arXiv abstract",
            }
        raise RuntimeError(f"Could not retrieve arXiv paper '{arxiv_id}'.")

    # 3. Direct HTTP/HTTPS URL (PDF or HTML/text)
    if is_remote:
        resp = _http_get(raw, timeout=max(timeout, 35.0))
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "").lower()
        if "pdf" in ctype or raw.lower().endswith(".pdf") or resp.content[:4] == b"%PDF":
            text = _extract_pdf_text(resp.content)
            if not text.strip():
                raise RuntimeError(f"Downloaded PDF from {raw} but could not extract readable text.")
        elif "text/plain" in ctype or "json" in ctype or "markdown" in ctype:
            text = resp.text
        else:
            text = _strip_html(resp.text)
        depth = "fulltext_read" if len(text.strip()) >= 1500 else "abstract_only"
        safe_id = "url_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return {
            "id": safe_id,
            "title": raw,
            "url": raw,
            "text": text,
            "reading_depth": depth,
            "locator": f"{depth} ({raw})",
        }

    raise FileNotFoundError(f"Neither a local file nor a valid arXiv ID / URL: {identifier_or_url}")


class LiteratureSearchPlugin(BasePlugin):
    """Gives the agent TLS-safe, rate-limit-tolerant arXiv/OpenAlex/GitHub/full-text tools."""

    name = "literature"

    def enabled(self, cfg: Any) -> bool:
        return bool(cfg.plugins.literature.enabled)

    def system_prompt_section(self, state: RunState, ctx: HookContext) -> str | None:
        providers = ", ".join(ctx.config.plugins.literature.providers)
        return (
            "# Literature & Code Discovery Tools\n"
            f"Enabled search tools ({providers}): use `search_arxiv`, `search_openalex`, `search_github`, "
            "`search_semantic_scholar`, `fetch_webpage`, and `read_paper_fulltext` directly instead of writing ad-hoc "
            "HTTP scrapers. Always prefer `read_paper_fulltext` before reproducing a paper so formulas/protocols are verified, "
            "and record verified sources in `literature_notes.md` (and `record_research_note` when harness is enabled)."
        )

    def tools(self, ctx: HookContext) -> list[ToolDef]:
        lcfg = ctx.config.plugins.literature
        providers = set(lcfg.providers)
        timeout = float(lcfg.timeout)
        tools: list[ToolDef] = []

        if "arxiv" in providers:
            def search_arxiv(query: str, max_results: int = 8) -> str:
                limit = max(1, min(25, int(max_results)))
                try:
                    resp = _http_get(
                        "https://export.arxiv.org/api/query",
                        params={
                            "search_query": f"all:{query}",
                            "start": 0,
                            "max_results": limit,
                            "sortBy": "relevance",
                            "sortOrder": "descending",
                        },
                        timeout=timeout,
                    )
                    resp.raise_for_status()
                except Exception as exc:
                    return f"arXiv search error: {type(exc).__name__}: {exc}"

                ns = {"atom": "http://www.w3.org/2005/Atom"}
                root = ET.fromstring(resp.text)
                entries = root.findall("atom:entry", ns)
                if not entries:
                    return f"No arXiv results found for '{query}'."

                blocks: list[str] = []
                for idx, entry in enumerate(entries, start=1):
                    eid = (entry.findtext("atom:id", "", ns) or "").strip()
                    title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
                    pub = (entry.findtext("atom:published", "", ns) or "")[:10]
                    summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
                    authors = [
                        (a.findtext("atom:name", "", ns) or "").strip()
                        for a in entry.findall("atom:author", ns)[:5]
                    ]
                    blocks.append(
                        f"[{idx}] {title}\n"
                        f"    URL: {eid} | Published: {pub} | Authors: {', '.join(authors)}\n"
                        f"    Abstract: {summary[:700]}"
                    )
                return f"arXiv results for '{query}' ({len(blocks)}):\n\n" + "\n\n".join(blocks)

            tools.append(
                ToolDef(
                    name="search_arxiv",
                    description="Search arXiv papers by keywords/topic and return verified titles, dates, URLs, and abstracts.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query keywords."},
                            "max_results": {"type": "integer", "description": "Number of papers (1-25, default 8)."},
                        },
                        "required": ["query"],
                    },
                    handler=search_arxiv,
                )
            )

        if "openalex" in providers:
            def search_openalex(query: str, max_results: int = 8) -> str:
                limit = max(1, min(25, int(max_results)))
                try:
                    resp = _http_get(
                        "https://api.openalex.org/works",
                        params={"search": query, "per-page": limit},
                        timeout=timeout,
                    )
                    if resp.status_code == 429:
                        return "OpenAlex API rate-limited (HTTP 429). Try search_arxiv."
                    resp.raise_for_status()
                    items = resp.json().get("results") or []
                except Exception as exc:
                    return f"OpenAlex search error: {type(exc).__name__}: {exc}"

                if not items:
                    return f"No OpenAlex results found for '{query}'."

                lines: list[str] = []
                for idx, work in enumerate(items, start=1):
                    title = work.get("title") or "(untitled)"
                    year = work.get("publication_year") or "N/A"
                    cites = work.get("cited_by_count", 0)
                    oa = work.get("open_access") or {}
                    oa_url = oa.get("oa_url") or work.get("doi") or work.get("id")
                    abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
                    lines.append(
                        f"[{idx}] {title} ({year}, cites={cites})\n"
                        f"    URL: {oa_url} | ID: {work.get('id')}\n"
                        f"    Abstract: {(abstract or '(none)')[:600]}"
                    )
                return f"OpenAlex results for '{query}' ({len(lines)}):\n\n" + "\n\n".join(lines)

            tools.append(
                ToolDef(
                    name="search_openalex",
                    description="Search OpenAlex works for scholarly papers, citation counts, open-access PDFs, and abstracts.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Academic search keywords."},
                            "max_results": {"type": "integer", "description": "Max works to return (1-25, default 8)."},
                        },
                        "required": ["query"],
                    },
                    handler=search_openalex,
                )
            )

        if "github" in providers:
            def search_github(query: str, max_results: int = 8) -> str:
                limit = max(1, min(20, int(max_results)))
                try:
                    resp = _http_get(
                        "https://api.github.com/search/repositories",
                        params={"q": query, "sort": "stars", "order": "desc", "per_page": limit},
                        headers={"Accept": "application/vnd.github+json"},
                        timeout=timeout,
                    )
                    if resp.status_code in {403, 429}:
                        return f"GitHub API rate-limited (HTTP {resp.status_code}). Try search_arxiv or fetch_webpage."
                    resp.raise_for_status()
                    items = resp.json().get("items") or []
                except Exception as exc:
                    return f"GitHub search error: {type(exc).__name__}: {exc}"

                if not items:
                    return f"No GitHub repositories found for '{query}'."
                lines = []
                for idx, repo in enumerate(items, start=1):
                    lines.append(
                        f"[{idx}] {repo.get('full_name')} (stars={repo.get('stargazers_count')}, "
                        f"lang={repo.get('language')}, updated={str(repo.get('updated_at', ''))[:10]})\n"
                        f"    URL: {repo.get('html_url')}\n"
                        f"    Desc: {repo.get('description') or '(none)'}"
                    )
                return f"GitHub repositories for '{query}':\n\n" + "\n\n".join(lines)

            tools.append(
                ToolDef(
                    name="search_github",
                    description="Search GitHub repositories for open-source baselines, benchmarks, and reference implementations.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Repository search query."},
                            "max_results": {"type": "integer", "description": "Max repos to return (1-20, default 8)."},
                        },
                        "required": ["query"],
                    },
                    handler=search_github,
                )
            )

        if "semantic_scholar" in providers:
            def search_semantic_scholar(query: str, max_results: int = 8) -> str:
                limit = max(1, min(20, int(max_results)))
                try:
                    resp = _http_get(
                        "https://api.semanticscholar.org/graph/v1/paper/search",
                        params={
                            "query": query,
                            "limit": limit,
                            "fields": "title,year,citationCount,url,abstract,externalIds",
                        },
                        timeout=timeout,
                    )
                    if resp.status_code == 429:
                        return "Semantic Scholar API rate-limited (HTTP 429). Use search_arxiv or search_openalex instead."
                    resp.raise_for_status()
                    items = resp.json().get("data") or []
                except Exception as exc:
                    return f"Semantic Scholar error: {type(exc).__name__}: {exc}"

                if not items:
                    return f"No Semantic Scholar papers found for '{query}'."
                lines = []
                for idx, item in enumerate(items, start=1):
                    ext = item.get("externalIds") or {}
                    arxiv_id = ext.get("ArXiv", "")
                    lines.append(
                        f"[{idx}] {item.get('title')} ({item.get('year')}, cites={item.get('citationCount')})\n"
                        f"    URL: {item.get('url')} | arXiv: {arxiv_id or 'N/A'}\n"
                        f"    Abstract: {str(item.get('abstract') or '(none)')[:500]}"
                    )
                return f"Semantic Scholar results for '{query}':\n\n" + "\n\n".join(lines)

            tools.append(
                ToolDef(
                    name="search_semantic_scholar",
                    description="Search Semantic Scholar for papers with citation counts and abstracts.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Academic search query."},
                            "max_results": {"type": "integer", "description": "Max papers (1-20, default 8)."},
                        },
                        "required": ["query"],
                    },
                    handler=search_semantic_scholar,
                )
            )

        if "webpage" in providers:
            def fetch_webpage(url: str, max_chars: int = 12_000) -> str:
                cap = max(1000, min(30_000, int(max_chars)))
                try:
                    resp = _http_get(url, timeout=timeout)
                    resp.raise_for_status()
                    ctype = resp.headers.get("content-type", "")
                    text = resp.text if "text/plain" in ctype or "json" in ctype else _strip_html(resp.text)
                    if len(text) > cap:
                        text = text[:cap] + f"\n... [truncated at {cap} chars]"
                    return f"URL: {url}\n\n{text}"
                except Exception as exc:
                    return f"Fetch error for {url}: {type(exc).__name__}: {exc}"

            tools.append(
                ToolDef(
                    name="fetch_webpage",
                    description="Fetch a webpage, arXiv abstract page, or raw GitHub README/file as readable text.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch."},
                            "max_chars": {"type": "integer", "description": "Max characters to return (default 12000)."},
                        },
                        "required": ["url"],
                    },
                    handler=fetch_webpage,
                )
            )

        def read_paper_fulltext(
            identifier_or_url: str,
            focus_query: str = "",
            max_chars: int = 16_000,
        ) -> str:
            cap = max(2000, min(32_000, int(max_chars)))
            try:
                paper = fetch_paper_content(
                    identifier_or_url,
                    workspace=ctx.workspace,
                    timeout=timeout,
                )
            except Exception as exc:
                return f"Full-text read error for '{identifier_or_url}': {type(exc).__name__}: {exc}"

            lit_dir = ctx.workspace / "literature_db"
            lit_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", paper["id"]).strip("_") or "paper"
            saved_md = lit_dir / f"{safe_name}.md"
            saved_md.write_text(paper["text"], encoding="utf-8")
            rel_saved = f"literature_db/{safe_name}.md"

            index_file = lit_dir / "index.json"
            index: dict[str, Any] = {}
            if index_file.is_file():
                try:
                    loaded = json.loads(index_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        index = loaded
                except Exception:
                    index = {}
            index[paper["id"]] = {
                "id": paper["id"],
                "title": paper["title"],
                "url": paper["url"],
                "reading_depth": paper["reading_depth"],
                "chars": len(paper["text"]),
                "saved_path": rel_saved,
                "locator": paper["locator"],
            }
            index_file.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

            excerpt, focus_loc = _select_focused_excerpt(paper["text"], focus_query, cap)
            locator = paper["locator"] if not focus_query.strip() else f"{paper['locator']} | {focus_loc}"

            note_id = ""
            if ctx.research_system is not None and ctx.study_id is not None:
                try:
                    url = paper["url"]
                    if url.startswith(("https://", "http://")):
                        rec = ctx.research_system.notebook.source(
                            ctx.study_id,
                            paper["title"],
                            url,
                            excerpt[:600] or paper["title"],
                            locator,
                            reading_depth=paper["reading_depth"],
                            saved_path=rel_saved,
                            content=paper["text"],
                        )
                    else:
                        rec = ctx.research_system.notebook.record(
                            ctx.study_id,
                            "source",
                            paper["title"],
                            details={
                                "url": url,
                                "excerpt": excerpt[:600] or paper["title"],
                                "locator": locator,
                                "reading_depth": paper["reading_depth"],
                                "saved_path": rel_saved,
                                "content_hash": ctx.research_system.artifacts.put(paper["text"].encode("utf-8")),
                                "plan_version": ctx.research_system.store.get(ctx.study_id).plan_version,
                            },
                        )
                    note_id = rec.id
                except Exception:
                    pass

            header = (
                f"Title: {paper['title']}\n"
                f"URL: {paper['url']}\n"
                f"reading_depth: {paper['reading_depth']}\n"
                f"saved_path: {rel_saved} ({len(paper['text'])} chars)\n"
                + (f"recorded_source_id: {note_id}\n" if note_id else "")
            )
            return f"{header}\n{excerpt}"

        tools.append(
            ToolDef(
                name="read_paper_fulltext",
                description=(
                    "Fetch, extract, and locally cache the full text of a paper (arXiv ID, PDF/HTML URL, or workspace file) "
                    "into literature_db/ with explicit reading_depth ('fulltext_read' or 'abstract_only') and optional focus_query."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "identifier_or_url": {
                            "type": "string",
                            "description": "arXiv ID (e.g. 2401.12345), PDF/HTML URL, or local workspace/literature_db path.",
                        },
                        "focus_query": {
                            "type": "string",
                            "description": "Optional query to extract matching sections/formulas/methods.",
                        },
                        "max_chars": {
                            "type": "integer",
                            "description": "Max characters returned (2000-32000, default 16000).",
                        },
                    },
                    "required": ["identifier_or_url"],
                },
                handler=read_paper_fulltext,
            )
        )

        for item in tools:
            if item.name.startswith("search_"):
                original = item.handler
                def tracked_search(_handler=original, _name=item.name, **arguments):
                    result = _handler(**arguments)
                    if ctx.research_system is not None and ctx.study_id:
                        ctx.research_system.notebook.record(ctx.study_id, "search", str(arguments),
                            details={"tool": _name, "result": result})
                    return result
                item.handler = tracked_search
        return tools

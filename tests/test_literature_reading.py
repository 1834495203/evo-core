"""Tests for HTML/PDF paper parsing, formula/table preservation, focus_query pagination, and reading coverage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evo_core.application.reading import ReadingIndex
from evo_core.config import CoreConfig
from evo_core.engine import ResearchKernel
from evo_core.llm import LLMResponse, ToolCallRequest
from evo_core.plugins.literature import (
    _extract_pdf_text,
    _select_focused_excerpt_with_spans,
    _strip_html,
    extract_section_text,
    format_equations,
    format_outline,
    format_tables,
)
from evo_core.system.research.literature import PluginLiteratureProvider


def test_strip_html_removes_arxiv_chrome_and_restores_latex_and_tables():
    html_doc = """
    <html>
      <body>
        <header><nav class="ltx_page_navbar">Skip to main content Report GitHub Issue</nav></header>
        <article class="ltx_document">
          <h1>1 Introduction</h1>
          <p>We define <math alttext="u_{\\text{tgt}}"><msub><mi>u</mi><mtext>tgt</mtext></msub></math> in 1-NFE.</p>
          <table class="ltx_equation">
            <tr><td><math display="block" alttext="\\frac{d}{dt} u(z_t, r, t) = v(z_t, t)"><mfrac><mi>d</mi><mi>dt</mi></mfrac><mi>u</mi></math></td><td>(1)</td></tr>
          </table>
          <table>
            <thead><tr><th>Model</th><th>1-NFE</th></tr></thead>
            <tbody><tr><td>DDPM</td><td>53</td></tr><tr><td>MeanFlow</td><td>412</td></tr></tbody>
          </table>
        </article>
        <footer class="ltx_page_footer">Colour theme Submit in GitHub</footer>
      </body>
    </html>
    """
    md = _strip_html(html_doc)
    assert "Skip to main content" not in md
    assert "Report GitHub Issue" not in md
    assert "Colour theme" not in md
    assert r"$u_{\text{tgt}}$" in md
    assert r"utgtu" not in md
    assert r"$$\n\frac{d}{dt} u(z_t, r, t) = v(z_t, t)\n$$" in md or r"\frac{d}{dt} u(z_t, r, t) = v(z_t, t)" in md
    assert "| Model | 1-NFE |" in md
    assert "| MeanFlow | 412 |" in md


def test_focused_excerpt_pagination_and_structure_views():
    blocks = [
        "# Title",
        "## 1 Introduction\nGeneral background on humanoid locomotion.",
        "## 2 Method\nMeanFlow learns interval velocity.\n\n$$\nu(z_t, r, t) = v(z_t, t)\n$$",
        "Table 1: Main results.\n\n| Method | Steps |\n| --- | --- |\n| DDPM-1 | 53 |\n| MeanFlow-1 | 412 |",
    ]
    for i in range(12):
        blocks.append(f"## 3.{i} Experiment {i}\nMeanFlow ablation detail {i}: " + ("meanflow " * 40))
    doc = "\n\n".join(blocks)

    outline = format_outline(doc)
    assert "1 Introduction" in outline
    assert "Table #1" in outline
    assert "Eq #1" in outline

    tbl_txt, tbl_next = format_tables(doc)
    assert tbl_next is None
    assert "| MeanFlow-1 | 412 |" in tbl_txt

    eq_txt, eq_next = format_equations(doc)
    assert eq_next is None
    assert "u(z_t, r, t) = v(z_t, t)" in eq_txt

    sec_txt, sec_loc, _, sec_spans = extract_section_text(doc, "2 Method")
    assert "MeanFlow learns interval velocity" in sec_txt
    assert "2 Method" in sec_loc
    assert len(sec_spans) == 1

    page1, loc1, next1, spans1 = _select_focused_excerpt_with_spans(doc, "meanflow", cap=1600, offset=0)
    assert next1 is not None and next1 > 0
    assert len(spans1) >= 2
    page2, loc2, next2, spans2 = _select_focused_excerpt_with_spans(doc, "meanflow", cap=1600, offset=next1)
    assert page1 != page2
    assert spans2 and spans2 != spans1


def test_read_paper_allows_8000_chars_tracks_focus_coverage_and_supports_views(tmp_path, monkeypatch):
    long_sections = [
        "# Test Paper",
        "## 1 Intro\n" + ("Intro text about humanoid policy. " * 20),
        "## 2 Equations\n$$\nu(z_t, r, t) = v(z_t, t) - (t - r) \\frac{d}{dt} u\n$$",
        "## 3 Results\nTable 1: Benchmark\n\n| Policy | Score |\n| --- | --- |\n| Ours | 99 |",
    ]
    for i in range(10):
        long_sections.append(f"## 4.{i} MeanFlow Detail {i}\n" + (f"MeanFlow passage {i} " * 45))
    full_text = "\n\n".join(long_sections)

    url = "https://example.test/meanflow-paper"
    monkeypatch.setattr(
        PluginLiteratureProvider,
        "search",
        lambda *a: [{"title": "MeanFlow Paper", "url": url, "abstract": "Summary."}],
    )
    monkeypatch.setattr(
        PluginLiteratureProvider,
        "read",
        lambda *a: {"content": full_text, "excerpt": full_text[:400], "reading_depth": "fulltext_read", "locator": "fulltext HTML"},
    )

    cfg = CoreConfig(
        model="offline-test",
        api_key="sk-offline",
        base_url="http://127.0.0.1:9/v1",
        workspace=str(tmp_path / "ws"),
        run_dir=str(tmp_path / "run"),
    )
    cfg.plugins.memory.enabled = False
    cfg.plugins.harness.enabled = True
    cfg.plugins.compactor.enabled = False

    step = 0
    seen: dict[str, dict] = {}

    def _tool(name: str, **kwargs):
        return ToolCallRequest(id=f"call_{step}_{name}", name=name, arguments=kwargs, arguments_raw=json.dumps(kwargs))

    def _out(messages, name):
        for m in reversed(messages):
            if m.get("role") == "tool" and m.get("name") == name:
                return json.JSONDecoder().raw_decode(m["content"].lstrip())[0]
        raise AssertionError(f"Missing tool output for {name}")

    class OfflineModel:
        api_key = "sk-offline"

        def complete(self, messages, tools=None, **kwargs):
            nonlocal step
            step += 1
            if step == 1:
                return LLMResponse("", "", [_tool("find_papers", query="MeanFlow")])
            if step == 2:
                cid = _out(messages, "find_papers")[0]["candidate_id"]
                return LLMResponse("", "", [_tool("read_paper", reference=cid, view="outline")])
            if step == 3:
                seen["outline"] = _out(messages, "read_paper")
                return LLMResponse("", "", [_tool("read_paper", reference="paper-1", view="tables")])
            if step == 4:
                seen["tables"] = _out(messages, "read_paper")
                return LLMResponse("", "", [_tool("read_paper", reference="paper-1", focus_query="MeanFlow", max_chars=5000, offset=0)])
            if step == 5:
                seen["focus1"] = _out(messages, "read_paper")
                next_off = seen["focus1"]["next_offset"]
                assert next_off is not None
                return LLMResponse("", "", [_tool("read_paper", reference="paper-1", focus_query="MeanFlow", max_chars=5000, offset=next_off)])
            seen["focus2"] = _out(messages, "read_paper")
            return LLMResponse("Done reading.", "")

    result = ResearchKernel(cfg, llm_client=OfflineModel()).run("Inspect MeanFlow paper.")
    assert result.status == "completed", result.error
    assert "1 Intro" in seen["outline"]["text"]
    assert "| Ours | 99 |" in seen["tables"]["text"]
    assert len(seen["focus1"]["text"]) > 2400
    assert seen["focus2"].get("previously_read") is not True
    assert seen["focus2"]["text"] != seen["focus1"]["text"]
    reading = seen["focus2"]["reading"]
    assert reading["read_range_count"] > 0
    assert reading["covered_chars"] > 0
    assert reading["coverage"] > 0.0

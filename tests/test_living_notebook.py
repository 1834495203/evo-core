"""Tests for the living research notebook, versioning, auto-linking, and context strategy."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from evo_core.config import load_config
from evo_core.engine import ResearchKernel
from evo_core.llm import LLMResponse, ToolCallRequest
from evo_core.system import build_system
from evo_core.system.research.evidence_contract import pending_interpretations
from evo_core.system.storage.sqlite import SqliteResearchStore


def _cfg(tmp_path: Path, run: str = "meta"):
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "config.default.yaml",
        {
            "workspace": str(tmp_path / "ws"),
            "run_dir": str(tmp_path / run),
        },
    )
    cfg.researcher_tools = "single"
    cfg.modules["coding"] = {"enabled": False}
    return cfg


def _tool(name: str, **args) -> ToolCallRequest:
    return ToolCallRequest(uuid4().hex, name, json.dumps(args), args)


def _resp(*calls: ToolCallRequest) -> LLMResponse:
    return LLMResponse("", "", tool_calls=list(calls))


def _out(messages: list[dict], name: str) -> dict:
    return next(
        json.loads(m["content"].split("\n\n[System Notice]", 1)[0])
        for m in reversed(messages)
        if m.get("role") == "tool" and m.get("name") == name
    )


def test_notebook_upsert_revises_in_place_versions_history_and_auto_links(tmp_path: Path) -> None:
    system = build_system(tmp_path / "system")
    study = system.controller.create("Investigate lr schedule")
    assert study.phase == "intake"

    # 1. Create a goal note -> phase advances to planning
    goal = system.notebook.upsert(
        study.id,
        kind="goal",
        title="Main Objective",
        text="Compare cosine vs constant learning rate.",
    )
    assert goal.kind == "goal"
    assert goal.details["version"] == 1
    assert goal.details["status"] == "active"
    assert system.store.get(study.id).phase == "planning"

    # 2. Tolerant kind normalization never raises ValueError
    lit = system.notebook.upsert(study.id, kind="literature", text="Prior work suggests warmup helps.")
    assert lit.kind == "literature"
    aliased = system.notebook.upsert(study.id, kind="unrecognized_custom_label", text="Fallback note.")
    assert aliased.kind == "experiment"

    # 3. Create and revise a hypothesis in place, preserving revision history
    hyp = system.notebook.upsert(
        study.id,
        kind="hypothesis",
        title="H1: Cosine beats constant",
        text="Cosine decay will lower val loss by >5%.",
    )
    assert hyp.details["version"] == 1
    hyp_v2 = system.notebook.upsert(
        study.id,
        note_id=hyp.id,
        text="Cosine decay lowered val loss by only 0.2%; effect is negligible.",
        status="refuted",
    )
    assert hyp_v2.id == hyp.id
    assert hyp_v2.kind == "hypothesis"
    assert hyp_v2.details["version"] == 2
    assert hyp_v2.details["status"] == "refuted"
    assert hyp_v2.details["title"] == "H1: Cosine beats constant"

    hist = system.notebook.history(study.id, hyp.id)
    assert len(hist) == 1
    assert hist[0]["version"] == 1
    assert "lower val loss by >5%" in hist[0]["record"]["text"]

    # Snapshot only shows the latest version of the note (no duplicates)
    snap = system.queries.snapshot(study.id)
    matching = [r for r in snap["records"] if r["id"] == hyp.id]
    assert len(matching) == 1
    assert matching[0]["details"]["status"] == "refuted"

    # 4. Auto-extract experiment refs from note text and mark interpreted
    from evo_core.system.domain import ExperimentSpec

    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "run.py").write_text("print('ok')\n", encoding="utf-8")
    spec = ExperimentSpec("Cosine pilot", str(ws), ("run.py",), "run.py", "p1", "d1", name="cosine-pilot")
    job = system.harness.submit(study.id, 1, spec, "rk-1")
    assert system.store.get(study.id).phase == "experimenting"
    system.store.claim("w1", study.id)
    system.store.finish_job(job.id, "w1", {"status": "succeeded", "metrics": {"loss": 0.42}, "artifacts": {}})
    assert system.store.get(study.id).phase == "analyzing"
    assert pending_interpretations(system.queries.snapshot(study.id)) == [job.id]

    # Mentioning experiment name in text auto-links it without explicit refs
    exp_note = system.notebook.upsert(
        study.id,
        kind="experiment",
        text="In cosine-pilot, validation loss plateaued at 0.42.",
    )
    assert job.id in exp_note.refs
    assert pending_interpretations(system.queries.snapshot(study.id)) == []

    # Archiving a note removes it from render_context
    ctx_before = system.notebook.render_context(system.queries.snapshot(study.id))
    assert "Main Objective" in ctx_before
    assert "H1: Cosine beats constant" in ctx_before
    assert "cosine-pilot" in ctx_before
    system.notebook.upsert(study.id, note_id=goal.id, status="archived")
    ctx_after = system.notebook.render_context(system.queries.snapshot(study.id))
    assert "Main Objective" not in ctx_after


def test_pinned_working_memory_compaction_and_old_tools_removed(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.plugins.compactor.context_limit_tokens = 260
    cfg.plugins.compactor.keep_recent_messages = 2
    cfg.plugins.compactor.keep_recent_tools = 2

    seen_tools: set[str] = set()
    pinned_views: list[str] = []
    summary_prompts: list[str] = []
    hyp_id = ""
    calls = 0

    class Model:
        api_key = "sk-offline-living-notebook"

        def complete(self, messages, tools=None, **kwargs):
            nonlocal calls, hyp_id
            if tools is None:
                # Auxiliary compactor summary call
                summary_prompts.append(messages[-1]["content"])
                return LLMResponse("Compact handoff synced with living notebook.", "", input_tokens=5, output_tokens=5)
            seen_tools.update(t["function"]["name"] for t in tools)
            last_content = str(messages[-1].get("content") or "")
            if "<research_notebook" in last_content:
                pinned_views.append(last_content)
            calls += 1
            if calls == 1:
                return _resp(
                    _tool("notebook", kind="goal", title="Study Goal", text="Verify living notebook persistence."),
                    _tool("notebook", kind="hypothesis", title="H1", text="Initial hypothesis text."),
                    _tool("write_file", file_path="big.txt", content="data " * 400),
                )
            if calls == 2:
                # Grab hypothesis note_id from tool output and revise it in place
                hyp_id = _out(messages, "notebook")["note_id"]
                return _resp(
                    _tool("notebook", note_id=hyp_id, text="Revised hypothesis after inspection.", status="supported"),
                    _tool("read_file", file_path="big.txt"),
                )
            if calls == 3:
                return _resp(
                    _tool("read_evidence", reference=hyp_id),
                    _tool("write_file", file_path="big2.txt", content="more " * 400),
                )
            if calls == 4:
                detail = _out(messages, "read_evidence")
                assert detail["version"] == 2
                assert detail["status"] == "supported"
                assert len(detail["revisions"]) == 1
                return _resp(_tool("read_file", file_path="big2.txt"))
            return LLMResponse("Completed with living notebook intact.", "")

    result = ResearchKernel(cfg, llm_client=Model()).run("Verify living notebook behavior.")
    assert result.status == "completed", result.error

    # Old note/plan tools are completely removed
    assert "notebook" in seen_tools
    for removed in ("record_note", "record_research_note", "write_todos", "set_research_focus", "think"):
        assert removed not in seen_tools

    # Pinned <research_notebook> was injected on subsequent turns and reflected the in-place revision
    assert any("Initial hypothesis text." in v for v in pinned_views)
    assert any("Revised hypothesis after inspection." in v and "supported" in v for v in pinned_views)

    # Compactor received the living notebook as source of truth
    if summary_prompts:
        assert any("<research_notebook" in p for p in summary_prompts)

    # Verify study phase advanced automatically out of intake
    snap = SqliteResearchStore(Path(cfg.run_dir) / "system/research.sqlite3").snapshot(result.study_id)
    assert snap["study"]["phase"] != "intake"


def test_read_paper_accepts_bare_arxiv_id_and_compactor_preserves_long_reading_output(tmp_path: Path, monkeypatch) -> None:
    from evo_core.system.research.literature import PluginLiteratureProvider

    long_body = ("Section 3: MeanFlow interval factor (t1 - t0) is critical for multi-step sampling. " * 90).strip()
    assert len(long_body) > 6000
    seen_urls: list[str] = []

    def fake_read(_self, url: str):
        seen_urls.append(url)
        return {
            "content": long_body,
            "excerpt": long_body[:200],
            "reading_depth": "fulltext_read",
            "locator": "section 3",
        }

    monkeypatch.setattr(PluginLiteratureProvider, "read", fake_read)

    cfg = _cfg(tmp_path, run="arxiv_meta")
    calls = 0
    observed_len = 0

    class ReaderModel:
        api_key = "sk-offline-arxiv-reader"

        def complete(self, messages, tools=None, **kwargs):
            nonlocal calls, observed_len
            calls += 1
            if calls == 1:
                return _resp(_tool("read_paper", reference="2505.13447", max_chars=7500))
            if calls == 2:
                tool_msg = next(m for m in reversed(messages) if m.get("role") == "tool" and m.get("name") == "read_paper")
                assert "Full output: artifact:" not in tool_msg["content"]
                payload = json.loads(tool_msg["content"])
                observed_len = len(payload["text"])
                return LLMResponse(f"Read arXiv 2505.13447 ({payload['source_id']}).", "")
            return LLMResponse("Done.", "")

    result = ResearchKernel(cfg, llm_client=ReaderModel()).run("Read arXiv paper 2505.13447.")
    assert result.status == "completed", result.error
    assert seen_urls == ["https://arxiv.org/abs/2505.13447"]
    assert observed_len > 6000


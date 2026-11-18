"""Tests for researcher ergonomics: tolerant notes, compactor hysteresis, async diagnostics, and edit_file hints."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from evo_core.config import load_config
from evo_core.engine import ResearchKernel
from evo_core.llm import LLMResponse, ToolCallRequest
from evo_core.plugins.compactor import ContextCompactorPlugin
from evo_core.protocol import RunState
from evo_core.system.research.literature import PluginLiteratureProvider
from evo_core.system.storage.artifacts import ArtifactStore
from evo_core.system.storage.sqlite import SqliteResearchStore


def _tool(name: str, **args) -> ToolCallRequest:
    return ToolCallRequest(uuid4().hex, name, json.dumps(args), args)


def _resp(*calls: ToolCallRequest) -> LLMResponse:
    return LLMResponse("", "", tool_calls=list(calls))


def _out(messages: list[dict], name: str) -> dict:
    raw = next(m["content"] for m in reversed(messages) if m["role"] == "tool" and m["name"] == name)
    return json.loads(raw.split("\n\n[System Notice]", 1)[0])


def _single_cfg(tmp_path: Path, run: str = "meta"):
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "config.default.yaml",
        {"workspace": str(tmp_path / "ws"), "run_dir": str(tmp_path / run)},
    )
    cfg.researcher_tools = "single"
    cfg.modules["coding"] = {"enabled": False}
    return cfg


def test_record_note_accepts_unlinked_observations_diagnostics_paper_prefixes_and_aliases(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        PluginLiteratureProvider,
        "read",
        lambda *a: {
            "content": "Diagnostic evidence text for testing.",
            "excerpt": "Diagnostic evidence excerpt.",
            "reading_depth": "fulltext_read",
            "locator": "section 1",
        },
    )
    cfg = _single_cfg(tmp_path)
    calls = 0
    diag_id = ""
    paper_doc_ref = ""

    class Model:
        api_key = "sk-offline-ergonomics"

        def complete(self, messages, *, tools=None, **kwargs):
            nonlocal calls, diag_id, paper_doc_ref
            calls += 1
            if calls == 1:
                return _resp(
                    _tool("write_file", file_path="probe.py", content="print('diag ok')\n"),
                    _tool("run_diagnostic", purpose="Run quick check", entrypoint="probe.py", kind="environment"),
                    _tool("read_paper", reference="https://example.test/p1"),
                    _tool("record_note", kind="note", text="Freeform pilot hypothesis/observation without refs."),
                )
            if calls == 2:
                diag = _out(messages, "run_diagnostic")
                diag_id = diag["id"]
                paper = _out(messages, "read_paper")
                paper_doc_ref = paper["document_ref"]
                return _resp(
                    _tool(
                        "record_note",
                        kind="finding",
                        text="Diagnostic confirmed environment and paper reading.",
                        refs=[f"diagnostic:{diag_id}", paper_doc_ref],
                        scope="project",
                    ),
                    _tool(
                        "record_note",
                        kind="observation",
                        text="Auto-linked via document_ref.",
                        document_ref=paper_doc_ref,
                        scope="project",
                    ),
                    _tool("record_note", kind="decision", text="Proceed to main sweep."),
                )
            return LLMResponse(f"Observed via {diag_id} and {paper_doc_ref}.", "")

    res = ResearchKernel(cfg, llm_client=Model()).run("Test tolerant record_note")
    assert res.status == "completed", res.error
    snap = SqliteResearchStore(Path(cfg.run_dir) / "system/research.sqlite3").snapshot(res.study_id)
    obs = [r for r in snap["records"] if r["kind"] == "observation"]
    assert len(obs) == 3
    assert obs[0]["details"]["evidence_status"] == "unlinked"
    assert diag_id in obs[1]["refs"]
    assert any(r.startswith("note-") for r in obs[1]["refs"])
    assert obs[2]["refs"]
    decisions = [r for r in snap["records"] if r["kind"] == "decision"]
    assert decisions[0]["details"]["choice"] == "continue"


def test_record_note_rejects_foreign_diagnostic_reference(tmp_path: Path) -> None:
    other = _single_cfg(tmp_path, "other_meta")
    other_diag_id = ""

    class OtherModel:
        api_key = "sk-offline-other"

        def complete(self, messages, *, tools=None, **kwargs):
            nonlocal other_diag_id
            if not other_diag_id:
                if any(m.get("name") == "run_diagnostic" for m in messages):
                    other_diag_id = _out(messages, "run_diagnostic")["id"]
                    return LLMResponse(f"Done ({other_diag_id}).", "")
                return _resp(
                    _tool("write_file", file_path="p.py", content="print('hi')\n"),
                    _tool("run_diagnostic", purpose="Other study diag", entrypoint="p.py", kind="environment"),
                )
            return LLMResponse("Done.", "")

    assert ResearchKernel(other, llm_client=OtherModel()).run("Other study").status == "completed"

    cfg = _single_cfg(tmp_path, "curr_meta")
    # Point to the same research system root to simulate another study in the same DB
    from evo_core.system import build_system

    system = build_system(Path(other.run_dir) / "system")
    study = system.controller.create("Current study")
    with pytest.raises(ValueError, match="belongs to another study"):
        system.notebook.record(study.id, "observation", "Foreign diag", (other_diag_id,))


def test_async_diagnostic_and_bare_read_evidence_references(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        PluginLiteratureProvider,
        "read",
        lambda *a: {
            "content": "Async paper body.",
            "excerpt": "Async excerpt.",
            "reading_depth": "fulltext_read",
            "locator": "sec 1",
        },
    )
    cfg = _single_cfg(tmp_path)
    calls = 0
    diag_id = ""

    class AsyncDiagModel:
        api_key = "sk-offline-async-diag"

        def complete(self, messages, *, tools=None, **kwargs):
            nonlocal calls, diag_id
            calls += 1
            if calls == 1:
                return _resp(
                    _tool(
                        "write_file",
                        file_path="bg_setup.py",
                        content="import time\ntime.sleep(0.15)\nprint('bg_setup_done')\n",
                    ),
                    _tool(
                        "run_diagnostic",
                        purpose="Background setup script",
                        entrypoint="bg_setup.py",
                        kind="setup",
                        wait=False,
                    ),
                    _tool("read_paper", reference="https://example.test/async-paper"),
                )
            if calls == 2:
                diag = _out(messages, "run_diagnostic")
                diag_id = diag["id"]
                assert diag["status"] in {"running", "succeeded"}
                return _resp(_tool("wait_for_evidence", experiments=[diag_id], wait_seconds=10))
            if calls == 3:
                waited = _out(messages, "wait_for_evidence")
                assert waited[0]["status"] == "succeeded"
                return _resp(
                    _tool("read_evidence", reference=diag_id),
                    _tool("read_evidence", reference="paper-1", view="overview"),
                )
            diag_read = _out(messages, "read_evidence")
            assert "document_ref" in diag_read or diag_read.get("id") == diag_id
            return LLMResponse(f"Async diagnostic {diag_id} finished cleanly.", "")

    res = ResearchKernel(cfg, llm_client=AsyncDiagModel()).run("Run async diagnostic and normalize refs.")
    assert res.status == "completed", res.error


def test_compactor_hysteresis_and_recent_code_argument_preservation(tmp_path: Path) -> None:
    cfg = _single_cfg(tmp_path)
    cfg.plugins.compactor.context_limit_tokens = 20_000
    cfg.plugins.compactor.edit_ratio = 0.50  # 10,000 tokens
    cfg.plugins.compactor.trigger_ratio = 0.85  # 17,000 tokens
    cfg.plugins.compactor.min_clear_tokens = 2_400
    cfg.plugins.compactor.keep_recent_tools = 2

    state = RunState(run_id="hysteresis", task_prompt="Test compactor hysteresis")
    # Build >10,000 tokens with only one small clearable tool output (below min_clear_tokens)
    long_code = "x = 1\n" * 600  # ~3600 chars
    state.messages = [
        {"role": "user", "content": state.task_prompt},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t0", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "name": "read_file", "tool_call_id": "t0", "content": "a" * 1600},
        {"role": "assistant", "content": "Reasoning " * 4000},  # pushes estimated > 10k tokens
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"file_path": "exp.py", "content": long_code})}}]},
        {"role": "tool", "name": "write_file", "tool_call_id": "t1", "content": "Wrote exp.py"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "name": "read_file", "tool_call_id": "t2", "content": long_code + "tail"},
        {"role": "assistant", "content": "Ready to edit."},
    ]
    events = []
    artifacts = ArtifactStore(tmp_path / "artifacts")
    ctx = SimpleNamespace(
        config=cfg,
        research_system=SimpleNamespace(artifacts=artifacts),
        run_dir=tmp_path,
        llm_client=SimpleNamespace(api_key=None),
        emit_event=lambda name, **details: events.append((name, details)),
    )
    plugin = ContextCompactorPlugin()
    projected = plugin.before_model_call(state, [{"role": "system", "content": "sys"}, *state.messages], ctx)
    # Tiny 1600-char savings (~325 tokens) is below min_clear_tokens (2400), so no thrashing clear fires
    assert not any(name == "context_tools_cleared" for name, _ in events)
    # Recent write_file arguments and read_file (<12k chars) remain intact in active window
    write_msg = next(m for m in projected if m.get("role") == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["id"] == "t1")
    assert "archived_arguments" not in write_msg["tool_calls"][0]["function"]["arguments"]
    read_msg = next(m for m in projected if m.get("role") == "tool" and m.get("tool_call_id") == "t2")
    assert "Full output:" not in read_msg["content"]


def test_edit_file_handles_crlf_and_provides_line_hints_on_error(tmp_path: Path) -> None:
    from evo_core.tools_core import build_core_tools
    from evo_core.sandbox import BackgroundProcessManager, WorkspaceSandbox

    ws = tmp_path / "ws"
    ws.mkdir()
    sample = ws / "app.py"
    sample.write_bytes(b"def alpha():\r\n    return 1\r\n\r\ndef beta():\r\n    return 1\r\n")

    sb = WorkspaceSandbox(ws)
    ctx = SimpleNamespace(sandbox=sb, bg_manager=BackgroundProcessManager(sb), observe_file=None, research_system=None)
    tools = {t.name: t for t in build_core_tools(RunState(run_id="e1", task_prompt="edit"), ctx)}

    # LF old_string matches CRLF file unambiguously and preserves CRLF
    ok = tools["edit_file"].handler(
        file_path="app.py",
        old_string="def alpha():\n    return 1",
        new_string="def alpha():\n    return 2",
    )
    assert ok.startswith("Updated app.py")
    assert b"return 2\r\n" in sample.read_bytes()

    # Duplicate match reports line numbers
    dup = tools["edit_file"].handler(file_path="app.py", old_string="return", new_string="yield")
    assert "lines [2, 5]" in dup

    # Missing match reports closest snippet with line numbers
    miss = tools["edit_file"].handler(
        file_path="app.py",
        old_string="def beta():\n    return 999",
        new_string="def beta():\n    return 3",
    )
    assert "Closest section" in miss and "def beta():" in miss

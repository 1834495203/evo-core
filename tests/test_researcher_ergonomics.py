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


def _tool(tool_name: str, /, **args) -> ToolCallRequest:
    return ToolCallRequest(uuid4().hex, tool_name, json.dumps(args), args)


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


def test_nested_metrics_path_aliases_forwarded_options_and_compact_verify(tmp_path: Path) -> None:
    cfg = _single_cfg(tmp_path, "rt002_meta")
    step = 0
    base_id = ""
    nested_id = ""

    nested_script = (
        "import json\n"
        "from pathlib import Path\n"
        "Path('outputs').mkdir(exist_ok=True)\n"
        "Path('outputs/nested_metrics.json').write_text(json.dumps({\n"
        "    'meta': {'algo': 'hnsw', 'dim': 128, 'notes': 'n' * 650},\n"
        "    'datasets': [{'name': 'sift', 'recall': 0.95}],\n"
        "}), encoding='utf-8')\n"
    )
    checker_script = (
        "import json\n"
        "from pathlib import Path\n"
        "m = json.loads(Path('outputs/nested_metrics.json').read_text(encoding='utf-8'))\n"
        "ok = m['datasets'][0]['recall'] >= 0.9\n"
        "Path('outputs/checks.json').write_text(json.dumps({'checks': [{'name': 'recall_ok', 'passed': ok}]}), encoding='utf-8')\n"
    )
    base_script = (
        "import json\n"
        "from pathlib import Path\n"
        "Path('outputs').mkdir(exist_ok=True)\n"
        "Path('outputs/metrics.json').write_text(json.dumps({'score': 0.5}), encoding='utf-8')\n"
    )

    class Model:
        api_key = "sk-offline-rt002"

        def complete(self, messages, *, tools=None, **kwargs):
            nonlocal step, base_id, nested_id
            step += 1
            if step == 1:
                return _resp(
                    _tool("write_file", file_path="base.py", content=base_script),
                    _tool("write_file", file_path="pkg/__init__.py", content=""),
                    _tool("write_file", file_path="pkg/nested_exp.py", content=nested_script),
                    _tool("write_file", file_path="checker.py", content=checker_script),
                    _tool(
                        "run_experiment",
                        name="base",
                        purpose="Baseline run",
                        comparison="Baseline score",
                        metrics=["score"],
                        entrypoint="base.py",
                    ),
                )
            if step == 2:
                base_brief = _out(messages, "run_experiment")
                base_id = base_brief["job_id"]
                assert base_brief["results_dir"] == f"results/{base_id}"
                assert base_brief["metrics_file"] == f"results/{base_id}/metrics.json"
                assert "verification_hint" in base_brief
                assert any(p.startswith(f"results/{base_id}/") for p in base_brief["artifact_files"])
                return _resp(
                    _tool(
                        "run_experiment",
                        name="nested",
                        purpose="Nested HNSW module run",
                        comparison="Nested recall vs baseline",
                        metrics=["recall"],
                        entrypoint="pkg/nested_exp.py",
                        files=["pkg/__init__.py", "pkg/nested_exp.py", "checker.py"],
                        timeout_seconds=120,
                        parent_id=base_id,
                        metrics_path="outputs/nested_metrics.json",
                        check_runner="checks_json",
                        module=True,
                    ),
                )
            if step == 3:
                nested_brief = _out(messages, "run_experiment")
                nested_id = nested_brief["job_id"]
                assert nested_brief["metrics"]["meta"]["algo"] == "hnsw"
                assert nested_brief["metrics"]["datasets"][0]["recall"] == 0.95
                assert set(nested_brief["metric_keys"]) == {"meta", "datasets"}
                assert nested_brief["results_dir"] == f"results/{nested_id}"
                assert nested_brief["metrics_file"] == f"results/{nested_id}/nested_metrics.json"
                assert nested_brief["timeout_seconds"] == 120
                assert nested_brief["parent_id"] == base_id
                assert "verification_hint" in nested_brief
                assert f"results/{nested_id}/nested_metrics.json" in nested_brief["artifact_files"]
                return _resp(
                    _tool("read_file", file_path=f"results/{nested_id}/outputs/nested_metrics.json"),
                    _tool("read_evidence", reference=nested_id, file_path=f"results/{nested_id}/outputs/nested_metrics.json"),
                    _tool("verify_experiment", job_id=nested_id, checker="checker.py", runner="checks_json"),
                )
            if step == 4:
                file_msg = next(m["content"] for m in reversed(messages) if m.get("name") == "read_file")
                assert '"algo": "hnsw"' in file_msg
                ev = _out(messages, "read_evidence")
                assert '"algo": "hnsw"' in ev["content"]
                receipt = _out(messages, "verify_experiment")
                assert receipt["checks_passed"] is True
                assert receipt["passed_count"] == 1 and receipt["failed_count"] == 0
                assert receipt["checks"][0]["name"] == "recall_ok"
                assert "metrics" not in receipt and "source_manifest" not in receipt
                return LLMResponse(f"Verified nested HNSW recall 0.95 ({nested_id}) over {base_id}.", "")
            return LLMResponse("Done.", "")

    res = ResearchKernel(cfg, llm_client=Model()).run("Test rt-002 nested metrics and verify receipt.")
    assert res.status == "completed", res.error
    run_dir = Path(cfg.run_dir)
    snap = SqliteResearchStore(run_dir / "system/research.sqlite3").snapshot(res.study_id)
    nested_job = next(j for j in snap["jobs"] if j["id"] == nested_id)
    assert nested_job["spec"]["timeout_seconds"] == 120
    assert nested_job["spec"]["parent_id"] == base_id
    assert nested_job["spec"]["metrics_path"] == "outputs/nested_metrics.json"
    assert nested_job["spec"]["check_runner"] == "checks_json"
    assert nested_job["spec"]["module"] is True
    assert (run_dir / "progress_index.json").is_file()
    from evo_core.application.researcher import ResearcherTools
    from evo_core.system import build_system

    rt = ResearcherTools(
        SimpleNamespace(
            research_system=build_system(run_dir / "system"),
            module_registry=SimpleNamespace(has_capability=lambda *a: False),
            sandbox=SimpleNamespace(science_python_dir=None),
            workspace=Path(cfg.workspace),
            run_dir=run_dir,
            llm_client=SimpleNamespace(api_key=None),
            study_id=res.study_id,
        ),
        SimpleNamespace(plugins=[]),
        {},
    )
    index = rt.progress_index(snap)
    assert index["latest_checked_result"]["id"] == nested_id
    assert index["latest_checked_result"]["metrics"]["datasets[0].recall"] == 0.95
    assert index["unchecked_successful_runs"] == [base_id]


def test_inline_diagnostic_and_wait_for_evidence_compactor_protection(tmp_path: Path) -> None:
    cfg = _single_cfg(tmp_path, "inline_diag_meta")
    step = 0
    async_ref = ""

    class DiagModel:
        api_key = "sk-offline-inline"

        def complete(self, messages, *, tools=None, **kwargs):
            nonlocal step, async_ref
            step += 1
            if step == 1:
                return _resp(
                    _tool("run_diagnostic", purpose="Inline probe", code="print('inline ok')", kind="environment"),
                    _tool(
                        "run_diagnostic",
                        purpose="Async inline",
                        code="import time\ntime.sleep(0.05)\nprint('async inline done')",
                        kind="analysis",
                        wait=False,
                    ),
                )
            if step == 2:
                diags = [
                    json.loads(m["content"].split("\n\n[System Notice]", 1)[0])
                    for m in messages
                    if m.get("role") == "tool" and m.get("name") == "run_diagnostic"
                ]
                assert diags[0]["status"] == "succeeded"
                assert "inline ok" in diags[0]["stdout_tail"]
                assert diags[1]["status"] == "running"
                assert "wait_for_evidence" in diags[1]["note"]
                async_ref = diags[1]["reference"]
                assert not (Path(cfg.workspace) / "_inline_diag.py").exists()
                return _resp(_tool("wait_for_evidence", experiments=[async_ref], wait_seconds=30))
            if step == 3:
                waited = _out(messages, "wait_for_evidence")
                assert isinstance(waited, list) and len(waited) == 1
                assert waited[0]["status"] == "succeeded"
                return LLMResponse("Inline diagnostics completed.", "")
            return LLMResponse("Done.", "")

    res = ResearchKernel(cfg, llm_client=DiagModel()).run("Test inline run_diagnostic.")
    assert res.status == "completed", res.error

    # Verify ContextCompactorPlugin._clear_old_output preserves wait_for_evidence outputs
    comp_cfg = _single_cfg(tmp_path, "comp_protect_meta")
    comp_cfg.plugins.compactor.context_limit_tokens = 4000
    comp_cfg.plugins.compactor.edit_ratio = 0.25
    comp_cfg.plugins.compactor.trigger_ratio = 0.95
    comp_cfg.plugins.compactor.min_clear_tokens = 1
    comp_cfg.plugins.compactor.keep_recent_tools = 0
    big_wait = json.dumps([{"job_id": "exp_1", "metrics": {"recall": 0.95, "note": "w" * 900}}])
    big_exec = "x" * 1200 + "\n[Command succeeded]"
    state = RunState(run_id="protect_wait", task_prompt="Protect wait_for_evidence")
    state.messages = [
        {"role": "user", "content": state.task_prompt},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "w1", "type": "function", "function": {"name": "wait_for_evidence", "arguments": "{}"}}]},
        {"role": "tool", "name": "wait_for_evidence", "tool_call_id": "w1", "content": big_wait},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "e1", "type": "function", "function": {"name": "execute", "arguments": "{}"}}]},
        {"role": "tool", "name": "execute", "tool_call_id": "e1", "content": big_exec},
        {"role": "assistant", "content": "R " * 1200},
    ]
    events = []
    ctx = SimpleNamespace(
        config=comp_cfg,
        research_system=SimpleNamespace(artifacts=ArtifactStore(tmp_path / "comp_artifacts")),
        run_dir=tmp_path / "comp_protect_meta",
        llm_client=SimpleNamespace(api_key=None),
        emit_event=lambda name, **details: events.append((name, details)),
    )
    (tmp_path / "comp_protect_meta").mkdir(parents=True, exist_ok=True)
    ContextCompactorPlugin().before_model_call(state, [{"role": "system", "content": "sys"}, *state.messages], ctx)
    assert state.messages[2]["content"] == big_wait
    assert state.messages[4]["content"].startswith("[Archived tool output]")
    assert any(name == "context_tools_cleared" for name, _ in events)

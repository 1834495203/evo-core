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
from evo_core.runtime.checkpoint import ToolReceipts
from evo_core.system.interaction.commands import UserCommandInbox
from evo_core.system.research.literature import PluginLiteratureProvider
from evo_core.system.storage.sqlite import SqliteResearchStore
from evo_core.system.storage.artifacts import ArtifactStore


TOOLS = {"find_papers", "read_paper", "start_experiment", "review_implementation",
         "wait_for_evidence", "record_note", "read_evidence"}


def config(tmp_path, run="meta"):
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.default.yaml", {
        "workspace": str(tmp_path / "ws"),
        "run_dir": str(tmp_path / run),
    })
    cfg.researcher_tools = "focused"
    cfg.modules["coding"] = {
        "enabled": True, "contract": "native",
        "factory": "evo_core.modules.native:coding_factory", "options": {"require_review": True},
    }
    return cfg


def tool(tool_name, **args):
    return ToolCallRequest(uuid4().hex, tool_name, json.dumps(args), args)


def response(*calls):
    return LLMResponse("", "", tool_calls=list(calls))


class Model:
    api_key = "sk-offline-test-key"

    def __init__(self, researcher):
        self.researcher = researcher
        self.coder_calls = 0

    def complete(self, messages, tools=None, **kwargs):
        names = {item["function"]["name"] for item in tools}
        if "write_file" in names:
            self.coder_calls += 1
            if self.coder_calls == 1:
                return response(
                    tool("write_file", file_path="experiment.py",
                         content="import json\nfrom pathlib import Path\ndef score(): return 7\n"
                         "if __name__ == '__main__':\n"
                         "    Path('outputs').mkdir(exist_ok=True)\n"
                         "    Path('outputs/metrics.json').write_text(json.dumps({'score': score()}))\n"),
                    tool("write_file", file_path="test_experiment.py",
                         content="from experiment import score\ndef test_score(): assert score() == 7\n"),
                    tool("write_file", file_path="check_experiment.py",
                         content="import json\nfrom pathlib import Path\n"
                         "metrics = json.loads(Path('outputs/metrics.json').read_text())\n"
                         "Path('outputs/checks.json').write_text(json.dumps({'checks': "
                         "[{'name': 'score', 'passed': metrics['score'] == 7}]}))\n"),
                )
            return LLMResponse("Implemented the experiment and independent check.", "")
        assert names == TOOLS
        assert "poll_coding_tasks" not in messages[0]["content"]
        return self.researcher(messages)


def output(messages, name):
    return next(json.loads(m["content"].split("\n\n[System Notice]", 1)[0]) for m in reversed(messages)
                if m["role"] == "tool" and m["name"] == name)


def test_experiment_first_and_project_memory_through_research_kernel(tmp_path):
    cfg = config(tmp_path)
    step = 0

    def researcher(messages):
        nonlocal step
        step += 1
        if step == 1:
            return response(
                tool("record_note", kind="hypothesis", text="The fixture returns a deterministic score."),
                tool("start_experiment", name="fixture-score", design="Measure the fixed score"),
            )
        if step == 2:
            return response(tool("wait_for_evidence"))
        if step == 3:
            ready = output(messages, "wait_for_evidence")
            assert ready["status"] == "review", ready
            store = SqliteResearchStore(Path(cfg.run_dir) / "system/research.sqlite3")
            UserCommandInbox(store).send(store.list_studies()[0]["id"], "pause")
            return response(tool("record_note", kind="hypothesis", text="This write is blocked by pause."))
        if step == 4:
            assert "[Saved study evidence]" in messages[-1]["content"]
            assert "The fixture returns a deterministic score." in messages[-1]["content"]
            ready = output(messages, "wait_for_evidence")
            return response(tool("read_evidence", reference=ready["id"], file_path="experiment.py"))
        if step == 5:
            assert "def score()" in output(messages, "read_evidence")["content"]
            return response(tool("review_implementation", experiment_id=output(messages, "wait_for_evidence")["id"],
                                 approved=True, rationale="Measures the requested score"))
        if step == 6:
            return response(tool("wait_for_evidence"))
        result = output(messages, "wait_for_evidence")
        assert result["status"] == "completed", result
        assert result["result"]["metrics"] == {"score": 7}
        assert result["result"]["checks_passed"]
        job_id = result["result"]["job_id"]
        if step == 7:
            return response(tool("record_note", kind="observation", text="The fixture score was 7.",
                                 refs=[job_id], scope="project"))
        return LLMResponse(f"The fixture score was 7 ({job_id}).", "")

    result = ResearchKernel(cfg, llm_client=Model(researcher)).run("Measure the fixture score.")
    assert result.status == "paused", result.error
    resumed = Model(researcher)
    result = ResearchKernel(cfg, llm_client=resumed).run("Measure the fixture score.", resume=True)
    assert result.status == "completed", result.error
    assert resumed.coder_calls == 0
    assert (Path(cfg.workspace) / "final_report.md").is_file()
    assert (Path(cfg.run_dir) / "system/reports/research_bundle.zip").is_file()

    def recall(messages):
        all_content = "\n".join(m.get("content") or "" for m in messages)
        assert "The fixture score was 7." in all_content
        assert "[Related project memory]" in all_content
        return response(tool("read_evidence", scope="project", query="fixture score"))

    def read_recalled_evidence(messages):
        if not any(m.get("name") == "read_evidence" for m in messages):
            return recall(messages)
        memory = output(messages, "read_evidence")["memories"][0]
        assert memory["details"]["evidence"][0]["metrics"] == {"score": 7}
        assert memory["details"]["run_id"] == result.run_id
        return LLMResponse("Current evidence is limited to prior work.", "")

    second = config(tmp_path, "next")
    result = ResearchKernel(second, llm_client=Model(read_recalled_evidence)).run("Revisit the fixture score.")
    assert result.status == "completed", result.error
    store = SqliteResearchStore(Path(second.run_dir) / "system/research.sqlite3")
    assert store.snapshot(result.study_id)["jobs"] == []


def test_literature_only_report(tmp_path, monkeypatch):
    url = "https://example.test/literature-fixture"
    monkeypatch.setattr(PluginLiteratureProvider, "search", lambda *a: [
        {"title": "Offline test source", "url": url, "abstract": "An example summary."}
    ])
    monkeypatch.setattr(PluginLiteratureProvider, "read", lambda *a: {
        "content": "Text from the offline research fixture.", "excerpt": "Offline fixture.",
        "reading_depth": "fulltext_read", "locator": "section 1",
    })
    step = 0

    def researcher(messages):
        nonlocal step
        step += 1
        if step == 1:
            return response(tool("find_papers", query="fixture research"))
        if step == 2:
            candidate = output(messages, "find_papers")[0]["candidate_id"]
            return response(tool("read_paper", reference=candidate))
        paper = output(messages, "read_paper")
        assert paper["reading_depth"] == "fulltext_read"
        assert "Text from the offline research fixture." == paper["text"]
        return LLMResponse(f"This review describes the example source ({paper['source_id']}).", "")

    cfg = config(tmp_path)
    model = Model(researcher)
    result = ResearchKernel(cfg, llm_client=model).run("Read the fixture source and summarize it.")
    assert result.status == "completed", result.error
    assert model.coder_calls == 0
    assert (Path(cfg.workspace) / "final_report.md").is_file()
    assert (Path(cfg.run_dir) / "system/reports/research_bundle.zip").is_file()


def test_single_agent_delivers_two_incremental_checked_results(tmp_path):
    cfg = config(tmp_path)
    cfg.researcher_tools = "single"
    cfg.modules["coding"] = {"enabled": False}
    cfg.plugins.harness.max_experiments = 2
    calls = 0
    first = None

    def script(value):
        return ("import json\nfrom pathlib import Path\nPath('outputs').mkdir(exist_ok=True)\n"
                f"Path('outputs/metrics.json').write_text(json.dumps({{'score': {value}}}))\n")

    class SingleModel:
        api_key = "sk-offline-single-agent"

        def complete(self, messages, tools=None, **kwargs):
            nonlocal calls, first
            names = {item["function"]["name"] for item in tools}
            assert names == {"find_papers", "read_paper", "read_evidence", "record_note",
                             "ls", "read_file", "write_file", "edit_file", "run_experiment", "wait_for_evidence",
                             "verify_experiment", "run_diagnostic", "search_text"}
            calls += 1
            if calls == 1:
                return response(
                    tool("write_file", file_path="probe.py", content="print('probe ' + 'x' * 6000 + ' end')\n"),
                    tool("run_diagnostic", purpose="Check runtime output", entrypoint="probe.py", kind="environment"),
                    tool("write_file", file_path="pilot.py", content=script(1)),
                    tool("write_file", file_path="checker.py",
                         content="import json\nfrom pathlib import Path\n"
                         "metrics = json.loads(Path('outputs/metrics.json').read_text())\n"
                         "Path('outputs/checks.json').write_text(json.dumps({'checks': "
                         "[{'name': 'valid score', 'passed': metrics['score'] in (1, 2)}]}))\n"),
                    tool("run_experiment", name="pilot", purpose="Measure initial result",
                         comparison="Initial fixture versus the follow-up", metrics=["score"],
                         entrypoint="pilot.py", check_entrypoint="checker.py"),
                )
            if calls == 2:
                first = output(messages, "run_experiment")
                diagnostic = output(messages, "run_diagnostic")
                assert first["metrics"] == {"score": 1} and first["checks_passed"] is True
                assert diagnostic["status"] == "succeeded"
                return response(tool("read_evidence", reference=diagnostic["logs"]["stdout.log"], offset=6000))
            if calls == 3:
                assert output(messages, "read_evidence")["content"].rstrip().endswith(" end")
                return response(
                    tool("record_note", kind="observation", text="The pilot produced score 1.", refs=[first["job_id"]]),
                    tool("edit_file", file_path="pilot.py", old_string="'score': 1", new_string="'score': 2"),
                    tool("run_experiment", name="follow-up", purpose="Try a revised implementation",
                         comparison="Compare revised implementation to pilot", metrics=["score"],
                         entrypoint="pilot.py", wait=False),
                )
            if calls == 4:
                return response(tool("wait_for_evidence", experiments=["follow-up"]))
            second = output(messages, "wait_for_evidence")[0]
            assert second["metrics"] == {"score": 2}, second
            if calls == 5:
                return response(tool("verify_experiment", job_id=second["job_id"], check_entrypoint="checker.py"))
            assert output(messages, "verify_experiment")["checks_passed"] is True
            return LLMResponse(f"Pilot score 1 ({first['job_id']}); follow-up score 2 ({second['job_id']}).", "")

    result = ResearchKernel(cfg, llm_client=SingleModel()).run("Measure a pilot, then compare a revised implementation.")
    assert result.status == "completed", result.error
    snapshot = SqliteResearchStore(Path(cfg.run_dir) / "system/research.sqlite3").snapshot(result.study_id)
    assert len(snapshot["jobs"]) == 2
    assert snapshot["experiment_budget"] == {"limit": 2, "used": 2, "pending_reservations": 0, "remaining": 0}
    assert json.loads(snapshot["jobs"][0]["spec"]["protocol"])["metrics"] == ["score"]
    assert snapshot["jobs"][0]["manifest"]["pilot.py"] != snapshot["jobs"][1]["manifest"]["pilot.py"]
    assert len(list((Path(cfg.run_dir) / "system/engineering").glob("diag_*/record.json"))) == 1
    summary = json.loads((Path(cfg.run_dir) / "summary.json").read_text(encoding="utf-8"))
    assert summary["model_calls_by_actor"] == {"main": 6}
    events = (Path(cfg.run_dir) / "events.jsonl").read_text(encoding="utf-8")
    assert '"event": "context_archived"' not in events


def test_single_context_keeps_history_until_pressure_and_persists_handoff(tmp_path):
    cfg = config(tmp_path)
    cfg.researcher_tools = "single"
    cfg.plugins.compactor.context_limit_tokens = 1800
    cfg.plugins.compactor.keep_recent_messages = 4
    cfg.plugins.compactor.keep_recent_tools = 1
    state = RunState(run_id="fixture", task_prompt="What controls recall?")
    state.messages = [{"role": "user", "content": state.task_prompt}, *(
        {"role": "assistant", "content": f"Short finding {i}"} for i in range(18)
    )]
    events = []
    summarized = []
    artifacts = ArtifactStore(tmp_path / "artifacts")

    class Summarizer:
        api_key = None

        def complete(self, messages, **kwargs):
            summarized.append(messages)
            assert "note-7" in messages[-1]["content"]
            return LLMResponse("note-7 reports a graph recall difference; validate under matched recall.", "")

    ctx = SimpleNamespace(config=cfg, research_system=SimpleNamespace(artifacts=artifacts),
                          run_dir=tmp_path, llm_client=Summarizer(),
                          emit_event=lambda name, **details: events.append((name, details)))
    plugin = ContextCompactorPlugin()
    head = {"role": "system", "content": "Researcher"}
    assert plugin.before_model_call(state, [head, *state.messages], ctx)[1:] == state.messages
    assert not summarized and not events
    for i in range(4):
        state.messages.append({"role": "tool", "name": "read_paper", "tool_call_id": str(i),
                               "content": "Literature passage. " * 56})
    plugin.before_model_call(state, [head, *state.messages], ctx)
    assert not summarized
    assert events[-1][0] == "context_tools_cleared"
    assert "[Archived tool output]" in state.messages[-4]["content"]
    assert "Full output:" not in state.messages[-1]["content"]
    state.messages.append({"role": "assistant", "content": "Evidence from note-7"})
    for i in range(20):
        state.messages.append({"role": "assistant", "content": "Interpretation and evidence " * 19})
        state.messages.append({"role": "user", "content": f"Preserved context {i}"})
    projected = plugin.before_model_call(state, [head, *state.messages], ctx)
    assert len(summarized) == 1
    assert "validate under matched recall" in projected[2]["content"]
    handoff = json.loads((tmp_path / "working_summary.json").read_text(encoding="utf-8"))
    assert handoff["status"] == "summarized"
    assert "note-7" in artifacts.read(handoff["archive"].removeprefix("artifact:")).decode()
    assert projected[-1]["content"] == "Preserved context 19"


def test_single_agent_records_focused_passage_and_linked_note(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg.researcher_tools = "single"
    cfg.modules["coding"] = {"enabled": False}
    marker = "The filter-aware traversal uses exact attribute predicates."
    monkeypatch.setattr(PluginLiteratureProvider, "read", lambda *a: {
        "content": "An introduction. " * 300 + "\n\n" + "Background. " * 280 + marker,
        "excerpt": "Introduction", "reading_depth": "fulltext_read", "locator": "fixture text",
    })
    source = None
    document_ref = None
    calls = 0

    class Reader:
        api_key = "sk-offline-focus-reading"

        def complete(self, messages, **kwargs):
            nonlocal calls, source, document_ref
            calls += 1
            if calls == 1:
                return response(tool("read_paper", reference="https://example.test/reading",
                                     focus_query="exact attribute predicates"))
            if calls == 2:
                page = output(messages, "read_paper")
                assert marker in page["text"] and page["reading_depth"] == "fulltext_read"
                source = page["source_id"]
                document_ref = page["document_ref"]
                return response(tool("read_paper", reference=source, focus_query="exact attribute predicates"))
            if calls == 3:
                page = output(messages, "read_paper")
                assert page["source_id"] == source and page["previously_read"]
                assert "[Reading progress]" in messages[-1]["content"]
                return response(tool("record_note", kind="observation",
                                     text="The predicates are exact in this traversal. Compare against post-filtering.",
                                     refs=[source], document_ref=document_ref, scope="project"))
            return LLMResponse(f"The fixture uses exact attribute predicates ({source}).", "")

    result = ResearchKernel(cfg, llm_client=Reader()).run("Read the fixture about attribute predicates.")
    assert result.status == "completed", result.error
    snapshot = SqliteResearchStore(Path(cfg.run_dir) / "system/research.sqlite3").snapshot(result.study_id)
    passage = next(r for r in snapshot["records"] if r["id"] == source)
    assert passage["details"]["read_span"]["focus_query"] == "exact attribute predicates"
    assert len([r for r in snapshot["records"] if r["details"].get("read_span")]) == 1
    assert any(r["kind"] == "observation" and r["refs"] == [source] for r in snapshot["records"])

    class Reuse:
        api_key = Reader.api_key

        def complete(self, messages, **kwargs):
            if not any(m.get("name") == "read_paper" for m in messages):
                return response(tool("read_paper", reference="https://example.test/reading", view="overview"))
            overview = output(messages, "read_paper")
            assert overview["document_ref"] == document_ref
            assert overview["reading_status"] == "unread" and overview["note_count"] == 1
            assert overview["notes"][0]["id"].startswith("memory:")
            return LLMResponse("Prior project notes are available.", "")

    second = config(tmp_path, "next-study")
    second.researcher_tools = "single"
    second.modules["coding"] = {"enabled": False}
    assert ResearchKernel(second, llm_client=Reuse()).run("Review the predicate comparison.").status == "completed"


def test_single_agent_long_text_overview_and_notes_survive_resume(tmp_path):
    cfg = config(tmp_path)
    cfg.researcher_tools = "single"
    cfg.modules["coding"] = {"enabled": False}
    reference = None
    stage = 0

    class Reader:
        api_key = "sk-offline-linked-reading"

        def complete(self, messages, **kwargs):
            nonlocal stage, reference
            stage += 1
            if stage == 1:
                return response(
                    tool("write_file", file_path="long.txt", content="A useful first premise. " * 180),
                    tool("read_evidence", reference="workspace:long.txt", view="overview"),
                )
            if stage == 2:
                index = output(messages, "read_evidence")
                reference = index["document_ref"]
                assert index["reading_status"] == "unread" and index["note_count"] == 0
                return response(
                    tool("record_note", kind="document", text="Intent: check the opening argument.", document_ref=reference),
                    tool("read_evidence", reference=reference),
                )
            if stage == 3:
                index = output(messages, "read_evidence")
                assert index["reading_status"] == "unread" and index["note_count"] == 1
                assert "content" not in index
                return response(tool("read_evidence", reference=reference, view="content", max_chars=48))
            if stage == 4:
                page = output(messages, "read_evidence")
                assert "useful first premise" in page["content"]
                assert page["reading_status"] == "partially_read" and page["next_offset"] == 48
                return response(tool("record_note", kind="document", text="The opening repeats the first premise.",
                                     document_ref=reference, refs=[page["reading_id"]], scope="project"))
            if stage == 5:
                return LLMResponse("Reading completed for this session.", "")
            if stage == 6:
                return response(tool("read_evidence", reference=reference))
            index = output(messages, "read_evidence")
            assert index["read_ranges"] == [[0, 48]] and index["next_unread_offset"] == 48
            assert index["note_count"] == 2 and index["reading_count"] == 1
            assert "opening repeats" in index["notes"][-1]["preview"]
            assert "content" not in index
            return LLMResponse("The prior reading and notes were recovered.", "")

    first = ResearchKernel(cfg, llm_client=Reader()).run("Read and annotate the long text.")
    assert first.status == "completed", first.error
    restored = ResearchKernel(cfg, llm_client=Reader()).run("Read and annotate the long text.", resume=True)
    assert restored.status == "completed", restored.error
    assert restored.run_id == first.run_id and stage == 7


@pytest.mark.parametrize("save_receipt", [False, True])
def test_single_agent_restart_reattaches_submitted_experiment(tmp_path, monkeypatch, save_receipt):
    cfg = config(tmp_path)
    cfg.researcher_tools = "single"
    cfg.modules["coding"] = {"enabled": False}
    cfg.plugins.harness.max_experiments = 1
    question = "Compare the fixed pilot with a reference score."
    complete = ToolReceipts.complete
    checkpoint_at_exit = None

    def interrupt_after_submit(self, record, result, **kwargs):
        nonlocal checkpoint_at_exit
        if record["tool"] == "run_experiment":
            checkpoint_at_exit = (Path(cfg.run_dir) / "state.json").read_bytes()
            if save_receipt:
                complete(self, record, result, **kwargs)
            raise RuntimeError("Simulated crash after submitting the experiment")
        complete(self, record, result, **kwargs)

    class InitialModel:
        api_key = "sk-offline-checkpoint"

        def complete(self, messages, *, tools=None, **kwargs):
            return response(
                tool("write_file", file_path="pilot.py",
                     content="from pathlib import Path\nPath('outputs').mkdir()\n"
                             "Path('outputs/metrics.json').write_text('{\"score\": 1}')\n"),
                tool("write_file", file_path="checker.py",
                     content="from pathlib import Path\n"
                             "ok = '\"score\": 1' in Path('outputs/metrics.json').read_text()\n"
                             "import json\nPath('outputs/checks.json').write_text(json.dumps("
                             "{'checks': [{'name': 'reference score', 'passed': ok}]}))\n"),
                tool("run_experiment", name="pilot", purpose=question, comparison="Pilot versus reference",
                     metrics=["score"], entrypoint="pilot.py", check_entrypoint="checker.py"),
            )

    with monkeypatch.context() as patch:
        patch.setattr(ToolReceipts, "complete", interrupt_after_submit)
        interrupted = ResearchKernel(cfg, llm_client=InitialModel()).run(question)
    assert interrupted.status == "failed"
    assert "Simulated crash" in interrupted.error
    # A process killed at this boundary would skip the kernel's cleanup save.
    assert checkpoint_at_exit is not None
    (Path(cfg.run_dir) / "state.json").write_bytes(checkpoint_at_exit)

    class ResumedModel:
        api_key = InitialModel.api_key

        def complete(self, messages, *, tools=None, **kwargs):
            result = output(messages, "run_experiment")
            assert result["job_id"] == "exp_1"
            assert result["metrics"] == {"score": 1} and result["checks_passed"]
            assert result.get("recovered", False) is (not save_receipt)
            assert sum(m.get("name") == "write_file" for m in messages) == 2
            assert "[Study progress index]" in messages[-1]["content"]
            return LLMResponse("The pilot measured the reference score of 1 (exp_1).", "")

    restored = ResearchKernel(cfg, llm_client=ResumedModel()).run(question, resume=True)
    assert restored.status == "completed", restored.error
    assert restored.run_id == interrupted.run_id
    run_dir = Path(cfg.run_dir)
    snapshot = SqliteResearchStore(run_dir / "system/research.sqlite3").snapshot(restored.study_id)
    assert snapshot["experiment_budget"] == {"limit": 1, "used": 1, "pending_reservations": 0, "remaining": 0}
    assert len(snapshot["jobs"]) == 1
    index = json.loads((run_dir / "progress_index.json").read_text(encoding="utf-8"))
    assert index["latest_checked_result"]["id"] == "exp_1"
    assert (Path(cfg.workspace) / "final_report.md").is_file()
    assert (Path(cfg.workspace) / "final_report.md").is_file()

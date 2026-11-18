"""Human experiment references remain scoped, durable and bound to canonical evidence."""
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, replace
import json
import io
from pathlib import Path
import zipfile

import pytest

from evo_core.config import CoreConfig
from evo_core.harness_server import HarnessSession
from evo_core.system import build_system
from evo_core.system.domain import ExperimentSpec, experiment_name
from evo_core.system.interaction.qa import CompanionQAAgent
from evo_core.system.research.evidence_contract import resolve_cited_experiment_ids


def setup_project(tmp_path):
    system = build_system(tmp_path / "system")
    study = system.controller.create("Named experiments", max_experiments=None)
    source = tmp_path / "source"
    source.mkdir()
    (source / "run.py").write_text("print('ok')", encoding="utf-8")
    spec = ExperimentSpec("Measure a baseline", str(source), ("run.py",), "run.py", "p", "d", name="基线-30种子")
    return system, study, spec


def test_names_are_unique_scoped_idempotent_and_survive_restart(tmp_path):
    system, study, spec = setup_project(tmp_path)
    job = system.harness.submit(study.id, 1, spec, "once")
    assert system.harness.submit(study.id, 1, spec, "once").id == job.id
    assert system.harness.resolve(" 基线-30种子 ", study_id=study.id).id == job.id
    assert system.harness.get(job.id).id == job.id
    with pytest.raises(ValueError, match="already exists"):
        system.harness.submit(study.id, 1, spec, "another")
    english = system.harness.submit(study.id, 1, replace(spec, name="Main-V1"), "english")
    assert system.harness.resolve("main-v1", study_id=study.id).id == english.id
    with pytest.raises(ValueError, match="already exists"):
        system.harness.submit(study.id, 1, replace(spec, name="MAIN-v1"), "duplicate-case")
    other = system.controller.create("Another study")
    same_name = system.harness.submit(other.id, 1, spec, "other")
    assert system.harness.resolve(spec.name, study_id=other.id).id == same_name.id
    with pytest.raises(ValueError, match="Ambiguous"):
        system.harness.get(spec.name)
    with pytest.raises(ValueError, match="another study"):
        system.harness.resolve(job.id, study_id=other.id)
    with pytest.raises(KeyError, match="Unknown experiment"):
        system.harness.resolve("typo", study_id=study.id)
    restored = build_system(tmp_path / "system")
    assert restored.harness.resolve(spec.name, study_id=study.id).id == job.id
    assert len(restored.queries.snapshot(study.id)["jobs"]) == 2


def test_concurrent_same_name_is_rejected_atomically(tmp_path):
    system, study, spec = setup_project(tmp_path)
    def submit(key):
        try:
            return system.harness.submit(study.id, 1, spec, key).status
        except ValueError as exc:
            assert "already exists" in str(exc)
            return "rejected"
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(submit, ["a", "b"])) == ["queued", "rejected"]
    assert len(system.queries.snapshot(study.id)["jobs"]) == 1


@pytest.mark.parametrize("name", ["x\ny", "x" * 161, "exp_" + "a" * 32])
def test_invalid_display_names_are_rejected(name):
    with pytest.raises(ValueError):
        experiment_name(name)


def test_named_exp_prefix_is_not_mistaken_for_unknown_id():
    job_id = "exp_" + "a" * 32
    assert resolve_cited_experiment_ids("Result from `exp_001-main`.", [job_id],
                                       {job_id: "exp_001-main"}) == ({job_id}, set())


def test_legacy_job_without_name_is_loadable(tmp_path):
    system, study, spec = setup_project(tmp_path)
    job = system.harness.submit(study.id, 1, replace(spec, name=""), "legacy")
    with system.store.connection(write=True) as db:
        body = json.loads(db.execute("SELECT body FROM jobs WHERE id=?", (job.id,)).fetchone()[0])
        body["spec"].pop("name")
        db.execute("UPDATE jobs SET body=? WHERE id=?", (json.dumps(body), job.id))
    restored = build_system(tmp_path / "system")
    assert restored.harness.get(job.id).id == job.id
    progress = restored.queries.progress(study.id)["experiments"][0]
    assert progress["name"] == "" and progress["display_name"] == spec.purpose


def test_names_work_through_tools_approval_results_notes_and_report(tmp_path):
    cfg = CoreConfig(workspace=str(tmp_path / "ws"), run_dir=str(tmp_path / "meta"), strict_roles=False)
    cfg.plugins.sanity_gate.enabled = False
    cfg.plugins.harness.experiment_timeout_seconds = 20
    session = HarnessSession(cfg, "Named experiment integration")
    def invoke(tool, **kwargs):
        result = session.invoke(tool, kwargs)
        assert result.status == "completed", result.error
        return result.data
    ws = Path(cfg.workspace)
    (ws / "producer.py").write_text(
        "import json\nfrom pathlib import Path\nPath('outputs').mkdir(exist_ok=True)\n"
        "Path('outputs/values.txt').write_text('10,20')\n"
        "Path('outputs/metrics.json').write_text(json.dumps({'n':2}))\n", encoding="utf-8")
    (ws / "analysis.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "meta=json.loads(Path('inputs/input_jobs.json').read_text(encoding='utf-8'))\n"
        "assert meta['jobs'][0]['name']=='独立基线'\n"
        "jid=meta['jobs'][0]['job_id']\n"
        "vals=Path(f'inputs/{jid}/values.txt').read_text().split(',')\n"
        "Path('outputs').mkdir(exist_ok=True)\n"
        "Path('outputs/metrics.json').write_text(json.dumps({'total':sum(map(int,vals))}))\n", encoding="utf-8")
    (ws / "check.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "m=json.loads(Path('outputs/metrics.json').read_text())\n"
        "Path('outputs/checks.json').write_text(json.dumps({'checks':[{'name':'positive','passed':all(v>0 for v in m.values())}]}))\n",
        encoding="utf-8")
    try:
        up = invoke("submit_experiment", name="独立基线", purpose="Producer", entrypoint="producer.py",
                    files=["producer.py", "check.py"], protocol="p", data_version="d", check_entrypoint="check.py")
        assert up["name"] == up["display_name"] == "独立基线" and up["checks_passed"] is True
        assert invoke("poll_experiments", experiments=["独立基线"], wait_seconds=0)[0]["job_id"] == up["job_id"]
        bad = session.invoke("poll_experiments", {"experiments": ["unknown"], "wait_seconds": 0})
        assert bad.status == "failed" and "Unknown experiment" in bad.error.message
        note = invoke("annotate_experiment", job_id="独立基线", note="Data ready")
        assert note["details"]["refs"] == [up["job_id"]]
        note = invoke("write_long_term_note", kind="observation", text="Baseline measured", refs=["独立基线"])
        assert note["details"]["refs"] == [up["job_id"]]
        observation = invoke("record_research_note", kind="observation", text="Producer ready", refs=["独立基线"])
        assert observation["refs"] == [up["job_id"]]
        system = session.ctx.research_system
        snapshot = system.queries.snapshot(session.ctx.study_id)
        qa = CompanionQAAgent(system.queries, system.events, system.artifacts, ws)
        detail = qa._build_read_tools(snapshot)["get_experiment_detail"][1]("独立基线")
        assert json.loads(detail)["id"] == up["job_id"]
        gate = session.harness.before_tool_call(session.state, "execute",
                                               {"purpose": "analysis", "experiment_ids": ["独立基线"]}, session.ctx)
        assert gate.action != "block"
        # Approval stores a name; submission can use the equivalent canonical ID.
        task = invoke("create_coding_task", text="Analyze existing data")
        spec = ExperimentSpec("Analysis", str(ws), ("analysis.py", "check.py"), "analysis.py", "p", "d",
                              timeout_seconds=20, check_entrypoint="check.py", input_jobs=("独立基线",))
        run = asdict(spec)
        run.pop("source_dir")
        run.pop("files")
        coding = session.ctx.module_registry.get("coding")
        sub = coding.submit(task["id"], str(ws), list(spec.files), run)
        invoke("review_code_submission", submission_id=sub["id"], approved=True, notes="Use existing inputs")
        down = invoke("submit_experiment", name="汇总分析", purpose="Analysis", entrypoint="analysis.py", protocol="p",
                      data_version="d", code_submission_id=sub["id"], input_jobs=[up["job_id"]], parent_id="独立基线")
        assert down["metrics"] == {"total": 30} and down["name"] == "汇总分析"
        stored = session.ctx.research_system.harness.get(down["job_id"])
        assert stored.spec["input_jobs"] == [up["job_id"]] and stored.spec["parent_id"] == up["job_id"]
        assert invoke("verify_experiment", job_id="汇总分析", check_entrypoint="check.py")["checks_passed"] is True
        report = invoke("archive_research_report", content="# Result\n\n`汇总分析` measured total=30.\n", refs=["汇总分析"])
        records = session.ctx.research_system.queries.snapshot(session.ctx.study_id)["records"]
        assert next(r for r in records if r["id"] == report["record_id"])["refs"] == [down["job_id"]]
        assert invoke("get_research_status")["experiments"][-1]["name"] == "汇总分析"
        bundle = invoke("export_research_bundle")
        with zipfile.ZipFile(bundle["bundle"]) as archive:
            rows = list(csv.DictReader(io.StringIO(archive.read("metrics.csv").decode("utf-8"))))
            assert {row["name"] for row in rows} == {"独立基线", "汇总分析"}
        desc = invoke("annotate_experiment", job_id="汇总分析", note="Flaw noted in review fixture", kind="limitation")
        assert desc["details"]["refs"] == [down["job_id"]]
        assert "Flaw noted in review fixture" in invoke("get_research_status")["experiments"][-1]["notes"]
    finally:
        session.close()

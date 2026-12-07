"""Tests for unified .env/password_file resolution, SSH env auto-registration, modular splits, and EvoCoreOperator."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from evo_core.application.targets import coerce_target_config, resolve_target_password
from evo_core.config import CoreConfig, TargetConfig, load_env_file_values, read_secret_file
from evo_core.mcp_server import EvoCoreOperator
from evo_core.modules import ssh_remote
from evo_core.modules.ssh import HybridWorkerPool, ParamikoTransport, SSHRemoteManager, SSHRemoteTarget
from evo_core.plugins.harness import ResearchHarnessPlugin
from evo_core.protocol import HookContext, RunState
from evo_core.sandbox import WorkspaceSandbox
from evo_core.system.bootstrap import build_system


def test_password_file_and_dotenv_resolution_and_redaction(tmp_path: Path, monkeypatch):
    pwd_file = tmp_path / "secret.pwd"
    pwd_file.write_text("file_secret_123\n", encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text("MY_SSH_PASS=dotenv_secret_456\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert read_secret_file("secret.pwd") == "file_secret_123"
    assert load_env_file_values()["MY_SSH_PASS"] == "dotenv_secret_456"

    t_file = coerce_target_config({"kind": "ssh", "host": "h", "user": "u", "password_file": "secret.pwd"})
    t_env = coerce_target_config({"kind": "ssh", "host": "h", "user": "u", "password_env": "MY_SSH_PASS"})
    cfg = CoreConfig(targets={"t_file": t_file, "t_env": t_env})

    assert resolve_target_password(cfg, "t_file", t_file) == "file_secret_123"
    assert resolve_target_password(cfg, "t_env", t_env) == "dotenv_secret_456"

    redacted = cfg.secrets_to_redact()
    assert "file_secret_123" in redacted
    assert "dotenv_secret_456" in redacted


def test_ssh_remote_package_split_exports():
    assert ssh_remote.SSHRemoteTarget is SSHRemoteTarget
    assert ssh_remote.SSHRemoteManager is SSHRemoteManager
    assert ssh_remote.HybridWorkerPool is HybridWorkerPool
    assert ssh_remote.ParamikoTransport is ParamikoTransport


def test_ssh_remote_python_auto_preregistered_on_before_run(tmp_path: Path):
    ws = tmp_path / "ws"
    run_dir = tmp_path / "run_meta"
    ws.mkdir()
    run_dir.mkdir()

    cfg = CoreConfig(
        workspace=str(ws),
        run_dir=str(run_dir),
        default_target="gpu",
        targets={
            "gpu": TargetConfig(
                kind="ssh",
                host="example.invalid",
                port=2222,
                user="root",
                remote_root="/root/autodl-tmp/tsfm",
                remote_python="/root/autodl-tmp/tsfm/.venv/bin/python",
                env={"HF_ENDPOINT": "https://hf-mirror.com"},
                description="Remote 4090D",
            )
        },
    )
    plugin = ResearchHarnessPlugin()
    state = RunState(run_id="r-autoreg", task_prompt="Test auto env registration")
    ctx = HookContext(
        config=cfg,
        workspace=ws,
        run_dir=run_dir,
        sandbox=WorkspaceSandbox(ws),
        bg_manager=None,
        llm_client=SimpleNamespace(api_key=None),
        emit_event=lambda *a, **k: None,
        state=state,
    )
    plugin.before_run(state, ctx)
    try:
        envs = ctx.research_system.environments.list()
        names = {e["name"]: e for e in envs}
        assert "gpu_default" in names
        assert names["gpu_default"]["python"] == "/root/autodl-tmp/tsfm/.venv/bin/python"
        assert names["gpu_default"]["target"] == "gpu"
        assert names["gpu_default"]["env"]["HF_ENDPOINT"] == "https://hf-mirror.com"
        assert names["gpu_default"]["is_default"] is True
    finally:
        if plugin._pool is not None:
            plugin._pool.shutdown()


def test_evocore_operator_status_steer_ask_and_list_runs(tmp_path: Path):
    run_meta = tmp_path / "runs" / "demo" / "run_meta"
    sys_root = run_meta / "system"
    system = build_system(sys_root)
    study = system.controller.create("Operator smoke study")
    (run_meta / "live_snapshot.json").write_text(
        json.dumps(
            {
                "study": {"id": study.id, "status": "running"},
                "experiments": [],
                "runtime": {
                    "run_id": "run-demo",
                    "status": "running",
                    "model_calls": 5,
                    "tool_calls_total": 9,
                    "input_tokens": 1000,
                    "cached_input_tokens": 900,
                    "elapsed_seconds": 12.5,
                },
            }
        ),
        encoding="utf-8",
    )

    op = EvoCoreOperator()
    try:
        report = op.status(str(run_meta), include_tails=False)
        assert report.study_id == study.id
        assert report.model_calls == 5
        assert report.cache_hit_rate == 90.0

        receipt = op.steer(str(run_meta), "suggestion", "Focus on TTM baseline")
        assert receipt.study_id == study.id
        assert receipt.kind == "suggestion"

        ans = op.ask(str(run_meta), "What is the current status?", no_llm=True)
        assert ans.study_id == study.id
        assert ans.answer

        runs = op.list_runs(str(tmp_path / "runs"))
        assert len(runs) == 1
        assert runs[0].name == "demo"
        assert runs[0].run_id == "run-demo"
    finally:
        op.close()


def test_externalized_prompts_and_custom_dir_override(tmp_path: Path):
    from evo_core.prompts import assemble_system_prompt, load_prompt

    for name in (
        "core_system",
        "single_agent",
        "companion_qa",
        "harness_instructions",
        "compactor_summary",
        "compactor_working_summary",
    ):
        text = load_prompt(name)
        assert len(text) > 40

    custom_dir = tmp_path / "my_prompts"
    custom_dir.mkdir()
    (custom_dir / "single_agent.md").write_text("CUSTOM_SINGLE_PROMPT", encoding="utf-8")
    (custom_dir / "core_system.md").write_text("CUSTOM_CORE_PROMPT", encoding="utf-8")

    assert load_prompt("single_agent", prompts_dir=custom_dir) == "CUSTOM_SINGLE_PROMPT"
    assembled = assemble_system_prompt(["SEC1"], rubric="RUBRIC1", prompts_dir=custom_dir)
    assert "CUSTOM_CORE_PROMPT" in assembled
    assert "SEC1" in assembled
    assert "RUBRIC1" in assembled

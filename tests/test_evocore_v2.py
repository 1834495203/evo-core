"""End-to-end tests for EvoCore v2: host control plane, unified Sandbox, typed services, prompts, and MCP."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import httpx
import pytest

from evo_core.config import CoreConfig, SandboxConfig, load_config, load_env_file_values, read_secret_file
from evo_core.core.kernel import ResearchKernel
from evo_core.core.llm import LLMResponse, ToolCallRequest
from evo_core.domain.models import ExperimentSpec, JobLaunchSpec, MountSpec, SandboxPolicy
from evo_core.interfaces.mcp_server import EvoCoreOperator
from evo_core.prompts import assemble_system_prompt, load_prompt
from evo_core.sandbox.local import LocalSandboxBackend
from evo_core.sandbox.remote import RemoteHttpBackend
from evo_core.storage.store import ResearchStore


def test_config_env_secret_file_and_policy(tmp_path: Path, monkeypatch):
    (tmp_path / "tok.pwd").write_text("remote_tok_999\n", encoding="utf-8")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-test\nOPENAI_BASE_URL=https://api.example.com/v1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    cfg = CoreConfig(
        sandbox=SandboxConfig(
            backend="local",
            mode="workspace_write",
            network="off",
            mounts=[{"source": str(tmp_path), "target": "/data", "read_only": True}],
            remote_token_file="tok.pwd",
        )
    )
    assert read_secret_file("tok.pwd") == "remote_tok_999"
    assert load_env_file_values()["OPENAI_API_KEY"] == "sk-test"
    assert cfg.resolved_api_credentials() == ("sk-test", "https://api.example.com/v1")
    assert "remote_tok_999" in cfg.secrets_to_redact()

    policy = cfg.sandbox.to_policy(tmp_path / "ws")
    assert policy.mode == "workspace_write"
    assert policy.network == "off"
    assert policy.mounts == (MountSpec(source=str(tmp_path), target="/data", read_only=True),)


def test_externalized_prompts_and_override(tmp_path: Path):
    for name in ("core_system", "single_agent", "companion_qa", "harness_instructions", "compactor_summary", "compactor_working_summary"):
        assert len(load_prompt(name)) > 30

    custom = tmp_path / "p"
    custom.mkdir()
    (custom / "core_system.md").write_text("CUSTOM_CORE", encoding="utf-8")
    assert "CUSTOM_CORE" in assemble_system_prompt(["SEC"], rubric="RUB", prompts_dir=custom)


def test_local_sandbox_exec_job_tail_and_pull_outputs(tmp_path: Path):
    ws = tmp_path / "ws"
    ex = tmp_path / "executions"
    ws.mkdir()
    (ws / "train.py").write_text(
        "import json, pathlib\n"
        "print('STEP_1_OK', flush=True)\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'acc': 0.95}))\n",
        encoding="utf-8",
    )
    backend = LocalSandboxBackend(ws, ex)
    policy = SandboxPolicy(workspace=str(ws), python_executable=sys.executable)
    try:
        res = backend.exec(f'"{sys.executable}" -c "print(123)"', policy=policy)
        assert res.exit_code == 0
        assert "123" in res.stdout

        handle = backend.start_job("exp_1", JobLaunchSpec(job_id="exp_1", name="smoke", command=[sys.executable, "train.py"], workspace_files=("train.py",), policy=policy))
        assert handle.pid is not None
        for _ in range(100):
            st = backend.job_status("exp_1")
            if st.state != "running":
                break
            time.sleep(0.05)
        assert st.state == "succeeded"

        tail = backend.tail_job("exp_1")
        assert "STEP_1_OK" in tail.stdout_tail

        pulled = backend.pull_outputs("exp_1", ws / "results" / "exp_1")
        assert "metrics.json" in pulled
        assert json.loads((ws / "results" / "exp_1" / "metrics.json").read_text())["acc"] == 0.95
    finally:
        backend.close()


def test_remote_http_backend_contract():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer secret-tok"
        if request.url.path == "/v1/exec":
            return httpx.Response(200, json={"exit_code": 0, "stdout": "remote_ok", "stderr": "", "elapsed_seconds": 0.1})
        if request.url.path == "/v1/jobs":
            return httpx.Response(200, json={"job_id": "exp_9", "pid": 42, "run_dir": "/remote/exp_9"})
        if request.url.path == "/v1/jobs/exp_9":
            return httpx.Response(200, json={"state": "running", "elapsed_seconds": 1.2})
        if request.url.path == "/v1/jobs/exp_9/tail":
            return httpx.Response(200, json={"stdout_tail": "epoch 1", "stderr_tail": ""})
        return httpx.Response(404)

    backend = RemoteHttpBackend("http://runner.local", token="secret-tok")
    backend._client = httpx.Client(base_url="http://runner.local", headers={"Authorization": "Bearer secret-tok"}, transport=httpx.MockTransport(handler))
    try:
        r = backend.exec("echo hi", policy=SandboxPolicy())
        assert r.stdout == "remote_ok"
        h = backend.start_job("exp_9", JobLaunchSpec(job_id="exp_9", name="r", command=["python", "a.py"]))
        assert h.pid == 42
        assert backend.job_status("exp_9").state == "running"
        assert backend.tail_job("exp_9").stdout_tail == "epoch 1"
    finally:
        backend.close()


def test_kernel_end_to_end_with_verification_and_operator(tmp_path: Path):
    ws = tmp_path / "runs" / "demo" / "workspace"
    rdir = tmp_path / "runs" / "demo" / "run_meta"
    cfg = CoreConfig(
        model="offline-mock",
        api_key="sk-mock",
        base_url="http://127.0.0.1:9/v1",
        workspace=str(ws),
        run_dir=str(rdir),
        sandbox=SandboxConfig(backend="local", python_executable=sys.executable),
    )

    step = [0]

    def _tc(tool_name: str, /, **kwargs):
        return ToolCallRequest(id=f"c{step[0]}_{tool_name}", name=tool_name, arguments=kwargs, arguments_raw=json.dumps(kwargs))

    class MockLLM:
        api_key = "sk-mock"

        def complete(self, messages, tools=None, **kwargs):
            step[0] += 1
            if step[0] == 1:
                return LLMResponse(
                    content="",
                    reasoning_content="",
                    tool_calls=[
                        _tc("write_file", path="bad.py", content="def broken(:\n"),
                        _tc(
                            "write_file",
                            path="exp.py",
                            content=(
                                "import json, pathlib\n"
                                "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
                                "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'mase': 0.52}))\n"
                            ),
                        ),
                        _tc(
                            "write_file",
                            path="check.py",
                            content=(
                                "import json, pathlib, sys\n"
                                "rdir = pathlib.Path(sys.argv[1])\n"
                                "m = json.loads((rdir / 'metrics.json').read_text())\n"
                                "(rdir / 'checks.json').write_text(json.dumps({'checks': [{'name': 'valid_mase', 'passed': m['mase'] > 0}]}))\n"
                            ),
                        ),
                    ],
                    input_tokens=100,
                    output_tokens=40,
                    cached_tokens=80,
                )
            if step[0] == 2:
                # Confirm AST syntax error was caught on bad.py
                bad_msg = next(m for m in messages if m.get("role") == "tool" and "SyntaxError" in m.get("content", ""))
                assert "SyntaxError" in bad_msg["content"]
                return LLMResponse(
                    content="",
                    reasoning_content="",
                    tool_calls=[
                        _tc(
                            "run_experiment",
                            name="baseline_mase",
                            purpose="Verify clean experiment pipeline",
                            comparison="baseline",
                            metrics=["mase"],
                            entrypoint="exp.py",
                            files=["exp.py"],
                            check_entrypoint="check.py",
                        ),
                        _tc("notebook", kind="hypothesis", text="exp_1 verified MASE=0.52", status="supported"),
                    ],
                    input_tokens=150,
                    output_tokens=50,
                    cached_tokens=120,
                )
            return LLMResponse(
                content="# Final Report\nVerified `exp_1` with MASE=0.52.",
                reasoning_content="",
                tool_calls=[],
                input_tokens=200,
                output_tokens=30,
                cached_tokens=180,
            )

    res = ResearchKernel(cfg, llm_client=MockLLM()).run("Run a minimal verified experiment.")
    assert res.status == "completed", res.error
    assert res.model_calls == 3
    assert (ws / "final_report.md").is_file()

    # Verify EvoCoreOperator (MCP service layer) reads everything cleanly
    op = EvoCoreOperator()
    try:
        rep = op.status(str(rdir), include_tails=False)
        assert rep.status == "completed"
        assert rep.cache_hit_rate > 80.0
        assert len(rep.experiments) == 1
        assert rep.experiments[0].status == "succeeded"
        assert rep.experiments[0].checks_passed is True

        ans = op.ask(str(rdir), "What happened?", no_llm=True)
        assert "exp_1" in ans.answer

        rec = op.steer(str(rdir), "suggestion", "Try TTM next")
        assert rec.kind == "suggestion"

        runs = op.list_runs(str(tmp_path / "runs"))
        assert len(runs) == 1 and runs[0].name == "demo"
    finally:
        op.close()

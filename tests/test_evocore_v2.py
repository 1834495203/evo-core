"""End-to-end tests for strongly-typed DI-based EvoCore (zero raw dicts, explicit hyperparameter configs)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ValidationError
import pytest

from evo_core.bootstrap import KernelBuilder
from evo_core.config import (
    ApiCredentials,
    BudgetConfig,
    CoreConfig,
    RuntimePolicyConfig,
    SandboxBackendKind,
    SandboxConfig,
    load_config,
    load_env_file_values,
    read_secret_file,
)
from evo_core.domain.events import (
    KernelEvent,
    ModelTurnCompletedEvent,
    RunFinishedEvent,
    RunStartedEvent,
)
from evo_core.domain.models import (
    CompletionRequest,
    EnvVar,
    ExecResult,
    JobHandle,
    JobLaunchSpec,
    JobState,
    JobStatus,
    LLMResponse,
    LogTail,
    MessageRole,
    MountSpec,
    NetworkMode,
    PersistedRunState,
    SandboxMode,
    SandboxPolicy,
    SerializedToolCall,
    SteerKind,
    StudyStatus,
    TokenUsage,
)
from evo_core.interfaces.mcp_server import EvoCoreOperator
from evo_core.prompts import PromptCatalog, assemble_system_prompt, load_prompt
from evo_core.sandbox.local import LocalSandboxBackend
from evo_core.sandbox.remote import RemoteHttpBackend


def test_config_strict_validation_env_secret_and_default_yaml(tmp_path: Path, monkeypatch):
    # Verify default YAML loads into strongly-typed CoreConfig
    repo_root = Path(__file__).resolve().parents[1]
    default_cfg = load_config(repo_root / "config.default.yaml")
    assert default_cfg.sandbox.backend == SandboxBackendKind.REMOTE
    assert default_cfg.sandbox.network == NetworkMode.ON
    assert any(e.name == "HF_ENDPOINT" for e in default_cfg.sandbox.env)

    # Verify unknown/typo hyperparameter fields are strictly rejected (extra="forbid")
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("unknown_hyperparam: 123\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad_yaml)

    (tmp_path / "tok.pwd").write_text("remote_tok_999\n", encoding="utf-8")
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-test\nOPENAI_BASE_URL=https://api.example.com/v1\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    cfg = CoreConfig(
        sandbox=SandboxConfig(
            backend=SandboxBackendKind.LOCAL,
            mode=SandboxMode.WORKSPACE_WRITE,
            network=NetworkMode.OFF,
            mounts=(MountSpec(source=str(tmp_path), target="/data", read_only=True),),
            env=(EnvVar(name="OMP_NUM_THREADS", value="4"),),
            remote_token_file="tok.pwd",
        )
    )
    assert read_secret_file("tok.pwd") == "remote_tok_999"
    assert load_env_file_values().get("OPENAI_API_KEY") == "sk-test"
    assert cfg.resolved_api_credentials() == ApiCredentials(
        api_key="sk-test",
        base_url="https://api.example.com/v1",
    )
    assert "remote_tok_999" in cfg.secrets_to_redact()

    policy = cfg.sandbox.to_policy(tmp_path / "ws")
    assert policy.mode == SandboxMode.WORKSPACE_WRITE
    assert policy.network == NetworkMode.OFF
    assert policy.mounts == (MountSpec(source=str(tmp_path), target="/data", read_only=True),)
    assert policy.env == (EnvVar(name="OMP_NUM_THREADS", value="4"),)


def test_externalized_prompt_catalog_and_override(tmp_path: Path):
    catalog = PromptCatalog()
    for name in (
        "core_system",
        "single_agent",
        "companion_qa",
        "harness_instructions",
        "compactor_summary",
        "compactor_working_summary",
    ):
        assert len(catalog.load(name)) > 30
        assert len(load_prompt(name)) > 30

    custom = tmp_path / "p"
    custom.mkdir()
    (custom / "core_system.md").write_text("CUSTOM_CORE", encoding="utf-8")
    assert "CUSTOM_CORE" in assemble_system_prompt(("SEC",), rubric="RUB", prompts_dir=custom)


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

        handle = backend.start_job(
            "exp_1",
            JobLaunchSpec(
                job_id="exp_1",
                name="smoke",
                command=(sys.executable, "train.py"),
                workspace_files=("train.py",),
                policy=policy,
            ),
        )
        assert handle.pid is not None
        st = backend.job_status("exp_1")
        for _ in range(100):
            st = backend.job_status("exp_1")
            if st.state != JobState.RUNNING:
                break
            time.sleep(0.05)
        assert st.state == JobState.SUCCEEDED

        tail = backend.tail_job("exp_1")
        assert "STEP_1_OK" in tail.stdout_tail

        pulled = backend.pull_outputs("exp_1", ws / "results" / "exp_1")
        assert "metrics.json" in pulled
        assert '"acc": 0.95' in (ws / "results" / "exp_1" / "metrics.json").read_text(encoding="utf-8")
    finally:
        backend.close()


def test_remote_http_backend_typed_wire_contract():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer secret-tok"
        if request.url.path == "/v1/exec":
            payload = ExecResult(exit_code=0, stdout="remote_ok", stderr="", elapsed_seconds=0.1)
            return httpx.Response(200, text=payload.model_dump_json())
        if request.url.path == "/v1/jobs":
            payload = JobHandle(job_id="exp_9", backend="remote", pid=42, run_dir="/remote/exp_9")
            return httpx.Response(200, text=payload.model_dump_json())
        if request.url.path == "/v1/jobs/exp_9":
            payload = JobStatus(job_id="exp_9", state=JobState.RUNNING, elapsed_seconds=1.2)
            return httpx.Response(200, text=payload.model_dump_json())
        if request.url.path == "/v1/jobs/exp_9/tail":
            payload = LogTail(job_id="exp_9", stdout_tail="epoch 1", stderr_tail="")
            return httpx.Response(200, text=payload.model_dump_json())
        return httpx.Response(404)

    backend = RemoteHttpBackend("http://runner.local", token="secret-tok")
    backend._client = httpx.Client(
        base_url="http://runner.local",
        headers=[("Authorization", "Bearer secret-tok"), ("Content-Type", "application/json")],
        transport=httpx.MockTransport(handler),
    )
    try:
        r = backend.exec("echo hi", policy=SandboxPolicy())
        assert r.stdout == "remote_ok"
        h = backend.start_job("exp_9", JobLaunchSpec(job_id="exp_9", name="r", command=("python", "a.py")))
        assert h.pid == 42
        assert backend.job_status("exp_9").state == JobState.RUNNING
        assert backend.tail_job("exp_9").stdout_tail == "epoch 1"
    finally:
        backend.close()


def test_kernel_builder_di_end_to_end_with_verification_and_operator(tmp_path: Path):
    ws = tmp_path / "runs" / "demo" / "workspace"
    rdir = tmp_path / "runs" / "demo" / "run_meta"
    cfg = CoreConfig(
        model="offline-mock",
        api_key="sk-mock",
        base_url="http://127.0.0.1:9/v1",
        workspace=str(ws),
        run_dir=str(rdir),
        runtime_policy=RuntimePolicyConfig(final_report_filename="deliverable.md"),
        sandbox=SandboxConfig(backend=SandboxBackendKind.LOCAL, python_executable=sys.executable),
    )

    def _call(step_no: int, tool_name: str, args_json: str) -> SerializedToolCall:
        return SerializedToolCall(id=f"c{step_no}_{tool_name}", name=tool_name, arguments_json=args_json)

    class TypedMockLLMClient:
        def __init__(self) -> None:
            self._step = 0

        @property
        def api_key(self) -> str | None:
            return "sk-mock"

        def complete(self, request: CompletionRequest) -> LLMResponse:
            self._step += 1
            if self._step == 1:
                return LLMResponse(
                    tool_calls=(
                        _call(1, "write_file", json.dumps({"path": "bad.py", "content": "def broken(:\n"})),
                        _call(
                            1,
                            "write_file",
                            json.dumps(
                                {
                                    "path": "exp.py",
                                    "content": (
                                        "import json, pathlib\n"
                                        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
                                        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'mase': 0.52}))\n"
                                    ),
                                }
                            ),
                        ),
                        _call(
                            1,
                            "write_file",
                            json.dumps(
                                {
                                    "path": "check.py",
                                    "content": (
                                        "import json, pathlib, sys\n"
                                        "rdir = pathlib.Path(sys.argv[1])\n"
                                        "m = json.loads((rdir / 'metrics.json').read_text())\n"
                                        "(rdir / 'checks.json').write_text(json.dumps({'checks': [{'name': 'valid_mase', 'passed': m['mase'] > 0}]}))\n"
                                    ),
                                }
                            ),
                        ),
                    ),
                    usage=TokenUsage(input_tokens=100, output_tokens=40, cached_input_tokens=80),
                )
            if self._step == 2:
                tool_msgs = [m for m in request.messages if m.role == MessageRole.TOOL and "SyntaxError" in m.content]
                assert len(tool_msgs) == 1
                return LLMResponse(
                    tool_calls=(
                        _call(
                            2,
                            "run_experiment",
                            json.dumps(
                                {
                                    "name": "baseline_mase",
                                    "purpose": "Verify clean experiment pipeline",
                                    "comparison": "baseline",
                                    "metrics": ["mase"],
                                    "entrypoint": "exp.py",
                                    "files": ["exp.py"],
                                    "check_entrypoint": "check.py",
                                }
                            ),
                        ),
                        _call(
                            2,
                            "notebook",
                            json.dumps(
                                {
                                    "kind": "hypothesis",
                                    "text": "exp_1 verified MASE=0.52",
                                    "status": "supported",
                                }
                            ),
                        ),
                    ),
                    usage=TokenUsage(input_tokens=150, output_tokens=50, cached_input_tokens=120),
                )
            return LLMResponse(
                content="# Final Report\nVerified `exp_1` with MASE=0.52.",
                usage=TokenUsage(input_tokens=200, output_tokens=30, cached_input_tokens=180),
            )

    recorded_events: list[KernelEvent] = []

    class RecordingEventListener:
        def on_event(self, event: KernelEvent) -> None:
            recorded_events.append(event)

    kernel = (
        KernelBuilder(cfg)
        .with_llm_client(TypedMockLLMClient())
        .with_event_listener(RecordingEventListener())
        .build()
    )
    res = kernel.run("Run a minimal verified experiment.")
    assert res.status == StudyStatus.COMPLETED, res.error
    assert res.model_calls == 3
    assert (ws / "deliverable.md").is_file()
    assert any(isinstance(e, RunStartedEvent) for e in recorded_events)
    assert sum(1 for e in recorded_events if isinstance(e, ModelTurnCompletedEvent)) == 3
    assert any(isinstance(e, RunFinishedEvent) for e in recorded_events)

    op = EvoCoreOperator()
    try:
        rep = op.status(str(rdir), include_tails=False)
        assert rep.status == StudyStatus.COMPLETED
        assert rep.cache_hit_rate > 80.0
        assert len(rep.experiments) == 1
        assert rep.experiments[0].status == JobState.SUCCEEDED
        assert rep.experiments[0].checks_passed is True

        ans = op.ask(str(rdir), "What happened?", no_llm=True)
        assert "exp_1" in ans.answer
        assert "mase=0.52" in ans.answer

        rec = op.steer(str(rdir), SteerKind.SUGGESTION, "Try TTM next")
        assert rec.kind == SteerKind.SUGGESTION

        runs = op.list_runs(str(tmp_path / "runs"))
        assert len(runs) == 1 and runs[0].name == "demo"
    finally:
        op.close()


def test_langchain_native_chat_model_middleware_kv_cache_and_callbacks(tmp_path: Path):
    ws = tmp_path / "ws"
    rdir = tmp_path / "run_meta"
    seen_calls: list[list[BaseMessage]] = []
    callback_events: list[str] = []

    class RecordingCallback(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            callback_events.append("chat_model_start")

        def on_tool_start(self, serialized, input_str, **kwargs):
            callback_events.append(f"tool_start:{serialized.get('name')}")

    class ScriptedChatModel(BaseChatModel):
        step: int = 0

        @property
        def _llm_type(self) -> str:
            return "scripted-test-model"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_calls.append(list(messages))
            self.step += 1
            if self.step == 1:
                ai = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_nb_1",
                            "name": "notebook",
                            "args": {"kind": "goal", "text": "Keep KV cache prefix static"},
                            "type": "tool_call",
                        }
                    ],
                    usage_metadata={
                        "input_tokens": 120,
                        "output_tokens": 25,
                        "total_tokens": 145,
                        "input_token_details": {"cache_read": 90},
                    },
                )
            else:
                ai = AIMessage(
                    content="Done with LangChain!",
                    usage_metadata={
                        "input_tokens": 200,
                        "output_tokens": 15,
                        "total_tokens": 215,
                        "input_token_details": {"cache_read": 160},
                    },
                )
            return ChatResult(generations=[ChatGeneration(message=ai)])

    cfg = CoreConfig(
        model="scripted-lc",
        workspace=str(ws),
        run_dir=str(rdir),
        sandbox=SandboxConfig(backend=SandboxBackendKind.LOCAL, python_executable=sys.executable),
    )
    kernel = (
        KernelBuilder(cfg)
        .with_chat_model(ScriptedChatModel())
        .with_callbacks((RecordingCallback(),))
        .build()
    )
    res = kernel.run("Verify LangChain middleware and KV cache layout.")

    assert res.status == StudyStatus.COMPLETED, res.error
    assert res.model_calls == 2
    assert res.tool_calls_total == 1
    assert res.cached_input_tokens == 250
    assert "chat_model_start" in callback_events
    assert "tool_start:notebook" in callback_events

    assert len(seen_calls) == 2
    second_call = seen_calls[1]
    assert "<research_notebook>" in str(second_call[-1].content)
    assert "<research_notebook>" not in str(second_call[1].content)

    saved_state = PersistedRunState.model_validate_json((rdir / "state.json").read_text(encoding="utf-8"))
    assert all("<research_notebook>" not in m.content for m in saved_state.messages)


def test_builtin_model_call_limit_middleware_enforces_budget(tmp_path: Path):
    class AlwaysToolCallModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "always-tool-call"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            ai = AIMessage(
                content="",
                tool_calls=[{"id": "tc_ls", "name": "ls", "args": {"path": "."}, "type": "tool_call"}],
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

    ws = tmp_path / "ws"
    rdir = tmp_path / "run_meta"
    cfg = CoreConfig(
        model="limit-test",
        workspace=str(ws),
        run_dir=str(rdir),
        budget=BudgetConfig(max_calls=1),
        sandbox=SandboxConfig(backend=SandboxBackendKind.LOCAL, python_executable=sys.executable),
    )
    res = KernelBuilder(cfg).with_chat_model(AlwaysToolCallModel()).build().run("Loop forever.")
    assert res.status == StudyStatus.BUDGET_EXHAUSTED
    assert res.model_calls == 1
    assert not (ws / "final_report.md").exists()

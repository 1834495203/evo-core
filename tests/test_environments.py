import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from evo_core.application.targets import close_ssh_manager
from evo_core.config import load_config
from evo_core.engine import ResearchKernel
from evo_core.llm import LLMResponse, ToolCallRequest
from evo_core.modules.ssh_remote import (
    ParamikoTransport,
    SSHRemoteTarget,
    use_transport_factory,
)
from evo_core.system.storage.environments import (
    EnvironmentStore,
    _resolve_one_path,
    apply_env_vars,
    resolve_env_paths,
)


def _base_config(tmp_path: Path, run: str = "run", overrides: dict | None = None):
    payload = {
        "workspace": str(tmp_path / "ws"),
        "run_dir": str(tmp_path / run),
        "science_python": sys.executable,
        "researcher_tools": "single",
    }
    if overrides:
        payload.update(overrides)
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.default.yaml", payload)
    cfg.modules["coding"] = {"enabled": False}
    return cfg


def _tool(tool_name: str, **args) -> ToolCallRequest:
    return ToolCallRequest(uuid4().hex, tool_name, json.dumps(args), args)


def _resp(*calls: ToolCallRequest, content: str = "") -> LLMResponse:
    return LLMResponse(content, "", tool_calls=list(calls))


class _FakeLLM:
    api_key = "fake"

    def __init__(self, fn):
        self._fn = fn

    def complete(self, messages, tools=None, **kwargs):
        return self._fn(messages, tools=tools, **kwargs)


def _tool_output(messages: list[dict], name: str) -> dict:
    raw = next(
        m["content"].split("\n\n[System Notice]", 1)[0]
        for m in reversed(messages)
        if m["role"] == "tool" and m["name"] == name
    )
    return json.loads(raw)


def _tool_text(messages: list[dict], name: str) -> str:
    return next(
        m["content"].split("\n\n[System Notice]", 1)[0]
        for m in reversed(messages)
        if m["role"] == "tool" and m["name"] == name
    )


def _write_cli_tool(bin_dir: Path, name: str, payload: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        (bin_dir / f"{name}.bat").write_text(f"@echo off\r\necho {payload}\r\n", encoding="utf-8")
    else:
        script = bin_dir / name
        script.write_text(f"#!/bin/sh\necho '{payload}'\n", encoding="utf-8")
        script.chmod(0o755)


class _FakeSSHTransport:
    """Real-subprocess local-disk SSH transport for end-to-end environment tests."""

    def __init__(self, remote_base: Path):
        self.remote_base = Path(remote_base).resolve()
        self.remote_base.mkdir(parents=True, exist_ok=True)
        self.connected = False

    def connect(self) -> None:
        self.connected = True

    def resolve_path(self, path: str) -> str:
        text = str(path or "").strip() or "."
        if text == "~":
            return self.remote_base.as_posix()
        if text.startswith("~/"):
            return (self.remote_base / text[2:]).resolve().as_posix()
        p = Path(text)
        if p.is_absolute():
            return p.resolve().as_posix()
        return (self.remote_base / text).resolve().as_posix()

    def mkdir_p(self, remote_path: str) -> None:
        Path(remote_path).mkdir(parents=True, exist_ok=True)

    def put_bytes(self, remote_path: str, data: bytes) -> None:
        p = Path(remote_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get_bytes(self, remote_path: str) -> bytes:
        return Path(remote_path).read_bytes()

    def get_tail_bytes(self, remote_path: str, max_bytes: int = 1600) -> bytes:
        p = Path(remote_path)
        if not p.is_file():
            return b""
        limit = max(0, int(max_bytes))
        if limit == 0:
            return b""
        with p.open("rb") as fh:
            size = p.stat().st_size
            if size > limit:
                fh.seek(size - limit)
            return fh.read(limit)

    def stat_size(self, remote_path: str) -> int | None:
        p = Path(remote_path)
        if p.is_file():
            return int(p.stat().st_size)
        return None

    def is_dir(self, remote_path: str) -> bool:
        return Path(remote_path).is_dir()

    def exists(self, remote_path: str) -> bool:
        return Path(remote_path).exists()

    def link_or_copy(self, src: str, dst: str) -> None:
        s, d = Path(src), Path(dst)
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists():
            d.unlink()
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)

    def list_files(self, remote_dir: str) -> list[tuple[str, int]]:
        root = Path(remote_dir)
        if not root.exists():
            return []
        if root.is_file():
            return [(root.name, int(root.stat().st_size))]
        out: list[tuple[str, int]] = []
        for item in sorted(root.rglob("*")):
            if "__pycache__" in item.parts:
                continue
            if item.is_file():
                out.append((item.relative_to(root).as_posix(), int(item.stat().st_size)))
        return out

    def exec_command(
        self,
        cmd: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        import shlex

        full_env = dict(os.environ)
        for k, v in (env or {}).items():
            full_env[str(k)] = str(v)
        work = Path(cwd) if cwd else self.remote_base
        work.mkdir(parents=True, exist_ok=True)
        use_shell = any(op in cmd for op in ("&&", "||", "|", ";", ">", "<"))
        run_arg: list[str] | str = cmd if use_shell else shlex.split(cmd, posix=True)
        proc = subprocess.run(
            run_arg,
            cwd=str(work),
            env=full_env,
            shell=use_shell,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""

    def close(self) -> None:
        self.connected = False


def test_environment_store_crud_defaults_and_path_resolution(tmp_path):
    store = EnvironmentStore(tmp_path / "env_store")

    e1 = store.register(
        "PyML",
        target="local",
        python=".venv/bin/python",
        env={"FOO": "1"},
        path_prepend=["tools/bin"],
        description="Primary ML env",
        is_default=True,
    )
    assert e1["is_default"] is True
    assert store.get("pyml")["name"] == "PyML"
    assert store.get_default("local")["name"] == "PyML"

    e2 = store.register("PyAlt", target="local", python="/opt/alt/python", is_default=True)
    assert e2["is_default"] is True
    assert store.get("pyml")["is_default"] is False
    assert store.get_default("local")["name"] == "PyAlt"

    # Separate target keeps its own default
    g1 = store.register("GpuEnv", target="gpu1", python="~/venv/bin/python", is_default=True)
    assert g1["is_default"] is True
    assert store.get_default("local")["name"] == "PyAlt"
    assert store.get_default("gpu1")["name"] == "GpuEnv"
    assert len(store.list()) == 3
    assert [r["name"] for r in store.list(target="gpu1")] == ["GpuEnv"]

    # Bypass keywords & errors
    assert store.resolve("none", target="local") is None
    assert store.resolve("system", target="local") is None
    assert store.resolve("default_system", target="gpu1") is None
    with pytest.raises(ValueError, match="Reserved environment name"):
        store.register("none", target="local")
    with pytest.raises(ValueError, match="Unknown environment"):
        store.resolve("missing", target="local")
    with pytest.raises(ValueError, match="cannot be used on target"):
        store.resolve("GpuEnv", target="local")

    # Path containment & drive-letter POSIX handling
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(ValueError, match="escapes workspace"):
        _resolve_one_path("../outside/bin", str(ws), posix=False)
    with pytest.raises(ValueError, match="escapes workspace"):
        _resolve_one_path("../outside/bin", "/remote/ws", posix=True)
    assert _resolve_one_path("C:/venv/Scripts/python.exe", "/remote/ws", posix=True) == "C:/venv/Scripts/python.exe"

    # Symlink preservation (venv binaries are often symlinks to base python)
    real_target = tmp_path / "base_python.exe"
    real_target.write_text("exe", encoding="utf-8")
    link_dir = ws / ".venv" / "bin"
    link_dir.mkdir(parents=True)
    link_path = link_dir / "python"
    try:
        os.symlink(real_target, link_path)
    except OSError:
        pass
    else:
        resolved = _resolve_one_path(".venv/bin/python", str(ws), posix=False)
        assert resolved == str(link_path)

    # Case-insensitive PATH prepend on Windows
    merged = apply_env_vars({"Path": "C:\\Windows\\System32"}, {"name": "PyML", "path_prepend": ["C:\\tool\\bin"], "env": {"X": "2"}})
    assert "Path" in merged and "PATH" not in merged
    assert merged["Path"].startswith("C:\\tool\\bin" + os.pathsep)
    assert merged["EVO_ENV_NAME"] == "PyML"
    assert merged["X"] == "2"


def test_local_environment_registry_across_execute_diagnostic_and_experiment(tmp_path):
    cfg = _base_config(tmp_path, run="local_env_run")
    ws = Path(cfg.workspace)
    ws.mkdir(parents=True, exist_ok=True)

    # Real local .venv inheriting site-packages (fast, no pip needed)
    venv_dir = ws / ".venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(venv_dir)],
        check=True,
    )
    venv_py_rel = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
    expected_venv_py = os.path.abspath(str(ws / venv_py_rel))

    # Non-Python binary tool directory inside workspace
    tool_bin = ws / "custom_tools"
    _write_cli_tool(tool_bin, "mycustomtool", "NON_PY_TOOL_OK")

    # Experiment source & verifier
    (ws / "src").mkdir()
    (ws / "src" / "run.py").write_text(
        "import json, os, pathlib, sys\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "out = {\n"
        "    'prefix': sys.prefix,\n"
        "    'evo_env': os.environ.get('EVO_ENV_NAME', ''),\n"
        "    'flag': os.environ.get('LOCAL_ENV_FLAG', ''),\n"
        "    'score': 1.0,\n"
        "}\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps(out), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (ws / "src" / "check_env.py").write_text(
        "import json, os, pathlib\n"
        "m = json.loads(pathlib.Path('outputs/metrics.json').read_text(encoding='utf-8'))\n"
        "passed = (m.get('evo_env') == os.environ.get('EVO_ENV_NAME', ''))\n"
        "pathlib.Path('outputs/checks.json').write_text(json.dumps({'checks': [{'name': 'env_match', 'passed': passed}]}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (ws / "scripts").mkdir()
    (ws / "scripts" / "nonpy_exp.cfg").write_text("mode=tool\n", encoding="utf-8")
    (ws / "scripts" / "run_tool.py").write_text(
        "import json, os, pathlib, shutil\n"
        "found = bool(shutil.which('mycustomtool'))\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'found': found, 'evo_env': os.environ.get('EVO_ENV_NAME', ''), 'tool_var': os.environ.get('TOOLCHAIN_VAR', '')}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    step = [0]
    exp_default_id = [""]

    def llm_fn(messages, tools=None, **kwargs):
        step[0] += 1
        n = step[0]
        if n == 1:
            return _resp(
                _tool(
                    "register_environment",
                    name="ml-venv",
                    python=venv_py_rel,
                    env={"LOCAL_ENV_FLAG": "from_ml_venv"},
                    path_prepend=["custom_tools"],
                    description="Workspace venv + tools",
                    is_default=True,
                ),
                _tool(
                    "register_environment",
                    name="alt-toolchain",
                    env={"TOOLCHAIN_VAR": "custom_nonpy"},
                    path_prepend=["custom_tools"],
                    description="Non-python toolchain env",
                    is_default=False,
                ),
            )
        if n == 2:
            return _resp(_tool("list_environments"))
        if n == 3:
            envs = _tool_output(messages, "list_environments")
            assert len(envs) == 2
            return _resp(
                _tool("execute", command="mycustomtool && python -c \"import os; print('ENV=' + os.environ.get('EVO_ENV_NAME', '') + ':' + os.environ.get('LOCAL_ENV_FLAG', ''))\"", purpose="debug"),
                _tool("execute", command="python -c \"import os, sys; print(os.environ.get('EVO_ENV_NAME'), os.environ.get('LOCAL_ENV_FLAG'), sys.prefix)\"", purpose="debug", env_name="none"),
            )
        if n == 4:
            # Verify execute used default env first, then bypassed with env_name="none"
            exec_outputs = [
                m["content"].split("\n\n[System Notice]", 1)[0]
                for m in messages
                if m["role"] == "tool" and m["name"] == "execute"
            ]
            assert "NON_PY_TOOL_OK" in exec_outputs[0]
            assert "ENV=ml-venv:from_ml_venv" in exec_outputs[0]
            assert "None None" in exec_outputs[1]
            return _resp(
                _tool(
                    "run_diagnostic",
                    purpose="Check default venv diagnostic",
                    code="import json, os, sys; print(json.dumps({'env': os.environ.get('EVO_ENV_NAME'), 'flag': os.environ.get('LOCAL_ENV_FLAG'), 'prefix': sys.prefix}))",
                    kind="debug",
                ),
                _tool(
                    "run_diagnostic",
                    purpose="Check system bypass diagnostic",
                    code="import json, os; print(json.dumps({'env': os.environ.get('EVO_ENV_NAME'), 'flag': os.environ.get('LOCAL_ENV_FLAG')}))",
                    kind="debug",
                    env_name="system",
                ),
            )
        if n == 5:
            diag_msgs = [
                json.loads(m["content"].split("\n\n[System Notice]", 1)[0])
                for m in messages
                if m["role"] == "tool" and m["name"] == "run_diagnostic"
            ]
            assert diag_msgs[0]["status"] == "succeeded"
            assert diag_msgs[0]["env_name"] == "ml-venv"
            d0 = json.loads(diag_msgs[0]["stdout_tail"].strip().splitlines()[-1])
            assert d0["env"] == "ml-venv"
            assert d0["flag"] == "from_ml_venv"
            assert os.path.normcase(os.path.abspath(d0["prefix"])) == os.path.normcase(str(venv_dir.resolve()))

            assert diag_msgs[1]["status"] == "succeeded"
            assert diag_msgs[1]["env_name"] == ""
            d1 = json.loads(diag_msgs[1]["stdout_tail"].strip().splitlines()[-1])
            assert d1["env"] is None
            assert d1["flag"] is None

            return _resp(
                _tool(
                    "run_experiment",
                    name="default-venv-exp",
                    purpose="Run experiment with registered default env",
                    comparison="Compare env propagation in worker",
                    metrics=["score"],
                    entrypoint="src/run.py",
                    files=["src/run.py", "src/check_env.py"],
                    check_entrypoint="src/check_env.py",
                ),
                _tool(
                    "run_experiment",
                    name="nonpy-alt-exp",
                    purpose="Run command experiment with explicit alt-toolchain env",
                    comparison="Compare non-python PATH tool discovery",
                    metrics=["found"],
                    entrypoint="scripts/nonpy_exp.cfg",
                    command=["{python}", "scripts/run_tool.py"],
                    files=["scripts/nonpy_exp.cfg", "scripts/run_tool.py"],
                    env_name="alt-toolchain",
                ),
                _tool(
                    "run_experiment",
                    name="bypass-exp",
                    purpose="Run experiment with bare system bypass",
                    comparison="Verify env_name=default_system bypasses default",
                    metrics=["score"],
                    entrypoint="src/run.py",
                    files=["src/run.py"],
                    env_name="default_system",
                ),
            )
        if n == 6:
            exp_msgs = [
                json.loads(m["content"].split("\n\n[System Notice]", 1)[0])
                for m in messages
                if m["role"] == "tool" and m["name"] == "run_experiment"
            ]
            for em in exp_msgs:
                assert em["status"] == "succeeded", em
            exp_default_id[0] = exp_msgs[0]["job_id"]
            assert exp_msgs[0]["checks_passed"] is True
            assert exp_msgs[0]["metrics"]["evo_env"] == "ml-venv"
            assert exp_msgs[0]["metrics"]["flag"] == "from_ml_venv"
            assert os.path.normcase(os.path.abspath(exp_msgs[0]["metrics"]["prefix"])) == os.path.normcase(str(venv_dir.resolve()))

            assert exp_msgs[1]["metrics"]["found"] is True
            assert exp_msgs[1]["metrics"]["evo_env"] == "alt-toolchain"
            assert exp_msgs[1]["metrics"]["tool_var"] == "custom_nonpy"

            assert exp_msgs[2]["metrics"]["evo_env"] == ""
            assert exp_msgs[2]["metrics"]["flag"] == ""
            return _resp(content="All local environment tests passed.")
        raise AssertionError(f"Unexpected step {n}")

    kernel = ResearchKernel(cfg, llm_client=_FakeLLM(llm_fn))
    state = kernel.run("Verify local registered environments")
    assert state.status == "completed", state.error

    from evo_core.system.bootstrap import build_system

    sys_store = build_system(Path(cfg.run_dir) / "system")
    job = sys_store.harness.get(exp_default_id[0])
    exec_json = json.loads(
        sys_store.artifacts.read(job.result["artifacts"]["execution.json"]).decode("utf-8")
    )
    assert exec_json["env_name"] == "ml-venv"
    assert os.path.normcase(os.path.abspath(exec_json["executable"])) == os.path.normcase(expected_venv_py)


def test_remote_ssh_environment_registry_and_paramiko_command_wrapping(tmp_path):
    remote_base = tmp_path / "remote_gpu_host"
    alt_bin = remote_base / "opt" / "alt_bin"
    _write_cli_tool(alt_bin, "gpucli", "GPU_CLI_READY")

    cfg = _base_config(
        tmp_path,
        run="ssh_env_run",
        overrides={
            "default_target": "gpu1",
            "targets": {
                "gpu1": {
                    "kind": "ssh",
                    "host": "fake-gpu",
                    "user": "alice",
                    "remote_root": "~/evo",
                    "remote_python": sys.executable,
                }
            },
        },
    )
    ws = Path(cfg.workspace)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "src").mkdir()
    (ws / "src" / "job.py").write_text(
        "import json, os, pathlib\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({\n"
        "    'env_name': os.environ.get('EVO_ENV_NAME', ''),\n"
        "    'remote_tag': os.environ.get('REMOTE_TAG', ''),\n"
        "    'val': 1.0,\n"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    step = [0]
    remote_job_id = [""]
    fake_py_posix = sys.executable.replace("\\", "/")

    def llm_fn(messages, tools=None, **kwargs):
        step[0] += 1
        n = step[0]
        if n == 1:
            return _resp(
                _tool(
                    "register_environment",
                    name="gpu-default",
                    target="gpu1",
                    python=fake_py_posix,
                    env={"REMOTE_TAG": "primary_gpu"},
                    path_prepend=[alt_bin.as_posix()],
                    is_default=True,
                ),
                _tool(
                    "register_environment",
                    name="gpu-alt",
                    target="gpu1",
                    python=fake_py_posix,
                    env={"REMOTE_TAG": "secondary_gpu"},
                    is_default=False,
                ),
            )
        if n == 2:
            probe_cmd = (
                f'{fake_py_posix} -c "import os, shutil; '
                "print('TAG=' + os.environ.get('EVO_ENV_NAME', '') + ':' + os.environ.get('REMOTE_TAG', '') + ':CLI=' + str(bool(shutil.which('gpucli'))))\""
            )
            return _resp(
                _tool("execute", command=probe_cmd, target="gpu1", purpose="debug"),
                _tool("execute", command=probe_cmd, target="gpu1", env_name="gpu-alt", purpose="debug"),
                _tool("execute", command=probe_cmd, target="gpu1", env_name="none", purpose="debug"),
            )
        if n == 3:
            execs = [
                m["content"].split("\n\n[System Notice]", 1)[0]
                for m in messages
                if m["role"] == "tool" and m["name"] == "execute"
            ]
            assert "TAG=gpu-default:primary_gpu:CLI=True" in execs[0]
            assert "TAG=gpu-alt:secondary_gpu:CLI=False" in execs[1]
            assert "TAG=::CLI=False" in execs[2]
            return _resp(
                _tool(
                    "run_diagnostic",
                    purpose="Remote default env diag",
                    target="gpu1",
                    code="import json, os; print(json.dumps({'env': os.environ.get('EVO_ENV_NAME'), 'tag': os.environ.get('REMOTE_TAG')}))",
                ),
                _tool(
                    "run_diagnostic",
                    purpose="Remote alt env diag",
                    target="gpu1",
                    env_name="gpu-alt",
                    code="import json, os; print(json.dumps({'env': os.environ.get('EVO_ENV_NAME'), 'tag': os.environ.get('REMOTE_TAG')}))",
                ),
                _tool(
                    "run_diagnostic",
                    purpose="Remote bypass diag",
                    target="gpu1",
                    env_name="none",
                    code="import json, os; print(json.dumps({'env': os.environ.get('EVO_ENV_NAME'), 'tag': os.environ.get('REMOTE_TAG')}))",
                ),
            )
        if n == 4:
            diags = [
                json.loads(m["content"].split("\n\n[System Notice]", 1)[0])
                for m in messages
                if m["role"] == "tool" and m["name"] == "run_diagnostic"
            ]
            assert diags[0]["env_name"] == "gpu-default"
            assert json.loads(diags[0]["stdout_tail"].strip().splitlines()[-1]) == {"env": "gpu-default", "tag": "primary_gpu"}
            assert diags[1]["env_name"] == "gpu-alt"
            assert json.loads(diags[1]["stdout_tail"].strip().splitlines()[-1]) == {"env": "gpu-alt", "tag": "secondary_gpu"}
            assert diags[2]["env_name"] == ""
            assert json.loads(diags[2]["stdout_tail"].strip().splitlines()[-1]) == {"env": None, "tag": None}
            return _resp(
                _tool(
                    "run_experiment",
                    name="remote-default-exp",
                    purpose="Remote experiment with default env",
                    comparison="Verify default env on SSH",
                    metrics=["val"],
                    entrypoint="src/job.py",
                    files=["src/job.py"],
                    target="gpu1",
                ),
                _tool(
                    "run_experiment",
                    name="remote-alt-exp",
                    purpose="Remote experiment with alt env",
                    comparison="Verify switching env on SSH",
                    metrics=["val"],
                    entrypoint="src/job.py",
                    files=["src/job.py"],
                    target="gpu1",
                    env_name="gpu-alt",
                ),
                _tool(
                    "run_experiment",
                    name="remote-bypass-exp",
                    purpose="Remote experiment bypassing default env",
                    comparison="Verify env_name=none on SSH",
                    metrics=["val"],
                    entrypoint="src/job.py",
                    files=["src/job.py"],
                    target="gpu1",
                    env_name="none",
                ),
            )
        if n == 5:
            exps = [
                json.loads(m["content"].split("\n\n[System Notice]", 1)[0])
                for m in messages
                if m["role"] == "tool" and m["name"] == "run_experiment"
            ]
            for em in exps:
                assert em["status"] == "succeeded", em
            remote_job_id[0] = exps[0]["job_id"]
            assert exps[0]["metrics"] == {"env_name": "gpu-default", "remote_tag": "primary_gpu", "val": 1.0}
            assert exps[1]["metrics"] == {"env_name": "gpu-alt", "remote_tag": "secondary_gpu", "val": 1.0}
            assert exps[2]["metrics"] == {"env_name": "", "remote_tag": "", "val": 1.0}
            return _resp(content="All remote SSH environment tests passed.")
        raise AssertionError(f"Unexpected step {n}")

    with use_transport_factory(lambda _name, _tcfg, _pwd: _FakeSSHTransport(remote_base)):
        kernel = ResearchKernel(cfg, llm_client=_FakeLLM(llm_fn))
        state = kernel.run("Verify remote SSH registered environments")
        assert state.status == "completed", state.error

    from evo_core.system.bootstrap import build_system

    sys_store = build_system(Path(cfg.run_dir) / "system")
    job = sys_store.harness.get(remote_job_id[0])
    exec_json = json.loads(
        sys_store.artifacts.read(job.result["artifacts"]["execution.json"]).decode("utf-8")
    )
    assert exec_json["env_name"] == "gpu-default"
    assert exec_json["executable"] == fake_py_posix

    # Also verify ParamikoTransport branch avoids overwriting PATH in env dict
    mock_paramiko = MagicMock(spec=ParamikoTransport)
    mock_paramiko.resolve_path.return_value = "/home/alice/.evo_remote"
    tcfg = cfg.targets["gpu1"]
    target_obj = SSHRemoteTarget("gpu1", tcfg, transport_factory=lambda *a: mock_paramiko)
    cmd_out, env_out = target_obj._prepare_exec(
        mock_paramiko,
        "python train.py",
        {
            "name": "gpu-conda",
            "python": "/opt/conda/envs/rl/bin/python",
            "path_prepend": ["/opt/cuda/bin"],
            "activate_script": "/opt/conda/etc/profile.d/conda.sh",
            "env": {"CUDA_HOME": "/opt/cuda"},
        },
    )
    assert "PATH" not in env_out
    assert env_out["EVO_ENV_NAME"] == "gpu-conda"
    assert env_out["CUDA_HOME"] == "/opt/cuda"
    assert cmd_out.startswith(". /opt/conda/etc/profile.d/conda.sh && export PATH=/opt/conda/envs/rl/bin:/opt/cuda/bin:\"$PATH\" && python train.py")

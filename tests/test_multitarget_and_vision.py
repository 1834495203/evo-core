import base64
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from uuid import uuid4

import pytest

from evo_core.config import load_config
from evo_core.engine import ResearchKernel
from evo_core.llm import LLMResponse, ToolCallRequest
from evo_core.modules.ssh_remote import use_transport_factory
from evo_core.plugins.compactor import ContextCompactorPlugin
from evo_core.plugins.harness import ResearchHarnessPlugin
from evo_core.plugins.sanity_gate import SanityGatePlugin
from evo_core.runtime.contracts import Capability, Export, Manifest, Module, Result, native_factory
from evo_core.system.bootstrap import build_system
from evo_core.system.delivery.bundle import export_bundle
from evo_core.system.storage.sqlite import SqliteResearchStore


_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _base_config(tmp_path: Path, run: str = "run", overrides: dict | None = None):
    payload = {
        "workspace": str(tmp_path / "ws"),
        "run_dir": str(tmp_path / run),
        "science_python": sys.executable,
    }
    if overrides:
        payload.update(overrides)
    return load_config(Path(__file__).resolve().parents[1] / "config.default.yaml", payload)


def _tool(tool_name: str, **args) -> ToolCallRequest:
    return ToolCallRequest(uuid4().hex, tool_name, json.dumps(args), args)


def _resp(*calls: ToolCallRequest, content: str = "") -> LLMResponse:
    return LLMResponse(content, "", tool_calls=list(calls))


def _tool_output(messages: list[dict], name: str) -> dict:
    raw = next(
        m["content"].split("\n\n[System Notice]", 1)[0]
        for m in reversed(messages)
        if m["role"] == "tool" and m["name"] == name
    )
    return json.loads(raw)


class FakeSSHTransport:
    """Real-subprocess local-disk SSH transport for end-to-end multi-target tests."""

    def __init__(self, remote_base: Path):
        self.remote_base = Path(remote_base).resolve()
        self.remote_base.mkdir(parents=True, exist_ok=True)
        self.connected = False
        self.put_calls: list[str] = []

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

    def _to_path(self, remote_path: str) -> Path:
        return Path(remote_path)

    def mkdir_p(self, remote_path: str) -> None:
        self._to_path(remote_path).mkdir(parents=True, exist_ok=True)

    def put_bytes(self, remote_path: str, data: bytes) -> None:
        p = self._to_path(remote_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        self.put_calls.append(remote_path.replace("\\", "/"))

    def get_bytes(self, remote_path: str) -> bytes:
        return self._to_path(remote_path).read_bytes()

    def get_tail_bytes(self, remote_path: str, max_bytes: int = 1600) -> bytes:
        p = self._to_path(remote_path)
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
        p = self._to_path(remote_path)
        if p.is_file():
            return int(p.stat().st_size)
        return None

    def is_dir(self, remote_path: str) -> bool:
        return self._to_path(remote_path).is_dir()

    def exists(self, remote_path: str) -> bool:
        return self._to_path(remote_path).exists()

    def link_or_copy(self, src: str, dst: str) -> None:
        s = self._to_path(src)
        d = self._to_path(dst)
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists():
            d.unlink()
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)

    def symlink_or_copy(self, src: str, dst: str) -> None:
        s = self._to_path(src)
        d = self._to_path(dst)
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.is_symlink() or d.is_file():
            d.unlink()
        elif d.is_dir():
            shutil.rmtree(d)
        try:
            os.symlink(s, d, target_is_directory=s.is_dir())
        except OSError:
            if s.is_dir():
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)

    def list_files(self, remote_dir: str) -> list[tuple[str, int]]:
        root = self._to_path(remote_dir)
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
        full_env = dict(os.environ)
        for k, v in (env or {}).items():
            full_env[str(k)] = str(v)
        work = Path(cwd) if cwd else self.remote_base
        work.mkdir(parents=True, exist_ok=True)
        use_shell = any(op in cmd for op in ("&&", "||", "|", ";", ">", "<"))
        run_arg: list[str] | str = cmd if use_shell else shlex.split(cmd, posix=True)
        try:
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
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            err = exc.stderr if isinstance(exc.stderr, str) else ""
            return 124, out, err + f"\n[timed out after {timeout}s]"

    def close(self) -> None:
        self.connected = False


def test_events_compaction_and_multi_secret_redaction(tmp_path):
    secret_pwd = "super-ssh-password-999"
    api_key = "sk-api-secret-888"
    cfg = _base_config(
        tmp_path,
        overrides={
            "api_key": api_key,
            "targets": {
                "gpu1": {
                    "kind": "ssh",
                    "host": "10.0.0.1",
                    "user": "bob",
                    "password": secret_pwd,
                }
            },
        },
    )
    assert api_key in cfg.secrets_to_redact(api_key)
    assert secret_pwd in cfg.secrets_to_redact(api_key)

    class _DummyLLM:
        def __init__(self, key):
            self.api_key = key

        def complete(self, messages, tools=None, **kwargs):
            return _resp(content=f"Done inspecting {secret_pwd} cleanly.")

    kernel = ResearchKernel(cfg, [], llm_client=_DummyLLM(api_key))
    state = kernel.run(f"Inspect {secret_pwd} and {api_key}")
    kernel._emit("capability_end", data={"giant": "x" * 120_000, "secret": secret_pwd})

    run_dir = Path(cfg.run_dir)
    events_text = (run_dir / "events.jsonl").read_text(encoding="utf-8")
    state_text = (run_dir / "state.json").read_text(encoding="utf-8")
    assert secret_pwd not in events_text
    assert api_key not in events_text
    assert secret_pwd not in state_text
    assert api_key not in state_text
    assert state.status == "completed"
    last_event_line = events_text.strip().splitlines()[-1]
    assert len(last_event_line) < 20_000


def test_files_dir_glob_expansion_and_non_python_command_experiment(tmp_path):
    cfg = _base_config(tmp_path)
    ws = Path(cfg.workspace)
    run_dir = Path(cfg.run_dir)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "src" / "sub").mkdir(parents=True)
    (ws / "configs").mkdir(parents=True)
    (ws / "scripts").mkdir(parents=True)

    (ws / "src" / "sub" / "calc.py").write_text("VALUE = 7\n", encoding="utf-8")
    (ws / "src" / "run_impl.py").write_text(
        "import json, pathlib, sys\n"
        "sys.path.insert(0, 'src')\n"
        "from sub.calc import VALUE\n"
        "cfg = json.loads(pathlib.Path('configs/a.json').read_text())\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'score': VALUE * cfg['mult']}))\n",
        encoding="utf-8",
    )
    (ws / "configs" / "a.json").write_text('{"mult": 6}', encoding="utf-8")
    (ws / "configs" / "ignore.txt").write_text("skip", encoding="utf-8")
    (ws / "scripts" / "job.cfg").write_text("custom_runner_config=true\n", encoding="utf-8")
    (ws / "verify_out.py").write_text(
        "import json, pathlib\n"
        "m = json.loads(pathlib.Path('outputs/metrics.json').read_text())\n"
        "pathlib.Path('outputs/checks.json').write_text(json.dumps({'checks': [{'name': 'score_ok', 'passed': m['score'] == 42}]}))\n",
        encoding="utf-8",
    )

    step = [0]

    def llm_fn(messages, tools=None, **kwargs):
        step[0] += 1
        if step[0] == 1:
            return _resp(
                _tool(
                    "run_experiment",
                    name="cmd-exp",
                    purpose="Verify directory/glob expansion and command runner",
                    comparison="Compare VALUE*mult against expected 42",
                    metrics=["score"],
                    entrypoint="scripts/job.cfg",
                    files=["src", "configs/*.json", "scripts/job.cfg"],
                    command=["{python}", "src/run_impl.py"],
                    check_entrypoint="verify_out.py",
                )
            )
        brief = _tool_output(messages, "run_experiment")
        assert brief["status"] == "succeeded"
        assert brief["metrics"]["score"] == 42
        assert brief["checks_passed"] is True
        return _resp(content=f"Completed {brief['job_id']} with score={brief['metrics']['score']} and verified checks.")

    class _Model:
        api_key = "sk-test"

        def complete(self, messages, tools=None, **kwargs):
            return llm_fn(messages, tools=tools, **kwargs)

    kernel = ResearchKernel(
        cfg,
        plugins=[SanityGatePlugin(), ResearchHarnessPlugin()],
        llm_client=_Model(),
    )
    state = kernel.run("Run custom command experiment with dir and glob expansion.")
    assert state.status == "completed"
    db_file = next(run_dir.rglob("research.sqlite3"))
    jobs = SqliteResearchStore(db_file)
    snap = next(iter(jobs.list_studies()))
    full = jobs.snapshot(snap["id"])
    manifest = full["jobs"][0]["manifest"]
    assert "configs/a.json" in manifest
    assert "src/sub/calc.py" in manifest
    assert "configs/ignore.txt" not in manifest


def test_vision_view_image_and_compactor_image_folding(tmp_path):
    cfg_default = _base_config(tmp_path, run="r0")
    cfg_vision = _base_config(
        tmp_path,
        run="r1",
        overrides={
            "vision": True,
            "plugins": {"compactor": {"keep_recent_images": 1}},
        },
    )
    ws = Path(cfg_vision.workspace)
    ws.mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        (ws / f"plot_{idx}.png").write_bytes(_TINY_PNG)

    seen_tools_per_config: dict[str, set[str]] = {}

    class _DefaultCheckModel:
        api_key = "sk-test"

        def complete(self, messages, tools=None, **kwargs):
            seen_tools_per_config["default"] = {t["function"]["name"] for t in (tools or [])}
            return _resp(content="Done without vision.")

    ResearchKernel(cfg_default, [ResearchHarnessPlugin()], llm_client=_DefaultCheckModel()).run("Check tools")
    assert "view_image" not in seen_tools_per_config["default"]

    turns = [0]
    saw_multimodal_msg = False

    class _VisionModel:
        api_key = "sk-test"

        def complete(self, messages, tools=None, **kwargs):
            nonlocal saw_multimodal_msg
            turns[0] += 1
            seen_tools_per_config["vision"] = {t["function"]["name"] for t in (tools or [])}
            if turns[0] == 1:
                return _resp(_tool("view_image", path="plot_0.png"))
            if turns[0] == 2:
                has_img = any(
                    isinstance(m.get("content"), list)
                    and any(b.get("type") == "image_url" for b in m["content"])
                    for m in messages
                )
                assert has_img
                saw_multimodal_msg = True
                return _resp(_tool("view_image", path="plot_1.png"))
            if turns[0] == 3:
                return _resp(_tool("view_image", path="plot_2.png"))
            raw_image_msgs = [
                m for m in messages
                if isinstance(m.get("content"), list)
                and any(isinstance(b, dict) and b.get("type") == "image_url" for b in m["content"])
            ]
            folded_msgs = [
                m for m in messages
                if isinstance(m.get("content"), list)
                and any(
                    isinstance(b, dict) and "[image omitted from older context" in str(b.get("text", ""))
                    for b in m["content"]
                )
            ]
            assert len(raw_image_msgs) == 1
            assert len(folded_msgs) == 2
            return _resp(content="Inspected all plots visually.")

    kernel = ResearchKernel(
        cfg_vision,
        [ContextCompactorPlugin(), ResearchHarnessPlugin()],
        llm_client=_VisionModel(),
    )
    state = kernel.run("Inspect plots 0..2 with view_image")
    assert state.status == "completed"
    assert "view_image" in seen_tools_per_config["vision"]
    assert saw_multimodal_msg


def test_ssh_multitarget_end_to_end_and_hybrid_pool(tmp_path):
    remote_root = (tmp_path / "remote_machine").resolve()
    remote_ds = remote_root / "shared_ds"
    remote_ds.mkdir(parents=True)
    (remote_ds / "samples.csv").write_text("x,y\n1,10\n2,20\n", encoding="utf-8")

    pre_ds = remote_root / "preconfigured_ds"
    pre_ds.mkdir(parents=True)
    (pre_ds / "weights.bin").write_bytes(b"preconfigured-weights-data")

    transport_holder: list[FakeSSHTransport] = []

    def _factory(name, tcfg, password):
        tr = FakeSSHTransport(remote_root)
        transport_holder.append(tr)
        return tr

    secret_pwd = "ssh-secret-pass-42"
    cfg = _base_config(
        tmp_path,
        overrides={
            "api_key": "sk-test-api",
            "plugins": {"harness": {"max_parallel_workers": 2}},
            "targets": {
                "gpu1": {
                    "kind": "ssh",
                    "host": "192.168.10.8",
                    "port": 2222,
                    "user": "researcher",
                    "password": secret_pwd,
                    "remote_root": remote_root.as_posix(),
                    "remote_python": sys.executable,
                    "max_parallel_workers": 1,
                    "max_archive_bytes": 2048,
                    "gpu_ids": ["0", "1"],
                    "datasets": {"pre_ds": pre_ds.as_posix()},
                    "description": "Remote A100 node",
                }
            },
        },
    )

    ws = Path(cfg.workspace)
    run_dir = Path(cfg.run_dir)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "remote_diag.py").write_text(
        "raise RuntimeError('intentional_remote_boom')\n",
        encoding="utf-8",
    )
    (ws / "train_remote.py").write_text(
        "import json, os, pathlib\n"
        "data_txt = pathlib.Path('data/shared_ds/samples.csv').read_text()\n"
        "lines = [ln for ln in data_txt.strip().splitlines()[1:] if ln]\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/light.txt').write_text(f'rows={len(lines)};gpus={os.environ.get(\"CUDA_VISIBLE_DEVICES\", \"\")}')\n"
        "pathlib.Path('outputs/heavy_ckpt.bin').write_bytes(b'H' * 5000)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'acc': 0.91, 'rows': len(lines)}))\n",
        encoding="utf-8",
    )
    (ws / "eval_remote.py").write_text(
        "import json, pathlib, sys\n"
        "job_in = sys.argv[1]\n"
        "ckpt = pathlib.Path(f'inputs/{job_in}/heavy_ckpt.bin').read_bytes()\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'ckpt_len': len(ckpt)}))\n",
        encoding="utf-8",
    )
    (ws / "check_remote.py").write_text(
        "import json, pathlib\n"
        "ckpt = pathlib.Path('outputs/heavy_ckpt.bin').read_bytes()\n"
        "m = json.loads(pathlib.Path('outputs/metrics.json').read_text())\n"
        "ok = len(ckpt) == 5000 and m.get('acc') == 0.91\n"
        "pathlib.Path('outputs/checks.json').write_text(json.dumps({'checks': [{'name': 'remote_heavy_ok', 'passed': ok}]}))\n",
        encoding="utf-8",
    )
    (ws / "train_local.py").write_text(
        "import json, pathlib\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'local_ok': 1.0}))\n",
        encoding="utf-8",
    )

    step = [0]
    exp_ids: dict[str, str] = {}

    class _SSHModel:
        api_key = "sk-test-api"

        def complete(self, messages, tools=None, **kwargs):
            step[0] += 1
            n = step[0]
            if n == 1:
                all_prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
                assert "Worker Python (" in all_prompt_text
                assert "gpu1" in all_prompt_text
                assert secret_pwd not in all_prompt_text
                return _resp(
                    _tool(
                        "execute",
                        command=f"\"{sys.executable}\" -c \"print('DEV=' + __import__('os').environ.get('CUDA_VISIBLE_DEVICES', ''))\"",
                        purpose="environment",
                        target="gpu1",
                    ),
                    _tool("list_experiment_datasets"),
                )
            if n == 2:
                exec_out = next(
                    m["content"] for m in reversed(messages) if m["role"] == "tool" and m["name"] == "execute"
                )
                assert "DEV=0,1" in exec_out
                ds_list = _tool_output(messages, "list_experiment_datasets")
                assert any(d["name"] == "pre_ds" and d["target"] == "gpu1" and d["location"] == "remote" for d in ds_list)
                return _resp(
                    _tool(
                        "run_diagnostic",
                        purpose="Probe remote traceback remapping",
                        entrypoint="remote_diag.py",
                        kind="debug",
                        target="gpu1",
                    ),
                    _tool(
                        "register_experiment_dataset",
                        path=remote_ds.as_posix(),
                        name="shared_ds",
                        version="v1",
                        target="gpu1",
                    ),
                )
            if n == 3:
                diag = _tool_output(messages, "run_diagnostic")
                assert diag["status"] == "failed"
                assert diag["target"] == "gpu1"
                failure_obj = diag.get("failure") or {}
                traceback_preview = (
                    str(diag.get("stderr_tail", ""))
                    + str(failure_obj.get("stderr_tail", ""))
                    + str(failure_obj.get("location", ""))
                )
                assert "intentional_remote_boom" in traceback_preview
                assert "remote_machine" not in traceback_preview
                assert "remote_machine" in str(failure_obj.get("cwd", ""))
                reg = _tool_output(messages, "register_experiment_dataset")
                assert reg["target"] == "gpu1" and reg["location"] == "remote"
                return _resp(
                    _tool(
                        "run_experiment",
                        name="bad-local",
                        purpose="Should reject remote dataset on local target",
                        comparison="mismatch test",
                        metrics=["acc"],
                        entrypoint="train_local.py",
                        datasets=["shared_ds"],
                        target="local",
                    )
                )
            if n == 4:
                err_msg = next(
                    m["content"] for m in reversed(messages) if m["role"] == "tool" and m["name"] == "run_experiment"
                )
                assert "gpu1" in err_msg and "local" in err_msg
                return _resp(
                    _tool(
                        "run_experiment",
                        name="ssh-train",
                        purpose="Train on gpu1 producing light + heavy remote_artifacts",
                        comparison="gpu1 remote train",
                        metrics=["acc", "rows"],
                        entrypoint="train_remote.py",
                        datasets=["shared_ds"],
                        target="gpu1",
                    ),
                    _tool(
                        "run_experiment",
                        name="local-run",
                        purpose="Parallel local job in HybridWorkerPool",
                        comparison="local hybrid baseline",
                        metrics=["local_ok"],
                        entrypoint="train_local.py",
                        target="local",
                    ),
                )
            if n == 5:
                tool_briefs = [
                    json.loads(m["content"].split("\n\n[System Notice]", 1)[0])
                    for m in messages[-2:]
                    if m["role"] == "tool" and m["name"] == "run_experiment"
                ]
                ssh_b = next(b for b in tool_briefs if b["name"] == "ssh-train")
                loc_b = next(b for b in tool_briefs if b["name"] == "local-run")
                assert ssh_b["status"] == "succeeded" and ssh_b["target"] == "gpu1"
                assert ssh_b["metrics"] == {"acc": 0.91, "rows": 2}
                assert "outputs/heavy_ckpt.bin" in (ssh_b.get("remote_artifacts") or {})
                assert loc_b["status"] == "succeeded" and loc_b["target"] == "local"
                exp_ids["ssh1"] = ssh_b["job_id"]
                exp_ids["loc1"] = loc_b["job_id"]
                return _resp(
                    _tool(
                        "verify_experiment",
                        job_id=exp_ids["ssh1"],
                        check_entrypoint="check_remote.py",
                    ),
                    _tool(
                        "run_experiment",
                        name="ssh-downstream",
                        purpose="Read heavy remote_artifacts from upstream gpu1 job",
                        comparison="downstream ckpt verify",
                        metrics=["ckpt_len"],
                        entrypoint="eval_remote.py",
                        input_jobs=[exp_ids["ssh1"]],
                        args=[exp_ids["ssh1"]],
                        target="gpu1",
                    ),
                )
            if n == 6:
                v_out = _tool_output(messages, "verify_experiment")
                d_out = _tool_output(messages, "run_experiment")
                assert v_out["checks_passed"] is True
                assert d_out["status"] == "succeeded"
                assert d_out["metrics"]["ckpt_len"] == 5000
                return _resp(
                    content=(
                        f"Finished remote experiment {exp_ids['ssh1']} (verified={v_out['checks_passed']}), "
                        f"downstream {d_out['job_id']}, and local {exp_ids['loc1']}."
                    )
                )
            return _resp(content="Done.")

    with use_transport_factory(_factory):
        kernel = ResearchKernel(cfg, [ResearchHarnessPlugin()], llm_client=_SSHModel())
        state = kernel.run("Run multi-target hybrid SSH + local workflow.")

    assert state.status == "completed"
    # Verify export_bundle succeeds using the study's system root even when remote_artifacts exist.
    sys_check = build_system(run_dir / "system")
    if not [r for r in sys_check.queries.snapshot(state.study_id)["records"] if r["kind"] == "report"]:
        sys_check.notebook.record(state.study_id, "report", "# Summary\nAll ok.", [])
    zip_path = export_bundle(sys_check, state.study_id, tmp_path / "bundle.zip")
    assert zip_path.is_file()

    assert not (ws / "results" / exp_ids["ssh1"] / "heavy_ckpt.bin").exists()
    assert (ws / "results" / exp_ids["ssh1"] / "light.txt").read_text(encoding="utf-8") == "rows=2;gpus=0,1"

    for path_obj in run_dir.rglob("*"):
        if path_obj.is_file() and path_obj.suffix in {".json", ".jsonl", ".txt", ".log"}:
            assert secret_pwd not in path_obj.read_text(encoding="utf-8", errors="ignore"), f"Leaked in {path_obj}"


def test_optional_native_process_and_diagnostic_modules(tmp_path):
    process_calls: list[tuple[str, str]] = []
    diag_calls: list[tuple[str, str]] = []

    PROC_MAN = Manifest("custom.proc", provides=(Capability("process.execute"),))
    DIAG_MAN = Manifest("custom.diag", provides=(Capability("diagnostic.run"),))

    @native_factory(PROC_MAN)
    def proc_factory(ctx):
        def _exec(call, args):
            target = args.get("target", "local")
            command = args["command"]
            process_calls.append((target, command))
            return Result(data={"returncode": 0, "output": f"[custom-proc:{target}] ok"})

        return Module(
            PROC_MAN,
            (
                Export(
                    "process.execute",
                    "execute",
                    _exec,
                    {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": ["integer", "null"]}, "target": {"type": "string"}}, "required": ["command"]},
                    {"type": "object"},
                    ("process.execute",),
                ),
            ),
        )

    @native_factory(DIAG_MAN)
    def diag_factory(ctx):
        def _run(call, args):
            target = args.get("target", "local")
            purpose = args["purpose"]
            diag_calls.append((target, purpose))
            return Result(data={"status": "succeeded", "returncode": 0, "stdout": f"[custom-diag:{target}]", "stderr": "", "output_files": {}})

        return Module(
            DIAG_MAN,
            (
                Export(
                    "diagnostic.run",
                    "run",
                    _run,
                    {"type": "object", "properties": {"run_id": {"type": "string"}, "kind": {"type": "string"}, "purpose": {"type": "string"}, "entrypoint": {"type": "string"}, "code": {"type": "string"}, "manifest": {"type": "object"}, "files_b64": {"type": "object"}, "args": {"type": "array", "items": {"type": "string"}}, "timeout_seconds": {"type": "integer"}, "target": {"type": "string"}}, "required": ["run_id", "kind", "purpose", "entrypoint"]},
                    {"type": "object"},
                    ("diagnostic.run",),
                ),
            ),
        )

    import sys as _sys
    _sys.modules["test_custom_mods_holder"] = type(_sys)("test_custom_mods_holder")
    _sys.modules["test_custom_mods_holder"].proc_factory = proc_factory
    _sys.modules["test_custom_mods_holder"].diag_factory = diag_factory

    cfg_with_mods = load_config(
        Path(__file__).resolve().parents[1] / "config.default.yaml",
        {
            "workspace": str(tmp_path / "ws"),
            "run_dir": str(tmp_path / "run"),
            "science_python": sys.executable,
            "modules": {
                "proc_mod": {"contract": "native", "factory": "test_custom_mods_holder:proc_factory"},
                "diag_mod": {"contract": "native", "factory": "test_custom_mods_holder:diag_factory"},
            },
        },
    )

    step = [0]

    class _ModModel:
        api_key = "sk-test"

        def complete(self, messages, tools=None, **kwargs):
            step[0] += 1
            if step[0] == 1:
                return _resp(
                    _tool("execute", command="echo hi", purpose="environment"),
                    _tool("run_diagnostic", purpose="probe mod", code="print(1)", kind="debug"),
                )
            exec_txt = next(m["content"] for m in reversed(messages) if m["role"] == "tool" and m["name"] == "execute")
            diag_out = _tool_output(messages, "run_diagnostic")
            assert "[custom-proc:local]" in exec_txt
            assert diag_out["status"] == "succeeded"
            return _resp(content="Optional modules executed cleanly.")

    state = ResearchKernel(cfg_with_mods, [ResearchHarnessPlugin()], llm_client=_ModModel()).run("Test optional modules")
    assert state.status == "completed"
    assert process_calls == [("local", "echo hi")]
    assert diag_calls == [("local", "probe mod")]


def test_no_execution_timeouts_or_blocking_hooks(tmp_path):
    from evo_core.protocol import RunState

    class _NoNet:
        api_key = "fake"

        def complete(self, *args, **kwargs):
            raise AssertionError("Should not invoke LLM")

    cfg_h = _base_config(tmp_path, run="meta_h")
    plugin = ResearchHarnessPlugin()
    kernel_h = ResearchKernel(cfg_h, [plugin], llm_client=_NoNet())
    ctx_h = kernel_h._build_ctx()
    state_h = RunState("t-no-timeout", "Verify no timeout schema or blocking", model_calls=1)
    ctx_h.state = state_h
    plugin.before_run(state_h, ctx_h)
    plugin.before_model_call(state_h, [], ctx_h)
    try:
        tools_h = kernel_h._collect_tools(state_h, ctx_h)
        assert "timeout" not in tools_h["execute"].parameters["properties"]
        assert "timeout_seconds" not in tools_h["submit_experiment"].parameters["properties"]
        assert "timeout_seconds" not in tools_h["verify_experiment"].parameters["properties"]

        dbg_args = {"command": "echo ok", "purpose": "debug"}
        assert plugin.before_tool_call(state_h, "execute", dbg_args, ctx_h).action == "allow"
        assert "timeout" not in dbg_args
        assert plugin.before_tool_call(state_h, "run_diagnostic", {"purpose": "probe", "code": "print(1)"}, ctx_h).action == "allow"

        sg = SanityGatePlugin()
        assert sg.before_tool_call(state_h, "run_diagnostic", {"purpose": "probe", "code": "print(1)"}, ctx_h).action == "allow"
        assert sg.before_tool_call(state_h, "execute", {"command": "echo ok", "purpose": "debug"}, ctx_h).action == "allow"
    finally:
        if plugin._pool is not None:
            plugin._pool.shutdown()

    cfg_s = _base_config(tmp_path, run="meta_s", overrides={"researcher_tools": "single"})
    cfg_s.modules["coding"] = {"enabled": False}
    captured_schemas: dict[str, dict] = {}

    class _SchemaModel:
        api_key = "fake"

        def complete(self, messages, tools=None, **kwargs):
            for t in tools or ():
                if isinstance(t, dict) and "function" in t:
                    fn = t["function"]
                    captured_schemas[fn["name"]] = fn.get("parameters") or {}
                elif hasattr(t, "name") and hasattr(t, "parameters"):
                    captured_schemas[t.name] = t.parameters or {}
            return _resp(content="Inspected schemas cleanly.")

    kernel_s = ResearchKernel(cfg_s, llm_client=_SchemaModel())
    st_s = kernel_s.run("Verify single-agent schemas")
    assert st_s.status == "completed", st_s.error
    assert "timeout" not in captured_schemas["execute"]["properties"]
    for tname in ("run_diagnostic", "run_experiment", "verify_experiment"):
        assert "timeout_seconds" not in captured_schemas[tname]["properties"]


def test_remote_diagnostic_failure_reports_remote_interpreter_and_cwd(tmp_path):
    from evo_core.application.engineering import EngineeringRuns
    from evo_core.application.targets import close_ssh_manager
    from evo_core.protocol import RunState

    remote_base = tmp_path / "remote_diag_host"
    cfg = _base_config(
        tmp_path,
        run="meta_diag",
        overrides={
            "researcher_tools": "single",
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
    cfg.modules["coding"] = {"enabled": False}
    diag_id = ""

    class _Model:
        api_key = "fake"

        def __init__(self):
            self.n = 0

        def complete(self, messages, tools=None, **kwargs):
            nonlocal diag_id
            self.n += 1
            if self.n == 1:
                return _resp(
                    _tool(
                        "run_diagnostic",
                        purpose="Fail remotely",
                        code="import sys; print('PRE_FAIL'); raise RuntimeError('boom-remote')",
                        kind="debug",
                        target="gpu1",
                    )
                )
            out = _tool_output(messages, "run_diagnostic")
            diag_id = out["id"]
            assert out["status"] == "failed"
            assert out["target"] == "gpu1"
            assert out["failure"]["target"] == "gpu1"
            assert out["failure"]["interpreter"] == sys.executable
            assert "diagnostics" in out["failure"]["cwd"]
            assert str((tmp_path / "ws").resolve()).replace("\\", "/") not in out["failure"]["cwd"].replace("\\", "/")
            return _resp(content="Verified remote diagnostic failure receipt.")

    with use_transport_factory(lambda name, tcfg, pwd: FakeSSHTransport(remote_base)):
        kernel = ResearchKernel(cfg, llm_client=_Model())
        state = kernel.run("Check remote failure metadata")
        assert state.status == "completed"
        rec_path = Path(cfg.run_dir) / "system" / "engineering" / diag_id / "record.json"
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        assert rec["failure"]["target"] == "gpu1"
        assert rec["failure"]["interpreter"] == sys.executable
        assert rec["remote_workspace"].endswith("/workspace")

        # Also prove EngineeringRuns prefers remote_python over local self.python when they differ.
        ctx = kernel._build_ctx()
        ctx.research_system = build_system(Path(cfg.run_dir) / "system")
        ctx.study_id = state.study_id
        ctx.state = RunState("check-eng", "Check engineering python", study_id=state.study_id)
        try:
            eng = EngineeringRuns(ctx, "/local/should/not/be/used/python")
            direct = eng.run(
                purpose="Check interpreter preference",
                code="raise ValueError('check-remote-interp')",
                target="gpu1",
            )
            assert direct["status"] == "failed"
            assert direct["failure"]["target"] == "gpu1"
            assert direct["failure"]["interpreter"] == sys.executable
            assert "diagnostics" in direct["failure"]["cwd"]
        finally:
            close_ssh_manager(ctx)


def test_live_tail_for_running_remote_diagnostic_and_experiment(tmp_path):
    import time

    remote_base = tmp_path / "remote_live_host"
    ready_diag = tmp_path / "ready_diag.txt"
    gate_diag = tmp_path / "gate_diag.txt"
    ready_exp = tmp_path / "ready_exp.txt"
    gate_exp = tmp_path / "gate_exp.txt"

    cfg = _base_config(
        tmp_path,
        run="meta_live",
        overrides={
            "researcher_tools": "single",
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
    cfg.modules["coding"] = {"enabled": False}
    cfg.plugins.sanity_gate.enforce_test_before_sweep = False
    ws = Path(cfg.workspace)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "slow_exp.py").write_text(
        "import json, pathlib, sys, time\n"
        "ready_p, gate_p = sys.argv[1], sys.argv[2]\n"
        "print('EXP_LINE_LIVE', flush=True)\n"
        "pathlib.Path(ready_p).write_text('1', encoding='utf-8')\n"
        "deadline = time.monotonic() + 10.0\n"
        "while not pathlib.Path(gate_p).exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.05)\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'acc': 0.9}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    def _wait_exists(path: Path, timeout_s: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not path.exists():
            if time.monotonic() >= deadline:
                raise AssertionError(f"Marker did not appear in time: {path}")
            time.sleep(0.05)

    diag_code = (
        f"import pathlib, time\n"
        f"print('DIAG_LINE_LIVE', flush=True)\n"
        f"pathlib.Path({repr(str(ready_diag))}).write_text('1', encoding='utf-8')\n"
        f"deadline = time.monotonic() + 10.0\n"
        f"while not pathlib.Path({repr(str(gate_diag))}).exists() and time.monotonic() < deadline:\n"
        f"    time.sleep(0.05)\n"
        f"print('DIAG_DONE', flush=True)\n"
    )
    refs: dict[str, str] = {}

    class _LiveModel:
        api_key = "fake"

        def __init__(self):
            self.n = 0

        def complete(self, messages, tools=None, **kwargs):
            self.n += 1
            if self.n == 1:
                return _resp(
                    _tool("run_diagnostic", purpose="Async diag", code=diag_code, kind="debug", wait=False, target="gpu1")
                )
            if self.n == 2:
                d_out = _tool_output(messages, "run_diagnostic")
                assert d_out["status"] == "running"
                refs["diag"] = d_out["reference"]
                _wait_exists(ready_diag)
                return _resp(_tool("read_evidence", reference=refs["diag"]))
            if self.n == 3:
                ev = _tool_output(messages, "read_evidence")
                assert ev["status"] == "running"
                assert "DIAG_LINE_LIVE" in ev["stdout_tail"]
                assert "elapsed_seconds" in ev
                gate_diag.write_text("go", encoding="utf-8")
                return _resp(_tool("wait_for_evidence", experiments=[refs["diag"]], wait_seconds=10))
            if self.n == 4:
                waited = _tool_output(messages, "wait_for_evidence")
                assert waited[0]["status"] == "succeeded"
                return _resp(
                    _tool(
                        "run_experiment",
                        name="live-exp",
                        purpose="Check live running tail on ssh",
                        comparison="live tail",
                        metrics=["acc"],
                        entrypoint="slow_exp.py",
                        files=["slow_exp.py"],
                        args=[str(ready_exp), str(gate_exp)],
                        wait=False,
                        target="gpu1",
                    )
                )
            if self.n == 5:
                e_out = _tool_output(messages, "run_experiment")
                refs["exp"] = e_out["job_id"]
                _wait_exists(ready_exp)
                return _resp(_tool("read_evidence", reference=refs["exp"]))
            if self.n == 6:
                ev_exp = _tool_output(messages, "read_evidence")
                assert ev_exp["status"] == "running"
                assert "EXP_LINE_LIVE" in ev_exp["stdout_tail"]
                gate_exp.write_text("go", encoding="utf-8")
                return _resp(_tool("wait_for_evidence", experiments=[refs["exp"]], wait_seconds=10))
            if self.n == 7:
                waited_exp = _tool_output(messages, "wait_for_evidence")
                assert waited_exp[0]["status"] == "succeeded"
                assert waited_exp[0]["metrics"] == {"acc": 0.9}
                return _resp(content="Live tails verified for remote diagnostic and experiment.")
            return _resp(content="Done.")

    with use_transport_factory(lambda name, tcfg, pwd: FakeSSHTransport(remote_base)):
        kernel = ResearchKernel(cfg, llm_client=_LiveModel())
        state = kernel.run("Test live tails for async remote work")
        assert state.status == "completed"


def test_ssh_target_close_cancels_active_remote_diagnostic(tmp_path):
    import threading
    import time
    from evo_core.config import TargetConfig
    from evo_core.modules.ssh_remote import SSHRemoteTarget

    remote_base = tmp_path / "remote_cancel_host"
    started = tmp_path / "diag_started.txt"
    tcfg = TargetConfig(
        kind="ssh",
        host="fake-cancel",
        user="alice",
        remote_root="~/evo",
        remote_python=sys.executable,
    )
    target = SSHRemoteTarget(
        "gpu1",
        tcfg,
        transport_factory=lambda name, cfg, pwd: FakeSSHTransport(remote_base),
    )
    result_box: dict[str, dict] = {}
    code = (
        f"import pathlib, time\n"
        f"pathlib.Path({repr(str(started))}).write_text('1', encoding='utf-8')\n"
        f"time.sleep(30)\n"
    )

    def _runner():
        result_box["res"] = target.run_diagnostic(
            run_id="diag_cancel123456",
            entrypoint="_inline_diag.py",
            inline_code=code,
        )

    th = threading.Thread(target=_runner, daemon=True)
    th.start()
    deadline = time.monotonic() + 10.0
    while not started.exists():
        if time.monotonic() >= deadline:
            target.close()
            raise AssertionError("Diagnostic did not start in time")
        time.sleep(0.05)

    t0 = time.monotonic()
    target.close()
    th.join(timeout=10.0)
    elapsed = time.monotonic() - t0
    assert not th.is_alive()
    assert elapsed < 8.0
    assert result_box["res"]["status"] == "failed"
    assert "cancelled" in result_box["res"]["error"].lower()


def test_pgid_wrapper_and_legacy_module_routes_ssh_targets(tmp_path):
    import ast
    from evo_core.application.targets import close_ssh_manager
    from evo_core.config import CoreConfig, TargetConfig
    from evo_core.modules.ssh_remote import _PGID_EXEC_WRAPPER

    # 1. Verify _PGID_EXEC_WRAPPER compiles cleanly with `python -c` (no SyntaxError).
    ast.parse(_PGID_EXEC_WRAPPER)
    compile_proc = subprocess.run(
        [sys.executable, "-B", "-c", "import ast, sys; ast.parse(sys.argv[1])", _PGID_EXEC_WRAPPER],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_proc.returncode == 0, compile_proc.stderr

    # 2. Verify CoreConfig with default empty `modules` (legacy experiments_factory) routes to SSH target.
    remote_base = tmp_path / "legacy_ssh_host"
    cfg = CoreConfig(
        workspace=str(tmp_path / "ws"),
        run_dir=str(tmp_path / "meta"),
        science_python=sys.executable,
        default_target="gpu1",
        targets={
            "gpu1": TargetConfig(
                kind="ssh",
                host="fake-legacy",
                user="alice",
                remote_root="~/evo",
                remote_python=sys.executable,
            )
        },
    )
    cfg.plugins.harness.executor = "ssh"
    cfg.plugins.sanity_gate.enforce_test_before_sweep = False
    ws = Path(cfg.workspace)
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "remote_check.py").write_text(
        "import json, pathlib\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/metrics.json').write_text(json.dumps({'cwd': pathlib.Path('.').resolve().as_posix()}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    class _Model:
        api_key = "fake"

        def __init__(self):
            self.n = 0

        def complete(self, messages, tools=None, **kwargs):
            self.n += 1
            if self.n == 1:
                return _resp(
                    _tool(
                        "run_experiment",
                        name="legacy-ssh",
                        purpose="Verify legacy module factory routes to SSH",
                        comparison="ssh route",
                        metrics=["cwd"],
                        entrypoint="remote_check.py",
                        files=["remote_check.py"],
                        target="gpu1",
                    )
                )
            out = _tool_output(messages, "run_experiment")
            assert out["status"] == "succeeded"
            assert out["target"] == "gpu1"
            assert str(remote_base.resolve().as_posix()) in out["metrics"]["cwd"]
            return _resp(content="Verified legacy module routing.")

    with use_transport_factory(lambda name, tcfg, pwd: FakeSSHTransport(remote_base)):
        state = ResearchKernel(cfg, llm_client=_Model()).run("Check legacy SSH routing")
        assert state.status == "completed", state.error


def test_ssh_reconnect_remote_env_cross_error_and_partial_outputs(tmp_path):
    from evo_core.application.engineering import EngineeringRuns
    from evo_core.application.targets import close_ssh_manager, format_environment_summary
    from evo_core.config import TargetConfig
    from evo_core.modules.ssh_remote import SSHRemoteTarget
    from evo_core.protocol import RunState
    from evo_core.system.bootstrap import build_system as _build
    from evo_core.system.domain import ExperimentSpec

    remote_base = tmp_path / "remote_resilience"
    created_transports: list[FakeSSHTransport] = []

    class _FlakySSHTransport(FakeSSHTransport):
        def __init__(self, base: Path, *, drop_first_poll: bool = False):
            super().__init__(base)
            self._drop_first_poll = drop_first_poll
            self._dropped = False

        def exists(self, remote_path: str) -> bool:
            if self._drop_first_poll and not self._dropped and remote_path.endswith("_evo_done.json"):
                self._dropped = True
                raise EOFError("Simulated Server connection dropped")
            return super().exists(remote_path)

    def _factory(name, tcfg, pwd):
        idx = len(created_transports)
        tr = _FlakySSHTransport(remote_base, drop_first_poll=(idx == 0))
        created_transports.append(tr)
        return tr

    tcfg = TargetConfig(
        kind="ssh",
        host="fake-resilient",
        user="alice",
        remote_root="~/evo",
        remote_python=sys.executable,
    )
    target = SSHRemoteTarget("gpu1", tcfg, transport_factory=_factory)
    try:
        card = target.environment_card()
        assert card["remote_root"] == (remote_base / "evo").resolve().as_posix()
        assert card["scratch_dir"] == (remote_base / "evo" / "scratch").resolve().as_posix()

        cfg_env = _base_config(
            tmp_path,
            run="meta_env",
            overrides={
                "default_target": "gpu1",
                "targets": {"gpu1": {"kind": "ssh", "host": "h", "user": "u", "remote_root": "~/evo"}},
            },
        )
        summary = format_environment_summary(cfg_env, {"executable": sys.executable, "packages": {}}, {"gpu1": card})
        assert f"scratch={card['scratch_dir']}" in summary

        # Remote execute sees EVO_REMOTE_ROOT and EVO_SCRATCH_DIR
        rc, out = target.execute(
            f"\"{sys.executable}\" -c \"import os; print('ENV_OK=' + str(os.environ['EVO_SCRATCH_DIR'] == os.environ['EVO_REMOTE_ROOT'] + '/scratch') + '|' + os.environ['EVO_REMOTE_ROOT'])\""
        )
        assert rc == 0
        assert f"ENV_OK=True|{card['remote_root']}" in out

        # Detached diagnostic survives mid-run SSH transport drop and reconnects cleanly
        diag_res = target.run_diagnostic(
            run_id="diag_recov123456",
            entrypoint="_inline_diag.py",
            inline_code="import time; time.sleep(0.15); print('RECOVERED_OK')\n",
        )
        assert diag_res["status"] == "succeeded"
        assert "RECOVERED_OK" in diag_res["stdout"]
        assert len(created_transports) >= 2

        # Failed remote experiment still archives partial outputs while keeping status='failed' and metrics={}
        sys_root = _build(tmp_path / "partial_sys")
        study = sys_root.controller.create("Partial outputs study")
        ws = tmp_path / "ws_partial"
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "partial_fail.py").write_text(
            "import json, pathlib\n"
            "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
            "pathlib.Path('outputs/partial.json').write_text(json.dumps({'step1_fid': 150.0}), encoding='utf-8')\n"
            "raise RuntimeError('oom_at_step_2')\n",
            encoding="utf-8",
        )
        job = sys_root.harness.submit(
            study.id,
            1,
            ExperimentSpec("Partial fail", str(ws), ("partial_fail.py",), "partial_fail.py", "p", "d", target="gpu1"),
            "ssh-partial-1",
        )
        ex_res = target.execute_job(job, sys_root.store, sys_root.artifacts)
        assert ex_res.status == "failed"
        assert ex_res.metrics == {}
        assert "outputs/partial.json" in ex_res.artifacts
        assert json.loads(sys_root.artifacts.read(ex_res.artifacts["outputs/partial.json"]).decode("utf-8")) == {"step1_fid": 150.0}
    finally:
        target.close()

    # Verify local worker also preserves partial outputs on failed runs
    local_ws = tmp_path / "ws_local_partial"
    local_ws.mkdir(parents=True, exist_ok=True)
    (local_ws / "local_partial_fail.py").write_text(
        "import json, pathlib\n"
        "pathlib.Path('outputs').mkdir(exist_ok=True)\n"
        "pathlib.Path('outputs/partial.json').write_text(json.dumps({'done': 1}), encoding='utf-8')\n"
        "raise ValueError('fail_later')\n",
        encoding="utf-8",
    )
    local_sys = _build(tmp_path / "local_partial_sys")
    st_loc = local_sys.controller.create("Local partial")
    local_sys.harness.submit(
        st_loc.id,
        1,
        ExperimentSpec("Local fail", str(local_ws), ("local_partial_fail.py",), "local_partial_fail.py", "p", "d"),
        "loc-partial-1",
    )
    done_loc = local_sys.worker("w-loc", python_executable=sys.executable).run_once()
    assert done_loc.status == "failed"
    assert done_loc.result["metrics"] == {}
    assert "outputs/partial.json" in done_loc.result["artifacts"]

    # Verify clearer cross-target error message on run_diagnostic(files=...)
    cfg_eng = _base_config(
        tmp_path,
        run="meta_eng",
        overrides={
            "researcher_tools": "single",
            "default_target": "gpu1",
            "targets": {"gpu1": {"kind": "ssh", "host": "h", "user": "u", "remote_root": "~/evo", "remote_python": sys.executable}},
        },
    )
    kernel = ResearchKernel(cfg_eng, llm_client=type("_M", (), {"api_key": "fake"})())
    ctx = kernel._build_ctx()
    ctx.research_system = _build(Path(cfg_eng.run_dir) / "system")
    ctx.study_id = "study-cross-err"
    ctx.state = RunState("cross-err", "Test cross error", study_id="study-cross-err")
    with use_transport_factory(_factory):
        try:
            eng = EngineeringRuns(ctx, sys.executable)
            with pytest.raises(ValueError) as exc_info:
                eng.run(purpose="Read remote file", code="print(1)", files=["remote_only.html"], target="gpu1")
            msg = str(exc_info.value)
            assert "local workspace" in msg
            assert "EVO_SCRATCH_DIR" in msg
        finally:
            close_ssh_manager(ctx)


def test_remote_file_tools_unbounded_budget_and_transient_pause(tmp_path):
    from evo_core.application.targets import close_ssh_manager
    from evo_core.config import CoreConfig
    from evo_core.protocol import RunState
    from evo_core.system.domain import Study
    from evo_core.tools_core import build_core_tools

    # 1. Unlimited experiment budget by default
    assert CoreConfig().plugins.harness.max_experiments is None
    assert Study("s1", "task", "dir").max_experiments is None

    # 2. Remote ls / read_file / search_text via target='gpu1' without new tools
    remote_root = (tmp_path / "remote_tools").resolve()
    scratch = remote_root / "scratch"
    (scratch / "code" / "MP1").mkdir(parents=True)
    (scratch / "code" / "MP1" / "policy.py").write_text(
        "class MeanPolicy:\n    def loss(self):\n        return 'dispersive'\n",
        encoding="utf-8",
    )

    def _factory(name, tcfg, password):
        return FakeSSHTransport(remote_root)

    cfg = _base_config(
        tmp_path,
        run="meta_tools",
        overrides={
            "researcher_tools": "single",
            "default_target": "gpu1",
            "targets": {
                "gpu1": {
                    "kind": "ssh",
                    "host": "127.0.0.1",
                    "user": "u",
                    "remote_root": remote_root.as_posix(),
                    "remote_python": sys.executable,
                }
            },
        },
    )
    kernel = ResearchKernel(cfg, [ResearchHarnessPlugin()], llm_client=type("_M", (), {"api_key": "fake"})())
    ctx = kernel._build_ctx()
    ctx.state = RunState("r1", "Test remote tools")
    with use_transport_factory(_factory):
        try:
            core_tools = {t.name: t for t in build_core_tools(ctx.state, ctx)}
            assert "ls" in core_tools and "read_file" in core_tools
            ls_out = core_tools["ls"].handler(path="code/MP1", target="gpu1")
            assert "policy.py" in ls_out
            read_out = core_tools["read_file"].handler(file_path="code/MP1/policy.py", target="gpu1")
            assert "MeanPolicy" in read_out
            from evo_core.application.text_search import search_text
            srch = search_text(ctx, "dispersive", path="code/MP1", target="gpu1")
            assert len(srch["matches"]) == 1
            assert srch["matches"][0]["line"] == 3
        finally:
            close_ssh_manager(ctx)

    # 3. Transient network error sets status='paused' (not 'failed')
    class _NetDropModel:
        api_key = "fake"

        def complete(self, messages, tools=None):
            raise RuntimeError("LLM request failed (APIConnectionError): Connection error.")

    cfg_net = _base_config(tmp_path, run="meta_net")
    k_net = ResearchKernel(cfg_net, llm_client=_NetDropModel())
    st_net = k_net.run("Test transient pause")
    assert st_net.status == "paused"
    assert "APIConnectionError" in (st_net.error or "")

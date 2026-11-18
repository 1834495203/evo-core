"""Tests for binary assets and >40 MB dataset mounting in formal experiments."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
import pytest

from evo_core.config import CoreConfig, load_config
from evo_core.harness_server import HarnessSession
from evo_core.system.storage.datasets import mount_data_assets


def test_binary_npy_file_in_submission_passes_test_inspect_and_experiment(tmp_path: Path) -> None:
    cfg = CoreConfig(
        workspace=str(tmp_path / "ws"),
        run_dir=str(tmp_path / "meta"),
        modules={"coding": {"options": {"require_review": True}}},
    )
    session = HarnessSession(cfg, "Binary npy submission")
    try:
        ws = Path(cfg.workspace)
        (ws / "data").mkdir(parents=True, exist_ok=True)
        # Magic bytes of NumPy .npy format + non-UTF-8 binary payload
        npy_bytes = b"\x93NUMPY\x01\x00F\x00{'descr': '<f8'}\n" + bytes(range(128, 256)) * 4
        (ws / "data" / "weights.npy").write_bytes(npy_bytes)
        (ws / "run.py").write_text(
            "import json\nfrom pathlib import Path\n"
            "raw = Path('data/weights.npy').read_bytes()\n"
            "assert raw.startswith(b'\\x93NUMPY')\n"
            "Path('outputs').mkdir(exist_ok=True)\n"
            "Path('outputs/metrics.json').write_text(json.dumps({'bytes': len(raw)}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        (ws / "test_run.py").write_text(
            "from pathlib import Path\n"
            "def test_binary_present():\n"
            "    assert Path('data/weights.npy').read_bytes().startswith(b'\\x93NUMPY')\n",
            encoding="utf-8",
        )
        task = session.invoke("create_coding_task", {"text": "Use binary npy", "name": "bin-task"}).data
        sub = session.kernel.execute_tool_with_hooks(
            session.state,
            session.ctx,
            session.tools,
            "submit_code",
            {
                "task_id": task["id"],
                "name": "bin-sub",
                "files": ["run.py", "test_run.py", "data/weights.npy"],
                "run": {"purpose": "Read binary npy", "entrypoint": "run.py", "protocol": "p1", "data_version": "v1"},
            },
            actor="subagent:coder",
            return_result=True,
        ).data

        tested = session.invoke("test_code_submission", {"submission_id": "bin-sub"})
        assert tested.status == "completed", tested.error
        assert tested.data["passed"] is True

        inspected = session.invoke("inspect_code_submission", {"submission_id": "bin-sub", "file_path": "data/weights.npy"})
        assert inspected.status == "completed", inspected.error
        assert inspected.data["binary"] is True and inspected.data["size"] == len(npy_bytes)

        session.invoke("review_code_submission", {"submission_id": "bin-sub", "approved": True, "notes": "Checked"})
        exp = session.invoke(
            "submit_experiment",
            {"purpose": "Read binary npy", "entrypoint": "run.py", "protocol": "p1", "data_version": "v1", "code_submission": "bin-sub", "name": "bin-exp"},
        )
        assert exp.status == "completed", exp.error
        assert exp.data["metrics"] == {"bytes": len(npy_bytes)}
    finally:
        session.close()


def test_41mb_data_file_in_coding_workspace_decouples_from_40mb_snapshot_limit(tmp_path: Path) -> None:
    cfg = CoreConfig(
        workspace=str(tmp_path / "ws"),
        run_dir=str(tmp_path / "meta"),
        modules={
            "coding": {
                "factory": "evo_core.modules.openhands:coding_factory",
                "options": {"python_executable": sys.executable, "state_root": str(tmp_path / "oh"), "require_review": True},
            }
        },
    )
    session = HarnessSession(cfg, "Large 41MB data mount")
    try:
        task = session.invoke("create_coding_task", {"text": "Train on 41MB data", "name": "big-data-task"}).data
        coding = session.ctx.module_registry.get("coding")
        _, tree, _ = coding.session(task["id"], Path(cfg.workspace))
        (tree / "data").mkdir(parents=True, exist_ok=True)
        size_41mb = 41 * 1024 * 1024
        big_file = tree / "data" / "large_matrix.npy"
        with big_file.open("wb") as fh:
            fh.write(b"\x93NUMPY\x01\x00")
            fh.seek(size_41mb - 1)
            fh.write(b"\x01")
        expected_hash = sha256(big_file.read_bytes()).hexdigest()

        (tree / "run.py").write_text(
            "import json\nfrom pathlib import Path\n"
            "p = Path('data/large_matrix.npy')\n"
            "ds = json.loads(Path('inputs/datasets.json').read_text(encoding='utf-8'))['datasets']\n"
            "Path('outputs').mkdir(exist_ok=True)\n"
            "Path('outputs/metrics.json').write_text(json.dumps({'size': p.stat().st_size, 'mounted_count': len(ds)}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        (tree / "test_data.py").write_text(
            f"from pathlib import Path\ndef test_big():\n    assert Path('data/large_matrix.npy').stat().st_size == {size_41mb}\n",
            encoding="utf-8",
        )
        (tree / "check.py").write_text(
            f"import json\nfrom pathlib import Path\n"
            f"m = json.loads(Path('outputs/metrics.json').read_text(encoding='utf-8'))\n"
            f"ok = (m['size'] == {size_41mb}) and Path('data/large_matrix.npy').stat().st_size == {size_41mb}\n"
            f"Path('outputs/checks.json').write_text(json.dumps({{'checks': [{{'name': 'size_ok', 'passed': ok}}]}}))\n",
            encoding="utf-8",
        )

        sub = session.invoke(
            "prepare_coding_submission",
            {
                "task_id": "big-data-task",
                "name": "big-sub",
                "test_paths": ["test_data.py"],
                "run": {
                    "purpose": "Process 41MB data",
                    "entrypoint": "run.py",
                    "check_entrypoint": "check.py",
                    "protocol": "p1",
                    "data_version": "real-41mb-v1",
                },
            },
        )
        assert sub.status == "completed", sub.error
        details = sub.data["details"]
        assert "data/large_matrix.npy" not in details["manifest"]
        assets = details["run"]["data_assets"]
        assert len(assets) == 1
        assert assets[0]["mount_path"] == "data/large_matrix.npy"
        assert assets[0]["size_bytes"] == size_41mb
        assert assets[0]["sha256"]

        tested = session.invoke("test_code_submission", {"submission_id": "big-sub"})
        assert tested.status == "completed", tested.error
        assert tested.data["passed"] is True

        session.invoke("review_code_submission", {"submission_id": "big-sub", "approved": True, "notes": "Reviewed"})
        exp = session.invoke(
            "submit_experiment",
            {
                "purpose": "Process 41MB data",
                "entrypoint": "run.py",
                "protocol": "p1",
                "data_version": "real-41mb-v1",
                "code_submission": "big-sub",
                "name": "big-exp",
            },
        )
        assert exp.status == "completed", exp.error
        assert exp.data["metrics"] == {"size": size_41mb, "mounted_count": 1}
        assert exp.data["checks_passed"] is True
        assert exp.data["data_assets"][0]["mount_path"] == "data/large_matrix.npy"
        assert exp.data["data_assets"][0]["size_bytes"] == size_41mb
        # Verify the original file bytes match
        assert sha256(big_file.read_bytes()).hexdigest() == expected_hash
    finally:
        session.close()


def test_register_dataset_and_checksum_verification(tmp_path: Path) -> None:
    cfg = load_config(
        overrides={
            "workspace": str(tmp_path / "ws"),
            "run_dir": str(tmp_path / "meta"),
            "plugins": {"sanity_gate": {"enforce_test_before_sweep": False}},
        }
    )
    session = HarnessSession(cfg, "Dataset registration & integrity")
    try:
        ws = Path(cfg.workspace)
        (ws / "researcher" / "raw").mkdir(parents=True, exist_ok=True)
        raw_bin = bytes(range(256)) * 64
        ds_file = ws / "researcher" / "raw" / "cohort.bin"
        ds_file.write_bytes(raw_bin)

        reg = session.invoke(
            "register_experiment_dataset",
            {"path": "raw/cohort.bin", "name": "cohort_v1", "version": "2026.11", "mount_path": "data/cohort.bin"},
        )
        assert reg.status == "completed", reg.error
        assert reg.data["id"] == "data-1" and reg.data["mount_path"] == "data/cohort.bin"

        listed = session.invoke("list_experiment_datasets", {})
        assert len(listed.data) == 1 and listed.data[0]["name"] == "cohort_v1"

        (ws / "src").mkdir(exist_ok=True)
        (ws / "src" / "eval.py").write_text(
            "import json\nfrom pathlib import Path\n"
            "data = Path('data/cohort.bin').read_bytes()\n"
            "Path('outputs').mkdir(exist_ok=True)\n"
            "Path('outputs/metrics.json').write_text(json.dumps({'n_bytes': len(data)}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        exp = session.invoke(
            "submit_experiment",
            {
                "purpose": "Eval cohort",
                "entrypoint": "src/eval.py",
                "protocol": "p1",
                "data_version": "2026.11",
                "datasets": ["cohort_v1"],
                "name": "cohort-eval",
            },
        )
        assert exp.status == "completed", exp.error
        assert exp.data["metrics"] == {"n_bytes": len(raw_bin)}
        assert exp.data["data_assets"][0]["name"] == "cohort_v1"

        # Tampering with stored dataset blob triggers checksum mismatch before execution
        full_asset = session.ctx.research_system.datasets.get("cohort_v1")
        (Path(full_asset["blob_root"]) / "data.bin").write_bytes(b"tampered")
        with pytest.raises(ValueError, match="checksum mismatch"):
            mount_data_assets([full_asset], tmp_path / "mount_fail")
    finally:
        session.close()

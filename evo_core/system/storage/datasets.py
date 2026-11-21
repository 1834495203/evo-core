"""Versioned, checksummed dataset assets decoupled from 40 MB source code snapshots."""

from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sqlite3
from typing import Any
import unicodedata

from ..domain import now
from .artifacts import relative_path

MAX_INLINE_DATA_BYTES = 2_000_000
MAX_CODE_SNAPSHOT_BYTES = 35_000_000
_IGNORE_DIRS = frozenset({
    ".git", ".research_modules", ".bg_processes", ".pytest_tmp", ".test_tmp",
    "__pycache__", ".venv", "venv", "node_modules",
})


def _clean_rel(name: str) -> str:
    return str(name).strip().lstrip("/").replace("\\", "/")


def _normalize_name(name: str) -> str:
    clean = unicodedata.normalize("NFC", str(name or "")).strip()
    if any(ch in clean for ch in ("\n", "\r", "\x00")):
        raise ValueError("Dataset name cannot contain control characters")
    return clean


def _file_digest(path: Path) -> tuple[str, int]:
    h = sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def mount_data_assets(data_assets: list[dict[str, Any]] | tuple[dict[str, Any], ...], destination: Path) -> dict[str, str]:
    """Verify SHA-256 checksums and mount data assets into destination workspace via hardlink/copy."""
    assets = [dict(a) for a in (data_assets or ()) if isinstance(a, dict)]
    if not assets:
        return {}
    dest_root = destination.resolve()
    staged: dict[str, str] = {}
    summary: list[dict[str, Any]] = []
    for asset in assets:
        if asset.get("location") == "remote":
            continue
        mount_rel = relative_path(_clean_rel(asset["mount_path"]))
        blob_root_raw = asset.get("blob_root")
        if not blob_root_raw:
            raise ValueError(f"Dataset asset missing blob_root: {asset.get('name') or asset.get('id')}")
        blob_root = Path(blob_root_raw).resolve()
        files_meta = asset.get("files") or {}
        if not isinstance(files_meta, dict) or not files_meta:
            raise ValueError(f"Dataset asset has empty file manifest: {asset.get('name') or asset.get('id')}")
        kind = asset.get("kind") or ("file" if list(files_meta) == ["."] else "dir")
        for rel_name, meta in sorted(files_meta.items()):
            src = (blob_root / "data.bin").resolve() if rel_name == "." and (blob_root / "data.bin").is_file() else (blob_root / relative_path(rel_name)).resolve()
            if not src.is_relative_to(blob_root) or not src.is_file() or src.is_symlink():
                raise ValueError(f"Dataset blob missing or invalid: {asset.get('mount_path')}:{rel_name}")
            actual_hash, _ = _file_digest(src)
            if actual_hash != meta.get("sha256"):
                raise ValueError(
                    f"Dataset checksum mismatch for {asset.get('name') or asset.get('id') or asset['mount_path']} ({rel_name})"
                )
            target_rel = mount_rel if (kind == "file" and rel_name == ".") else (mount_rel / relative_path(rel_name))
            target = (dest_root / target_rel).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Dataset mount_path escapes workspace: {target_rel}")
            _link_or_copy(src, target)
            staged[target_rel.as_posix()] = actual_hash
        summary.append({
            "id": asset.get("id", ""),
            "name": asset.get("name", ""),
            "version": asset.get("version", ""),
            "mount_path": mount_rel.as_posix(),
            "sha256": asset.get("sha256", ""),
            "size_bytes": asset.get("size_bytes", 0),
            "file_count": asset.get("file_count", len(files_meta)),
        })
    datasets_manifest = dest_root / "inputs" / "datasets.json"
    datasets_manifest.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"datasets": summary}, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    datasets_manifest.write_bytes(raw)
    staged["inputs/datasets.json"] = sha256(raw).hexdigest()
    return staged


class DatasetStore:
    """Persistent registry of checksummed real datasets decoupled from code snapshots."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "datasets.sqlite3"
        with self._connect(write=True) as db:
            db.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY,
                    name_key TEXT UNIQUE,
                    sha256 TEXT NOT NULL,
                    mount_path TEXT NOT NULL,
                    body TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS counters (
                    prefix TEXT PRIMARY KEY,
                    val INTEGER NOT NULL
                );
                """
            )

    def _connect(self, *, write: bool = False) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        if write:
            db.execute("BEGIN IMMEDIATE")
        return db

    def register(
        self,
        source: Path,
        *,
        name: str = "",
        version: str = "",
        mount_path: str = "",
    ) -> dict[str, Any]:
        src = Path(source).resolve()
        if not src.exists() or src.is_symlink():
            raise ValueError(f"Dataset source does not exist or is a symlink: {source}")
        clean_name = _normalize_name(name)
        name_key = clean_name.casefold() if clean_name else None

        files_meta: dict[str, dict[str, Any]] = {}
        file_pairs: list[tuple[Path, str]] = []
        total_bytes = 0
        if src.is_file():
            kind = "file"
            digest_hex, size = _file_digest(src)
            files_meta["."] = {"sha256": digest_hex, "size": size}
            file_pairs.append((src, "data.bin"))
            total_bytes = size
            default_mount = f"data/{src.name}"
        elif src.is_dir():
            kind = "dir"
            for directory, dirs, names in os.walk(src):
                dirs[:] = sorted(
                    d for d in dirs if d not in _IGNORE_DIRS and not d.startswith(".") and not (Path(directory) / d).is_symlink()
                )
                for fname in sorted(names):
                    if fname.startswith("."):
                        continue
                    item = Path(directory) / fname
                    if item.is_symlink() or not item.resolve().is_relative_to(src):
                        raise ValueError(f"Dataset contains symlink escaping directory: {item}")
                    rel_posix = item.relative_to(src).as_posix()
                    digest_hex, size = _file_digest(item)
                    files_meta[rel_posix] = {"sha256": digest_hex, "size": size}
                    file_pairs.append((item, rel_posix))
                    total_bytes += size
            if not files_meta:
                raise ValueError(f"Dataset directory contains no files: {source}")
            default_mount = f"data/{src.name}"
        else:
            raise ValueError(f"Unsupported dataset path type: {source}")

        eff_mount = relative_path(_clean_rel(mount_path) if mount_path else default_mount).as_posix()
        bundle_sha = sha256(
            json.dumps({"kind": kind, "files": files_meta}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        blob_root = (self.root / "blobs" / bundle_sha[:24]).resolve()
        blob_root.mkdir(parents=True, exist_ok=True)
        for origin_file, rel_blob in file_pairs:
            dest_blob = (blob_root / rel_blob).resolve()
            if not dest_blob.is_relative_to(blob_root):
                raise ValueError(f"Invalid dataset member path: {rel_blob}")
            if dest_blob.exists():
                existing_hash, _ = _file_digest(dest_blob)
                expected_hash = files_meta["." if kind == "file" else rel_blob]["sha256"]
                if existing_hash != expected_hash:
                    _link_or_copy(origin_file, dest_blob)
            else:
                _link_or_copy(origin_file, dest_blob)

        with closing(self._connect(write=True)) as db:
            try:
                if name_key:
                    existing_named = db.execute("SELECT body FROM datasets WHERE name_key=?", (name_key,)).fetchone()
                    if existing_named is not None:
                        existing = json.loads(existing_named["body"])
                        if existing["sha256"] == bundle_sha and existing["mount_path"] == eff_mount:
                            db.commit()
                            return existing
                        raise ValueError(f"Dataset name '{clean_name}' already exists with different content or mount_path")
                else:
                    row = db.execute(
                        "SELECT body FROM datasets WHERE sha256=? AND mount_path=? AND name_key IS NULL",
                        (bundle_sha, eff_mount),
                    ).fetchone()
                    if row is not None:
                        db.commit()
                        return json.loads(row["body"])

                db.execute("INSERT OR IGNORE INTO counters VALUES('data-', 0)")
                db.execute("UPDATE counters SET val = val + 1 WHERE prefix='data-'")
                num = db.execute("SELECT val FROM counters WHERE prefix='data-'").fetchone()[0]
                asset_id = f"data-{num}"
                record = {
                    "id": asset_id,
                    "name": clean_name,
                    "version": str(version or "").strip(),
                    "kind": kind,
                    "target": "local",
                    "location": "local",
                    "mount_path": eff_mount,
                    "source_path": str(src),
                    "blob_root": str(blob_root),
                    "sha256": bundle_sha,
                    "size_bytes": total_bytes,
                    "file_count": len(files_meta),
                    "files": files_meta,
                    "created_at": now(),
                }
                db.execute(
                    "INSERT INTO datasets VALUES(?,?,?,?,?)",
                    (asset_id, name_key, bundle_sha, eff_mount, json.dumps(record, ensure_ascii=False, sort_keys=True)),
                )
                db.commit()
                return record
            except BaseException:
                if db.in_transaction:
                    db.rollback()
                raise

    def register_remote(
        self,
        remote_path: str,
        *,
        target: str,
        name: str = "",
        version: str = "",
        mount_path: str = "",
        sha256_hex: str = "",
        size_bytes: int = 0,
        file_count: int = 1,
        kind: str = "dir",
    ) -> dict[str, Any]:
        target_name = str(target or "").strip()
        if not target_name or target_name == "local":
            raise ValueError("Remote dataset requires a non-local target name")
        rpath = str(remote_path or "").strip()
        if not rpath:
            raise ValueError("Remote dataset path cannot be empty")
        clean_name = _normalize_name(name)
        name_key = clean_name.casefold() if clean_name else None
        tail = rpath.rstrip("/").rsplit("/", 1)[-1] or "dataset"
        eff_mount = relative_path(_clean_rel(mount_path) if mount_path else f"data/{tail}").as_posix()
        bundle_sha = sha256_hex or sha256(
            json.dumps({"target": target_name, "remote_path": rpath, "kind": kind}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        with closing(self._connect(write=True)) as db:
            try:
                if name_key:
                    existing_named = db.execute("SELECT body FROM datasets WHERE name_key=?", (name_key,)).fetchone()
                    if existing_named is not None:
                        existing = json.loads(existing_named["body"])
                        if (
                            existing.get("target", "local") == target_name
                            and existing.get("remote_path") == rpath
                            and existing["mount_path"] == eff_mount
                        ):
                            db.commit()
                            return existing
                        raise ValueError(f"Dataset name '{clean_name}' already exists with different target/path/mount_path")
                else:
                    row = db.execute(
                        "SELECT body FROM datasets WHERE sha256=? AND mount_path=? AND name_key IS NULL",
                        (bundle_sha, eff_mount),
                    ).fetchone()
                    if row is not None:
                        existing = json.loads(row["body"])
                        if existing.get("target") == target_name and existing.get("remote_path") == rpath:
                            db.commit()
                            return existing

                db.execute("INSERT OR IGNORE INTO counters VALUES('data-', 0)")
                db.execute("UPDATE counters SET val = val + 1 WHERE prefix='data-'")
                num = db.execute("SELECT val FROM counters WHERE prefix='data-'").fetchone()[0]
                asset_id = f"data-{num}"
                record = {
                    "id": asset_id,
                    "name": clean_name,
                    "version": str(version or "").strip(),
                    "kind": kind,
                    "target": target_name,
                    "location": "remote",
                    "mount_path": eff_mount,
                    "source_path": rpath,
                    "remote_path": rpath,
                    "blob_root": "",
                    "sha256": bundle_sha,
                    "size_bytes": int(size_bytes),
                    "file_count": int(file_count),
                    "files": {},
                    "created_at": now(),
                }
                db.execute(
                    "INSERT INTO datasets VALUES(?,?,?,?,?)",
                    (asset_id, name_key, bundle_sha, eff_mount, json.dumps(record, ensure_ascii=False, sort_keys=True)),
                )
                db.commit()
                return record
            except BaseException:
                if db.in_transaction:
                    db.rollback()
                raise

    def get(self, reference: str) -> dict[str, Any]:
        ref = _normalize_name(reference)
        if not ref:
            raise ValueError("Dataset reference cannot be empty")
        with closing(self._connect()) as db:
            row = db.execute("SELECT body FROM datasets WHERE id=?", (ref,)).fetchone()
            if row is None:
                row = db.execute("SELECT body FROM datasets WHERE name_key=?", (ref.casefold(),)).fetchone()
            if row is None:
                raise KeyError(f"Unknown dataset: {reference}")
            return json.loads(row["body"])

    def list(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT body FROM datasets ORDER BY rowid ASC").fetchall()
            return [json.loads(r["body"]) for r in rows]

    def resolve_or_register(
        self,
        ref_or_path: str,
        *,
        search_roots: tuple[Path, ...] = (),
        version: str = "",
        mount_path: str = "",
    ) -> dict[str, Any]:
        raw = str(ref_or_path or "").strip()
        if not raw:
            raise ValueError("Dataset reference or path cannot be empty")
        try:
            return self.get(raw)
        except KeyError:
            pass
        rel = relative_path(_clean_rel(raw))
        for root in search_roots:
            root_resolved = Path(root).resolve()
            candidate = (root_resolved / rel).resolve()
            if candidate.is_relative_to(root_resolved) and candidate.exists() and not candidate.is_symlink():
                return self.register(candidate, version=version, mount_path=mount_path or rel.as_posix())
        raise ValueError(f"Unknown dataset '{ref_or_path}': register it with register_experiment_dataset or pass a valid workspace path")


def partition_code_and_data(
    source_dir: Path,
    candidate_files: list[str] | tuple[str, ...],
    dataset_store: DatasetStore,
    *,
    explicit_data_paths: list[str] | tuple[str, ...] = (),
    version: str = "",
    inline_limit: int = MAX_INLINE_DATA_BYTES,
    max_snapshot_bytes: int = MAX_CODE_SNAPSHOT_BYTES,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Split large/declared data files from code snapshot files and register them as checksummed datasets."""
    root = Path(source_dir).resolve()
    explicit = {_clean_rel(p) for p in explicit_data_paths if str(p).strip()}
    unique_files: list[str] = []
    for f in candidate_files:
        cf = _clean_rel(f)
        if cf and cf not in unique_files:
            unique_files.append(cf)

    sizes: dict[str, int] = {}
    code_files: list[str] = []
    data_files: list[str] = []

    for cf in unique_files:
        path = (root / relative_path(cf)).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.is_symlink():
            raise ValueError(f"File missing or invalid in workspace: {cf}")
        size = path.stat().st_size
        sizes[cf] = size
        is_python = cf.endswith(".py")
        if cf in explicit or (not is_python and size > inline_limit):
            data_files.append(cf)
        else:
            code_files.append(cf)

    total_code = sum(sizes[cf] for cf in code_files)
    if total_code > max_snapshot_bytes:
        # Spill largest non-Python files to dataset storage before failing the code snapshot cap.
        spill_candidates = sorted(
            (cf for cf in code_files if not cf.endswith(".py")),
            key=lambda cf: (-sizes[cf], cf),
        )
        for cf in spill_candidates:
            if total_code <= max_snapshot_bytes:
                break
            code_files.remove(cf)
            data_files.append(cf)
            total_code -= sizes[cf]

    data_assets: list[dict[str, Any]] = []
    for cf in sorted(set(data_files)):
        src = (root / relative_path(cf)).resolve()
        asset = dataset_store.register(src, version=version, mount_path=cf)
        data_assets.append(asset)
    return code_files, data_assets


def merge_data_assets(*groups: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None) -> list[dict[str, Any]]:
    """Merge data_asset dicts across submission/request layers, deduplicated by mount_path."""
    by_mount: dict[str, dict[str, Any]] = {}
    for group in groups:
        for asset in (group or ()):
            if isinstance(asset, dict) and asset.get("mount_path"):
                by_mount[_clean_rel(asset["mount_path"])] = dict(asset)
    return list(by_mount.values())


def prepare_submission_files(
    source_dir: Path,
    candidate_files: list[str] | tuple[str, ...],
    run: dict[str, Any] | None,
    dataset_root: Path,
    *,
    explicit_data_paths: list[str] | tuple[str, ...] = (),
) -> tuple[list[str], dict[str, Any]]:
    """Partition candidate files into code snapshot files vs checksummed DatasetStore assets."""
    run_dict = dict(run or {})
    ds_store = DatasetStore(dataset_root)
    code_files, data_assets = partition_code_and_data(
        source_dir,
        candidate_files,
        ds_store,
        explicit_data_paths=explicit_data_paths,
        version=str(run_dict.get("data_version") or ""),
    )
    merged = merge_data_assets(run_dict.get("data_assets"), data_assets)
    if merged:
        run_dict["data_assets"] = merged
    return code_files, run_dict

"""Actionable failure summaries for Python runs, backed by original logs."""

import json
from pathlib import Path
import re


_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in (.*))?\s*$', re.MULTILINE)
_MISSING = re.compile(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]")


def _read_code_context(file_ref: str, line_no: int, *, source_root=None, cwd=None, radius: int = 5) -> str:
    roots = [Path(r) for r in (source_root, cwd) if r]
    cand_path = Path(file_ref)
    target = None
    if cand_path.is_file():
        target = cand_path
    else:
        for root in roots:
            p = (root / file_ref).resolve()
            if p.is_file():
                target = p
                break
    if target is None:
        return ""
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if not lines:
        return ""
    lo = max(1, line_no - radius)
    hi = min(len(lines), line_no + radius)
    return "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(lo, hi + 1))


def failure_feedback(
    stderr,
    *,
    error="",
    python=None,
    cwd=None,
    files=(),
    logs=None,
    returncode=None,
    stdout="",
    source_root=None,
):
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    fallback = error or (f"Python exited with code {returncode}" if returncode is not None else "Execution failed")
    message = (lines[-1] if lines else fallback)[:420]
    result = {"message": message, "error": error, "interpreter": python, "cwd": cwd,
              "returncode": returncode, "logs": logs or {}}
    if stderr.strip():
        result["stderr_tail"] = stderr[-1000:]
    if stdout and stdout.strip():
        result["stdout_tail"] = stdout[-600:]
    frames = _FRAME.findall(stderr)
    for filename, line, function in reversed(frames):
        path = filename.replace("\\", "/")
        relative = next((f for f in sorted(files, key=len, reverse=True)
                         if path == f or path.endswith("/" + f)), None)
        if relative:
            result["location"] = {"file": relative, "line": int(line), "function": function}
            ctx_snippet = _read_code_context(relative, int(line), source_root=source_root, cwd=cwd)
            if ctx_snippet:
                result["code_context"] = ctx_snippet
            break
    else:
        if frames:
            filename, line, function = frames[-1]
            result["location"] = {"file": filename, "line": int(line), "function": function}
            ctx_snippet = _read_code_context(filename, int(line), source_root=source_root, cwd=cwd)
            if ctx_snippet:
                result["code_context"] = ctx_snippet
    missing = _MISSING.search(stderr)
    if missing:
        result["missing_module"] = missing.group(1)
    return result


def experiment_failure(job, artifacts, source_root=None):
    get = (lambda key, default=None: job.get(key, default)) if isinstance(job, dict) else (
        lambda key, default=None: getattr(job, key, default))
    execution = get("result") or {}
    refs = execution.get("artifacts") or {}
    metadata_ref = refs.get("execution.json") or refs.get("executor.json")
    try:
        meta = json.loads(artifacts.read(metadata_ref)) if metadata_ref else {}
    except (OSError, ValueError):
        meta = {}
    try:
        stderr = artifacts.read(refs["stderr.log"])[-8000:].decode("utf-8", errors="replace") if "stderr.log" in refs else ""
    except (OSError, ValueError):
        stderr = ""
    try:
        stdout = artifacts.read(refs["stdout.log"])[-4000:].decode("utf-8", errors="replace") if "stdout.log" in refs else ""
    except (OSError, ValueError):
        stdout = ""
    logs = {name: f"artifact:{refs[name]}" for name in ("stderr.log", "stdout.log") if name in refs}
    interpreter = meta.get("executable") or ("python" if meta.get("executor") == "docker" else None)
    if meta.get("executor") == "docker" and meta.get("image"):
        interpreter = f"python in Docker image {meta['image']}"
    return failure_feedback(stderr, error=execution.get("error", ""), python=interpreter,
                            cwd=meta.get("cwd") or ("/workspace" if meta.get("executor") == "docker" else None),
                            files=get("manifest", {}), logs=logs,
                            returncode=execution.get("returncode"),
                            stdout=stdout, source_root=source_root)

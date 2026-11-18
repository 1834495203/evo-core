"""Actionable failure summaries for Python runs, backed by original logs."""

import json
import re


_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in (.*))?\s*$', re.MULTILINE)
_MISSING = re.compile(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]")


def failure_feedback(stderr, *, error="", python=None, cwd=None, files=(), logs=None, returncode=None):
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    fallback = error or (f"Python exited with code {returncode}" if returncode is not None else "Execution failed")
    message = (lines[-1] if lines else fallback)[:420]
    result = {"message": message, "error": error, "interpreter": python, "cwd": cwd,
              "returncode": returncode, "logs": logs or {}}
    frames = _FRAME.findall(stderr)
    for filename, line, function in reversed(frames):
        path = filename.replace("\\", "/")
        relative = next((f for f in sorted(files, key=len, reverse=True)
                         if path == f or path.endswith("/" + f)), None)
        if relative:
            result["location"] = {"file": relative, "line": int(line), "function": function}
            break
    else:
        if frames:
            filename, line, function = frames[-1]
            result["location"] = {"file": filename, "line": int(line), "function": function}
    missing = _MISSING.search(stderr)
    if missing:
        result["missing_module"] = missing.group(1)
    return result


def experiment_failure(job, artifacts):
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
    logs = {name: f"artifact:{refs[name]}" for name in ("stderr.log", "stdout.log") if name in refs}
    interpreter = meta.get("executable") or ("python" if meta.get("executor") == "docker" else None)
    if meta.get("executor") == "docker" and meta.get("image"):
        interpreter = f"python in Docker image {meta['image']}"
    return failure_feedback(stderr, error=execution.get("error", ""), python=interpreter,
                            cwd=meta.get("cwd") or ("/workspace" if meta.get("executor") == "docker" else None),
                            files=get("manifest", {}), logs=logs,
                            returncode=execution.get("returncode"))

"""Minimal core toolset required for end-to-end autonomous research."""

from __future__ import annotations

import difflib
import re
from typing import Any

from .protocol import HookContext, RunState, ToolDef


def _closest_section_hint(text: str, old_string: str) -> str:
    """Return a nearby line-numbered snippet when *old_string* does not match."""
    lines = text.splitlines()
    needle_lines = [ln.strip() for ln in old_string.splitlines() if ln.strip()]
    if not lines or not needle_lines:
        return ""
    win = max(1, min(len(lines), len(needle_lines)))
    anchor = needle_lines[0]
    needle = "\n".join(needle_lines[:win])
    best_idx, best_score = 0, 0.0
    for idx in range(len(lines)):
        cand = "\n".join(ln.strip() for ln in lines[idx : idx + win])
        score = difflib.SequenceMatcher(None, needle, cand).ratio()
        if anchor and anchor in lines[idx]:
            score += 0.25
        if score > best_score:
            best_idx, best_score = idx, score
    if best_score < 0.35:
        return ""
    lo = max(0, best_idx - 2)
    hi = min(len(lines), best_idx + win + 4)
    snippet = "\n".join(f"{k + 1}: {lines[k]}" for k in range(lo, hi))
    return f"\nClosest section (lines {lo + 1}-{hi}):\n{snippet}"


def _match_line_numbers(text: str, needle: str, limit: int = 10) -> list[int]:
    """Return 1-based line numbers for up to *limit* occurrences of *needle*."""
    positions: list[int] = []
    pos = 0
    while needle and len(positions) < limit:
        found = text.find(needle, pos)
        if found == -1:
            break
        positions.append(text[:found].count("\n") + 1)
        pos = found + max(1, len(needle))
    return positions


def build_core_tools(state: RunState, ctx: HookContext) -> list[ToolDef]:
    """Build the minimal workspace, shell, background, planning, and reflection tools."""
    sandbox = ctx.sandbox
    bg = ctx.bg_manager

    def ls(path: str = ".", target: str = "local") -> str:
        from .application.targets import get_ssh_manager, resolve_target

        target_name, tcfg = resolve_target(ctx, target)
        if tcfg.kind == "ssh":
            mgr = get_ssh_manager(ctx)
            if mgr is None:
                return f"[Error] SSH target '{target_name}' could not be initialized."
            return mgr.list_dir(target_name, path)
        if target_name != "local" or tcfg.kind != "local":
            return f"[Error] Unsupported target kind '{tcfg.kind}' for target '{target_name}'."
        resolved = sandbox.resolve_path(path)
        if not resolved.exists():
            return f"Error: path does not exist: {path}"
        if resolved.is_file():
            return f"{sandbox.rel_path(resolved)} ({resolved.stat().st_size} bytes)"
        entries = sorted(resolved.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        if not entries:
            return f"(empty directory: {sandbox.rel_path(resolved)})"
        lines: list[str] = []
        for entry in entries[:200]:
            if entry.name in {"__pycache__", ".git"}:
                continue
            if entry.is_dir():
                lines.append(f"{entry.name}/")
            else:
                lines.append(f"{entry.name}  ({entry.stat().st_size} bytes)")
        if len(entries) > 200:
            lines.append(f"... ({len(entries) - 200} more entries)")
        return "\n".join(lines)

    def read_file(file_path: str, offset: int = 0, limit: int = 250, target: str = "local") -> str:
        from .application.targets import get_ssh_manager, resolve_target

        target_name, tcfg = resolve_target(ctx, target)
        if tcfg.kind == "ssh":
            mgr = get_ssh_manager(ctx)
            if mgr is None:
                return f"[Error] SSH target '{target_name}' could not be initialized."
            return mgr.read_text_lines(target_name, file_path, offset=offset, limit=limit)
        if target_name != "local" or tcfg.kind != "local":
            return f"[Error] Unsupported target kind '{tcfg.kind}' for target '{target_name}'."
        resolved = sandbox.resolve_path(file_path)
        if not resolved.is_file():
            norm = file_path.strip().lstrip("/").replace("\\", "/")
            m = re.match(r"^(results/exp_[a-f0-9]+)/outputs/(.+)$", norm)
            if m:
                alt = sandbox.resolve_path(f"{m.group(1)}/{m.group(2)}")
                if alt.is_file():
                    resolved = alt
            if not resolved.is_file():
                hint = ""
                if norm.startswith("outputs/"):
                    rest = norm.removeprefix("outputs/")
                    results_root = sandbox.workspace / "results"
                    if results_root.is_dir():
                        matches = sorted(
                            sandbox.rel_path(p)
                            for p in results_root.glob(f"exp_*/{rest}")
                            if p.is_file()
                        )
                        if matches:
                            hint = f" (Hint: synchronized experiment outputs live at '{matches[-1]}' without the 'outputs/' prefix.)"
                return f"Error: file not found: {file_path}{hint}"
        raw = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(raw)
        start = max(0, int(offset))
        count = max(1, min(600, int(limit)))
        sliced = raw[start : start + count]
        body = "\n".join(f"{start + i + 1}: {line}" for i, line in enumerate(sliced))
        if len(body) > 28_000:
            body = body[:28_000] + "\n... (output truncated by byte cap)"
        header = f"[{sandbox.rel_path(resolved)}: lines {start + 1}-{start + len(sliced)} of {total}]"
        return f"{header}\n{body}"

    def write_file(file_path: str, content: str) -> str:
        target = sandbox.resolve_path(file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        rel = sandbox.rel_path(target)
        note_id = ctx.observe_file(rel, content) if ctx.observe_file else None
        return f"Wrote {len(content)} chars ({len(content.splitlines())} lines) to {rel}" + (f"; archived note {note_id}" if note_id else "")

    def edit_file(
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        target = sandbox.resolve_path(file_path)
        if not target.is_file():
            return f"Error: file not found: {file_path}"
        text = target.read_text(encoding="utf-8", errors="replace")
        src, old, new = text, old_string, new_string
        count = src.count(old)
        eol = None
        if count == 0 and old_string:
            norm_text = text.replace("\r\n", "\n")
            norm_old = old_string.replace("\r\n", "\n")
            norm_count = norm_text.count(norm_old)
            if norm_count > 0:
                src, old, new, count = norm_text, norm_old, new_string.replace("\r\n", "\n"), norm_count
                eol = "\r\n" if "\r\n" in text else "\n"
        if count == 0:
            return f"Error: old_string not found in {file_path}.{_closest_section_hint(text, old_string)}"
        if count > 1 and not replace_all:
            positions = _match_line_numbers(src, old)
            return (
                f"Error: old_string matched {count} times in {file_path} (lines {positions}). "
                "Provide more context or pass replace_all=true."
            )
        first_idx = src.find(old) if old else 0
        updated = src.replace(old, new) if replace_all else src.replace(old, new, 1)
        if eol == "\r\n":
            updated = updated.replace("\n", "\r\n")
            target.write_bytes(updated.encode("utf-8"))
        else:
            target.write_text(updated, encoding="utf-8")
        note_id = ctx.observe_file(sandbox.rel_path(target), updated) if ctx.observe_file else None
        out_lines = updated.splitlines()
        line_idx = updated[:max(0, first_idx)].count("\n")
        lo = max(0, line_idx - 3)
        hi = min(len(out_lines), line_idx + 4)
        snippet = "\n".join(f"{k + 1}: {out_lines[k]}" for k in range(lo, hi))
        return (
            f"Updated {sandbox.rel_path(target)} ({count if replace_all else 1} replacement(s))."
            + (f" Archived note {note_id}" if note_id else "")
            + (f"\nSnippet:\n{snippet}" if snippet else "")
        )

    def execute(
        command: str,
        purpose: str | None = None,
        experiment_ids: list[str] | None = None,
        target: str | None = None,
        env_name: str | None = None,
    ) -> str:
        from .application.targets import get_ssh_manager, resolve_target
        from .sandbox import validate_command
        from .system.storage.environments import apply_env_vars, resolve_env_paths

        err = validate_command(command, dangerous=sandbox.dangerous)
        if err:
            return err
        target_name, tcfg = resolve_target(ctx, target)
        rs = getattr(ctx, "research_system", None)
        env_store = getattr(rs, "environments", None) if rs is not None else None
        raw_env_name = str(env_name or "").strip()
        if env_store is not None:
            try:
                env_spec = env_store.resolve(env_name, target=target_name)
            except ValueError as exc:
                return f"[Error] {exc}"
        elif raw_env_name and raw_env_name.lower() not in {"none", "system", "default_system"}:
            return f"[Error] Unknown environment: {env_name!r}. Environment registry is unavailable."
        else:
            env_spec = None

        mod_reg = getattr(ctx, "module_registry", None)
        has_proc_mod = mod_reg is not None and mod_reg.has_capability("process.execute")
        provider_id = mod_reg.provider("process.execute") if has_proc_mod else ""
        if has_proc_mod and (target_name != "local" or not str(provider_id).endswith("ssh_remote")):
            exec_kwargs = {"command": command, "target": target_name}
            if env_spec is not None:
                exec_kwargs["environment"] = env_spec
            res = mod_reg.service("process.execute").execute(**exec_kwargs)
            if isinstance(res, dict):
                return str(res.get("output") or res.get("stdout") or "")
            return str(res)
        if target_name == "local" and tcfg.kind == "local":
            try:
                resolved_local = resolve_env_paths(env_spec, str(sandbox.workspace), posix=False)
            except ValueError as exc:
                return f"[Error] {exc}"
            extra_env = apply_env_vars(sandbox.env, resolved_local) if resolved_local is not None else None
            act = str((resolved_local or {}).get("activate_script") or "")
            _rc, output = sandbox.execute(command, extra_env=extra_env, activate_script=act)
            return output
        if tcfg.kind == "ssh":
            mgr = get_ssh_manager(ctx)
            if mgr is None:
                return f"[Error] SSH target '{target_name}' could not be initialized."
            _rc, output = mgr.execute(target_name, command, environment=env_spec)
            return output
        return f"[Error] Unsupported target kind '{tcfg.kind}' for target '{target_name}'."

    def run_in_background(command: str, name: str | None = None) -> str:
        _pid, msg = bg.launch(command, name=name)
        return msg

    def check_process(process_id: str) -> str:
        return bg.check(process_id)

    def stop_process(process_id: str) -> str:
        return bg.stop(process_id)

    def list_processes() -> str:
        rows = bg.list_all()
        if not rows:
            return "No background processes launched in this run."
        return "\n".join(
            f"- {r['process_id']} ({r['name']}): {r['status']} [{r['elapsed_s']}s] log={r['log']}"
            for r in rows
        )

    def write_todos(todos: list[dict[str, Any]]) -> str:
        cleaned: list[dict[str, str]] = []
        for idx, item in enumerate(todos, start=1):
            if not isinstance(item, dict):
                continue
            cleaned.append(
                {
                    "id": str(item.get("id") or idx),
                    "content": str(item.get("content") or ""),
                    "status": str(item.get("status") or "pending"),
                }
            )
        state.todos = cleaned
        summary = "\n".join(f"- [{t['status']}] ({t['id']}) {t['content']}" for t in cleaned)
        return f"Updated {len(cleaned)} todo(s):\n{summary}" if summary else "Cleared todo list."

    def think(reflection: str) -> str:
        return "Reflection recorded."

    tools = [
        ToolDef(
            name="ls",
            description="List files and subdirectories inside the local workspace (target='local') or a remote target workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')."},
                    "target": {"type": "string", "description": "Optional target name: 'local' (default) or an SSH target name (e.g. 'gpu1')."},
                },
            },
            handler=ls,
        ),
        ToolDef(
            name="read_file",
            description="Read a text file in the local workspace (target='local') or a remote target workspace with line numbers and optional pagination.",
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Workspace-relative file path."},
                    "offset": {"type": "integer", "description": "0-based start line (default 0)."},
                    "limit": {"type": "integer", "description": "Max lines to read (default 250)."},
                    "target": {"type": "string", "description": "Optional target name: 'local' (default) or an SSH target name (e.g. 'gpu1')."},
                },
                "required": ["file_path"],
            },
            handler=read_file,
        ),
        ToolDef(
            name="write_file",
            description="Create or overwrite a file in the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Workspace-relative file path."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["file_path", "content"],
            },
            handler=write_file,
        ),
        ToolDef(
            name="edit_file",
            description="Edit an existing file in the workspace using exact string replacement.",
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Workspace-relative file path."},
                    "old_string": {"type": "string", "description": "Exact existing text to replace."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
            handler=edit_file,
        ),
        ToolDef(
            name="execute",
            description=(
                "Run a shell command in the local workspace root (target='local') or remote target scratch directory "
                "(target=<name>) with no forced execution timeout. When harness is enabled, declare "
                "purpose=environment/setup/test/debug/analysis."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "purpose": {"type": "string", "enum": ["environment", "setup", "test", "debug", "analysis", "experiment"]},
                    "experiment_ids": {"type": "array", "items": {"type": "string"}, "description": "Completed ledger experiments used by analysis."},
                    "target": {"type": "string", "description": "Optional execution target name (default: configured default_target, e.g. 'local' or an SSH target name)."},
                    "env_name": {"type": "string", "description": "Optional registered environment name (from register_environment). Uses target's default registered environment when omitted; pass 'none' or 'system' to use the bare system environment."},
                },
                "required": ["command"],
            },
            handler=execute,
        ),
        ToolDef(
            name="run_in_background",
            description="Start a long-running experiment in the background and return a process_id immediately.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run detached."},
                    "name": {"type": "string", "description": "Optional short label for this run."},
                },
                "required": ["command"],
            },
            handler=run_in_background,
        ),
        ToolDef(
            name="check_process",
            description="Check status and recent log output of a background process.",
            parameters={
                "type": "object",
                "properties": {
                    "process_id": {"type": "string", "description": "ID returned by run_in_background."},
                },
                "required": ["process_id"],
            },
            handler=check_process,
        ),
        ToolDef(
            name="stop_process",
            description="Terminate a running background process started via run_in_background.",
            parameters={
                "type": "object",
                "properties": {
                    "process_id": {"type": "string", "description": "ID returned by run_in_background."},
                },
                "required": ["process_id"],
            },
            handler=stop_process,
        ),
        ToolDef(
            name="list_processes",
            description="List all background processes launched in this run and their current status.",
            parameters={"type": "object", "properties": {}},
            handler=list_processes,
        ),
        ToolDef(
            name="write_todos",
            description="Maintain a structured list of research stages and their status (pending/in_progress/completed).",
            parameters={
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "content": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                },
                            },
                            "required": ["content", "status"],
                        },
                    }
                },
                "required": ["todos"],
            },
            handler=write_todos,
        ),
        ToolDef(
            name="think",
            description="Record brief private reasoning before major hypotheses, experimental pivots, or sanity checks.",
            parameters={
                "type": "object",
                "properties": {
                    "reflection": {"type": "string", "description": "Concise reasoning checkpoint."},
                },
                "required": ["reflection"],
            },
            handler=think,
        ),
    ]
    if ctx.research_system is not None:
        tools = [t for t in tools if t.name != "run_in_background"]
        next(t for t in tools if t.name == "execute").parameters["required"].append("purpose")
    return tools

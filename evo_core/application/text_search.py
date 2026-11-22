"""Bounded literal search over workspace files and immutable text artifacts."""

import os
import re


_SKIP_DIRS = {".git", ".research_modules", ".runtime", ".evo_run", "__pycache__", ".venv", "venv", "node_modules"}
_MAX_FILES = 500
_MAX_SCAN_BYTES = 40_000_000


def _matches(text, pattern, reference):
    offset = 0
    for line_number, line in enumerate(text.splitlines(keepends=True), 1):
        for match in pattern.finditer(line):
            start = max(0, match.start() - 80)
            end = min(len(line), match.end() + 90)
            yield {
                "reference": reference, "line": line_number, "column": match.start() + 1,
                "match_offset": offset + match.start(), "read_offset": offset + start,
                "preview": line[start:end].rstrip(),
            }
        offset += len(line)


def search_text(ctx, query, path=".", reference="", limit=12, case_sensitive=False, target="local"):
    if not query.strip() or len(query) > 180 or "\n" in query or "\r" in query:
        raise ValueError("Supply a nonempty literal search term of at most 180 characters on one line")
    limit = max(1, min(25, limit))
    if not reference:
        from .targets import get_ssh_manager, resolve_target

        target_name, tcfg = resolve_target(ctx, target)
        if tcfg.kind == "ssh":
            mgr = get_ssh_manager(ctx)
            if mgr is None:
                raise RuntimeError(f"SSH target '{target_name}' could not be initialized.")
            return mgr.search_text(
                target_name,
                query,
                path=path,
                limit=limit,
                case_sensitive=case_sensitive,
            )
    pattern = re.compile(re.escape(query), 0 if case_sensitive else re.IGNORECASE)

    def sources():
        if reference.startswith("artifact:"):
            data = ctx.research_system.artifacts.read(reference.removeprefix("artifact:"))
            yield reference, data
            return
        if reference and not reference.startswith("workspace:"):
            raise ValueError("Use a workspace: or artifact: reference. Use read_paper with focus_query for papers.")
        selected = ctx.sandbox.resolve_path(reference.removeprefix("workspace:") if reference else path)
        if not selected.exists():
            raise FileNotFoundError(selected)
        if selected.is_file():
            paths = (selected,)
        else:
            def files():
                for root, directories, names in os.walk(selected, followlinks=False):
                    directories[:] = sorted(d for d in directories if d not in _SKIP_DIRS and not d.startswith("."))
                    current = selected.__class__(root)
                    for name in sorted(names):
                        yield current / name
            paths = files()
        for candidate in paths:
            rel = candidate.relative_to(ctx.workspace)
            if (not candidate.resolve().is_relative_to(ctx.workspace) or candidate.is_symlink()
                    or any(part in _SKIP_DIRS for part in rel.parts)
                    or candidate.name.startswith(".env") or candidate.suffix in {".key", ".pem", ".pfx"}):
                continue
            try:
                if candidate.stat().st_size <= (40_000_000 if selected.is_file() else 2_000_000):
                    yield "workspace:" + rel.as_posix(), candidate.read_bytes()
            except OSError:
                continue

    results = []
    scanned = 0
    scanned_bytes = 0
    pinned = {}
    for source, data in sources():
        if scanned >= _MAX_FILES or scanned_bytes + len(data) > _MAX_SCAN_BYTES:
            return {"matches": results, "truncated": True, "scan_limit_reached": True,
                    "files_scanned": scanned}
        scanned += 1
        scanned_bytes += len(data)
        if b"\x00" in data:
            continue
        for match in _matches(data.decode("utf-8", errors="replace"), pattern, source):
            if len(results) == limit:
                return {"matches": results, "truncated": True, "files_scanned": scanned}
            if source.startswith("workspace:"):
                match["workspace_reference"] = source
                if source not in pinned:
                    pinned[source] = ctx.research_system.artifacts.put(data)
                match["reference"] = "artifact:" + pinned[source]
            results.append(match)
    return {"matches": results, "truncated": False, "files_scanned": scanned}

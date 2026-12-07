"""Externalized prompt loader and system prompt assembly.

Prompts live as plain Markdown files under ``prompts/`` (or a user-specified
``prompts_dir`` in config), never hardcoded in Python source.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def resolve_prompt_path(name: str, *, prompts_dir: str | Path | None = None) -> Path:
    """Resolve *name* (e.g. 'single_agent' or 'single_agent.md') across search roots."""
    filename = name if name.endswith(".md") else f"{name}.md"
    candidates: list[Path] = []
    if prompts_dir:
        base = Path(prompts_dir).expanduser()
        candidates.append(base / filename if base.is_absolute() else Path.cwd() / base / filename)
        if not base.is_absolute():
            candidates.append(Path(__file__).resolve().parents[1] / base / filename)
    candidates.append(Path.cwd() / "prompts" / filename)
    candidates.append(DEFAULT_PROMPTS_DIR / filename)
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Prompt file '{filename}' not found. Searched: {searched}")


def load_prompt(name: str, *, prompts_dir: str | Path | None = None) -> str:
    """Load an external prompt file as UTF-8 text."""
    return resolve_prompt_path(name, prompts_dir=prompts_dir).read_text(encoding="utf-8").strip()


CORE_SYSTEM_PROMPT = load_prompt("core_system")


def assemble_system_prompt(
    plugin_sections: list[str],
    rubric: str | None = None,
    *,
    prompts_dir: str | Path | None = None,
) -> str:
    """Combine the external core prompt with sections from enabled plugins."""
    parts = [load_prompt("core_system", prompts_dir=prompts_dir)]
    for section in plugin_sections:
        cleaned = section.strip()
        if cleaned:
            parts.append(cleaned)
    if rubric and rubric.strip():
        parts.append(f"# Research and Delivery Requirements\n{rubric.strip()}")
    return "\n\n".join(parts)

"""Externalized prompt catalog service and system prompt assembly."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


class PromptCatalog:
    """Injectable strongly-typed service loading external Markdown prompt templates."""

    def __init__(self, prompts_dir: str | Path | None = None) -> None:
        self._prompts_dir = Path(prompts_dir).expanduser() if prompts_dir else None

    def resolve_path(self, name: str) -> Path:
        filename = name if name.endswith(".md") else f"{name}.md"
        candidates: list[Path] = []
        if self._prompts_dir is not None:
            if self._prompts_dir.is_absolute():
                candidates.append(self._prompts_dir / filename)
            else:
                candidates.append(Path.cwd() / self._prompts_dir / filename)
                candidates.append(Path(__file__).resolve().parents[1] / self._prompts_dir / filename)
        candidates.append(Path.cwd() / "prompts" / filename)
        candidates.append(DEFAULT_PROMPTS_DIR / filename)
        for cand in candidates:
            if cand.is_file():
                return cand
        searched = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"Prompt file '{filename}' not found. Searched: {searched}")

    def load(self, name: str) -> str:
        return self.resolve_path(name).read_text(encoding="utf-8").strip()

    def assemble_system_prompt(
        self,
        plugin_sections: Sequence[str] = (),
        *,
        rubric: str | None = None,
        base_prompt_name: str = "core_system",
    ) -> str:
        parts = [self.load(base_prompt_name)]
        for section in plugin_sections:
            cleaned = section.strip()
            if cleaned:
                parts.append(cleaned)
        if rubric and rubric.strip():
            parts.append(f"# Research and Delivery Requirements\n{rubric.strip()}")
        return "\n\n".join(parts)


def resolve_prompt_path(name: str, *, prompts_dir: str | Path | None = None) -> Path:
    return PromptCatalog(prompts_dir).resolve_path(name)


def load_prompt(name: str, *, prompts_dir: str | Path | None = None) -> str:
    return PromptCatalog(prompts_dir).load(name)


def assemble_system_prompt(
    plugin_sections: Sequence[str],
    rubric: str | None = None,
    *,
    prompts_dir: str | Path | None = None,
) -> str:
    return PromptCatalog(prompts_dir).assemble_system_prompt(plugin_sections, rubric=rubric)

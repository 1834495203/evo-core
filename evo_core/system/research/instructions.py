"""Storage/tool instructions, loaded from external prompt files."""

from __future__ import annotations

from ...prompts import load_prompt

HARNESS_INSTRUCTIONS = load_prompt("harness_instructions")

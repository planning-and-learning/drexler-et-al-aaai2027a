"""Prompt assembly and sketch extraction for agent nodes.

Shared prompt docs live under ``flow/docs`` so prompt resources stay with the
flow graph instead of the runtime harness.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import cast
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

DOCS_DIR = Path(__file__).resolve().parents[2] / "flow" / "docs"
_TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
_JINJA = Environment(
    loader=FileSystemLoader(str(_TEMPLATES)),
    autoescape=False,
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_template(name: str, **ctx: object) -> str:
    return _JINJA.get_template(name).render(**ctx)


def read_doc(name: str) -> str:
    return (DOCS_DIR / name).read_text(encoding="utf-8")


def _rules() -> str:
    return (DOCS_DIR / "RULES.md").read_text(encoding="utf-8")


def _phase_md(phase: str) -> str:
    """Phase task text. The GAN flow drives agents via workspace sessions (not
    assemble_prompt); this remains for the single-call path / tests."""
    p = DOCS_DIR / f"{phase}.md"
    return p.read_text(encoding="utf-8") if p.exists() else f"(phase: {phase})"


def agentic_rules() -> str:
    """Scope guardrail injected into the agentic prompt (training-tasks only)."""
    return (DOCS_DIR / "SCOPE.md").read_text(encoding="utf-8")


def hard_rules() -> str:
    """The shared Hard Rules (RULES.md), for self-contained prompts (e.g. the codex workspace task)."""
    return _rules()


def render_context(context: dict[str, object]) -> str:
    """Render injected artifacts, each under a labelled header.

    Values that look like code/JSON are fenced; the optional ``__fence__`` key
    maps artifact names to a fence language (e.g. ``{"domain.pddl": "lisp"}``).
    """
    fence_value = context.get("__fence__")
    fences: dict[str, str] = {}
    if isinstance(fence_value, Mapping):
        fence_map = cast(Mapping[object, object], fence_value)
        for key, value in fence_map.items():
            fences[str(key)] = str(value)
    parts: list[str] = []
    for name, value in context.items():
        if name == "__fence__":
            continue
        lang = fences.get(name, "")
        text = value if isinstance(value, str) else _to_text(value)
        parts.append(f"## {name}\n\n```{lang}\n{text}\n```")
    return "\n\n".join(parts)


def _to_text(value: object) -> str:
    import json

    try:
        return json.dumps(value, indent=2, sort_keys=True)
    except TypeError:
        return str(value)


def assemble_prompt(phase: str, context: dict[str, object], output_contract: str) -> str:
    return "\n\n".join(
        [
            "# Hard Rules (apply to every step)",
            _rules(),
            "# Phase Task",
            _phase_md(phase),
            "# Injected Artifacts",
            render_context(context),
            "# Output Contract",
            output_contract,
        ]
    )


_SKETCH_FENCE = re.compile(r"```(?:policy|sketch|lisp|scheme)?\s*(\(:sketch.*?)\s*```", re.DOTALL)


def extract_sketch(text: str) -> str | None:
    """Pull a ``(:sketch ...)`` body from an agent response.

    Uses the LAST match, not the first: some backends (e.g. ``codex exec``) echo
    the full prompt — which contains syntax examples — before the model's answer,
    so the real answer is always last. Tries fenced blocks first, then balanced
    top-level S-expressions.
    """
    matches = _SKETCH_FENCE.findall(text)
    if matches:
        return matches[-1].strip()
    best = None
    idx = text.rfind("(:sketch")
    while idx != -1:
        depth = 0
        for i in range(idx, len(text)):
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[idx : i + 1].strip()
        # unbalanced from this idx; try an earlier one
        idx = text.rfind("(:sketch", 0, idx)
    return best


def extract_action(text: str) -> str:
    """Return the agentic action ``TRY`` or ``COMMIT`` from a reply.

    Uses the LAST ``ACTION:`` line (codex echoes the prompt, so the model's own
    answer is last). Defaults to ``COMMIT`` when absent, so a reply that just emits
    a sketch terminates the loop safely.
    """
    matches = re.findall(r"(?im)^\s*ACTION:\s*(TRY|COMMIT)\b", text)
    return matches[-1].upper() if matches else "COMMIT"


_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str) -> str | None:
    matches = _JSON_FENCE.findall(text)
    if matches:
        return matches[-1].strip()
    # Fallback: first balanced top-level object.
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1].strip()
    return None

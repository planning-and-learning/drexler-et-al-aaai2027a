"""Build a stable, training-only workspace for one agent (generator OR adversary).
Each agent gets ONE stable live workspace reused across the whole run
(``output/<side>/workspace/``). The generator workspace holds the policy it
authors (``policy.txt``); the adversary workspace holds the policy-under-test
(``policy.txt``, refreshed each round) plus its OWN problems. Authoritative
artifacts are copied into node-local output directories.

The LLM-facing contract is text-only: agents return policies or
benchmark configuration JSON. The orchestrator owns every MCP call and commits
all generated tasks. Workspace scripts remain as local diagnostic helpers, but
prompts do not ask agents to execute them.

The workspace scripts (``*.sh``) are rendered from Jinja templates in ``templates/``
(one ``<name>.sh.j2`` each) so the shell lives in real, shellcheck-able files instead
of hard-coded Python strings.
"""

from __future__ import annotations

import shutil
import stat
from pathlib import Path
from collections.abc import Mapping

from jinja2 import Environment, FileSystemLoader

from .shared import copy_problem_preserving_conflicts

WORKSPACE_UNSOLVABILITY_CLASSIFIER = "unsolvability_classifier.txt"

# Workspace scripts live as Jinja templates in ``templates/`` (real, shellcheck-able
# .sh.j2 files) instead of hard-coded Python strings. ``{{ }}`` (vars) and ``{% %}``
# (blocks) don't collide with bash's ``${...}``/``$(...)``. The one collision is bash's
# ``${#var}`` (string length) vs Jinja's default ``{#`` COMMENT delimiter, so we move the
# comment delimiter out of the way (we don't use Jinja comments). ``keep_trailing_newline``
# preserves the final newline so rendered scripts match byte-for-byte.
_TEMPLATES = Path(__file__).resolve().parent / "templates"
_JINJA = Environment(
    loader=FileSystemLoader(str(_TEMPLATES)),
    keep_trailing_newline=True,
    autoescape=False,
    comment_start_string="{#@",
    comment_end_string="@#}",
)


def _render(name: str, ctx: Mapping[str, object]) -> str:
    return _JINJA.get_template(name).render(**ctx)


def _write_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

def _copy_deadend_classifier(ws: Path, classifier_file: str | None) -> str | None:
    if not classifier_file:
        return None
    src = Path(classifier_file)
    if not src.exists():
        raise FileNotFoundError(f"unsolvability classifier file does not exist: {src}")
    dst = ws / WORKSPACE_UNSOLVABILITY_CLASSIFIER
    shutil.copyfile(src, dst)
    return WORKSPACE_UNSOLVABILITY_CLASSIFIER


def _sync_problems(ws: Path, problem_dir: Path | None, problem_names: list[str]) -> None:
    probs = ws / "problems"
    probs.mkdir(parents=True, exist_ok=True)
    if problem_dir is None:
        return
    for name in problem_names:
        src = Path(problem_dir) / name
        copy_problem_preserving_conflicts(src, probs, name)


def refresh_workspace(
    ws: Path, *, current_sketch: str, problem_dir: Path | None, problem_names: list[str],
) -> None:
    """Resumed turn: rewrite ``policy.txt`` and ADD committed problems.

    The pool is append-only so prior adversary attacks remain available for
    inspection across the resumed session.
    """
    sketch = current_sketch if current_sketch.endswith("\n") else current_sketch + "\n"
    (ws / "policy.txt").write_text(sketch, encoding="utf-8")
    _sync_problems(ws, problem_dir, problem_names)


def build_workspace(
    *,
    side: str,
    output_dir: Path,
    python: str,
    domain_pddl: Path,
    problem_dir: Path | None,
    problem_names: list[str],
    current_sketch: str,
    domain_name: str,
    trial_state_budget: int,
    validation_num_rollouts: int = 1,
    solution_witness: bool = False,
    witness_trace: bool = False,
    plan_trace: bool = False,
    successors: bool = False,
    execute_max_time_s: float = 60.0,
    prove_max_time_s: float = 60.0,
    plan_state_budget: int = 1_000_000,
    plan_max_time: float = 60.0,
    unsolvability_classifier_file: str | None = None,
) -> Path:
    """Create (or refresh) ``output_dir/<side>/workspace/`` and return it.

    ``side`` is ``"generator"`` or ``"adversary"``. Both get diagnostic ``check.sh``,
    ``plan.sh``, ``execute.sh``, and ``prove.sh`` helpers mirroring the orchestrator
    gates. The adversary also gets ``benchmark.sh`` for manual debugging, not as
    an LLM prompt obligation. On a resumed turn, live artifacts are refreshed and
    scripts are regenerated."""
    is_gen = side == "generator"
    ws = (output_dir / side / "workspace").resolve()
    (ws / "problems").mkdir(parents=True, exist_ok=True)

    sketch = current_sketch if current_sketch.endswith("\n") else current_sketch + "\n"
    (ws / "policy.txt").write_text(sketch, encoding="utf-8")
    (ws / "domain.pddl").write_text(Path(domain_pddl).read_text(encoding="utf-8"), encoding="utf-8")
    _sync_problems(ws, problem_dir, problem_names)
    workspace_classifier_file = _copy_deadend_classifier(ws, unsolvability_classifier_file)

    ctx = {
        "python": python,
        "pytyr_invoke": "pytyr-mcp-invoke",
        "pytyr_role": "planning",
        "domain_name": domain_name,
        "trial_state_budget": trial_state_budget,
        "validation_num_rollouts": validation_num_rollouts,
        "solution_witness": solution_witness,
        "witness_trace": witness_trace,
        "plan_trace": plan_trace,
        "successors": successors,
        "execute_max_time_s": f"{execute_max_time_s:.0f}",
        "prove_max_time_s": f"{prove_max_time_s:.0f}",
        "plan_state_budget": plan_state_budget,
        "plan_max_time": f"{plan_max_time:.0f}",
        "unsolvability_classifier_file": workspace_classifier_file,
        "is_gen": is_gen,
    }
    # Diagnostic helper scripts only; orchestration calls typed validation/planning APIs directly.
    _write_exec(ws / "check.sh", _render("check.sh.j2", ctx))
    _write_exec(ws / "prove.sh", _render("prove.sh.j2", ctx))
    _write_exec(ws / "execute.sh", _render("execute.sh.j2", ctx))
    _write_exec(ws / "plan.sh", _render("plan.sh.j2", ctx))
    if not is_gen:
        _write_exec(ws / "benchmark.sh", _render("benchmark.sh.j2", ctx))
    return ws

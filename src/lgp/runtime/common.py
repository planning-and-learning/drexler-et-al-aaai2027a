"""General text, trace, and transcript helpers shared by the flow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias, cast
from pyrunir_mcp.enums import DumpFormat, RunItemCategory, RunStatus
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lgp.keys import Keys

from .artifact_paths import (
    dictionary_files,
    relative_artifact,
    run_dir_for,
    safe_artifact_path,
    with_format,
)
from .harness.agent import AgentResult
from .shared import write_transcript

SKETCH_SYNTAX_SEMANTICS = (Path(__file__).resolve().parents[3] / "docs" / "policy-syntax-semantics.tex").read_text(encoding="utf-8")
FEATURE_SYNTAX_SEMANTICS = (Path(__file__).resolve().parents[3] / "docs" / "feature-syntax-semantics.tex").read_text(encoding="utf-8")


def read_text(path: Path, limit: int | None = None) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return f"<missing: {path}>"
    if limit is not None and len(text) > limit:
        return text[:limit] + "\n... <truncated>"
    return text


def domain_pddl_text(shared: dict[str, Any]) -> str:
    return read_text(shared["paths"].domain_pddl)


def generator_text(shared: dict[str, Any]) -> str:
    return read_text(shared["paths"].generator_py)


def dl_docs_text(shared: dict[str, Any]) -> str:
    return read_text(shared["paths"].dl_docs)


def solvable_problem_dir(rec: dict[str, Any]) -> Path:
    """Directory of problems to prove/execute for a batch.

    Prefer an explicit sibling/child ``solvable`` directory when present. This
    keeps validation tied to the solvability-filtered pool even if the generated
    batch also preserves the unfiltered ``problems`` directory for debugging.
    """
    batch_dir = Path(rec[Keys.DIR])
    explicit = batch_dir.parent / "solvable"
    if explicit.is_dir():
        return explicit
    child = batch_dir / "solvable"
    if child.is_dir():
        return child
    if not rec.get(Keys.UNSOLVABLE):
        return batch_dir
    filtered = batch_dir.parent / f"{batch_dir.name}__solvable"
    filtered.mkdir(exist_ok=True)
    for name in rec[Keys.SOLVABLE]:
        source_text = (batch_dir / name).read_text(encoding="utf-8")
        target = filtered / name
        try:
            with target.open("x", encoding="utf-8") as fh:
                fh.write(source_text)
        except FileExistsError:
            if target.read_text(encoding="utf-8") != source_text:
                raise
    return filtered



_CATEGORY_HINT: dict[str, str] = {
    RunItemCategory.OPEN_STATE: "reachable state where the policy specifies no progress",
    RunItemCategory.DEADEND: "reachable state classified as a dead-end",
    RunItemCategory.CYCLE: "policy permits a cycle (no well-founded progress)",
}

_ArtifactItem: TypeAlias = dict[str, object]


def _trace_head(
    trace: _ArtifactItem,
    *,
    include_hint: bool,
    include_solution_witness: bool,
) -> str:
    category = trace.get(Keys.FAILURE_CATEGORY) or trace.get(RunirKeys.CATEGORY)
    identifier = trace.get(RunirKeys.ID) or "counterexample"
    head = f"- {identifier}"
    if category is not None:
        head += f" category={category}"
    if include_hint:
        hint = "successful reference; preserve this working behavior"
        if trace.get(RunirKeys.KIND) != RunStatus.SUCCESS:
            hint = (
                _CATEGORY_HINT.get(str(category), "")
                if include_solution_witness and category is not None
                else ""
            )
        if hint:
            head += f" ({hint})"
    task = trace.get(TyrKeys.TASK) or trace.get(Keys.PROBLEM_FILE)
    if task:
        head += f" task={task}"
    status = trace.get(RunirKeys.STATUS)
    if status:
        head += f" status={status}"
    return head


def format_prove_traces(
    result: object,
    max_evidence_per_task: int | None = 1,
    include_cycle: bool = True,
    output_format: str = DumpFormat.PSV,
    include_solution_witness: bool = True,
    include_witness_trace: bool = True,
    include_successors: bool = True,
    include_plan_trace: bool = True,
) -> str:
    """Compact text of MCP-owned counterexample artifacts for an agent.

    Items are grouped by their per-task run directory; each group lists that directory's
    run-global dictionary files once, then each witness's counterexample/witness-trace/successor/plan-trace/facts files
    as paths relative to the directory (pointing at the ``output_format`` rendering — ``psv`` by
    default; ``md``/``json`` are also on disk). The ``fK``/``rK``/``aK``/``pK`` aliases inside the
    witness files resolve against the listed dictionaries. ``max_evidence_per_task`` caps each
    task independently, prioritizing regular counterexamples before successful reference traces;
    one cycle per task is extra and does not consume that capacity. Pass
    ``max_evidence_per_task=None`` to disable this cap.
    The four ``include_*`` switches mirror which optional evidence was produced upstream
    and prevent disabled evidence from entering the agent-facing path list.
    """
    if result is None or not isinstance(result, dict):
        return "(no counterexamples)"
    result_map = cast(dict[object, object], result)
    items = result_map.get(Keys.ITEMS)
    successes = result_map.get(RunirKeys.SUCCESSES)
    all_traces: list[_ArtifactItem] = [cast(_ArtifactItem, t) for t in cast(list[object], items) if isinstance(t, dict)] if isinstance(items, list) else []
    success_traces: list[_ArtifactItem] = [cast(_ArtifactItem, t) for t in cast(list[object], successes) if isinstance(t, dict)] if isinstance(successes, list) else []
    if not include_witness_trace:
        success_traces = []
    if not all_traces and not success_traces:
        return "(no counterexamples)"
    counterexamples = [
        trace
        for trace in all_traces
        if include_cycle
        or (trace.get(Keys.FAILURE_CATEGORY) or trace.get(RunirKeys.CATEGORY))
        != RunItemCategory.CYCLE
    ]
    traces: list[_ArtifactItem]
    if max_evidence_per_task is None:
        traces = counterexamples + success_traces
    else:
        cycles = [
            trace
            for trace in counterexamples
            if (trace.get(Keys.FAILURE_CATEGORY) or trace.get(RunirKeys.CATEGORY))
            == RunItemCategory.CYCLE
        ]
        regular = [trace for trace in counterexamples if trace not in cycles]
        traces = list(cycles)
        counts: dict[str, int] = {}
        for trace in regular + success_traces:
            task = str(trace.get(TyrKeys.TASK) or trace.get(Keys.PROBLEM_FILE) or "(unknown)")
            if counts.get(task, 0) >= max_evidence_per_task:
                continue
            traces.append(trace)
            counts[task] = counts.get(task, 0) + 1

    artifacts_value = result_map.get(RunirKeys.ARTIFACTS)
    artifacts: _ArtifactItem = cast(_ArtifactItem, artifacts_value) if isinstance(artifacts_value, dict) else {}
    artifact_root_value = result_map.get(RunirKeys.OUTPUT_DIR) or artifacts.get(RunirKeys.OUTPUT_DIR)
    artifact_root = Path(str(artifact_root_value)).resolve().as_posix() if artifact_root_value else None

    groups: dict[str, list[_ArtifactItem]] = {}
    order: list[str] = []
    unresolved: list[_ArtifactItem] = []
    path_keys: list[str] = []
    if include_solution_witness:
        path_keys.extend((Keys.PATH, RunirKeys.WITNESS_PATH))
    if include_witness_trace:
        path_keys.append(RunirKeys.WITNESS_TRACE_PATH)
    if include_successors:
        path_keys.append(RunirKeys.SUCCESSORS_PATH)
    if include_plan_trace:
        path_keys.append(RunirKeys.PLAN_TRACE_PATH)
    for trace in traces:
        path_source = next((trace.get(key) for key in path_keys if trace.get(key)), None)
        path = with_format(safe_artifact_path(path_source, artifact_root), output_format)
        run_dir = run_dir_for(path)
        if run_dir is None:
            unresolved.append(trace)
            continue
        if run_dir not in groups:
            groups[run_dir] = []
            order.append(run_dir)
        groups[run_dir].append(trace)

    chunks: list[str] = []
    if artifact_root and order:
        chunks.append(f"artifact_root={artifact_root}")
        artifact_locations = (
            "Each failure lives in a per-task run directory under `failures/<id>/`."
        )
        if include_witness_trace:
            artifact_locations += (
                " Successful reference witness traces live under `successes/<id>/`."
            )
        chunks.append(
            artifact_locations
            + f" The run-global dictionary files are under `dicts/` (features/rules/actions/atoms) and "
            f"the fK/rK/aK/pK aliases in the .{output_format} files resolve against them. "
            "Static atoms are listed in `dicts/atoms.*`; per-state `[facts]` rows list only "
            "fluent/derived pK aliases. Paths "
            "below are relative to each `dir=`."
        )
    for run_dir in order:
        chunks.append(f"## dir={run_dir}")
        dictionaries = dictionary_files(run_dir, output_format)
        if dictionaries:
            chunks.append("dictionaries: " + " ".join(dictionaries))
        if (Path(run_dir) / f"summary.{output_format}").is_file():
            chunks.append(f"summary: summary.{output_format}")
        for trace in groups[run_dir]:
            chunks.append(
                _trace_head(
                    trace,
                    include_hint=True,
                    include_solution_witness=include_solution_witness,
                )
            )
            rels: list[str] = []
            seen_rels: set[str] = set()
            for key in (Keys.PATH, RunirKeys.WITNESS_PATH, RunirKeys.WITNESS_TRACE_PATH, RunirKeys.SUCCESSORS_PATH, RunirKeys.PLAN_TRACE_PATH, Keys.FACTS_PATH):
                if key in (Keys.PATH, RunirKeys.WITNESS_PATH, Keys.FACTS_PATH) and not include_solution_witness:
                    continue
                if key == RunirKeys.WITNESS_TRACE_PATH and not include_witness_trace:
                    continue
                if key == RunirKeys.SUCCESSORS_PATH and not include_successors:
                    continue
                if key == RunirKeys.PLAN_TRACE_PATH and not include_plan_trace:
                    continue
                rel = relative_artifact(trace.get(key), run_dir, artifact_root, output_format)
                if rel and rel not in seen_rels:
                    rels.append(rel)
                    seen_rels.add(rel)
            dirs = {rel.rsplit("/", 1)[0] for rel in rels if "/" in rel}
            if rels and len(dirs) == 1 and all("/" in rel for rel in rels):
                # A failure's artifacts share one `failures/<id>/` dir — name it once, then the files
                # (`witness`/`witness_trace`/`successors`/`plan_trace` are self-labeling filenames).
                chunks.append(f"    {dirs.pop()}/: " + " ".join(rel.rsplit("/", 1)[1] for rel in rels))
            else:
                for rel in rels:
                    chunks.append(f"    {rel}")
    for trace in unresolved:
        chunks.append(
            _trace_head(
                trace,
                include_hint=False,
                include_solution_witness=include_solution_witness,
            )
        )
    return "\n".join(chunks) if chunks else "(no counterexamples)"


def record_agent(shared: dict[str, Any], phase: str, result: AgentResult,
                 agentic: bool = False, workspace: str | None = None) -> None:
    write_transcript(
        shared,
        {
            Keys.PHASE: phase,
            RunirKeys.KIND: "agent" if agentic else "lm",
            Keys.WORKSPACE: workspace,
            Keys.BACKEND: result.backend,
            Keys.MODEL: result.model,
            Keys.RETURN_CODE: result.returncode,
            Keys.DURATION_S: round(result.duration_s, 2),
            Keys.PROMPT: result.prompt,
            Keys.ANSWER: result.text,
            Keys.REASONING: result.reasoning,
            Keys.RAW: result.raw,
            Keys.STDERR: result.stderr,
        },
    )

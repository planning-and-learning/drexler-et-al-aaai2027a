"""Run a single reasoning step on the configured LLM backend (claude | codex).

Proposal agents may inspect explicitly named files and emit text. Syntax-repair
sessions may edit only their scratch candidate. The orchestrator owns durable
artifacts and every validation or tool call, so backends remain interchangeable.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias, cast

from ..config import RunConfig
from ..paths import make_paths, repo_root
from .prompts import assemble_prompt


JsonObject: TypeAlias = dict[str, Any]


def _loads_json_object(text: str) -> JsonObject | None:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return cast(JsonObject, obj) if isinstance(obj, dict) else None


class AgentError(RuntimeError):
    pass


@dataclass
class AgentResult:
    text: str
    raw: str
    prompt: str
    backend: str
    model: str | None
    returncode: int
    duration_s: float
    session_id: str | None = None   # claude session for --resume continuation
    stderr: str = ""
    reasoning: str = ""             # model thinking blocks (claude stream-json), if any


def _claude_cmd(config: RunConfig, session_id: str | None = None) -> list[str]:
    # The prompt is fed via stdin (see run_agent), not as an argv positional, so a
    # very large prompt cannot blow the OS ARG_MAX limit. `claude -p` reads stdin.
    # `stream-json` (requires `--verbose`) emits the assistant's thinking blocks so we
    # can log the model's reasoning; the final text is recovered from the result event.
    cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose"]
    if session_id:
        cmd += ["--resume", session_id]
    model = config.resolved_model()
    if model:
        cmd += ["--model", model]
    return cmd


def _claude_events(stdout: str) -> list[JsonObject]:
    """Parse ``claude -p`` output into a list of JSON objects.

    ``stream-json`` emits one object per line (JSONL: a ``system`` init event,
    ``assistant``/``user`` message events, and a terminal ``result`` event); the older
    ``json`` format emits a single object. Both reduce to a list of dicts here so the
    extractors below are format-agnostic (and tests that feed a lone object still work).
    """
    stripped = stdout.strip()
    if not stripped:
        return []
    try:  # fast path: a single JSON object (--output-format json)
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        pass
    else:
        return [obj] if isinstance(obj, dict) else []
    events: list[JsonObject] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        obj = _loads_json_object(line)
        if obj is not None:
            events.append(obj)
    return events


def _claude_result_obj(events: list[JsonObject]) -> JsonObject | None:
    """The terminal result object: stream-json's ``type == "result"`` event, or the
    lone object of the single-object ``json`` format."""
    for ev in reversed(events):
        if ev.get("type") == "result":
            return ev
    if len(events) == 1 and "result" in events[0]:
        return events[0]
    return None


def _concat_assistant_blocks(events: list[JsonObject], block_type: str) -> str:
    """Concatenate a content-block field across all assistant message events.

    ``block_type`` is the content block's ``type`` (``"thinking"`` for reasoning,
    ``"text"`` for visible output); the value is read from the same-named field.
    """
    parts: list[str] = []
    for ev in events:
        if ev.get("type") != "assistant":
            continue
        message = ev.get("message")
        msg = cast(JsonObject, message) if isinstance(message, dict) else None
        content = msg.get("content") if msg is not None else None
        if not isinstance(content, list):
            continue
        for block_value in cast(list[object], content):
            block = cast(JsonObject, block_value) if isinstance(block_value, dict) else None
            if block is not None and block.get("type") == block_type:
                value = block.get(block_type)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())
    return "\n\n".join(parts)


def _extract_claude_session(stdout: str) -> str | None:
    for ev in _claude_events(stdout):
        sid = ev.get("session_id")
        if sid:
            return str(sid)
    return None


def _extract_claude_reasoning(stdout: str) -> str:
    """Concatenate the model's thinking blocks (extended-thinking reasoning) from the
    stream-json event log. Empty when thinking is disabled or absent."""
    return _concat_assistant_blocks(_claude_events(stdout), "thinking")


def _codex_cmd(config: RunConfig, last_msg_file: str,
               session_id: str | None = None) -> list[str]:
    """Build a ``codex exec`` (or ``codex exec resume``) command.

    ``-o`` writes ONLY the final agent message to ``last_msg_file`` (clean
    extraction, no prompt echo); ``--json`` emits JSONL events on stdout so we can
    recover the session (``thread_id``). New sessions run read-only sandboxed
    (the agent only reasons over injected artifacts); ``resume`` inherits the
    original session's sandbox so it takes no ``--sandbox`` flag.

    No positional prompt: ``codex exec`` reads its instructions from stdin (fed by
    run_agent), so an arbitrarily large prompt never hits the OS ARG_MAX limit.
    """
    if session_id:
        cmd = ["codex", "exec", "resume", session_id, "--json",
               "-o", last_msg_file, "--skip-git-repo-check"]
    else:
        cmd = ["codex", "exec", "--json", "-o", last_msg_file,
               "--sandbox", "read-only", "--skip-git-repo-check"]
    cmd += _codex_model_args(config)
    return cmd


def _codex_model_args(config: RunConfig) -> list[str]:
    model = config.resolved_model()
    args = ["-m", model] if model else []
    effort = config.resolved_reasoning_effort()
    if effort:
        args += ["-c", f'model_reasoning_effort="{effort}"']
    return args


def _extract_codex_session(stdout: str) -> str | None:
    """Recover the codex session id (``thread_id``) from the JSONL event stream."""
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        obj = _loads_json_object(line)
        if obj is not None:
            tid = obj.get("thread_id") or obj.get("session_id") or obj.get("conversation_id")
            if tid:
                return str(tid)
    return None


def _extract_codex_reasoning(stdout: str) -> str:
    """Best-effort: concatenate codex reasoning blocks from the JSONL event stream.

    codex surfaces reasoning either as an older ``agent_reasoning`` event or as a thread
    ``item.completed`` event whose item is a ``reasoning`` item (same top-level shape that
    :func:`_read_codex_text` / :func:`_extract_codex_session` parse). ``*_delta`` / raw
    streaming events are skipped to avoid duplicating the finalized blocks. Empty when the
    model emits no reasoning summary (e.g. reasoning summaries disabled).
    """
    parts: list[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        obj = _loads_json_object(line)
        if obj is None:
            continue
        text: str | None = None
        if str(obj.get("type", "")) == "agent_reasoning":
            value = obj.get("text") or obj.get("reasoning")
            text = value if isinstance(value, str) else None
        else:
            item_value = obj.get("item")
            item = cast(JsonObject, item_value) if isinstance(item_value, dict) else None
            if item is not None and str(item.get("type", "")) == "reasoning":
                value = item.get("text") or item.get("summary")
                text = value if isinstance(value, str) else None
        if text and text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts)


def _read_codex_text(last_msg_file: str, stdout: str) -> str:
    """Prefer the clean ``-o`` final message; fall back to the last
    ``agent_message`` item in the JSONL stream, then to raw stdout."""
    try:
        t = Path(last_msg_file).read_text(encoding="utf-8").strip()
        if t:
            return t
    except OSError:
        pass
    msgs: list[str] = []
    for line in stdout.splitlines():
        obj = _loads_json_object(line)
        item_value = obj.get("item") if obj is not None else None
        item = cast(JsonObject, item_value) if isinstance(item_value, dict) else None
        if item is not None and item.get("type") == "agent_message" and item.get("text"):
            msgs.append(str(item["text"]))
    return (msgs[-1] if msgs else stdout).strip()



def _codex_error_detail(stdout: str) -> str | None:
    for line in stdout.splitlines():
        obj = _loads_json_object(line)
        if obj is None:
            continue
        t = str(obj.get("type", ""))
        if t not in {"error", "turn.failed", "stream.error"} and "error" not in t:
            continue
        value = obj.get("message") or obj.get("error")
        if isinstance(value, dict):
            error_value = cast(JsonObject, value)
            nested = error_value.get("message") or error_value.get("error")
            return str(nested if nested is not None else error_value)
        if isinstance(value, str):
            nested_obj = _loads_json_object(value)
            if nested_obj is not None:
                error = nested_obj.get("error")
                if isinstance(error, dict):
                    error_object = cast(JsonObject, error)
                    if error_object.get("message"):
                        return str(error_object["message"])
                if nested_obj.get("message"):
                    return str(nested_obj["message"])
            return value
        return json.dumps(obj)[:1000]
    return None


def _check_codex_error(stdout: str) -> None:
    """Raise ``AgentTransientError`` if the JSONL stream reported an error event
    (rate limit / overload / stream failure). Lenient: only called when no answer
    text was produced, so normal runs never trip it."""
    detail = _codex_error_detail(stdout)
    if detail:
        raise AgentTransientError(f"codex error event: {detail}")


class AgentTransientError(AgentError):
    """A transient backend error (rate limit / overload) worth retrying."""


def _exclusive_scratch_file(directory: Path, prefix: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_{time.time_ns()}_{os.getpid()}"
    for index in range(1, 10000):
        suffix = "" if index == 1 else f"_{index:03d}"
        candidate = directory / f"{stem}{suffix}.txt"
        try:
            with candidate.open("x", encoding="utf-8"):
                pass
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not allocate scratch file under {directory}")


def _workspace_agent_env() -> dict[str, str]:
    env = os.environ.copy()
    root = repo_root()
    bin_dir = root / ".venv" / "bin"
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["PYTYR_MCP_ROLE"] = "planning"
    return env


def _agent_scratch_root(config: RunConfig) -> Path:
    paths = make_paths(
        config.domain_name,
        run_root=Path(config.run_root) if config.run_root else None,
        run_id=config.run_id,
    )
    digest = hashlib.sha1(str(paths.output_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / "prompt-prove-patch-code" / "agent_scratch" / paths.domain_name / digest


def _run_agent_scratch_file(config: RunConfig, prefix: str) -> Path:
    return _exclusive_scratch_file(_agent_scratch_root(config) / "text", prefix)


def _run_agent_cwd(config: RunConfig) -> Path:
    cwd = _agent_scratch_root(config) / "text"
    cwd.mkdir(parents=True, exist_ok=True)
    return cwd


def _workspace_agent_scratch_file(config: RunConfig, workspace: Path, prefix: str) -> Path:
    digest = hashlib.sha1(str(workspace.resolve()).encode("utf-8")).hexdigest()[:12]
    return _exclusive_scratch_file(_agent_scratch_root(config) / "workspace" / digest, prefix)


def _extract_claude_text(stdout: str) -> str:
    """Return claude's result text, raising AgentTransientError on an API error.

    ``claude -p`` reports API problems via ``is_error`` / ``subtype`` /
    ``api_error_status`` on its result event while still exiting 0; surfacing them as a
    transient error lets the node retry with backoff instead of mis-reading an error
    string as "the model returned no JSON/sketch". Works for both ``stream-json`` (the
    terminal ``result`` event) and the older single-object ``json`` format.
    """
    events = _claude_events(stdout)
    result = _claude_result_obj(events)
    if result is not None:
        if result.get("is_error") or (result.get("subtype") not in (None, "success")):
            raise AgentTransientError(
                f"claude API error: subtype={result.get('subtype')} "
                f"api_error_status={result.get('api_error_status')} "
                f"result={str(result.get('result'))[:200]}"
            )
        if isinstance(result.get("result"), str):
            return result["result"]
    # No result event (e.g. truncated stream): fall back to the assistant text blocks,
    # then to raw stdout.
    return _concat_assistant_blocks(events, "text") or stdout


def run_agent(
    phase: str,
    context: JsonObject,
    output_contract: str,
    config: RunConfig,
    timeout: float | None = None,
    session_id: str | None = None,
    resume_message: str | None = None,
) -> AgentResult:
    """Run one reasoning step.

    Session mode (claude ``--resume`` / codex ``exec resume``): if ``session_id``
    is given, continue that conversation and send only ``resume_message`` (the new
    delta) — the model retains prior turns (rules/grammar/sketches/counterexamples)
    and auto-compacts. Otherwise start fresh from the fully assembled prompt; the
    returned ``session_id`` can seed later resumes.
    """
    model = config.resolved_model()
    effective_timeout = timeout if timeout is not None else config.agent_timeout_s
    resuming = bool(session_id and resume_message is not None
                    and config.backend in ("claude", "codex"))
    prompt = resume_message if resuming else assemble_prompt(phase, context, output_contract)
    assert prompt is not None

    # Dry-run: read canned response instead of calling an LLM.
    if config.agent_dry_run_dir is not None:
        canned = Path(config.agent_dry_run_dir) / f"{phase}.txt"
        if not canned.exists():
            raise AgentError(f"dry-run canned file missing: {canned}")
        text = canned.read_text(encoding="utf-8")
        return AgentResult(text, text, prompt, "dry-run", model, 0, 0.0, session_id or "dry-run")

    from ..console import console

    codex_last: str | None = None
    if config.backend == "claude":
        cmd = _claude_cmd(config, session_id=session_id if resuming else None)
    else:
        codex_last_path = _run_agent_scratch_file(config, "codex_last")
        codex_last = str(codex_last_path)
        cmd = _codex_cmd(config, codex_last,
                         session_id=session_id if resuming else None)
    console(f"  agent[{phase}] {config.backend} model={model} "
            f"({'resume' if resuming else 'new'}, timeout {effective_timeout:.0f}s, "
            f"prompt {len(prompt)} chars) ...")
    start = time.monotonic()
    try:
        # The prompt is piped via stdin (not an argv positional) so a large prompt
        # never exceeds the OS ARG_MAX limit. subprocess writes it and closes stdin,
        # so the backend cannot block waiting on input.
        cp = subprocess.run(cmd, capture_output=True, text=True,
                            timeout=effective_timeout, input=prompt,
                            cwd=str(_run_agent_cwd(config)))
    except subprocess.TimeoutExpired as exc:
        console(f"  agent[{phase}] TIMEOUT after {effective_timeout:.0f}s")
        raise AgentError(f"{config.backend} timed out after {effective_timeout:.0f}s") from exc
    finally:
        duration = time.monotonic() - start

    reasoning = ""
    if config.backend == "claude":
        text = _extract_claude_text(cp.stdout)
        new_session = _extract_claude_session(cp.stdout) or session_id
        reasoning = _extract_claude_reasoning(cp.stdout)
    else:
        assert codex_last is not None
        text = _read_codex_text(codex_last, cp.stdout)
        new_session = _extract_codex_session(cp.stdout) or session_id
        reasoning = _extract_codex_reasoning(cp.stdout)
        if codex_last:
            try:
                Path(codex_last).unlink()
            except OSError:
                pass
        if not text.strip():
            _check_codex_error(cp.stdout)  # raises AgentTransientError on an error event
    codex_detail = _codex_error_detail(cp.stdout) if config.backend == "codex" else None
    if cp.returncode != 0 and codex_detail:
        text = ""
    console(f"  agent[{phase}] -> {len(text)} chars, exit {cp.returncode} ({duration:.1f}s)")
    if cp.returncode != 0 and codex_detail:
        console(f"  agent[{phase}] error: {codex_detail[-500:]}")
    if cp.returncode != 0 and not text.strip():
        detail = codex_detail or cp.stderr[-1500:]
        raise AgentError(f"{config.backend} exited {cp.returncode}: {detail}")
    return AgentResult(text.strip(), cp.stdout, prompt, config.backend, model, cp.returncode,
                       duration, new_session, cp.stderr, reasoning)


def run_workspace_agent(workspace: Path, prompt: str, config: RunConfig,
                        timeout: float | None, session_id: str | None = None) -> AgentResult:
    """Run ONE autonomous agent session in an isolated workspace (agentic propose).

    Unlike :func:`run_agent` (text-only), here the agent may edit files and run shell
    commands. codex is confined by ``--sandbox workspace-write -C <ws>``; claude runs
    with ``--permission-mode bypassPermissions`` (no FS sandbox -- relies on
    ``cwd=workspace`` + the training-only workspace; the held-out test set doesn't
    exist on disk during the loop). The agent edits ``policy.txt`` and runs the
    ``./check.sh`` / ``./prove.sh`` wrappers; the orchestrator reads ``policy.txt`` back.

    Session mode: if ``session_id`` is given, RESUME that conversation (codex
    ``exec resume``; claude ``--resume``) so design reasoning + the workspace's
    ``trials/`` accumulate across propose turns -- ``prompt`` is then just the new
    delta (fresh counterexample / "the batch grew"), not the whole task. The new
    session id is returned on the result for the next turn. The workspace itself is
    stable (the orchestrator reuses one dir), so the resumed agent still sees its own
    prior edits even if backend session memory degrades."""
    from ..console import console

    workspace = Path(workspace).resolve()
    model = config.resolved_model()
    resuming = bool(session_id)

    if config.agent_dry_run_dir is not None:
        dry_dir = Path(config.agent_dry_run_dir)
        response_path = dry_dir / "propose-ws.txt"
        if not response_path.exists():
            response_path = dry_dir / "workspace.txt"
        if not response_path.exists():
            response_path = dry_dir / "propose.txt"
        if not response_path.exists():
            raise AgentError(f"dry-run workspace response missing: {response_path}")
        text = response_path.read_text(encoding="utf-8")
        artifact_path = dry_dir / "policy.txt"
        if artifact_path.exists():
            (Path(workspace) / "policy.txt").write_text(artifact_path.read_text(encoding="utf-8"), encoding="utf-8")
        with (Path(workspace) / "session.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"backend": "dry-run", "prompt": prompt, "response": text}) + "\n")
        console(f"  agent[propose-ws] dry-run (workspace {workspace.name}) -> {len(text)} chars")
        return AgentResult(text.strip(), text, prompt, "dry-run", model, 0, 0.0, session_id or "dry-run")
    last: str | None = None
    if config.backend == "codex":
        last = str(_workspace_agent_scratch_file(config, workspace, "codex_ws_last"))
        if resuming:
            # `exec resume` inherits the original session's sandbox -> no --sandbox flag.
            cmd = ["codex", "exec", "resume", session_id, "--json", "-o", last,
                   "--skip-git-repo-check"]
        else:
            cmd = ["codex", "exec", "--json", "-o", last,
                   "--sandbox", "workspace-write", "-C", str(workspace), "--skip-git-repo-check"]
        cmd += _codex_model_args(config)
    else:  # claude: autonomous file edits + bash, non-interactive
        cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose",
               "--permission-mode", "bypassPermissions"]
        if resuming:
            cmd += ["--resume", session_id]
        if model:
            cmd += ["--model", model]
    # `<= 0` (or None) = no wall limit: let the agent work until it stops on its own;
    # the state-bounded outer prove + run_max_node_steps are the safeguards.
    wall = timeout if (timeout and timeout > 0) else None
    console(f"  agent[propose-ws] {config.backend} model={model} (workspace {workspace.name}, "
            f"{'resume' if resuming else 'new'}, "
            f"timeout {'unbounded' if wall is None else f'{wall:.0f}s'}) ...")
    start = time.monotonic()
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=wall,
                            input=prompt, cwd=str(workspace), env=_workspace_agent_env())
    except subprocess.TimeoutExpired as exc:
        console("  agent[propose-ws] TIMEOUT")
        raise AgentError(f"{config.backend} workspace session timed out after {wall:.0f}s") from exc
    finally:
        duration = time.monotonic() - start
    reasoning = ""
    if config.backend == "codex":
        assert last is not None
        text = _read_codex_text(last, cp.stdout)
        new_session = _extract_codex_session(cp.stdout) or session_id
        reasoning = _extract_codex_reasoning(cp.stdout)
        if last:
            try:
                Path(last).unlink()
            except OSError:
                pass
    else:
        text = _extract_claude_text(cp.stdout)
        new_session = _extract_claude_session(cp.stdout) or session_id
        reasoning = _extract_claude_reasoning(cp.stdout)
    # Persist the session (edits, command runs, messages) alongside the trials/ dirs.
    # Append (not overwrite) so resumed turns keep the full record in the stable ws.
    try:
        with (Path(workspace) / "session.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(cp.stdout if cp.stdout.endswith("\n") else cp.stdout + "\n")
            if cp.stderr:
                fh.write(json.dumps({"type": "process.stderr", "text": cp.stderr}) + "\n")
    except OSError:
        pass
    codex_detail = _codex_error_detail(cp.stdout) if config.backend == "codex" else None
    if cp.returncode != 0 and codex_detail:
        text = ""
    console(f"  agent[propose-ws] -> exit {cp.returncode} ({duration:.1f}s)")
    if cp.returncode != 0:
        detail = codex_detail or (cp.stderr[-1500:] if cp.stderr else cp.stdout[-1500:])
        if detail:
            console(f"  agent[propose-ws] error: {detail[-500:]}")
        raise AgentError(f"{config.backend} workspace session exited {cp.returncode}: {detail}")
    return AgentResult(text.strip(), cp.stdout, prompt, config.backend, model, cp.returncode,
                       duration, new_session, cp.stderr, reasoning)

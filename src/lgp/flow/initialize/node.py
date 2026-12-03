"""Initialize: seed the empty policy and initialize both agent scratches.

No benchmark batch is created up front. The adversary agent later proposes
benchmark configs, and Python turns successful proposals into committed tasks.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast
from pyrunir_mcp.keys import Keys as RunirKeys

from lgp.keys import Keys


from pocketflow import Node

from lgp.runtime.config import RunConfig
from lgp.runtime.paths import Paths
from lgp.runtime.planning_api import describe_problem_generator
from lgp.runtime.runir_api import write_empty_policy_file
from lgp.runtime.shared import write_json_once, write_once, append_event, enter_phase, node_output_dir



def _read_generator_source(path: Path, *, max_chars: int = 20000) -> str | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n# ... truncated ...\n"


class InitializeNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "initialize")
        return shared

    def exec(self, shared: dict[str, object]) -> tuple[Path, str]:
        cfg = cast(RunConfig, shared["config"])
        paths = cast(Paths, shared["paths"])
        domain_pddl = paths.domain_pddl
        out = node_output_dir(shared)
        write_json_once(out / "meta.json", {Keys.DOMAIN: shared.get("domain_name")})
        input_path = out / "empty_policy.input.txt"
        formatted_path = out / "empty_policy.formatted.txt"
        write_once(input_path, "")
        write_empty_policy_file(shared, domain_pddl, formatted_path)
        generator_path = paths.generator_py
        generator_source = _read_generator_source(generator_path)
        shared["generator_source_path"] = str(generator_path)
        shared["generator_source"] = generator_source
        if generator_source is not None:
            write_once(out / "generator.py", generator_source)
        else:
            write_json_once(out / "generator_source_error.json", {Keys.PATH: str(generator_path), RunirKeys.ERROR: "not readable"})
        try:
            data = describe_problem_generator(cfg.domain_name)
            primary = cast(dict[str, object], data[RunirKeys.PRIMARY])
            shared["generator_signature"] = f"make_problem{primary[RunirKeys.SIGNATURE]}"
            shared[Keys.GENERATOR_ACCEPTS_SEED] = bool(
                primary.get(Keys.GENERATOR_ACCEPTS_SEED, False)
            )
            write_json_once(out / "generator_description.json", data)
        except (KeyError, OSError, ImportError, TypeError, ValueError) as exc:
            shared["generator_signature"] = "make_problem(<generator config JSON>)"
            shared[Keys.GENERATOR_ACCEPTS_SEED] = False
            write_json_once(out / "generator_description_error.json", {RunirKeys.ERROR: str(exc)})
        return formatted_path, formatted_path.read_text(encoding="utf-8").strip()

    def post(self, shared: dict[str, object], shared_: dict[str, object], empty_sketch: tuple[Path, str]) -> str:
        empty_sketch_path, empty_sketch_text = empty_sketch
        shared["empty_sketch_path"] = empty_sketch_path
        shared["empty_sketch_text"] = empty_sketch_text
        # Empty (factory) policy: current_sketch_path = None is the "empty policy" sentinel.
        shared["sketch_index"] = 0
        shared["current_sketch_text"] = None
        shared["current_sketch_path"] = None
        shared["patched"] = True
        # Both INDEPENDENT agent scratches (sessions resumed across the whole run).
        shared["generator"] = {"session_id": None, "seeded": False}
        shared["adversary"] = {"session_id": None, "seeded": False}
        # No committed batch yet: the adversary proposes the first task configs.
        append_event(
            shared, "Initialize", "Complete",
            "Outcome: Empty policy initialized; no seed batch was created.\nNext: Ask the adversary to propose task configurations.",
        )
        return "default"  # -> adversary sub-flow

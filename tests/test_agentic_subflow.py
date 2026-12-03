"""The two GAN sub-flows are plain pocketflow.Flow instances whose terminal nodes
return the actions the top-level GuardedFlow routes on (so unrouted terminals
propagate to the parent rather than dead-ending)."""

from __future__ import annotations

from pathlib import Path

from pocketflow import Flow

from lgp.flow import build_generator_subflow, build_adversary_subflow
from lgp.flow.flow import build_flow
from lgp.runtime.config import RunConfig


def test_generator_subflow_shape() -> None:
    g = build_generator_subflow()
    assert isinstance(g, Flow)
    assert type(g.start_node).__name__ == "GeneratorEnterNode"


def test_top_level_routes_adversary_failed_to_finalize() -> None:
    flow = build_flow(RunConfig(domain_name="hiking_binary"))
    assert flow.start_node is not None
    adversary = flow.start_node.successors["default"]
    assert type(adversary.successors["failed"]).__name__ == "FinalizeNode"


def test_top_level_routes_generator_failed_to_finalize() -> None:
    flow = build_flow(RunConfig(domain_name="hiking_binary"))
    assert flow.start_node is not None
    adversary = flow.start_node.successors["default"]
    generator = adversary.successors["counterexample"]
    assert type(generator.successors["failed"]).__name__ == "FinalizeNode"


def test_adversary_subflow_shape() -> None:
    d = build_adversary_subflow()
    assert isinstance(d, Flow)
    assert type(d.start_node).__name__ == "AdversaryEnterNode"


def test_generator_gate_routes_to_propose_and_exit() -> None:
    g = build_generator_subflow()
    enter = g.start_node
    assert enter is not None
    propose = enter.successors["default"]
    assert type(propose).__name__ == "GeneratorProposeNode"
    reformat = propose.successors["default"]
    assert type(reformat).__name__ == "GeneratorReformatNode"
    execute = reformat.successors["ok"]
    assert type(execute).__name__ == "GeneratorExecuteNode"
    prove = execute.successors["ok"]
    assert type(prove).__name__ == "GeneratorProveNode"
    assert reformat.successors["parse_error"] is propose
    assert type(reformat.successors["failed"]).__name__ == "TerminalNode"
    assert execute.successors["unsolved"] is propose
    assert prove.successors["unsolved"] is propose
    assert type(execute.successors["failed"]).__name__ == "TerminalNode"
    assert type(prove.successors["solved"]).__name__ == "GeneratorExitNode"
    assert type(prove.successors["failed"]).__name__ == "TerminalNode"


def test_adversary_gate_loops_and_exits() -> None:
    d = build_adversary_subflow()
    enter = d.start_node
    assert enter is not None
    reformat = enter.successors["default"]
    assert type(reformat).__name__ == "AdversaryReformatNode"
    bench = reformat.successors["ok"]
    assert type(bench).__name__ == "AdversaryBenchmarkProposeNode"
    create = bench.successors["ok"]
    assert type(create).__name__ == "AdversaryBenchmarkCreateNode"
    execute = create.successors["ok"]
    assert type(execute).__name__ == "AdversaryExecuteNode"
    prove = execute.successors["ok"]
    assert type(prove).__name__ == "AdversaryProveNode"
    assert type(reformat.successors["parse_error"]).__name__ == "TerminalNode"
    assert type(reformat.successors["failed"]).__name__ == "TerminalNode"
    assert bench.successors["retry"] is bench
    assert type(bench.successors["failed"]).__name__ == "TerminalNode"
    assert create.successors["retry"] is bench
    assert type(create.successors["failed"]).__name__ == "TerminalNode"
    assert type(execute.successors["failed"]).__name__ == "TerminalNode"
    assert prove.successors["unlikely"] is bench
    assert type(prove.successors["unsolved"]).__name__ == "AdversaryExitNode"
    assert type(prove.successors["likely"]).__name__ == "AdversaryExitNode"
    assert type(prove.successors["failed"]).__name__ == "TerminalNode"


def test_flow_layout_is_flattened_by_phase() -> None:
    root = Path(__file__).resolve().parents[1] / "src/lgp/flow"

    assert not (root / "generator").exists()
    assert not (root / "adversary").exists()
    for phase in (
        "benchmark_refinement",
        "enter",
        "execute",
        "exit",
        "propose",
        "prove",
        "reformat",
    ):
        assert (root / phase / "node.py").is_file(), phase
        assert (root / phase / "runtime.py").is_file(), phase
        assert (root / phase / "types.py").is_file(), phase

def test_runtime_contains_only_helpers_and_setup_resources() -> None:
    root = Path(__file__).resolve().parents[1] / "src/lgp"

    assert (root / "flow/validation.py").is_file()

    assert sorted(p.name for p in (root / "flow/templates").glob("*.md.j2")) == [
        "adversary_benchmark.md.j2",
        "adversary_preamble.md.j2",
        "generator_preamble.md.j2",
        "generator_redesign.md.j2",
        "test_data.md.j2",
    ]
    assert sorted(p.name for p in (root / "runtime/templates").glob("*.j2")) == [
        "benchmark.sh.j2",
        "check.sh.j2",
        "execute.sh.j2",
        "plan.sh.j2",
        "prove.sh.j2",
    ]


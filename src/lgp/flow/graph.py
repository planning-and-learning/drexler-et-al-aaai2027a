"""Assemble generator and adversary graph-role subflows from flat phase packages."""

from __future__ import annotations

from pocketflow import Flow

from lgp.runtime.terminal import TerminalNode

from .benchmark_refinement import AdversaryBenchmarkCreateNode, AdversaryBenchmarkProposeNode
from .enter import GeneratorEnterNode, AdversaryEnterNode
from .execute import GeneratorExecuteNode, AdversaryExecuteNode
from .exit import GeneratorExitNode, AdversaryExitNode
from .prove import GeneratorProveNode, AdversaryProveNode
from .propose import GeneratorProposeNode
from .reformat import GeneratorReformatNode, AdversaryReformatNode


def build_generator_subflow(retries: int = 1, wait: float = 0.0) -> Flow:
    enter = GeneratorEnterNode()
    propose = GeneratorProposeNode(max_retries=retries, wait=wait)
    reformat = GeneratorReformatNode()
    execute = GeneratorExecuteNode()
    prove = GeneratorProveNode()
    exit_node = GeneratorExitNode()
    failed_node = TerminalNode("failed")

    _ = enter >> propose
    _ = propose >> reformat
    _ = propose - "failed" >> failed_node
    _ = reformat - "ok" >> execute
    _ = reformat - "parse_error" >> propose
    _ = reformat - "failed" >> failed_node
    _ = execute - "ok" >> prove
    _ = execute - "unsolved" >> propose
    _ = execute - "failed" >> failed_node
    _ = prove - "unsolved" >> propose
    _ = prove - "solved" >> exit_node
    _ = prove - "failed" >> failed_node

    return Flow(start=enter)


def build_adversary_subflow(retries: int = 1, wait: float = 0.0) -> Flow:
    enter = AdversaryEnterNode()
    bench_propose = AdversaryBenchmarkProposeNode(max_retries=retries, wait=wait)
    bench_create = AdversaryBenchmarkCreateNode()
    reformat = AdversaryReformatNode()
    execute = AdversaryExecuteNode()
    prove = AdversaryProveNode()
    exit_node = AdversaryExitNode()
    failed_node = TerminalNode("failed")

    _ = enter >> reformat
    _ = reformat - "ok" >> bench_propose
    _ = reformat - "replay" >> execute
    _ = reformat - "parse_error" >> failed_node
    _ = reformat - "failed" >> failed_node
    _ = bench_propose - "ok" >> bench_create
    _ = bench_propose - "retry" >> bench_propose
    _ = bench_propose - "failed" >> failed_node
    _ = bench_create - "ok" >> execute
    _ = bench_create - "retry" >> bench_propose
    _ = bench_create - "failed" >> failed_node
    _ = execute - "ok" >> prove
    _ = execute - "unlikely" >> bench_propose
    _ = execute - "unsolved" >> exit_node
    _ = execute - "inconclusive" >> exit_node
    _ = execute - "failed" >> failed_node
    _ = prove - "unlikely" >> bench_propose
    _ = prove - "unsolved" >> exit_node
    _ = prove - "likely" >> exit_node
    _ = prove - "inconclusive" >> exit_node
    _ = prove - "failed" >> failed_node

    return Flow(start=enter)

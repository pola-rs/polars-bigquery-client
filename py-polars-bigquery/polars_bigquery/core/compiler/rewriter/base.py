"""Shared iterative rewriting helpers for Stage 3 (`rewriter/`).

Modules under `rewriter/` operate strictly on schema-free IR with zero
`polars_bigquery.core.types` or `polars` imports. All schema-aware validation
and future schema-dependent lowering stay in Stage 2
(`polars_bigquery.core.compiler.datatypes`).
"""

from __future__ import annotations

import collections
from collections.abc import Callable

from polars_bigquery.core.compiler._traversal import replace_children
from polars_bigquery.core.compiler.ir.base import Expr

NodeRewriterFunc = Callable[[Expr], Expr]
RewriterFunc = Callable[[Expr], Expr]


def _apply_node_rewriter(node: Expr, node_rewriter: NodeRewriterFunc) -> Expr:
    """Apply `node_rewriter` to `node` repeatedly until a fixed point is reached."""
    while True:
        rewritten = node_rewriter(node)
        if rewritten is node or rewritten == node:
            return node
        node = rewritten


def rewrite_tree(root: Expr, node_rewriter: NodeRewriterFunc) -> Expr:
    """Rewrite an `Expr` IR tree iteratively using `node_rewriter`.

    Performs a two-pass iterative traversal to avoid Python's recursion limit
    on deeply nested expression trees:
    1. Pass 1 (Top-down BFS traversal): Applies `node_rewriter` to each node until
       it reaches a fixed point before queueing its children, allowing top-down
       rewrites (such as pushing `Not` down through nested `Or` nodes) to cascade.
    2. Pass 2 (Bottom-up reconstruction): Reconstructs parent nodes with their
       rewritten children in reverse BFS order and re-applies `node_rewriter` so
       bottom-up simplifications (such as boolean literal folding) cascade upward.
    """
    nodes: list[Expr] = [root]
    children_map: list[tuple[int, ...]] = [()]
    queue: collections.deque[int] = collections.deque([0])

    while queue:
        curr_idx = queue.popleft()
        node = _apply_node_rewriter(nodes[curr_idx], node_rewriter)
        nodes[curr_idx] = node

        node_children = node.children()
        if node_children:
            child_indices: list[int] = []
            for child in node_children:
                c_idx = len(nodes)
                nodes.append(child)
                children_map.append(())
                queue.append(c_idx)
                child_indices.append(c_idx)
            children_map[curr_idx] = tuple(child_indices)

    for idx in range(len(nodes) - 1, -1, -1):
        child_indices = children_map[idx]
        if child_indices:
            child_nodes = tuple(nodes[c_idx] for c_idx in child_indices)
            reconstructed = replace_children(nodes[idx], child_nodes)
            nodes[idx] = _apply_node_rewriter(reconstructed, node_rewriter)

    return nodes[0]


__all__ = [
    "NodeRewriterFunc",
    "RewriterFunc",
    "replace_children",
    "rewrite_tree",
]

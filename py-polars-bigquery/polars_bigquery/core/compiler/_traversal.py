"""Shared iterative BFS traversal and child-replacement helpers for compiler IR trees.

This module operates strictly on schema-free IR nodes and must not import
`polars_bigquery.core.types` or `polars`.
"""

from __future__ import annotations

import collections
import dataclasses
import functools

from polars_bigquery.core.compiler.ir.base import (
    BinaryExpr,
    Expr,
    TernaryExpr,
    UnaryExpr,
    Unsupported,
    VariadicExpr,
)


def flatten_expr_bfs(
    root: Expr,
    *,
    descend_unsupported: bool = True,
) -> tuple[list[Expr], list[tuple[int, ...]]]:
    """Flatten an `Expr` tree in top-down BFS order without Python recursion.

    Returns `(nodes, children_map)` such that every child edge `(parent, child)`
    satisfies `parent < child`. Evaluating `nodes` from index `len(nodes) - 1`
    down to `0` therefore guarantees a bottom-up post-order evaluation. When
    `descend_unsupported` is `False`, `Unsupported` nodes are recorded without
    enqueuing their `operands`.
    """
    nodes: list[Expr] = [root]
    children_map: list[tuple[int, ...]] = [()]
    queue: collections.deque[int] = collections.deque([0])

    while queue:
        curr_idx = queue.popleft()
        curr_node = nodes[curr_idx]
        if not descend_unsupported and isinstance(curr_node, Unsupported):
            continue
        node_children = curr_node.children()
        if node_children:
            child_indices: list[int] = []
            for child in node_children:
                c_idx = len(nodes)
                nodes.append(child)
                children_map.append(())
                queue.append(c_idx)
                child_indices.append(c_idx)
            children_map[curr_idx] = tuple(child_indices)

    return nodes, children_map


@functools.singledispatch
def replace_children(node: Expr, children: tuple[Expr, ...]) -> Expr:
    """Return a copy of `node` with its children replaced by `children`."""
    if not children:
        return node
    msg = f"Cannot replace children on leaf or unhandled IR node: {type(node).__name__}"
    raise TypeError(msg)


@replace_children.register
def replace_unary_children(node: UnaryExpr, children: tuple[Expr, ...]) -> Expr:
    """Return a copy of a `UnaryExpr` node with its single child replaced."""
    if len(children) != 1:
        msg = f"UnaryExpr requires exactly 1 child, got {len(children)}"
        raise ValueError(msg)
    if children[0] is node.expr:
        return node
    return dataclasses.replace(node, expr=children[0])


@replace_children.register
def replace_binary_children(node: BinaryExpr, children: tuple[Expr, ...]) -> Expr:
    """Return a copy of a `BinaryExpr` node with its two children replaced."""
    if len(children) != 2:
        msg = f"BinaryExpr requires exactly 2 children, got {len(children)}"
        raise ValueError(msg)
    if children[0] is node.left and children[1] is node.right:
        return node
    return dataclasses.replace(node, left=children[0], right=children[1])


@replace_children.register
def replace_variadic_children(node: VariadicExpr, children: tuple[Expr, ...]) -> Expr:
    """Return a copy of a `VariadicExpr` node with its operands replaced."""
    if not children:
        msg = "VariadicExpr requires at least 1 child, got 0"
        raise ValueError(msg)
    if len(children) == len(node.operands) and all(
        new_c is old_c for new_c, old_c in zip(children, node.operands, strict=False)
    ):
        return node
    return dataclasses.replace(node, operands=children)


@replace_children.register
def replace_ternary_children(node: TernaryExpr, children: tuple[Expr, ...]) -> Expr:
    """Return a copy of a `TernaryExpr` node with its three children replaced."""
    if len(children) != 3:
        msg = f"TernaryExpr requires exactly 3 children, got {len(children)}"
        raise ValueError(msg)
    if (
        children[0] is node.predicate
        and children[1] is node.truthy
        and children[2] is node.falsy
    ):
        return node
    return dataclasses.replace(
        node, predicate=children[0], truthy=children[1], falsy=children[2]
    )


@replace_children.register
def replace_unsupported_children(node: Unsupported, children: tuple[Expr, ...]) -> Expr:
    """Return a copy of an `Unsupported` node with its operands replaced."""
    if len(children) == len(node.operands) and all(
        new_c is old_c for new_c, old_c in zip(children, node.operands, strict=False)
    ):
        return node
    return dataclasses.replace(node, operands=children)


__all__ = ["flatten_expr_bfs", "replace_children"]

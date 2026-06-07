"""Restricted Python sandbox for verifiable code execution."""

from __future__ import annotations

import ast
import io
import math
import re
from contextlib import redirect_stdout
from typing import Any

ALLOWED_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

ALLOWED_MODULES = {"math": math}


class SandboxError(Exception):
    pass


class _SafetyVisitor(ast.NodeVisitor):
    """Reject imports, dunder access, and dangerous constructs."""

    _FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals"}

    def visit_Import(self, node: ast.Import) -> None:
        raise SandboxError(f"Import not allowed: {ast.unparse(node)}")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        raise SandboxError(f"Import not allowed: {ast.unparse(node)}")

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in self._FORBIDDEN_NAMES:
            raise SandboxError(f"Call to forbidden function: {node.func.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise SandboxError(f"Dunder/private attribute access not allowed: {node.attr}")
        self.generic_visit(node)


def execute_python(code: str, *, timeout_chars: int = 2000) -> str:
    """Run user code in a restricted namespace and return captured stdout."""
    code = code.strip()
    if not code:
        return "Error: empty code"
    if len(code) > timeout_chars:
        return f"Error: code exceeds {timeout_chars} characters"

    try:
        tree = ast.parse(code, mode="exec")
        _SafetyVisitor().visit(tree)
    except SandboxError as exc:
        return f"Error: {exc}"
    except SyntaxError as exc:
        return f"Error: syntax error — {exc}"

    namespace: dict[str, Any] = {"__builtins__": ALLOWED_BUILTINS, **ALLOWED_MODULES}
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer):
            exec(compile(tree, "<agent>", "exec"), namespace)  # noqa: S102
    except Exception as exc:  # noqa: BLE001 — sandbox must catch user code errors
        return f"Error: {type(exc).__name__}: {exc}"

    output = buffer.getvalue().strip()
    if not output and "result" in namespace:
        output = str(namespace["result"])
    return output or "(no output)"


def evaluate_expression(expression: str) -> str:
    """Safely evaluate a math expression."""
    expr = expression.strip()
    if not expr:
        return "Error: empty expression"
    if not re.fullmatch(r"[\d\s+\-*/().,%^]+", expr):
        return "Error: expression contains disallowed characters"
    try:
        # ^ is exponent in some user inputs; map to **
        normalized = expr.replace("^", "**")
        value = eval(normalized, {"__builtins__": {}}, {})  # noqa: S307 — restricted chars
    except Exception as exc:  # noqa: BLE001
        return f"Error: {exc}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)

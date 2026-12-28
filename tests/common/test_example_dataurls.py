from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read_dataurl() -> str:
    tree = ast.parse((ROOT / "vedo" / "__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "dataurl"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    return node.value.value
    raise AssertionError("Could not locate string constant dataurl in vedo/__init__.py")


def _is_dataurl_expr(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "dataurl") or (
        isinstance(node, ast.Attribute) and node.attr == "dataurl"
    )


def _iter_example_dataurl_suffixes():
    for path in sorted((ROOT / "examples").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Add)
                and _is_dataurl_expr(node.left)
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, str)
            ):
                yield path.relative_to(ROOT).as_posix(), node.lineno, node.right.value


def test_example_dataurl_suffixes_do_not_duplicate_prefix() -> None:
    dataurl = _read_dataurl()
    assert dataurl.endswith("/data/")

    invalid = [
        (rel_path, lineno, suffix)
        for rel_path, lineno, suffix in _iter_example_dataurl_suffixes()
        if suffix.startswith(("/", "data/"))
    ]

    assert not invalid, f"Malformed dataurl suffixes in examples: {invalid}"

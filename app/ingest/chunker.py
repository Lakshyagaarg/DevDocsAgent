from __future__ import annotations

from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from app.schemas import Chunk

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "node_modules",
    ".tox",
}

PY_LANGUAGE = Language(tspython.language())
PARSER = Parser(PY_LANGUAGE)


def _iter_python_files(repo_dir: Path) -> list[Path]:
    """Return sorted Python files in repo_dir, skipping noisy directories."""
    files: list[Path] = []
    for path in repo_dir.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.relative_to(repo_dir).parts):
            continue
        if path.is_file():
            files.append(path)
    return sorted(files)


def _get_name(node: Node, source_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return "<anonymous>"
    return source_bytes[name_node.start_byte : name_node.end_byte].decode(
        "utf-8", errors="replace"
    )


def _get_signature(func_node: Node, lines: list[str]) -> str:
    """Extract the function signature header line(s) up to the body."""
    body_node = func_node.child_by_field_name("body")
    start_row = func_node.start_point[0]
    if body_node is not None:
        sig_end_row = max(start_row, body_node.start_point[0])
        sig_lines = lines[start_row : sig_end_row + 1]
        text = " ".join(line.strip() for line in sig_lines)
        if ":" in text:
            return text[: text.find(":") + 1].strip()
    return lines[start_row].strip()


def _split_chunk(
    rel_path: str,
    symbol: str,
    class_name: str | None,
    signature: str,
    start_line: int,
    end_line: int,
    lines: list[str],
    max_lines: int,
    overlap: int,
) -> list[Chunk]:
    """Split a function/method chunk if it exceeds max_lines, keeping real line numbers."""
    func_lines = lines[start_line - 1 : end_line]
    total = len(func_lines)

    if total <= max_lines:
        return [
            Chunk(
                file=rel_path,
                start_line=start_line,
                end_line=end_line,
                symbol=symbol,
                code="\n".join(func_lines),
            )
        ]

    step = max(1, max_lines - overlap)
    context_prefix = (
        f"# Context: class {class_name} | {signature}"
        if class_name
        else f"# Context: {signature}"
    )

    chunks: list[Chunk] = []
    offset = 0
    while offset < total:
        slice_end = min(offset + max_lines, total)
        part_start = start_line + offset
        part_end = start_line + slice_end - 1
        snippet = "\n".join(func_lines[offset:slice_end])

        # Repeat class name and signature on continuation chunks
        code = snippet if offset == 0 else f"{context_prefix}\n{snippet}"
        chunks.append(
            Chunk(
                file=rel_path,
                start_line=part_start,
                end_line=part_end,
                symbol=symbol,
                code=code,
            )
        )

        if slice_end >= total:
            break
        offset += step

    return chunks


def _unwrap_decorated(node: Node) -> Node:
    """Return the underlying function/class node if wrapped in a decorator."""
    if node.type == "decorated_definition":
        for child in node.children:
            if child.type in {"function_definition", "class_definition"}:
                return child
    return node


def _extract_from_node(
    node: Node,
    source_bytes: bytes,
    lines: list[str],
    rel_path: str,
    max_lines: int,
    overlap: int,
    class_name: str | None = None,
) -> list[Chunk]:
    """Extract function and class-method chunks from a top-level or class body node."""
    chunks: list[Chunk] = []
    for child in node.children:
        target = _unwrap_decorated(child)
        outer = child  # Preserves decorator lines in start_line

        if target.type == "function_definition":
            name = _get_name(target, source_bytes)
            symbol = f"{class_name}.{name}" if class_name else name
            signature = _get_signature(target, lines)
            start_line = outer.start_point[0] + 1
            end_line = outer.end_point[0] + 1

            chunks.extend(
                _split_chunk(
                    rel_path=rel_path,
                    symbol=symbol,
                    class_name=class_name,
                    signature=signature,
                    start_line=start_line,
                    end_line=end_line,
                    lines=lines,
                    max_lines=max_lines,
                    overlap=overlap,
                )
            )

        elif target.type == "class_definition":
            nested_class = _get_name(target, source_bytes)
            full_class = f"{class_name}.{nested_class}" if class_name else nested_class
            body = target.child_by_field_name("body")
            if body is not None:
                chunks.extend(
                    _extract_from_node(
                        node=body,
                        source_bytes=source_bytes,
                        lines=lines,
                        rel_path=rel_path,
                        max_lines=max_lines,
                        overlap=overlap,
                        class_name=full_class,
                    )
                )

    return chunks


def chunk_repo(
    repo_dir: str | Path,
    max_lines: int = 80,
    overlap: int = 15,
) -> list[Chunk]:
    """
    Parse Python files in a repository into function/method Chunk objects.

    Args:
        repo_dir: Path to the local repository root.
        max_lines: Maximum lines per chunk before splitting with overlap.
        overlap: Number of overlapping lines between split chunks.

    Returns:
        List of Chunk objects with POSIX relative paths and 1-based line numbers.
    """
    if max_lines <= 0:
        raise ValueError("max_lines must be greater than 0.")
    if overlap < 0 or overlap >= max_lines:
        raise ValueError("overlap must be >= 0 and < max_lines.")

    root = Path(repo_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Repository directory does not exist: {root}")

    all_chunks: list[Chunk] = []

    for py_file in _iter_python_files(root):
        try:
            source_bytes = py_file.read_bytes()
        except OSError:
            continue

        rel_path = py_file.relative_to(root).as_posix()
        text = source_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        if not lines:
            continue

        tree = PARSER.parse(source_bytes)
        all_chunks.extend(
            _extract_from_node(
                node=tree.root_node,
                source_bytes=source_bytes,
                lines=lines,
                rel_path=rel_path,
                max_lines=max_lines,
                overlap=overlap,
            )
        )

    return all_chunks

from __future__ import annotations

from pathlib import Path

from app.schemas import Citation


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _safe_resolve(repo_dir: Path, rel_path: str) -> Path | None:
    """Resolve rel_path inside repo_dir and block path traversal."""
    normalized = rel_path.replace("\\", "/").lstrip("/")
    candidate = (repo_dir / normalized).resolve()
    try:
        candidate.relative_to(repo_dir)
    except ValueError:
        return None
    return candidate


def verify_citation(
    repo_dir: str | Path,
    citation: Citation,
) -> tuple[bool, str]:
    """
    Verify that a Citation exists in repo_dir and its snippet matches exactly.

    Returns:
        (True, "ok") if valid, otherwise (False, reason).
    """
    root = Path(repo_dir).resolve()
    target = _safe_resolve(root, citation.file)

    if target is None:
        return False, f"Invalid path outside repository: {citation.file}"
    if not target.is_file():
        return False, f"File does not exist: {citation.file}"
    if citation.start_line < 1 or citation.end_line < citation.start_line:
        return (
            False,
            f"Invalid line range: {citation.start_line}-{citation.end_line}",
        )

    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return False, f"Could not read file {citation.file}: {exc}"

    lines = _normalize_newlines(text).split("\n")
    # Avoid counting a trailing empty element caused by a final newline
    if lines and lines[-1] == "":
        lines.pop()

    if citation.end_line > len(lines):
        return (
            False,
            f"end_line {citation.end_line} exceeds file length {len(lines)}",
        )

    actual = "\n".join(lines[citation.start_line - 1 : citation.end_line])
    expected = _normalize_newlines(citation.snippet)

    if actual != expected:
        return False, f"Snippet mismatch at {citation.file}:{citation.start_line}-{citation.end_line}"

    return True, "ok"


def filter_valid_citations(
    repo_dir: str | Path,
    citations: list[Citation],
) -> tuple[list[Citation], list[tuple[Citation, str]]]:
    """Split citations into (valid_citations, rejected_with_reasons)."""
    valid: list[Citation] = []
    rejected: list[tuple[Citation, str]] = []

    for citation in citations:
        ok, reason = verify_citation(repo_dir, citation)
        if ok:
            valid.append(citation)
        else:
            rejected.append((citation, reason))

    return valid, rejected

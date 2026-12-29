from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.ingest.chunker import chunk_repo
from app.ingest.loader import load_repo
from app.llm import (
    GeneratedPatch,
    GeneratedTest,
    _default_scrub,
    diagnose,
    generate_patch,
    generate_repro_test,
)
from app.retrieve.citations import filter_valid_citations
from app.retrieve.hybrid import retrieve
from app.schemas import Chunk, Citation, Diagnosis, Trace


@dataclass
class DiagnosisResult:
    """Output of the diagnosis stage for a single stack trace."""

    repo_dir: str
    chunks: list[Chunk]
    retrieved_chunks: list[Chunk]
    diagnosis: Diagnosis
    valid_citations: list[Citation]
    rejected_citations: list[tuple[Citation, str]]


@dataclass
class RepairResult:
    """Output of the full diagnosis + test + patch workflow."""

    diagnosis_result: DiagnosisResult
    repro_test: GeneratedTest | None
    patch: GeneratedPatch | None
    status: str  # "verified" | "unverified"
    reason: str


def _normalize_diff_path(raw_path: str) -> str:
    path = raw_path.strip().strip('"').replace("\\", "/")
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path.lstrip("./")


def touches_test_files(diff: str) -> list[str]:
    """Return any test file paths touched by a unified diff."""
    flagged: list[str] = []
    for line in diff.splitlines():
        if line.startswith(("--- ", "+++ ")):
            target = line[4:].split("\t", 1)[0].strip()
            if target == "/dev/null":
                continue
            norm = _normalize_diff_path(target)
        elif line.startswith("diff --git "):
            parts = line.split()
            if len(parts) < 4:
                continue
            norm = _normalize_diff_path(parts[3])
        else:
            continue

        filename = Path(norm).name.lower()
        parts_lower = [p.lower() for p in Path(norm).parts]
        is_test = (
            "tests" in parts_lower
            or "test" in parts_lower
            or filename.startswith("test_")
            or filename.endswith("_test.py")
            or filename == "conftest.py"
        )
        if is_test and norm not in flagged:
            flagged.append(norm)

    return flagged


def run_diagnosis_pipeline(
    repo_url: str,
    commit_sha: str,
    trace: Trace,
    top_k: int = 5,
    mode: str = "hybrid_with_trace",
    scrub_fn: Callable[[str], str] = _default_scrub,
    diagnose_fn: Callable[[Trace, list[Chunk]], Diagnosis] | None = None,
) -> DiagnosisResult:
    """Run the diagnosis workflow on a git repository commit and Trace."""
    repo_dir = load_repo(repo_url, commit_sha)
    return diagnose_local_repo(
        repo_dir=repo_dir,
        trace=trace,
        top_k=top_k,
        mode=mode,
        scrub_fn=scrub_fn,
        diagnose_fn=diagnose_fn,
    )


def diagnose_local_repo(
    repo_dir: str | Path,
    trace: Trace,
    top_k: int = 5,
    mode: str = "hybrid_with_trace",
    scrub_fn: Callable[[str], str] = _default_scrub,
    diagnose_fn: Callable[[Trace, list[Chunk]], Diagnosis] | None = None,
    max_retries: int = 2,
) -> DiagnosisResult:
    """Run chunk -> retrieve -> diagnose -> verify citations with bounded retries."""
    repo_path = str(Path(repo_dir).resolve())
    chunks = chunk_repo(repo_path)
    retrieved = retrieve(trace, chunks, top_k=top_k, mode=mode, repo_dir=repo_path)

    feedback: str | None = None
    attempts = 1 if diagnose_fn is not None else max_retries + 1

    diagnosis: Diagnosis | None = None
    valid: list[Citation] = []
    rejected: list[tuple[Citation, str]] = []

    for _ in range(attempts):
        if diagnose_fn is not None:
            diagnosis = diagnose_fn(trace, retrieved)
        else:
            diagnosis = diagnose(
                trace,
                retrieved,
                scrub_fn=scrub_fn,
                feedback=feedback,
            )

        valid, rejected = filter_valid_citations(repo_path, diagnosis.citations)
        if not rejected and valid:
            break

        if rejected:
            feedback = "\n".join(
                f"- {c.file}:{c.start_line}-{c.end_line}: {reason}"
                for c, reason in rejected
            )
        else:
            feedback = "- No citations were returned. Include at least one exact citation."

    assert diagnosis is not None
    return DiagnosisResult(
        repo_dir=repo_path,
        chunks=chunks,
        retrieved_chunks=retrieved,
        diagnosis=diagnosis,
        valid_citations=valid,
        rejected_citations=rejected,
    )


def repair_local_repo(
    repo_dir: str | Path,
    trace: Trace,
    top_k: int = 5,
    mode: str = "hybrid_with_trace",
    scrub_fn: Callable[[str], str] = _default_scrub,
    verify_test_fn: Callable[[str, GeneratedTest], tuple[bool, str]] | None = None,
    verify_patch_fn: Callable[[str, GeneratedTest, GeneratedPatch], tuple[bool, str]] | None = None,
    max_retries: int = 2,
) -> RepairResult:
    """
    Run diagnosis -> repro test generation -> patch generation with bounded retries.

    `verify_test_fn(repo_dir, test)` should return `(ok, feedback)` from Docker
    confirming the new test fails before the fix.
    `verify_patch_fn(repo_dir, test, patch)` should return `(ok, feedback)` from Docker
    confirming the new test passes with no new regressions.
    """
    diag_result = diagnose_local_repo(
        repo_dir=repo_dir,
        trace=trace,
        top_k=top_k,
        mode=mode,
        scrub_fn=scrub_fn,
        max_retries=max_retries,
    )

    # Stage 1: Generate (and optionally verify) reproduction test
    repro_test: GeneratedTest | None = None
    test_feedback: str | None = None
    test_verified = False

    for _ in range(max_retries + 1):
        repro_test = generate_repro_test(
            trace=trace,
            diagnosis=diag_result.diagnosis,
            chunks=diag_result.retrieved_chunks,
            scrub_fn=scrub_fn,
            feedback=test_feedback,
        )
        if verify_test_fn is None:
            break

        ok, msg = verify_test_fn(diag_result.repo_dir, repro_test)
        if ok:
            test_verified = True
            break
        test_feedback = msg

    if verify_test_fn is not None and not test_verified:
        return RepairResult(
            diagnosis_result=diag_result,
            repro_test=repro_test,
            patch=None,
            status="unverified",
            reason=f"Reproduction test failed verification: {test_feedback}",
        )

    assert repro_test is not None

    # Stage 2: Generate patch, enforce no-test-edits guard, and optionally verify in Docker
    patch: GeneratedPatch | None = None
    patch_feedback: str | None = None
    patch_verified = False

    for _ in range(max_retries + 1):
        patch = generate_patch(
            trace=trace,
            diagnosis=diag_result.diagnosis,
            chunks=diag_result.retrieved_chunks,
            repro_test=repro_test,
            scrub_fn=scrub_fn,
            feedback=patch_feedback,
        )

        test_edits = touches_test_files(patch.diff)
        if test_edits:
            patch_feedback = (
                "Patch rejected because it modifies test files: "
                + ", ".join(test_edits)
                + ". Only modify source files."
            )
            continue

        if verify_patch_fn is None:
            break

        ok, msg = verify_patch_fn(diag_result.repo_dir, repro_test, patch)
        if ok:
            patch_verified = True
            break
        patch_feedback = msg

    if verify_patch_fn is None or verify_test_fn is None:
        return RepairResult(
            diagnosis_result=diag_result,
            repro_test=repro_test,
            patch=patch,
            status="unverified",
            reason="Docker verification hooks (Person A sandbox) not attached yet.",
        )

    if not patch_verified:
        return RepairResult(
            diagnosis_result=diag_result,
            repro_test=repro_test,
            patch=patch,
            status="unverified",
            reason=f"Patch failed verification: {patch_feedback}",
        )

    return RepairResult(
        diagnosis_result=diag_result,
        repro_test=repro_test,
        patch=patch,
        status="verified",
        reason="Reproduction test failed before fix and passed after patch with no regressions.",
    )

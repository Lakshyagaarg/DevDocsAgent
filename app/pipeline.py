from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.ingest.chunker import chunk_repo
from app.ingest.loader import load_repo
from app.llm import _default_scrub, diagnose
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


def run_diagnosis_pipeline(
    repo_url: str,
    commit_sha: str,
    trace: Trace,
    top_k: int = 5,
    mode: str = "hybrid_with_trace",
    scrub_fn: Callable[[str], str] = _default_scrub,
    diagnose_fn: Callable[[Trace, list[Chunk]], Diagnosis] | None = None,
) -> DiagnosisResult:
    """
    Run Person B's end-to-end diagnosis workflow on a repo commit and Trace.

    Uses `diagnose_fn` if supplied (useful for dry-runs/tests without an API key);
    otherwise calls `app.llm.diagnose` with `scrub_fn`.
    """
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

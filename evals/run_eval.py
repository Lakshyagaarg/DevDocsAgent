from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.ingest.chunker import chunk_repo
from app.ingest.loader import load_repo
from app.llm import diagnose
from app.retrieve.citations import filter_valid_citations
from app.retrieve.hybrid import retrieve
from app.schemas import Frame, Trace

DEFAULT_MODES = ["trace_only", "bm25", "hybrid", "hybrid_with_trace"]


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _build_trace(case: dict[str, Any]) -> Trace:
    """
    Build a Trace from a benchmark case.

    Supports either:
      - structured `trace` dict ({exception_type, message, frames})
      - raw `stack_trace` string (uses Person A's parse_trace if available)
    """
    if "trace" in case and isinstance(case["trace"], dict):
        frames = [Frame(**f) for f in case["trace"].get("frames", [])]
        return Trace(
            exception_type=case["trace"]["exception_type"],
            message=case["trace"]["message"],
            frames=frames,
        )

    raw_trace = case.get("stack_trace", "")
    if not raw_trace:
        raise ValueError("Case must include either 'trace' or 'stack_trace'.")

    try:
        from app.retrieve.trace_parser import parse_trace
    except ImportError as exc:
        raise RuntimeError(
            "Case uses raw 'stack_trace', but app/retrieve/trace_parser.py is not "
            "available yet. Add a structured 'trace' object or pull trace_parser.py from Person A."
        ) from exc

    return parse_trace(raw_trace)


def _resolve_repo_dir(case: dict[str, Any]) -> str:
    if "local_repo_dir" in case and case["local_repo_dir"]:
        return str(Path(case["local_repo_dir"]).resolve())
    return load_repo(case["repo_url"], case["buggy_sha"])


def _check_recall(retrieved_files: list[str], root_cause_file: str) -> bool:
    target = _normalize_path(root_cause_file)
    for f in retrieved_files:
        norm = _normalize_path(f)
        if norm == target or norm.endswith(f"/{target}"):
            return True
    return False


def run_evaluation(
    benchmark_path: str | Path,
    modes: list[str] = DEFAULT_MODES,
    top_k: int = 5,
    with_llm: bool = False,
) -> dict[str, dict[str, Any]]:
    cases = json.loads(Path(benchmark_path).read_text(encoding="utf-8-sig"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("benchmark.json must be a non-empty JSON list of cases.")

    # Cache loaded repos & chunks so every mode evaluates the exact same corpus
    prepared: list[tuple[dict[str, Any], str, Trace, list[Any]]] = []
    for case in cases:
        repo_dir = _resolve_repo_dir(case)
        trace = _build_trace(case)
        chunks = chunk_repo(repo_dir)
        prepared.append((case, repo_dir, trace, chunks))

    results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        hits = 0
        total_citations = 0
        valid_citations = 0

        for case, repo_dir, trace, chunks in prepared:
            retrieved = retrieve(trace, chunks, top_k=top_k, mode=mode, repo_dir=repo_dir)
            if _check_recall([c.file for c in retrieved], case["root_cause_file"]):
                hits += 1

            if with_llm:
                diagnosis = diagnose(trace, retrieved)
                valid, _ = filter_valid_citations(repo_dir, diagnosis.citations)
                total_citations += len(diagnosis.citations)
                valid_citations += len(valid)

        n = len(prepared)
        results[mode] = {
            "cases": n,
            "recall_at_k": hits / n,
            "valid_citations": valid_citations,
            "total_citations": total_citations,
            "citation_rate": (valid_citations / total_citations) if total_citations else None,
        }

    return results


def _print_table(results: dict[str, dict[str, Any]], top_k: int, with_llm: bool) -> None:
    header = f"{'Mode':<20} | {'Recall@' + str(top_k):<10} | {'Valid Citations':<18}"
    print(header)
    print("-" * len(header))
    for mode, stats in results.items():
        recall_str = f"{stats['recall_at_k'] * 100:.1f}%"
        if with_llm and stats["citation_rate"] is not None:
            cite_str = (
                f"{stats['valid_citations']}/{stats['total_citations']} "
                f"({stats['citation_rate'] * 100:.1f}%)"
            )
        else:
            cite_str = "skipped"
        print(f"{mode:<20} | {recall_str:<10} | {cite_str:<18}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DevDocs Agent retrieval & citations.")
    parser.add_argument(
        "--benchmark",
        default="evals/benchmark.json",
        help="Path to benchmark JSON file.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-K chunks for Recall@K.")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Also call Gemini diagnose() and measure verified citation rate.",
    )
    args = parser.parse_args()

    results = run_evaluation(
        benchmark_path=args.benchmark,
        top_k=args.top_k,
        with_llm=args.with_llm,
    )
    _print_table(results, top_k=args.top_k, with_llm=args.with_llm)


if __name__ == "__main__":
    main()

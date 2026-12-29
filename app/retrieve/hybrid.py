from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.schemas import Chunk, Trace

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_MODEL_CACHE: dict[str, SentenceTransformer] = {}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _get_model(model_name: str = DEFAULT_EMBED_MODEL) -> SentenceTransformer:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _chunk_text(chunk: Chunk) -> str:
    return f"{chunk.file} {chunk.symbol}\n{chunk.code}"


def _build_query(trace: Trace) -> str:
    frame_hints = " ".join(f"{f.file} {f.function}" for f in trace.frames)
    return f"{trace.exception_type}: {trace.message} {frame_hints}".strip()


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _find_traced_indices(trace: Trace, chunks: Sequence[Chunk]) -> list[int]:
    """Return chunk indices matching any frame's file and line range."""
    matched: list[int] = []
    seen: set[int] = set()

    for frame in trace.frames:
        frame_file = _normalize_path(frame.file)
        for idx, chunk in enumerate(chunks):
            if idx in seen:
                continue
            chunk_file = _normalize_path(chunk.file)
            same_file = chunk_file == frame_file or chunk_file.endswith(
                f"/{frame_file}"
            )
            if same_file and chunk.start_line <= frame.line <= chunk.end_line:
                matched.append(idx)
                seen.add(idx)

    return matched


def _bm25_rank(query: str, chunks: Sequence[Chunk]) -> list[int]:
    tokenized_corpus = [_tokenize(_chunk_text(c)) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(query))
    return [int(i) for i in np.argsort(scores)[::-1]]


def _faiss_rank(
    query: str,
    chunks: Sequence[Chunk],
    model_name: str = DEFAULT_EMBED_MODEL,
    batch_size: int = 16,
) -> list[int]:
    model = _get_model(model_name)
    texts = [_chunk_text(c) for c in chunks]

    doc_embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    query_embedding = model.encode(
        [query],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    dim = doc_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product on normalized vectors == cosine
    index.add(doc_embeddings)

    _, indices = index.search(query_embedding, len(chunks))
    return [int(i) for i in indices[0] if i >= 0]


def _rrf_merge(
    rankings: Sequence[Sequence[int]],
    k: int = 60,
) -> list[int]:
    """Merge multiple ranked index lists with Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return [idx for idx, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def retrieve(
    trace: Trace,
    chunks: list[Chunk],
    top_k: int = 5,
    mode: str = "hybrid_with_trace",
    repo_dir: str | Path | None = None,
    model_name: str = DEFAULT_EMBED_MODEL,
    batch_size: int = 16,
) -> list[Chunk]:
    """
    Retrieve the top_k most relevant chunks for a Trace.

    Modes (useful for evaluation comparisons):
        - "trace_only": only chunks matching traced frames.
        - "bm25": BM25 lexical ranking only.
        - "hybrid": BM25 + FAISS merged with RRF.
        - "hybrid_with_trace": traced frames first, then hybrid RRF.
    """
    if not chunks or top_k <= 0:
        return []

    query = _build_query(trace)
    selected: list[int] = []
    seen: set[int] = set()

    def _add(indices: Sequence[int]) -> None:
        for idx in indices:
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
                if len(selected) >= top_k:
                    break

    if mode in {"trace_only", "hybrid_with_trace"}:
        _add(_find_traced_indices(trace, chunks))
        if mode == "trace_only" or len(selected) >= top_k:
            return [chunks[i] for i in selected]

    if mode == "bm25":
        _add(_bm25_rank(query, chunks))
    elif mode in {"hybrid", "hybrid_with_trace"}:
        bm25_order = _bm25_rank(query, chunks)
        faiss_order = _faiss_rank(
            query, chunks, model_name=model_name, batch_size=batch_size
        )
        _add(_rrf_merge([bm25_order, faiss_order]))
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    return [chunks[i] for i in selected]

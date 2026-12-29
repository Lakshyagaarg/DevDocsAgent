from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from app.pipeline import (
    DiagnosisResult,
    RepairResult,
    diagnose_local_repo,
    repair_local_repo,
    run_diagnosis_pipeline,
)
from app.schemas import Frame, Trace


def _parse_frames(raw_frames: str) -> list[Frame]:
    """Parse lines formatted as 'file:line:function' into Frame objects."""
    frames: list[Frame] = []
    for idx, line in enumerate(raw_frames.splitlines(), start=1):
        entry = line.strip()
        if not entry:
            continue
        parts = entry.rsplit(":", 2)
        if len(parts) != 3:
            raise ValueError(
                f"Frame line {idx} must be 'file:line:function', got: {entry}"
            )
        file_path, line_str, func_name = (p.strip() for p in parts)
        if not line_str.isdigit() or int(line_str) < 1:
            raise ValueError(f"Frame line {idx} has an invalid line number: {line_str}")
        frames.append(Frame(file=file_path, line=int(line_str), function=func_name))
    return frames


def _render_diagnosis(result: DiagnosisResult) -> None:
    st.subheader("Diagnosis")
    st.write(result.diagnosis.explanation)

    m1, m2, m3 = st.columns(3)
    m1.metric("Indexed chunks", len(result.chunks))
    m2.metric("Verified citations", len(result.valid_citations))
    m3.metric("Rejected citations", len(result.rejected_citations))

    st.subheader("Verified Citations")
    if result.valid_citations:
        for c in result.valid_citations:
            with st.expander(f"{c.file}:{c.start_line}-{c.end_line}", expanded=True):
                st.code(c.snippet, language="python")
    else:
        st.warning("No verified citations returned.")

    if result.rejected_citations:
        st.subheader("Rejected Citations")
        for c, reason in result.rejected_citations:
            with st.expander(f"{c.file}:{c.start_line}-{c.end_line} — {reason}"):
                st.code(c.snippet, language="python")

    with st.expander("Retrieved chunks sent to LLM"):
        for chunk in result.retrieved_chunks:
            st.markdown(
                f"**{chunk.symbol}** (`{chunk.file}:{chunk.start_line}-{chunk.end_line}`)"
            )
            st.code(chunk.code, language="python")


def _render_repair(repair: RepairResult) -> None:
    st.divider()
    st.subheader("Verification Status")
    if repair.status == "verified":
        st.success(f"Status: {repair.status} — {repair.reason}")
    else:
        st.warning(f"Status: {repair.status} — {repair.reason}")

    st.subheader("Generated Reproduction Test")
    if repair.repro_test is not None:
        st.caption(f"File: `{repair.repro_test.file_path}` — {repair.repro_test.rationale}")
        st.code(repair.repro_test.code, language="python")
    else:
        st.info("No reproduction test generated.")

    st.subheader("Generated Patch Diff")
    if repair.patch is not None:
        st.caption(f"Summary: {repair.patch.summary}")
        st.code(repair.patch.diff, language="diff")
    else:
        st.info("No patch generated.")


def main() -> None:
    st.set_page_config(page_title="DevDocs Agent", layout="wide")
    st.title("DevDocs Agent")
    st.caption("Stack trace diagnosis, reproduction test, and patch diff preview")

    with st.sidebar:
        st.header("Source & Mode")
        run_mode = st.radio(
            "Pipeline action",
            ["Diagnose only", "Diagnose + Test + Patch"],
        )
        source_mode = st.radio("Repository source", ["Local path", "Git URL + SHA"])
        retrieval_mode = st.selectbox(
            "Retrieval mode",
            ["hybrid_with_trace", "hybrid", "bm25", "trace_only"],
        )
        top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=3)

    if source_mode == "Local path":
        repo_path = st.text_input("Local repository path", value=".")
        repo_url = ""
        commit_sha = ""
    else:
        repo_url = st.text_input(
            "Git repository URL",
            placeholder="https://github.com/psf/requests.git",
        )
        commit_sha = st.text_input(
            "Commit SHA",
            placeholder="411597aec6a58dd07c89e27edfd3c092fc5a9cb8",
        )
        repo_path = ""

    col1, col2 = st.columns([1, 2])
    with col1:
        exception_type = st.text_input("Exception type", value="ValueError")
    with col2:
        message = st.text_input(
            "Exception message", value="max_lines must be greater than 0"
        )

    raw_frames = st.text_area(
        "Stack frames (one per line: file:line:function)",
        value="app/ingest/chunker.py:205:chunk_repo",
        height=120,
    )

    button_label = "Diagnose" if run_mode == "Diagnose only" else "Generate Test & Patch"
    if st.button(button_label, type="primary"):
        try:
            frames = _parse_frames(raw_frames)
            trace = Trace(
                exception_type=exception_type.strip(),
                message=message.strip(),
                frames=frames,
            )

            with st.spinner("Running pipeline..."):
                if run_mode == "Diagnose + Test + Patch":
                    if source_mode != "Local path":
                        raise ValueError(
                            "Full test/patch generation currently uses 'Local path'. "
                            "Clone the commit locally or use 'Diagnose only' for Git URL + SHA."
                        )
                    repair_res = repair_local_repo(
                        repo_dir=repo_path.strip(),
                        trace=trace,
                        top_k=top_k,
                        mode=retrieval_mode,
                    )
                    st.session_state["last_diag"] = repair_res.diagnosis_result
                    st.session_state["last_repair"] = repair_res
                else:
                    if source_mode == "Local path":
                        diag_res = diagnose_local_repo(
                            repo_dir=repo_path.strip(),
                            trace=trace,
                            top_k=top_k,
                            mode=retrieval_mode,
                        )
                    else:
                        diag_res = run_diagnosis_pipeline(
                            repo_url=repo_url.strip(),
                            commit_sha=commit_sha.strip(),
                            trace=trace,
                            top_k=top_k,
                            mode=retrieval_mode,
                        )
                    st.session_state["last_diag"] = diag_res
                    st.session_state.pop("last_repair", None)

            st.session_state.pop("last_error", None)
        except Exception as exc:
            st.session_state.pop("last_diag", None)
            st.session_state.pop("last_repair", None)
            st.session_state["last_error"] = str(exc)

    if "last_error" in st.session_state:
        st.error(f"Pipeline failed: {st.session_state['last_error']}")

    diag: DiagnosisResult | None = st.session_state.get("last_diag")
    if diag is not None:
        st.divider()
        _render_diagnosis(diag)

    repair: RepairResult | None = st.session_state.get("last_repair")
    if repair is not None:
        _render_repair(repair)


if __name__ == "__main__":
    main()

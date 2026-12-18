"""Automated tests for Week 3 (Module 3: parent-window RAG, coverage, persistence, retrieval)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.rag_index import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_SIZE_TOKENS,
    DEFAULT_DOCX_PATH,
    EVALUATION_QUESTIONS,
    MINILM_MAX_WORDPIECE_TOKENS,
    SAFE_WINDOW_TOTAL_LIMIT,
    build_index,
    chunk_guideline_text,
    count_tiktoken_tokens,
    extract_docx_to_text,
    load_embedding_model,
    query_guidelines,
    split_chunk_into_embedding_windows,
    verify_persistence_fresh_process,
)


@pytest.fixture(scope="module")
def shared_embeddings():
    embeddings, load_lat, dim = load_embedding_model()
    return embeddings, load_lat, dim


def test_docx_extraction_preserves_content_and_disclaimer(tmp_path: Path):
    before_hash = hashlib.sha256(DEFAULT_DOCX_PATH.read_bytes()).hexdigest()
    out_txt = tmp_path / "mrna_safety_guidelines.txt"
    text = extract_docx_to_text(DEFAULT_DOCX_PATH, out_txt)

    assert out_txt.exists()
    after_hash = hashlib.sha256(DEFAULT_DOCX_PATH.read_bytes()).hexdigest()
    assert before_hash == after_hash, "Source DOCX must never be modified."

    for expected in [
        "Section 1: Storage and Handling Requirements",
        "Section 2: Dosing Guidance by Age Band",
        "Section 3: Contraindications and Warnings",
        "Section 4: Adverse Event Documentation",
        "Do not present it, or any report your pipeline generates from it, as real clinical or regulatory guidance.",
        "End of Document.",
    ]:
        assert expected in text


def test_logical_token_chunking_size_overlap_and_bounds(tmp_path: Path):
    text = extract_docx_to_text(DEFAULT_DOCX_PATH, tmp_path / "guidelines.txt")
    chunks = chunk_guideline_text(
        text,
        chunk_size=CHUNK_SIZE_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
    )
    assert len(chunks) == 5

    token_counts = [count_tiktoken_tokens(c) for c in chunks]
    assert all(count <= CHUNK_SIZE_TOKENS for count in token_counts)
    assert all(300 <= count <= 500 for count in token_counts[:-1])

    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_words = set(prev_chunk.split()[-45:])
        next_words = set(next_chunk.split()[:45])
        assert len(prev_words & next_words) > 0

    with pytest.raises(ValueError, match="chunk_size must be in \\[300, 500\\]"):
        chunk_guideline_text(text, chunk_size=200, chunk_overlap=20)
    with pytest.raises(ValueError, match="empty"):
        chunk_guideline_text("   ")


def test_embedding_windows_within_wordpiece_limit_and_full_coverage(tmp_path: Path, shared_embeddings):
    embeddings, load_lat, dim = shared_embeddings
    assert load_lat >= 0.0
    assert dim == 384

    raw_text = extract_docx_to_text(DEFAULT_DOCX_PATH, tmp_path / "guidelines.txt")
    logical_chunks = chunk_guideline_text(raw_text)

    all_window_texts: list[str] = []
    for idx, chunk in enumerate(logical_chunks):
        windows, diag = split_chunk_into_embedding_windows(
            logical_chunk=chunk,
            parent_chunk_index=idx,
            embeddings=embeddings,
            raw_text=raw_text,
        )
        assert diag["all_windows_within_256"] is True
        assert diag["full_non_whitespace_coverage"] is True
        for w in windows:
            assert w["window_wordpiece_tokens"] <= SAFE_WINDOW_TOTAL_LIMIT
            assert w["window_wordpiece_tokens"] < MINILM_MAX_WORDPIECE_TOKENS
            assert w["parent_chunk_index"] == idx
            assert w["source_section"]
            all_window_texts.append(w["window_text"])

    combined_windows = "\n".join(all_window_texts)
    # Confirm key tail & end-of-document phrases are fully represented in embedding windows.
    for required_phrase in [
        "Dose Adjustment for Elevated Biomarker Levels",
        "inflammatory biomarker level meaningfully above the normal reference range",
        "Defer" if False else "should have dosing deferred until the biomarker returns to a normal range",
        "Escalation Criteria",
        "End of Document.",
    ]:
        assert required_phrase in combined_windows


def test_build_index_and_fresh_process_persistence(tmp_path: Path, shared_embeddings):
    embeddings, _, _ = shared_embeddings
    txt_out = tmp_path / "mrna_safety_guidelines.txt"
    chroma_dir = tmp_path / "chroma_store"

    build_info = build_index(
        docx_path=DEFAULT_DOCX_PATH,
        txt_path=txt_out,
        persist_dir=chroma_dir,
        embeddings=embeddings,
        reset_store=True,
    )

    assert build_info["embedding_dim"] == 384
    assert build_info["logical_chunk_count"] == 5
    assert build_info["embedding_window_count"] > build_info["logical_chunk_count"]
    assert build_info["index_build_latency_s"] > 0.0
    assert build_info["vectorstore"]._collection.count() == build_info["embedding_window_count"]

    persistence = verify_persistence_fresh_process(
        question=EVALUATION_QUESTIONS[0]["question"],
        k=3,
        persist_dir=chroma_dir,
    )
    assert persistence["persisted_window_count"] == build_info["embedding_window_count"]
    assert persistence["query_latency_s"] > 0.0
    parent_ids = persistence["top_parent_chunk_indices"]
    assert len(parent_ids) == 3
    assert len(set(parent_ids)) == 3


def test_query_guidelines_dedup_five_domains_and_biomarker_retrieval(tmp_path: Path, shared_embeddings):
    embeddings, _, _ = shared_embeddings
    build_info = build_index(
        docx_path=DEFAULT_DOCX_PATH,
        txt_path=tmp_path / "mrna_safety_guidelines.txt",
        persist_dir=tmp_path / "chroma_store",
        embeddings=embeddings,
        reset_store=True,
    )
    store = build_info["vectorstore"]
    logical_chunks_set = set(build_info["logical_chunks"])

    expected_keywords = {
        "storage": ("-25c", "refrigerat", "ultra-low"),
        "dosing": ("micrograms", "age", "clinician review"),
        "contraindications": ("anaphylaxis", "contraindication", "precautions"),
        "biomarker_precautions": ("dose adjustment for elevated biomarker levels", "normal reference range"),
        "adverse_event_reporting": ("24 hours", "adverse event", "escalat"),
    }

    for item in EVALUATION_QUESTIONS:
        res = query_guidelines(item["question"], k=3, vectorstore=store)
        assert len(res["chunks"]) == 3
        assert len(res["results"]) == 3
        assert 0.0 < res["query_latency_s"] < 5.0

        # Must return 3 distinct original logical chunks (deduplicated by parent chunk).
        parent_indices = [r["metadata"]["parent_chunk_index"] for r in res["results"]]
        assert len(set(parent_indices)) == 3

        for r in res["results"]:
            assert r["content"] in logical_chunks_set
            assert r["metadata"]["source"]
            assert r["metadata"]["source_docx"]
            assert r["metadata"]["source_section"]
            assert r["metadata"]["window_wordpiece_tokens"] <= SAFE_WINDOW_TOTAL_LIMIT

        combined = " ".join(res["chunks"]).lower()
        assert any(kw in combined for kw in expected_keywords[item["topic"]])

        if item["topic"] == "biomarker_precautions":
            # Biomarker section must be matched cleanly in top results (not dropped by truncation).
            assert any(
                "Dose Adjustment for Elevated Biomarker Levels" in r["content"]
                for r in res["results"][:2]
            )

    with pytest.raises(ValueError, match="non-empty string"):
        query_guidelines("   ", k=3, vectorstore=store)
    with pytest.raises(ValueError, match="k must be >= 1"):
        query_guidelines("storage?", k=0, vectorstore=store)

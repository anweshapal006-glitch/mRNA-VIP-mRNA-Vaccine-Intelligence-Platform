"""Module 3 — Retrieval-Augmented Generation (RAG) Index & Retrieval Pipeline.

Extracts text strictly from the supplied educational reference DOCX
(data/Moderna_mRNA_Safety_Guidelines.docx), creates logical 350-token chunks
(cl100k_base, 50-token overlap), splits each logical chunk into safe WordPiece
embedding windows (<=220 content tokens, well within all-MiniLM-L6-v2's
256-token limit) so zero source text is truncated, stores windows in persistent
ChromaDB, deduplicates retrieval by parent logical chunk, and measures
model-loading, index-building, and query latencies separately.

Educational prototype only — does not generate clinical guidance.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Use workspace-local .venv/model_cache when present so offline runs work cleanly.
_LOCAL_CACHE_ROOT = Path(__file__).resolve().parent.parent / ".venv" / "model_cache"
if _LOCAL_CACHE_ROOT.exists():
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(_LOCAL_CACHE_ROOT / "tiktoken"))
    os.environ.setdefault("HF_HOME", str(_LOCAL_CACHE_ROOT / "huggingface"))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import docx
import tiktoken
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import TokenTextSplitter

DEFAULT_DOCX_PATH = Path("data/Moderna_mRNA_Safety_Guidelines.docx")
DEFAULT_TXT_PATH = Path("data/mrna_safety_guidelines.txt")
PERSIST_DIR = Path("outputs/chroma_store")
COLLECTION_NAME = "mrna_safety_guidelines"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

TIKTOKEN_ENCODING = "cl100k_base"
CHUNK_SIZE_TOKENS = 350
CHUNK_OVERLAP_TOKENS = 50

MINILM_MAX_WORDPIECE_TOKENS = 256
# Conservative content-token limit so [CLS] + content + [SEP] <= 222 (safely < 240 < 256).
MAX_WINDOW_WORDPIECE_CONTENT_TOKENS = 220
WINDOW_OVERLAP_WORDPIECE_TOKENS = 32
SAFE_WINDOW_TOTAL_LIMIT = 240

EVALUATION_QUESTIONS: list[dict[str, str]] = [
    {
        "topic": "storage",
        "question": "What are the ultra-low temperature and refrigerated storage requirements for mRNA vials?",
    },
    {
        "topic": "dosing",
        "question": "What is the dosing guidance by age band and when do high doses require secondary clinician review?",
    },
    {
        "topic": "contraindications",
        "question": "What are the absolute contraindications and precautions requiring secondary review?",
    },
    {
        "topic": "biomarker_precautions",
        "question": "What precautions apply for patients with elevated inflammatory biomarker levels?",
    },
    {
        "topic": "adverse_event_reporting",
        "question": "What are the reporting thresholds and escalation criteria for adverse events?",
    },
]


def _iter_block_items(doc: DocxDocument):
    """Yield Paragraph and Table objects in exact document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def extract_docx_to_text(
    docx_path: str | Path = DEFAULT_DOCX_PATH,
    txt_path: str | Path = DEFAULT_TXT_PATH,
) -> str:
    """Extract all paragraphs and tables from the supplied DOCX into a reproducible TXT file."""
    src = Path(docx_path)
    if not src.exists():
        raise FileNotFoundError(f"Source guideline DOCX not found: {src}")

    doc = docx.Document(str(src))
    lines: list[str] = []

    for block in _iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            style_name = block.style.name if block.style else ""
            if style_name.startswith("Heading"):
                lines.append(f"\n## {text}" if style_name == "Heading 1" else f"\n### {text}")
            elif style_name == "List Paragraph":
                lines.append(f"- {text}")
            else:
                lines.append(text)
        elif isinstance(block, Table):
            for row in block.rows:
                cell_texts = [
                    " ".join(p.text.strip() for p in cell.paragraphs if p.text.strip())
                    for cell in row.cells
                ]
                non_empty = [c for c in cell_texts if c]
                if non_empty:
                    lines.append(" | ".join(non_empty))

    extracted = "\n".join(lines).strip() + "\n"
    out = Path(txt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(extracted, encoding="utf-8")
    return extracted


def count_tiktoken_tokens(text: str, encoding_name: str = TIKTOKEN_ENCODING) -> int:
    """Count tokens using tiktoken cl100k_base."""
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def chunk_guideline_text(
    text: str,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    chunk_overlap: int = CHUNK_OVERLAP_TOKENS,
    encoding_name: str = TIKTOKEN_ENCODING,
) -> list[str]:
    """Split guideline text into logical token-bounded chunks (350 tokens, 50 overlap)."""
    if not text or not text.strip():
        raise ValueError("Guideline text is empty; cannot create chunks.")
    if not (300 <= chunk_size <= 500):
        raise ValueError(f"chunk_size must be in [300, 500] per PRD, got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(f"Invalid chunk_overlap {chunk_overlap} for chunk_size {chunk_size}.")

    splitter = TokenTextSplitter(
        encoding_name=encoding_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(text)
    if not chunks:
        raise RuntimeError("Token splitter produced zero chunks.")
    return chunks


def load_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
) -> tuple[HuggingFaceEmbeddings, float, int]:
    """Load the sentence-transformer embedding model and measure load latency + dimension."""
    t0 = time.perf_counter()
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    sample_vec = embeddings.embed_query("dimension check")
    load_latency_s = round(time.perf_counter() - t0, 4)
    return embeddings, load_latency_s, len(sample_vec)


def _extract_heading_spans(raw_text: str) -> list[tuple[int, str]]:
    """Return sorted (char_offset, heading_title) pairs for markdown headings in raw_text."""
    spans: list[tuple[int, str]] = []
    for match in re.finditer(r"^(#{2,3})\s+(.+)$", raw_text, flags=re.MULTILINE):
        spans.append((match.start(), match.group(2).strip()))
    return spans


def infer_source_section(
    raw_text: str,
    snippet: str,
    heading_spans: list[tuple[int, str]] | None = None,
) -> str:
    """Identify the document section(s) spanned by a chunk or window substring."""
    if heading_spans is None:
        heading_spans = _extract_heading_spans(raw_text)
    if not heading_spans:
        return "Document Body"

    probe = snippet.strip()
    start_idx = raw_text.find(probe)
    if start_idx == -1 and len(probe) > 80:
        start_idx = raw_text.find(probe[:80])
    if start_idx == -1 and len(probe) > 40:
        start_idx = raw_text.find(probe[len(probe) // 4 : len(probe) // 4 + 40])
    if start_idx == -1:
        return "Document Header / General"

    end_idx = start_idx + len(probe)
    active_before = [title for pos, title in heading_spans if pos <= start_idx]
    inside = [title for pos, title in heading_spans if start_idx < pos < end_idx]

    ordered: list[str] = []
    if active_before:
        ordered.append(active_before[-1])
    for title in inside:
        if title not in ordered:
            ordered.append(title)
    if not ordered:
        return "Document Header / Note to Students"
    return " | ".join(ordered)


def split_chunk_into_embedding_windows(
    logical_chunk: str,
    parent_chunk_index: int,
    embeddings: HuggingFaceEmbeddings,
    raw_text: str,
    max_content_tokens: int = MAX_WINDOW_WORDPIECE_CONTENT_TOKENS,
    overlap_tokens: int = WINDOW_OVERLAP_WORDPIECE_TOKENS,
    safe_total_limit: int = SAFE_WINDOW_TOTAL_LIMIT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split one logical chunk into overlapping WordPiece windows safely under 256 tokens.

    Uses BertTokenizerFast character offset mappings so every window is an exact
    verbatim substring of logical_chunk and 100% of non-whitespace characters are
    covered with zero WordPiece truncation.
    """
    if max_content_tokens <= overlap_tokens:
        raise ValueError("max_content_tokens must exceed overlap_tokens.")
    if safe_total_limit > MINILM_MAX_WORDPIECE_TOKENS:
        raise ValueError("safe_total_limit cannot exceed MiniLM 256-token limit.")

    client = getattr(embeddings, "_client", None)
    tokenizer = getattr(client, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("SentenceTransformer tokenizer is unavailable for windowing.")

    raw_wp_total = len(tokenizer.encode(logical_chunk, add_special_tokens=True, truncation=False))
    encoded = tokenizer(
        logical_chunk,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    offsets: list[tuple[int, int]] = [
        (int(s), int(e)) for s, e in encoded["offset_mapping"] if int(e) > int(s)
    ]
    if not offsets:
        raise ValueError(f"Logical chunk {parent_chunk_index} produced zero tokenizer offsets.")

    heading_spans = _extract_heading_spans(raw_text)
    windows: list[dict[str, Any]] = []
    covered_chars = [False] * len(logical_chunk)

    start_tok = 0
    window_idx = 0
    while start_tok < len(offsets):
        end_tok = min(len(offsets), start_tok + max_content_tokens)
        char_start = offsets[start_tok][0]
        char_end = offsets[end_tok - 1][1]
        window_text = logical_chunk[char_start:char_end]

        # Guard against re-tokenization boundary shifts exceeding safe_total_limit.
        wp_count = len(tokenizer.encode(window_text, add_special_tokens=True, truncation=False))
        while wp_count > safe_total_limit and end_tok > start_tok + 1:
            end_tok -= 1
            char_end = offsets[end_tok - 1][1]
            window_text = logical_chunk[char_start:char_end]
            wp_count = len(tokenizer.encode(window_text, add_special_tokens=True, truncation=False))

        if wp_count > MINILM_MAX_WORDPIECE_TOKENS:
            raise RuntimeError(
                f"Window {parent_chunk_index}.{window_idx} has {wp_count} WordPiece tokens (>256)."
            )

        for ci in range(char_start, char_end):
            covered_chars[ci] = True

        windows.append(
            {
                "parent_chunk_id": f"logical_chunk_{parent_chunk_index}",
                "parent_chunk_index": parent_chunk_index,
                "window_index": window_idx,
                "window_text": window_text,
                "parent_text": logical_chunk,
                "char_start": char_start,
                "char_end": char_end,
                "window_wordpiece_tokens": wp_count,
                "source_section": infer_source_section(raw_text, window_text, heading_spans),
            }
        )

        if end_tok >= len(offsets):
            break
        next_start = end_tok - overlap_tokens
        if next_start <= start_tok:
            next_start = end_tok
        start_tok = next_start
        window_idx += 1

    uncovered_non_ws = [
        idx
        for idx, ch in enumerate(logical_chunk)
        if not ch.isspace() and not covered_chars[idx]
    ]
    if uncovered_non_ws:
        raise RuntimeError(
            f"Logical chunk {parent_chunk_index} has {len(uncovered_non_ws)} uncovered characters."
        )

    parent_diag = {
        "parent_chunk_index": parent_chunk_index,
        "char_length": len(logical_chunk),
        "tiktoken_tokens": count_tiktoken_tokens(logical_chunk),
        "raw_parent_wordpiece_tokens": raw_wp_total,
        "raw_parent_would_truncate_without_windowing": raw_wp_total > MINILM_MAX_WORDPIECE_TOKENS,
        "window_count": len(windows),
        "max_window_wordpiece_tokens": max(w["window_wordpiece_tokens"] for w in windows),
        "min_window_wordpiece_tokens": min(w["window_wordpiece_tokens"] for w in windows),
        "all_windows_within_256": all(
            w["window_wordpiece_tokens"] <= MINILM_MAX_WORDPIECE_TOKENS for w in windows
        ),
        "full_non_whitespace_coverage": True,
        "source_section": infer_source_section(raw_text, logical_chunk, heading_spans),
    }
    return windows, parent_diag


def build_index(
    docx_path: str | Path = DEFAULT_DOCX_PATH,
    txt_path: str | Path = DEFAULT_TXT_PATH,
    persist_dir: str | Path = PERSIST_DIR,
    collection_name: str = COLLECTION_NAME,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    chunk_overlap: int = CHUNK_OVERLAP_TOKENS,
    embeddings: HuggingFaceEmbeddings | None = None,
    reset_store: bool = True,
) -> dict[str, Any]:
    """Extract DOCX, build 350-token logical chunks + <=220-WP windows, and persist in ChromaDB."""
    raw_text = extract_docx_to_text(docx_path=docx_path, txt_path=txt_path)
    logical_chunks = chunk_guideline_text(
        raw_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if embeddings is None:
        embeddings, model_load_latency_s, embedding_dim = load_embedding_model()
    else:
        model_load_latency_s = 0.0
        embedding_dim = len(embeddings.embed_query("dimension check"))

    all_windows: list[dict[str, Any]] = []
    parent_diagnostics: list[dict[str, Any]] = []
    for p_idx, chunk in enumerate(logical_chunks):
        windows, p_diag = split_chunk_into_embedding_windows(
            logical_chunk=chunk,
            parent_chunk_index=p_idx,
            embeddings=embeddings,
            raw_text=raw_text,
        )
        all_windows.extend(windows)
        parent_diagnostics.append(p_diag)

    persist_path = Path(persist_dir)
    if reset_store and persist_path.exists():
        shutil.rmtree(persist_path)
    persist_path.mkdir(parents=True, exist_ok=True)

    texts_to_embed = [w["window_text"] for w in all_windows]
    metadatas = [
        {
            "source": str(Path(txt_path).as_posix()),
            "source_docx": str(Path(docx_path).as_posix()),
            "source_section": w["source_section"],
            "parent_chunk_id": w["parent_chunk_id"],
            "parent_chunk_index": w["parent_chunk_index"],
            "window_index": w["window_index"],
            "window_wordpiece_tokens": w["window_wordpiece_tokens"],
            "parent_tiktoken_tokens": parent_diagnostics[w["parent_chunk_index"]]["tiktoken_tokens"],
            "parent_text": w["parent_text"],
            "truncated_by_minilm": False,
        }
        for w in all_windows
    ]
    ids = [f"chunk_{w['parent_chunk_index']}_win_{w['window_index']}" for w in all_windows]

    t_build = time.perf_counter()
    vectorstore = Chroma.from_texts(
        texts=texts_to_embed,
        embedding=embeddings,
        metadatas=metadatas,
        ids=ids,
        persist_directory=str(persist_path),
        collection_name=collection_name,
    )
    index_build_latency_s = round(time.perf_counter() - t_build, 4)

    stored_count = vectorstore._collection.count()
    if stored_count != len(all_windows):
        raise RuntimeError(
            f"Chroma collection count ({stored_count}) != embedding window count ({len(all_windows)})."
        )

    return {
        "vectorstore": vectorstore,
        "embeddings": embeddings,
        "extracted_text": raw_text,
        "logical_chunks": logical_chunks,
        "logical_chunk_count": len(logical_chunks),
        "windows": all_windows,
        "embedding_window_count": len(all_windows),
        "embedding_dim": embedding_dim,
        "parent_diagnostics": parent_diagnostics,
        "model_load_latency_s": model_load_latency_s,
        "index_build_latency_s": index_build_latency_s,
        "persist_dir": str(persist_path),
        "collection_name": collection_name,
    }


def open_persisted_store(
    persist_dir: str | Path = PERSIST_DIR,
    collection_name: str = COLLECTION_NAME,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> tuple[Chroma, float, float]:
    """Reopen an existing persisted ChromaDB collection without re-embedding."""
    persist_path = Path(persist_dir)
    if not persist_path.exists():
        raise FileNotFoundError(
            f"Persisted Chroma store not found at {persist_path}. Run build_index() first."
        )

    if embeddings is None:
        embeddings, model_load_latency_s, _ = load_embedding_model()
    else:
        model_load_latency_s = 0.0

    t_open = time.perf_counter()
    vectorstore = Chroma(
        persist_directory=str(persist_path),
        embedding_function=embeddings,
        collection_name=collection_name,
    )
    store_open_latency_s = round(time.perf_counter() - t_open, 4)
    return vectorstore, model_load_latency_s, store_open_latency_s


def query_guidelines(
    question: str,
    k: int = 3,
    vectorstore: Chroma | None = None,
    persist_dir: str | Path = PERSIST_DIR,
    collection_name: str = COLLECTION_NAME,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> dict[str, Any]:
    """Retrieve top-k distinct logical chunks by deduplicating matched embedding windows."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    model_load_latency_s = 0.0
    store_open_latency_s = 0.0
    if vectorstore is None:
        vectorstore, model_load_latency_s, store_open_latency_s = open_persisted_store(
            persist_dir=persist_dir,
            collection_name=collection_name,
            embeddings=embeddings,
        )

    total_windows = vectorstore._collection.count()
    fetch_k = min(total_windows, max(k * 5, total_windows))
    if fetch_k < 1:
        raise RuntimeError("ChromaDB collection is empty.")

    t_query = time.perf_counter()
    window_hits = vectorstore.similarity_search_with_score(question, k=fetch_k)
    query_latency_s = round(time.perf_counter() - t_query, 4)

    dedup_results: list[dict[str, Any]] = []
    seen_parents: set[int] = set()

    for doc, score in window_hits:
        meta = dict(doc.metadata)
        parent_idx = int(meta["parent_chunk_index"])
        if parent_idx in seen_parents:
            continue
        seen_parents.add(parent_idx)

        parent_text = meta.get("parent_text", doc.page_content)
        clean_meta = {
            "source": meta.get("source"),
            "source_docx": meta.get("source_docx"),
            "source_section": meta.get("source_section"),
            "parent_chunk_id": meta.get("parent_chunk_id"),
            "parent_chunk_index": parent_idx,
            "matched_window_index": int(meta.get("window_index", 0)),
            "window_wordpiece_tokens": int(meta.get("window_wordpiece_tokens", 0)),
            "parent_tiktoken_tokens": int(meta.get("parent_tiktoken_tokens", 0)),
        }
        dedup_results.append(
            {
                "rank": len(dedup_results) + 1,
                "content": parent_text,
                "matched_window_preview": doc.page_content[:220],
                "metadata": clean_meta,
                "distance": round(float(score), 4),
            }
        )
        if len(dedup_results) >= k:
            break

    return {
        "question": question,
        "k": k,
        "chunks": [item["content"] for item in dedup_results],
        "results": dedup_results,
        "candidate_windows_inspected": len(window_hits),
        "query_latency_s": query_latency_s,
        "model_load_latency_s": model_load_latency_s,
        "store_open_latency_s": store_open_latency_s,
    }


def verify_persistence_fresh_process(
    question: str,
    k: int = 3,
    persist_dir: str | Path = PERSIST_DIR,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Verify ChromaDB persistence by querying in a brand-new Python subprocess."""
    script = (
        "import json; "
        "from src.rag_index import open_persisted_store, query_guidelines; "
        f"store, m_lat, s_lat = open_persisted_store(persist_dir={str(persist_dir)!r}, "
        f"collection_name={collection_name!r}); "
        "count = store._collection.count(); "
        f"res = query_guidelines({question!r}, k={k}, vectorstore=store); "
        "print(json.dumps({"
        "'persisted_window_count': count, "
        "'model_load_latency_s': m_lat, "
        "'store_open_latency_s': s_lat, "
        "'query_latency_s': res['query_latency_s'], "
        "'top_parent_chunk_indices': [r['metadata']['parent_chunk_index'] for r in res['results']], "
        "'top_matched_sections': [r['metadata']['source_section'] for r in res['results']], "
        "'top_chunk_preview': res['chunks'][0][:160] if res['chunks'] else ''"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_week3_pipeline(
    docx_path: str | Path = DEFAULT_DOCX_PATH,
    txt_path: str | Path = DEFAULT_TXT_PATH,
    persist_dir: str | Path = PERSIST_DIR,
    eval_json_path: str | Path = "outputs/reports/rag_evaluation.json",
    eval_md_path: str | Path = "outputs/reports/rag_evaluation.md",
) -> dict[str, Any]:
    """Build parent-window RAG index, run 5 queries, verify persistence, and export logs."""
    build_info = build_index(
        docx_path=docx_path,
        txt_path=txt_path,
        persist_dir=persist_dir,
        reset_store=True,
    )
    vectorstore = build_info["vectorstore"]
    raw_text = build_info["extracted_text"]

    query_records: list[dict[str, Any]] = []
    for item in EVALUATION_QUESTIONS:
        res = query_guidelines(
            item["question"],
            k=3,
            vectorstore=vectorstore,
        )
        query_records.append(
            {
                "topic": item["topic"],
                "question": item["question"],
                "k": res["k"],
                "query_latency_s": res["query_latency_s"],
                "results": res["results"],
            }
        )

    persistence_check = verify_persistence_fresh_process(
        question=EVALUATION_QUESTIONS[0]["question"],
        k=3,
        persist_dir=persist_dir,
    )

    total_tiktoken = count_tiktoken_tokens(raw_text)
    max_window_wp = max(w["window_wordpiece_tokens"] for w in build_info["windows"])
    truncated_windows = sum(
        1 for w in build_info["windows"] if w["window_wordpiece_tokens"] > MINILM_MAX_WORDPIECE_TOKENS
    )

    report_payload: dict[str, Any] = {
        "source_docx": str(Path(docx_path).as_posix()),
        "extracted_txt": str(Path(txt_path).as_posix()),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimension": build_info["embedding_dim"],
        "minilm_max_wordpiece_tokens": MINILM_MAX_WORDPIECE_TOKENS,
        "chunking_config": {
            "tokenizer": TIKTOKEN_ENCODING,
            "logical_chunk_size_tokens": CHUNK_SIZE_TOKENS,
            "logical_chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
            "prd_range_tokens": "300-500",
            "embedding_window_max_content_wordpiece_tokens": MAX_WINDOW_WORDPIECE_CONTENT_TOKENS,
            "embedding_window_overlap_wordpiece_tokens": WINDOW_OVERLAP_WORDPIECE_TOKENS,
            "embedding_window_safe_total_limit": SAFE_WINDOW_TOTAL_LIMIT,
        },
        "corpus_stats": {
            "characters": len(raw_text),
            "words": len(raw_text.split()),
            "total_tiktoken_tokens": total_tiktoken,
            "logical_chunk_count": build_info["logical_chunk_count"],
            "embedding_window_count": build_info["embedding_window_count"],
            "max_window_wordpiece_tokens": max_window_wp,
            "windows_exceeding_minilm_256_limit": truncated_windows,
            "all_parent_chunks_100pct_covered": all(
                d["full_non_whitespace_coverage"] for d in build_info["parent_diagnostics"]
            ),
        },
        "parent_chunk_diagnostics": build_info["parent_diagnostics"],
        "window_diagnostics": [
            {
                "parent_chunk_index": w["parent_chunk_index"],
                "window_index": w["window_index"],
                "wordpiece_tokens_with_special": w["window_wordpiece_tokens"],
                "source_section": w["source_section"],
                "window_preview": w["window_text"][:140],
            }
            for w in build_info["windows"]
        ],
        "latencies_s": {
            "model_load_latency_s": build_info["model_load_latency_s"],
            "index_build_latency_s": build_info["index_build_latency_s"],
            "mean_query_latency_s": round(
                sum(q["query_latency_s"] for q in query_records) / len(query_records), 4
            ),
            "per_query_latencies_s": {
                q["topic"]: q["query_latency_s"] for q in query_records
            },
        },
        "selectivity_limitation": (
            f"The supplied guideline document contains {total_tiktoken} cl100k_base tokens "
            f"({len(raw_text.split())} words), producing {build_info['logical_chunk_count']} logical chunks "
            f"split into {build_info['embedding_window_count']} non-truncated WordPiece embedding windows. "
            f"Deduplicated k=3 retrieval still returns 3/{build_info['logical_chunk_count']} logical chunks "
            "per query (60% of the corpus), which keeps recall high while limiting corpus-level selectivity."
        ),
        "queries": query_records,
        "persistence_verification": persistence_check,
    }

    json_out = Path(eval_json_path)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Module 3 — RAG Index Evaluation Report (Parent-Window Embedding)",
        "",
        "## Corpus, Logical Chunks & Embedding Windows",
        f"- **Source DOCX:** `{report_payload['source_docx']}`",
        f"- **Extracted Text:** `{report_payload['extracted_txt']}` ({len(raw_text)} chars, {len(raw_text.split())} words, {total_tiktoken} `cl100k_base` tokens)",
        f"- **Logical Chunking:** `chunk_size={CHUNK_SIZE_TOKENS}`, `chunk_overlap={CHUNK_OVERLAP_TOKENS}` (`{TIKTOKEN_ENCODING}`)",
        f"- **Logical Parent Chunks:** `{build_info['logical_chunk_count']}`",
        f"- **Embedding Windows (<=220 content WordPiece tokens, overlap 32):** `{build_info['embedding_window_count']}`",
        f"- **Embedding Model:** `{EMBEDDING_MODEL_NAME}` (dimension: `{build_info['embedding_dim']}`, max WordPiece length: `{MINILM_MAX_WORDPIECE_TOKENS}`)",
        f"- **Max Observed Window WordPiece Tokens (w/ Special):** `{max_window_wp}` | **Truncated Windows:** `{truncated_windows}/{build_info['embedding_window_count']}`",
        "",
        "## Parent Chunk Coverage & Window Breakdown",
        "| Parent Chunk | `cl100k_base` Tokens | Raw WP Tokens (If Unsplit) | Windows | Max Window WP | Covered 100%? |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for d in build_info["parent_diagnostics"]:
        md_lines.append(
            f"| {d['parent_chunk_index']} | {d['tiktoken_tokens']} | "
            f"{d['raw_parent_wordpiece_tokens']} | {d['window_count']} | "
            f"{d['max_window_wordpiece_tokens']} | "
            f"{'Yes' if d['full_non_whitespace_coverage'] else 'No'} |"
        )

    md_lines.extend(
        [
            "",
            "## Latency Breakdown (Separated)",
            f"- **Model Load Latency:** `{build_info['model_load_latency_s']:.4f}s`",
            f"- **Index Build Latency:** `{build_info['index_build_latency_s']:.4f}s`",
            f"- **Mean Steady-State Query Latency (k=3 deduplicated):** `{report_payload['latencies_s']['mean_query_latency_s']:.4f}s`",
            "",
            "## Five Topical Retrieval Queries (k=3 Distinct Logical Chunks)",
            "| Topic | Question | Query Latency (s) | Top-3 Parent Chunks | Top-1 Matched Section |",
            "|---|---|---:|---|---|",
        ]
    )
    for q in query_records:
        p_idxs = [str(r["metadata"]["parent_chunk_index"]) for r in q["results"]]
        top1_sec = q["results"][0]["metadata"]["source_section"]
        md_lines.append(
            f"| {q['topic']} | {q['question']} | {q['query_latency_s']:.4f} | {', '.join(p_idxs)} | {top1_sec} |"
        )

    md_lines.extend(
        [
            "",
            "## Fresh-Process ChromaDB Persistence Verification",
            f"- **Persisted Embedding Window Count:** `{persistence_check['persisted_window_count']}`",
            f"- **Fresh Process Model Load Latency:** `{persistence_check['model_load_latency_s']:.4f}s`",
            f"- **Fresh Process Store Open Latency:** `{persistence_check['store_open_latency_s']:.4f}s`",
            f"- **Fresh Process Query Latency:** `{persistence_check['query_latency_s']:.4f}s`",
            f"- **Top Distinct Parent Chunk Indices:** `{persistence_check['top_parent_chunk_indices']}`",
        ]
    )

    md_out = Path(eval_md_path)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report_payload


if __name__ == "__main__":
    summary = run_week3_pipeline()
    print(f"Logical chunks: {summary['corpus_stats']['logical_chunk_count']}")
    print(f"Embedding windows: {summary['corpus_stats']['embedding_window_count']}")
    print(f"Embedding dim: {summary['embedding_dimension']}")
    print(
        f"Max window WordPiece tokens: {summary['corpus_stats']['max_window_wordpiece_tokens']} "
        f"(truncated windows: {summary['corpus_stats']['windows_exceeding_minilm_256_limit']})"
    )
    print("Latencies (s):", json.dumps(summary["latencies_s"], indent=2))
    print("Persistence check:", json.dumps(summary["persistence_verification"], indent=2))

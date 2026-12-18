# Module 3 — RAG Index Evaluation Report (Parent-Window Embedding)

## Corpus, Logical Chunks & Embedding Windows
- **Source DOCX:** `data/Moderna_mRNA_Safety_Guidelines.docx`
- **Extracted Text:** `data/mrna_safety_guidelines.txt` (6378 chars, 919 words, 1290 `cl100k_base` tokens)
- **Logical Chunking:** `chunk_size=350`, `chunk_overlap=50` (`cl100k_base`)
- **Logical Parent Chunks:** `5`
- **Embedding Windows (<=220 content WordPiece tokens, overlap 32):** `9`
- **Embedding Model:** `all-MiniLM-L6-v2` (dimension: `384`, max WordPiece length: `256`)
- **Max Observed Window WordPiece Tokens (w/ Special):** `222` | **Truncated Windows:** `0/9`

## Parent Chunk Coverage & Window Breakdown
| Parent Chunk | `cl100k_base` Tokens | Raw WP Tokens (If Unsplit) | Windows | Max Window WP | Covered 100%? |
|---|---:|---:|---:|---:|:---:|
| 0 | 350 | 349 | 2 | 222 | Yes |
| 1 | 350 | 366 | 2 | 222 | Yes |
| 2 | 350 | 352 | 2 | 222 | Yes |
| 3 | 350 | 353 | 2 | 222 | Yes |
| 4 | 90 | 94 | 1 | 94 | Yes |

## Latency Breakdown (Separated)
- **Model Load Latency:** `23.4343s`
- **Index Build Latency:** `0.7645s`
- **Mean Steady-State Query Latency (k=3 deduplicated):** `0.0345s`

## Five Topical Retrieval Queries (k=3 Distinct Logical Chunks)
| Topic | Question | Query Latency (s) | Top-3 Parent Chunks | Top-1 Matched Section |
|---|---|---:|---|---|
| storage | What are the ultra-low temperature and refrigerated storage requirements for mRNA vials? | 0.0386 | 0, 1, 2 | Note to Students | Section 1: Storage and Handling Requirements | 1.1 Ultra-Low Temperature Storage |
| dosing | What is the dosing guidance by age band and when do high doses require secondary clinician review? | 0.0359 | 2, 1, 3 | 2.1 General Dosing Principles | 2.2 Age-Banded Reference Doses |
| contraindications | What are the absolute contraindications and precautions requiring secondary review? | 0.0339 | 4, 3, 2 | 4.1 Reporting Thresholds | 4.2 Escalation Criteria |
| biomarker_precautions | What precautions apply for patients with elevated inflammatory biomarker levels? | 0.0293 | 2, 3, 4 | 2.2 Age-Banded Reference Doses | 2.3 Dose Adjustment for Elevated Biomarker Levels | Section 3: Contraindications and Warnings | 3.1 Absolute Contraindications |
| adverse_event_reporting | What are the reporting thresholds and escalation criteria for adverse events? | 0.0348 | 4, 3, 2 | 4.1 Reporting Thresholds | 4.2 Escalation Criteria |

## Fresh-Process ChromaDB Persistence Verification
- **Persisted Embedding Window Count:** `9`
- **Fresh Process Model Load Latency:** `22.1926s`
- **Fresh Process Store Open Latency:** `0.1369s`
- **Fresh Process Query Latency:** `0.0382s`
- **Top Distinct Parent Chunk Indices:** `[0, 1, 2]`

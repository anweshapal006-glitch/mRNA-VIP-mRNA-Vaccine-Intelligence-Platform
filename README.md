# mRNA-VIP — mRNA Vaccine Intelligence Platform

> **Educational Engineering Prototype Disclaimer:** This project uses 500 synthetic patient records and an educational mRNA safety reference guide for applied AI/ML engineering demonstration only. It is **not** a clinical system and must never be used for real medical decision-making, vaccine eligibility, or dosage determination.

## Current Project Status

- **Phase 1 (Setup):** Complete (`.venv`, unmodified source data in `data/`, `.gitignore`, `.env.example`, `requirements.txt`).
- **Week 1 (Module 1 — Data Pipeline & ML Risk Classifier):** Implemented, verified, and approved.
- **Week 2 (Module 2 — mRNA Sequence Self-Attention Engine):** Implemented, verified, and approved.
- **Week 3 (Module 3 — RAG Retrieval Index):** Implemented, verified, and approved (`all-MiniLM-L6-v2` + persistent ChromaDB).
- **Week 4 (Modules 4–5 — Structured Report Generator & Dashboard):** Implemented and verified (`EducationalSafetyReport` + 3-panel `dashboard.png`).

## Environment Setup

```powershell
# 1. Create and activate the project virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install current module dependencies
pip install -r requirements.txt

# 3. Copy .env.example to .env when preparing Week 4 OpenAI integration (never commit .env)
Copy-Item .env.example .env
```

## Week 1 — Data Pipeline & ML Risk Classifier

- `src/data_pipeline.py`: Validates the 7 required CSV columns, preserves literal `"None"` categories, profiles missingness, and writes `data/patient_records_clean.csv` strictly for EDA.
- `src/risk_model.py`: Excludes `Patient_ID`, performs an 80/20 stratified train/test split (`random_state=42`), encapsulates median/mode imputation, `StandardScaler`, and categorical encoding inside a `ColumnTransformer` + `Pipeline`, selects via 5-fold `StratifiedKFold` CV on training data only across `LogisticRegression` and `RandomForestClassifier` with explicit ordinal vs one-hot encoding, and evaluates once on the held-out test set.

```powershell
.\.venv\Scripts\python.exe src\risk_model.py
.\.venv\Scripts\pytest.exe tests\test_ml_pipeline.py -v
```

## Week 2 — mRNA Sequence Self-Attention Engine

> **Educational Math Demo Only:** `src/attention.py` uses fixed-seed (`seed=42`) randomly initialized embeddings and $W_Q, W_K, W_V$ matrices. It is **not** a trained biological sequence model and does **not** predict vaccine effectiveness or safety.

- `src/attention.py`: Validates sequences of length `5–50` over `{A, C, G, U}`, computes $Q, K, V$ and scaled dot-product attention via PyTorch and NumPy, asserts every row sums to `1.0`, and saves `outputs/figures/attention_heatmap.png` and `outputs/reports/attention_outputs.npz`.

```powershell
.\.venv\Scripts\python.exe src\attention.py
.\.venv\Scripts\pytest.exe tests\test_attention.py -v
```

## Week 3 — Retrieval-Augmented Generation (RAG) Index

- `src/rag_index.py`: Extracts `data/Moderna_mRNA_Safety_Guidelines.docx` into `data/mrna_safety_guidelines.txt` (preserving all sections and the educational disclaimer), creates `5` logical `350`-token chunks (`cl100k_base`, `50`-token overlap), splits each logical chunk into non-truncated WordPiece embedding windows (`<= 220` content tokens / `<= 222` total tokens, `32`-token overlap, well under `all-MiniLM-L6-v2`'s `256`-token limit), persists `9` `384`-d embeddings in `outputs/chroma_store/`, deduplicates retrieval by parent logical chunk (`query_guidelines(question, k=3)`), separates model-load / index-build / steady-state query latencies, evaluates 5 topical queries, and verifies persistence in a fresh Python subprocess.

```powershell
.\.venv\Scripts\python.exe src\rag_index.py
.\.venv\Scripts\pytest.exe tests\test_rag_index.py -v
```

## Week 4 — Structured Report Generator & 3-Panel Dashboard

- `src/schemas.py` & `src/report_generator.py`: Integrates Module 1 (`outputs/risk_model.joblib`) and Module 3 (`outputs/chroma_store/`) with OpenAI (`langchain-openai`), wraps patient/retrieved text in `<untrusted_data>` delimiters, enforces `EducationalSafetyReport` Pydantic validation (max 1 retry), verifies verbatim citations & `mcg`→`mg` display conversion, and exports `.json`, `.md`, and `llm_latency.json` to `outputs/reports/`.
- `src/dashboard.py`: Builds `outputs/figures/dashboard.png` (≥150 DPI) with 3 panels directly from saved Module 1–4 artifacts.

```powershell
# Generate structured educational safety report (requires GROQ_API_KEY in .env)
.\.venv\Scripts\python.exe src\report_generator.py

# Generate 3-panel dashboard from saved module outputs
.\.venv\Scripts\python.exe src\dashboard.py

# Run complete Week 1-4 automated test suite
.\.venv\Scripts\pytest.exe -v
```

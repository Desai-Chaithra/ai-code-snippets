# Indian Statutory & Regulatory Compliance Assistant (RBI / SEBI / GST Circulars)

## 1. Overview
This project implements a 12-stage Retrieval-Augmented Generation (RAG) compliance assistant designed for Indian regulatory documents such as Reserve Bank of India (RBI), Securities and Exchange Board of India (SEBI), and Goods and Services Tax (GST) circulars. Regulatory texts combine numbered clauses, annexure tables, date-stamped amendments, and superseding instructions—making standard naive chunking and unranked vector search prone to stale or incomplete answers.

The application provides both a modular Python pipeline (`src/`) and a multi-tab **Gradio** (`6.x`) frontend (`src/app.py`) for document ingestion, interactive compliance Q&A with source inspection, automated evaluation, and telemetry monitoring.

## 2. End-to-End 12-Stage Pipeline

| Stage | Module | Role in Compliance RAG |
| :--- | :--- | :--- |
| **1. Ingestion** | `src/stage_01_02_ingest_chunk.py` | Loads `.pdf`, `.txt`, and `.md` circulars, normalizes whitespace, and extracts metadata (`regulator`, `circular_no`, `issue_date`, `effective_date`, `status`). |
| **2. Chunking** | `src/stage_01_02_ingest_chunk.py` | Splits documents by clause/section boundaries while keeping annexure tables and list items intact with overlap and parent circular metadata. |
| **3. Embeddings** | `src/stage_03_04_embed_store.py` | Generates dense vector representations for each chunk (supporting OpenAI embeddings or local SentenceTransformers/Ollama backends). |
| **4. Vector Storage** | `src/stage_03_04_embed_store.py` | Persists embeddings, text, and structured metadata in a local **ChromaDB** collection (`data/storage/chroma_db/`), supporting idempotent upsert and filtered queries. |
| **5. Query Processing** | `src/stage_05_06_query_retrieve.py` | Normalizes user questions, expands common Indian regulatory abbreviations (e.g., KYC, FEMA, ITC, LODR, GSTR-2B), and extracts metadata filter hints. |
| **6. Retrieval** | `src/stage_05_06_query_retrieve.py` | Queries ChromaDB using vector similarity and optional metadata filters (`regulator`, `status`), returning candidate chunks with similarity scores. |
| **7. Reranking** | `src/stage_07_rerank.py` | Re-scores candidate chunks with a cross-encoder or relevance scorer and applies recency/active-status weighting so active rules rank ahead of superseded notices. |
| **8. Context Preparation** | `src/stage_08_09_10_synth.py` | Deduplicates overlapping chunks, orders evidence cleanly, enforces a token/character budget, and attaches citation tags (`[C1]`, `[C2]`, ...). |
| **9. Augmentation** | `src/stage_08_09_10_synth.py` | Builds a grounded system and user prompt instructing the model to rely strictly on provided circular excerpts, cite sources, note date/amendment caveats, and abstain if unsupported. |
| **10. Generation** | `src/stage_08_09_10_synth.py` | Invokes the configured LLM (API or local model) to produce a structured compliance answer with explicit source references. |
| **11. Evaluation** | `src/stage_11_12_eval_monitor.py` | Runs offline/batch checks over sample Q&A cases measuring context relevance, groundedness/faithfulness, citation presence, and abstention accuracy. |
| **12. Monitoring** | `src/stage_11_12_eval_monitor.py` | Appends structured JSONL traces (`data/storage/telemetry.jsonl`) per query capturing stage latencies, retrieved scores, abstention rates, and lexical/topic query drift. |

## 3. Gradio Frontend (`src/app.py`)
The Gradio interface (`gr.Blocks`) organizes workflows into four focused tabs:
* **Ingestion & Indexing:** Upload circulars (`.pdf`, `.txt`, `.md`), assign regulator/date/status metadata, run Stages 1–4, and inspect indexed chunk counts.
* **Compliance Chat:** Ask regulatory questions with optional filters (`All`, `RBI`, `SEBI`, `GST`), view cited answers, and inspect rewritten queries, reranked chunks, and per-stage timings.
* **Evaluation:** Run evaluation against `data/sample_eval_dataset.json` (or custom test rows) to inspect per-question scores and aggregate metrics.
* **Monitoring:** View recent query telemetry, latency summaries, abstention ratios, and query drift indicators from `data/storage/telemetry.jsonl`.

## 4. Key Design Decisions & Caveats
* **Superseded vs. Active Circulars:** Regulatory history matters. Metadata flags (`active` vs. `superseded`) plus effective dates help surface current rules without erasing historical circulars needed for audit trails.
* **Strict Abstention on Missing Context:** Compliance guidance should not guess when relevant circulars are absent; prompts and evaluation explicitly test refusal/abstention behavior.
* **Disclaimer:** This tool is an engineering and research aid for regulatory document exploration—not a substitute for formal legal, chartered accountancy, or compliance sign-off.
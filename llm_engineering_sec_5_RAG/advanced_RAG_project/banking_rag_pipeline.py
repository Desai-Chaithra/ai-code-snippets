"""
End-to-End 12-Stage Banking RAG Pipeline (Beginner to Advanced).

Stages:
  1. Ingestion            -> Normalize raw banking policy/circular text and metadata
  2. Chunking             -> Split on numbered clauses with overlap and section metadata
  3. Embeddings           -> Compute L2-normalized vectors (offline feature-hashing default)
  4. Vector Storage       -> Store and query chunks with metadata filters and cosine similarity
  5. Query Processing     -> Normalize query, expand banking acronyms, infer domain filter
  6. Retrieval            -> Retrieve top-k candidate chunks matching domain/status filters
  7. Reranking            -> Re-score candidates using lexical + vector + active/recency boost
  8. Context Preparation  -> Deduplicate chunks, apply char budget, attach [C1], [C2] tags
  9. Augmentation         -> Build grounded prompt with citation and abstention rules
 10. Generation           -> Extractive/grounded synthesis from retrieved clauses (LLM-ready)
 11. Evaluation           -> Score abstention accuracy, citation presence, keyword & ground overlap
 12. Monitoring           -> Record per-stage latency, retrieval scores, abstention, and drift

Run:
  python banking_rag_pipeline.py
"""

from __future__ import annotations
import hashlib 
import json 
import re 
import time 
from collections import Counter 
from datetime import datetime, timezone 
from typing import Any 

import numpy as np 
from pydantic import BaseModel, Field 

# =======================================================
# Shared Schema & Sample Banking Knowledge Base
# =======================================================

class BankingChunk(BaseModel):
    chunk_id: str 
    doc_id: str
    source_title: str 
    domain: str 
    effective_year: int 
    status: str = "active"
    section: str = "General"
    text: str 
    embedding: list[float] = Field(default_factory=list)
    vector_store: float = 0.0
    rerank_score: float = 0.0

class ProcessedQuery(BaseModel):
    original_query: str 
    normalized_query: str
    expanded_query: str
    inferred_domain: str 
    expanded_terms: list[str] = Field(default_factory=list)

class PreparedContext(BaseModel):
    formatted_context: str
    selected_chunks: list[BankingChunk] = Field(default_factory=list)
    citation_map: dict[str, dict[str, Any]] = Field(default_factory=dict)
    total_chars: int = 0

class GeneratorAnswer(BaseModel):
    answer: str 
    abstained: bool = False
    citations_used: list[str] = Field(default_factory=list)

class EvalCaseResult(BaseModel):
    case_id: str 
    question: str 
    abstained: bool
    expected_abstain: bool
    abstention_correct: bool
    has_citations: bool
    keyword_coverage: float 
    grounding_overlap: float
    passed: bool

class TelemetryRecord(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    query: str
    domain_filter: str
    abstained: bool
    top_rerank_score: float
    retrieved_count: int
    stage_timings_ms: dict[str, float]
    total_latency_ms: float
    drift_score: float
    drift_alert: bool


SAMPLE_BANKING_DOCS: list[dict[str, Any]] = [
    {
        "doc_id": "rbi_kyc_2025",
        "source_title": "RBI Master Direction - Know Your Customer (KYC) & Re-KYC (2025)",
        "domain": "KYC",
        "effective_year": 2025,
        "status": "active",
        "text": (
            "1.1 Customer Risk Categorization: Banks must classify retail customers into Low, Medium, and High risk "
            "based on identity verification, transaction profile, and geographic exposure.\n"
            "1.2 Re-KYC Timelines: Periodic Re-KYC is required at least once every 10 years for Low-risk individuals, "
            "once every 8 years for Medium-risk customers, and once every 2 years for High-risk customers.\n"
            "1.3 Video-CIP (V-CIP): Banks may complete Customer Due Diligence via live Video-based Customer "
            "Identification Process using Aadhaar e-KYC or DigiLocker where permitted, with liveness and geo-checks."
        ),
    },
    {
        "doc_id": "rbi_kyc_2018_old",
        "source_title": "RBI Circular - Legacy Periodic Updation Schedule (2018) [SUPERSEDED]",
        "domain": "KYC",
        "effective_year": 2018,
        "status": "superseded",
        "text": (
            "2.1 Legacy Updation Note: Earlier operational guidance applied uniform branch-visit verification cycles "
            "prior to updated digital Re-KYC and V-CIP norms."
        ),
    },
    {
        "doc_id": "bank_payments_2025",
        "source_title": "Retail Digital Payments, NEFT/RTGS & UPI Dispute Policy (2025)",
        "domain": "PAYMENTS",
        "effective_year": 2025,
        "status": "active",
        "text": (
            "3.1 RTGS & NEFT Rails: RTGS supports real-time gross settlement for high-value transfers with a minimum "
            "floor of INR 2,00,000 for customer transactions and no upper ceiling set by RBI; NEFT settles in "
            "half-hourly batches round the clock.\n"
            "3.2 Failed UPI & Auto-Reversal: If a UPI payment fails and the customer account is debited without credit "
            "to the beneficiary, banks must auto-reverse the amount within T+1 day or pay prescribed delay compensation.\n"
            "3.3 Unauthorized Electronic Banking Liability: Prompt reporting by the customer reduces zero-liability "
            "exposure; delayed reporting increases customer liability based on account type and reporting window."
        ),
    },
    {
        "doc_id": "bank_loans_2025",
        "source_title": "Floating Rate Retail Loans, Reset & Key Facts Statement (KFS) Policy (2025)",
        "domain": "LOANS",
        "effective_year": 2025,
        "status": "active",
        "text": (
            "4.1 Key Facts Statement (KFS): Lenders must provide a standardized Key Facts Statement detailing Annual "
            "Percentage Rate (APR), benchmark rate, spread, reset periodicity, and penal charges before loan sanction.\n"
            "4.2 EMI vs Tenure Reset: At benchmark or spread reset dates, borrowers must receive clear communication "
            "on options to switch between EMI adjustment and loan tenure extension, along with any switch fee."
        ),
    },
]

# ==============================================================================
# Stage 1 & Stage 2: Ingestion & Clause-Aware Chunking
# ==============================================================================
CLAUSE_RE = re.compile(r"(?m)^(\d+\.\d+\s+[^:\n]+)")


def stage_01_ingest_documents(raw_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stage 1: Normalize whitespace and validate required metadata fields."""
    cleaned: list[dict[str, Any]] = []
    for doc in raw_docs:
        text = doc["text"].replace("\r\n", "\n").strip()
        text = re.sub(r"[ \t]+", " ", text)
        cleaned.append({**doc, "text": text})
    return cleaned


def stage_02_chunk_documents(
    docs: list[dict[str, Any]], max_chars: int = 450, overlap_chars: int = 60
) -> list[BankingChunk]:
    """Stage 2: Clause-aware chunking with sliding-window fallback."""
    chunks: list[BankingChunk] = []
    for doc in docs:
        text = doc["text"]
        matches = list(CLAUSE_RE.finditer(text))
        segments: list[tuple[str, str]] = []

        if not matches:
            segments.append(("General", text))
        else:
            for idx, match in enumerate(matches):
                start = match.start()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                segments.append((match.group(1).strip(), text[start:end].strip()))

        chunk_idx = 0
        for section_name, body in segments:
            if len(body) <= max_chars:
                pieces = [body]
            else:
                pieces = []
                pos = 0
                step = max(1, max_chars - overlap_chars)
                while pos < len(body):
                    pieces.append(body[pos : pos + max_chars].strip())
                    pos += step

            for piece in pieces:
                chunks.append(
                    BankingChunk(
                        chunk_id=f"{doc['doc_id']}_chk_{chunk_idx:03d}",
                        doc_id=doc["doc_id"],
                        source_title=doc["source_title"],
                        domain=doc["domain"],
                        effective_year=doc["effective_year"],
                        status=doc.get("status", "active"),
                        section=section_name,
                        text=piece,
                    )
                )
                chunk_idx += 1
    return chunks


# ==============================================================================
# Stage 3 & Stage 4: Embeddings & Vector Storage
# ==============================================================================
EMBED_DIM = 256


def stage_03_embed_text(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Stage 3: Deterministic L2-normalized embedding (swap with OpenAI/SentenceTransformer)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    if not tokens:
        return vec.tolist()

    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
        padded = f"#{tok}#"
        for i in range(len(padded) - 2):
            th = int(hashlib.sha1(padded[i : i + 3].encode("utf-8")).hexdigest(), 16)
            vec[th % dim] += 0.25

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


class stage_04_BankingVectorStore:
    """Stage 4: In-memory vector store with metadata filtering & cosine similarity."""

    def __init__(self) -> None:
        self._records: dict[str, BankingChunk] = {}

    def upsert(self, chunks: list[BankingChunk]) -> int:
        for chunk in chunks:
            emb = chunk.embedding or stage_03_embed_text(f"{chunk.section} {chunk.text}")
            self._records[chunk.chunk_id] = chunk.model_copy(update={"embedding": emb})
        return len(chunks)

    def count(self) -> int:
        return len(self._records)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 6,
        domain: str | None = None,
        status: str | None = None,
    ) -> list[BankingChunk]:
        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        scored: list[BankingChunk] = []

        for rec in self._records.values():
            if domain and domain != "ALL" and rec.domain.upper() != domain.upper():
                continue
            if status and rec.status.lower() != status.lower():
                continue

            d_vec = np.array(rec.embedding, dtype=np.float32)
            d_norm = float(np.linalg.norm(d_vec))
            sim = float(np.dot(q_vec, d_vec) / (q_norm * d_norm)) if (q_norm > 0 and d_norm > 0) else 0.0
            scored.append(rec.model_copy(update={"vector_score": max(0.0, sim)}))

        scored.sort(key=lambda item: item.vector_score, reverse=True)
        return scored[:top_k]


# ==============================================================================
# Stage 5 & Stage 6: Query Processing & Retrieval
# ==============================================================================
BANKING_ACRONYMS: dict[str, str] = {
    "kyc": "know your customer customer due diligence",
    "re-kyc": "periodic kyc updation risk categorization",
    "v-cip": "video based customer identification process aadhaar digilocker",
    "rtgs": "real time gross settlement high value transfer",
    "neft": "national electronic funds transfer batch settlement",
    "upi": "unified payments interface auto reversal t+1",
    "kfs": "key facts statement annual percentage rate apr spread",
    "emi": "equated monthly installment loan tenure reset",
}

DOMAIN_HINTS: dict[str, list[str]] = {
    "KYC": ["kyc", "re-kyc", "v-cip", "customer due diligence", "aadhaar", "digilocker"],
    "PAYMENTS": ["rtgs", "neft", "upi", "reversal", "transfer", "electronic banking"],
    "LOANS": ["loan", "kfs", "key facts statement", "apr", "emi", "tenure", "spread", "reset"],
}


def stage_05_process_query(query: str, explicit_domain: str | None = None) -> ProcessedQuery:
    """Stage 5: Normalize query, expand banking acronyms, and infer domain."""
    normalized = re.sub(r"\s+", " ", query.strip().lower())
    tokens = re.findall(r"[a-z0-9\-]+", normalized)

    expanded_terms: list[str] = []
    for tok in tokens:
        if tok in BANKING_ACRONYMS:
            expanded_terms.append(BANKING_ACRONYMS[tok])

    inferred_domain: str | None = None
    if explicit_domain and explicit_domain != "ALL":
        inferred_domain = explicit_domain.upper()
    else:
        best_hits = 0
        for dom, keywords in DOMAIN_HINTS.items():
            hits = sum(1 for kw in keywords if kw in normalized)
            if hits > best_hits:
                best_hits = hits
                inferred_domain = dom

    expanded_query = f"{query.strip()} {' '.join(expanded_terms)}".strip()
    return ProcessedQuery(
        original_query=query,
        normalized_query=normalized,
        expanded_query=expanded_query,
        inferred_domain=inferred_domain,
        expanded_terms=expanded_terms,
    )


def stage_06_retrieve_chunks(
    store: stage_04_BankingVectorStore,
    processed_query: ProcessedQuery,
    top_k: int = 6,
) -> list[BankingChunk]:
    """Stage 6: Retrieve candidate chunks using vector similarity."""
    q_emb = stage_03_embed_text(processed_query.expanded_query)
    return store.search(
        query_embedding=q_emb,
        top_k=top_k,
        domain=processed_query.inferred_domain,
        status=None,  # Keep superseded chunks in candidates so Stage 7 can demote them explicitly
    )


# ==============================================================================
# Stage 7: Reranking
# ==============================================================================
def stage_07_rerank_chunks(
    processed_query: ProcessedQuery,
    candidates: list[BankingChunk],
    top_k: int = 3,
) -> list[BankingChunk]:
    """Stage 7: Re-score candidates using vector similarity + lexical overlap + active/recency boost."""
    q_terms = set(re.findall(r"[a-z0-9]+", processed_query.expanded_query.lower()))
    if not q_terms:
        return candidates[:top_k]

    reranked: list[BankingChunk] = []
    for chunk in candidates:
        c_terms = set(re.findall(r"[a-z0-9]+", f"{chunk.section} {chunk.text}".lower()))
        lexical_overlap = len(q_terms & c_terms) / max(1, len(q_terms))
        status_multiplier = 1.0 if chunk.status == "active" else 0.45
        recency_bonus = max(0.0, (chunk.effective_year - 2018) * 0.015)

        score = (0.55 * chunk.vector_score + 0.45 * lexical_overlap + recency_bonus) * status_multiplier
        reranked.append(chunk.model_copy(update={"rerank_score": round(score, 4)}))

    reranked.sort(key=lambda item: item.rerank_score, reverse=True)
    return reranked[:top_k]


# ==============================================================================
# Stage 8, Stage 9 & Stage 10: Context Prep, Augmentation & Generation
# ==============================================================================
def stage_08_prepare_context(chunks: list[BankingChunk], max_chars: int = 2400) -> PreparedContext:
    """Stage 8: Deduplicate chunks, enforce character budget, and assign citation IDs."""
    seen_texts: set[str] = set()
    selected: list[BankingChunk] = []
    citation_map: dict[str, dict[str, Any]] = {}
    blocks: list[str] = []
    used_chars = 0

    for chunk in chunks:
        norm_key = re.sub(r"\s+", " ", chunk.text.strip().lower())
        if norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)

        cite_id = f"C{len(selected) + 1}"
        entry_text = (
            f"[{cite_id}] Source: {chunk.source_title} | Section: {chunk.section} "
            f"| Status: {chunk.status} ({chunk.effective_year})\n{chunk.text}"
        )
        if blocks and (used_chars + len(entry_text) > max_chars):
            break

        selected.append(chunk)
        citation_map[cite_id] = {
            "chunk_id": chunk.chunk_id,
            "source_title": chunk.source_title,
            "section": chunk.section,
            "status": chunk.status,
            "rerank_score": chunk.rerank_score,
        }
        blocks.append(entry_text)
        used_chars += len(entry_text)

    return PreparedContext(
        formatted_context="\n\n".join(blocks),
        selected_chunks=selected,
        citation_map=citation_map,
        total_chars=used_chars,
    )


def stage_09_augment_prompt(query: str, prepared: PreparedContext) -> str:
    """Stage 9: Construct a strict grounded prompt with citation and abstention instructions."""
    return (
        "SYSTEM RULES:\n"
        "- Answer strictly from the provided banking policy context.\n"
        "- Cite supporting clauses inline as [C1], [C2], etc.\n"
        "- If the context does not contain enough information, abstain clearly.\n\n"
        f"CONTEXT:\n{prepared.formatted_context}\n\n"
        f"USER QUESTION:\n{query}"
    )


def stage_10_generate_answer(
    processed_query: ProcessedQuery,
    prepared: PreparedContext,
    min_relevance_score: float = 0.14,
) -> GeneratedAnswer:
    """
    Stage 10: Grounded synthesis with abstention guard.
    (Replace the body with an LLM API call when wiring a chat model.)
    """
    if not prepared.selected_chunks:
        return GeneratedAnswer(
            answer="Insufficient banking policy context available to answer this question.",
            abstained=True,
            citations_used=[],
        )

    top_score = max(c.rerank_score for c in prepared.selected_chunks)
    q_content_tokens = {
        t for t in re.findall(r"[a-z0-9]+", processed_query.normalized_query) if len(t) > 3
    }
    context_tokens = set(re.findall(r"[a-z0-9]+", prepared.formatted_context.lower()))
    token_hit_ratio = (len(q_content_tokens & context_tokens) / len(q_content_tokens)) if q_content_tokens else 0.0

    if top_score < min_relevance_score or token_hit_ratio < 0.25:
        return GeneratedAnswer(
            answer=(
                "I cannot answer this from the available banking circulars and policies because "
                "the provided context does not cover this topic."
            ),
            abstained=True,
            citations_used=[],
        )

    matched_lines: list[str] = []
    citations_used: list[str] = []
    for idx, chunk in enumerate(prepared.selected_chunks, start=1):
        cite_tag = f"C{idx}"
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text) if s.strip()]
        best_sent = sentences[0] if sentences else chunk.text
        best_sent_hits = -1
        for sent in sentences:
            s_toks = set(re.findall(r"[a-z0-9]+", sent.lower()))
            hits = len(q_content_tokens & s_toks)
            if hits > best_sent_hits:
                best_sent_hits = hits
                best_sent = sent

        if best_sent_hits > 0 or idx == 1:
            matched_lines.append(f"- {best_sent} [{cite_tag}]")
            citations_used.append(cite_tag)

    if not matched_lines:
        return GeneratedAnswer(
            answer="The retrieved policy excerpts do not directly address the requested detail.",
            abstained=True,
            citations_used=[],
        )

    return GeneratedAnswer(
        answer="Based on the retrieved banking documents:\n" + "\n".join(matched_lines),
        abstained=False,
        citations_used=citations_used,
    )


# ==============================================================================
# Stage 11 & Stage 12: Evaluation & Monitoring
# ==============================================================================
def stage_11_evaluate_pipeline(
    run_fn: Any,
    eval_cases: list[dict[str, Any]],
) -> tuple[dict[str, float], list[EvalCaseResult]]:
    """Stage 11: Evaluate abstention accuracy, citation usage, keyword & context grounding."""
    results: list[EvalCaseResult] = []
    for case in eval_cases:
        out = run_fn(case["question"], domain_filter=case.get("domain", "ALL"))
        ans: GeneratedAnswer = out["answer"]
        ctx: PreparedContext = out["context"]

        expected_abstain = bool(case.get("should_abstain", False))
        abstention_correct = ans.abstained == expected_abstain
        has_citations = bool(ans.citations_used) if not expected_abstain else (len(ans.citations_used) == 0)

        keywords = [k.lower() for k in case.get("expected_keywords", [])]
        ans_lower = ans.answer.lower()
        if keywords:
            kw_cov = sum(1 for kw in keywords if kw in ans_lower) / len(keywords)
        else:
            kw_cov = 1.0 if ans.abstained else 0.0

        ans_tokens = set(re.findall(r"[a-z0-9]+", ans_lower))
        ctx_tokens = set(re.findall(r"[a-z0-9]+", ctx.formatted_context.lower()))
        grounding_overlap = (len(ans_tokens & ctx_tokens) / max(1, len(ans_tokens))) if ans_tokens else 0.0

        passed = abstention_correct and (expected_abstain or (kw_cov >= 0.4 and grounding_overlap >= 0.35))
        results.append(
            EvalCaseResult(
                case_id=case["id"],
                question=case["question"],
                abstained=ans.abstained,
                expected_abstain=expected_abstain,
                abstention_correct=abstention_correct,
                has_citations=has_citations,
                keyword_coverage=round(kw_cov, 3),
                grounding_overlap=round(grounding_overlap, 3),
                passed=passed,
            )
        )

    n = max(1, len(results))
    summary = {
        "total_cases": float(len(results)),
        "pass_rate": round(sum(1 for r in results if r.passed) / n, 3),
        "abstention_accuracy": round(sum(1 for r in results if r.abstention_correct) / n, 3),
        "avg_keyword_coverage": round(sum(r.keyword_coverage for r in results) / n, 3),
        "avg_grounding_overlap": round(sum(r.grounding_overlap for r in results) / n, 3),
    }
    return summary, results


class stage_12_TelemetryMonitor:
    """Stage 12: Tracks stage latencies, abstention rate, and lexical query drift."""

    def __init__(self, drift_threshold: float = 0.80) -> None:
        self.drift_threshold = drift_threshold
        self.records: list[TelemetryRecord] = []
        self._baseline_tokens: Counter[str] = Counter()

    def _compute_drift(self, query: str) -> tuple[float, bool]:
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not self._baseline_tokens:
            self._baseline_tokens.update(q_tokens)
            return 0.0, False

        base_set = set(self._baseline_tokens.keys())
        novel_ratio = (len(q_tokens - base_set) / len(q_tokens)) if q_tokens else 0.0
        self._baseline_tokens.update(q_tokens)
        drift_score = round(novel_ratio, 3)
        return drift_score, drift_score >= self.drift_threshold

    def log(
        self,
        query: str,
        domain_filter: str,
        answer: GeneratedAnswer,
        reranked_chunks: list[BankingChunk],
        stage_timings_ms: dict[str, float],
        total_latency_ms: float,
    ) -> TelemetryRecord:
        top_score = max((c.rerank_score for c in reranked_chunks), default=0.0)
        drift_score, drift_alert = self._compute_drift(query)
        rec = TelemetryRecord(
            query=query,
            domain_filter=domain_filter,
            abstained=answer.abstained,
            top_rerank_score=top_score,
            retrieved_count=len(reranked_chunks),
            stage_timings_ms=stage_timings_ms,
            total_latency_ms=round(total_latency_ms, 3),
            drift_score=drift_score,
            drift_alert=drift_alert,
        )
        self.records.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        if not self.records:
            return {"queries": 0}
        n = len(self.records)
        return {
            "queries": n,
            "avg_latency_ms": round(sum(r.total_latency_ms for r in self.records) / n, 3),
            "abstention_rate": round(sum(1 for r in self.records if r.abstained) / n, 3),
            "avg_drift_score": round(sum(r.drift_score for r in self.records) / n, 3),
            "drift_alerts": sum(1 for r in self.records if r.drift_alert),
        }


# ==============================================================================
# End-to-End Orchestrator & Demo
# ==============================================================================
class BankingRAGPipeline:
    def __init__(self, raw_docs: list[dict[str, Any]]) -> None:
        self.store = stage_04_BankingVectorStore()
        self.monitor = stage_12_TelemetryMonitor()

        cleaned = stage_01_ingest_documents(raw_docs)
        chunks = stage_02_chunk_documents(cleaned)
        self.store.upsert(chunks)

    def query(self, question: str, domain_filter: str = "ALL") -> dict[str, Any]:
        t_start = time.perf_counter()
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        pq = stage_05_process_query(question, explicit_domain=domain_filter)
        timings["stage_05_query_processing"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        candidates = stage_06_retrieve_chunks(self.store, pq, top_k=6)
        timings["stage_06_retrieval"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        reranked = stage_07_rerank_chunks(pq, candidates, top_k=3)
        timings["stage_07_reranking"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        prepared = stage_08_prepare_context(reranked, max_chars=2400)
        timings["stage_08_context_prep"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        _prompt = stage_09_augment_prompt(question, prepared)
        timings["stage_09_augmentation"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        ans = stage_10_generate_answer(pq, prepared)
        timings["stage_10_generation"] = round((time.perf_counter() - t0) * 1000, 3)

        total_ms = (time.perf_counter() - t_start) * 1000
        telemetry = self.monitor.log(
            query=question,
            domain_filter=domain_filter,
            answer=ans,
            reranked_chunks=reranked,
            stage_timings_ms=timings,
            total_latency_ms=total_ms,
        )

        return {
            "processed_query": pq,
            "reranked_chunks": reranked,
            "context": prepared,
            "answer": ans,
            "telemetry": telemetry,
        }


if __name__ == "__main__":
    pipeline = BankingRAGPipeline(SAMPLE_BANKING_DOCS)
    print(f"Indexed chunks in vector store: {pipeline.store.count()}\n")

    sample_questions = [
        ("How often is Re-KYC required for Low-risk customers?", "KYC"),
        ("What is the minimum RTGS amount and how are failed UPI debits handled?", "PAYMENTS"),
        ("What must lenders share in a Key Facts Statement (KFS) for floating-rate loans?", "LOANS"),
        ("What is the RBI interest rate rule for space stations in 2030?", "ALL"),
    ]

    for q, dom in sample_questions:
        res = pipeline.query(q, domain_filter=dom)
        print(f"Q ({dom}): {q}")
        print(f"Abstained: {res['answer'].abstained} | Latency: {res['telemetry'].total_latency_ms} ms")
        print(res["answer"].answer)
        print("-" * 70)

    eval_dataset = [
        {
            "id": "eval_1",
            "question": "What are the Re-KYC timelines for Low, Medium, and High risk customers?",
            "domain": "KYC",
            "expected_keywords": ["10 years", "8 years", "2 years"],
            "should_abstain": False,
        },
        {
            "id": "eval_2",
            "question": "What is the minimum amount for RTGS customer transactions?",
            "domain": "PAYMENTS",
            "expected_keywords": ["rtgs", "2,00,000"],
            "should_abstain": False,
        },
        {
            "id": "eval_3",
            "question": "What is the RBI repo rate decision for Mars colony banking?",
            "domain": "ALL",
            "expected_keywords": [],
            "should_abstain": True,
        },
    ]

    eval_summary, eval_details = stage_11_evaluate_pipeline(pipeline.query, eval_dataset)
    print("\nStage 11 Evaluation Summary:")
    print(json.dumps(eval_summary, indent=2))

    print("\nStage 12 Monitoring Summary:")
    print(json.dumps(pipeline.monitor.summary(), indent=2))
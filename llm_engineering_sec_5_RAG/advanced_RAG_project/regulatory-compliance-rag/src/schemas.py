from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field

RegulatorType = Literal["RBI", "SEBI", "GST", "OTHER"]
CircularStatusType = Literal["active", "amended", "superseded", "unknown"]

class CircularMetadata(BaseModel):
    doc_id: str 
    source_filename: str 
    regulator: RegulatorType = "OTHER"
    circular_no: str = "UNSPECIFIED"
    issue_date: str = "UNSPECIFIED"
    effective_date: str = "UNSPECIFIED"
    status: CircularStatusType = "active"

class CircularDocument(BaseModel):
    metadate: CircularMetadata
    text: str

class ChunkRecord(BaseModel):
    chunk_id: str 
    doc_id: str 
    chunk_index: int 
    text: str 
    metadata: CircularMetadata
    score: float = 0.0
    rerank_score: float = 0.0

class ProcessedQuery(BaseModel):
    original_query: str 
    normalizedd_query: str 
    expanded_query: str 
    inferred_regulator: RegulatorType | None = None 
    expanded_terms: list[str] = Field(default_factory=list)

class PreparedContext(BaseModel):
    formatted_context: str
    selected_chunks: list[ChunkRecord] = Field(default_factory=list)
    citation_map: dict[str, dict[str, str]] = Field(default_factory=dict)
    total_chars: int = 0


class ComplianceAnswer(BaseModel):
    answer: str
    abstained: bool = False
    citations_used: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    case_id: str
    question: str
    abstained: bool
    expected_abstain: bool
    abstention_correct: bool
    has_citations: bool
    keyword_coverage: float = 0.0
    groundedness_score: float = 0.0
    passed: bool = False
    notes: str = ""


class TelemetryRecord(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    query: str
    expanded_query: str
    regulator_filter: str
    abstained: bool
    top_rerank_score: float
    retrieved_count: int
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    drift_score: float = 0.0
    drift_alert: bool = False

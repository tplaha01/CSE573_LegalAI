from datetime import date
from typing import List, Optional, Literal

from pydantic import BaseModel, Field, validator


class CaseAnalysisRequest(BaseModel):
    facts: str = ""
    legal_issues: str = ""
    petitioner_arguments: str = ""
    respondent_arguments: str = ""
    evidence: str = ""
    statutes: str = ""
    question: str = ""
    query_date: Optional[str] = None
    query_doc_id: Optional[str] = None
    use_llm: bool = True
    include_raw_output: bool = False

    top_k: int = Field(default=5, ge=1, le=20)

    use_graph: bool = True

    @validator("query_date")
    def query_date_must_be_iso_date(cls, value):
        if value in (None, ""):
            return None
        try:
            date.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("query_date must use YYYY-MM-DD format") from exc
        return value


class IssueExtractionRequest(BaseModel):
    """Only party-attributed text may enter the issue-only adapter."""
    case_title: str = Field(default="", max_length=500)
    petitioners_arguments: str = Field(default="", max_length=10000)
    respondents_arguments: str = Field(default="", max_length=10000)

    class Config:
        extra = "forbid"


class SuggestedLegalIssue(BaseModel):
    legal_issue: str


class IssueExtractionResponse(BaseModel):
    suggested_issues: List[SuggestedLegalIssue]
    model: str
    adapter_revision: str
    review_status: Literal["review_required"] = "review_required"


class LegalQuery(BaseModel):
    full_query: str

    facts_query: str = ""
    issues_query: str = ""
    arguments_query: str = ""
    evidence_query: str = ""
    statutes_query: str = ""
    question_query: str = ""
    case_context_query: str = ""
    query_date: Optional[str] = None
    query_doc_id: Optional[str] = None


class Passage(BaseModel):
    chunk_id: str
    doc_id: str
    citation_id: Optional[int] = None

    case_name: str
    source_url: Optional[str] = None
    decision_date: Optional[date] = None
    decision_date_source: Optional[str] = None
    decision_date_conflict: bool = False

    page: Optional[int] = None
    section: Optional[str] = None

    text: str

    lexical_score: Optional[float] = None
    semantic_score: Optional[float] = None
    graph_score: Optional[float] = None
    combined_score: Optional[float] = None

    relevance_reasons: List[str] = []


class Citation(BaseModel):
    citation_id: int

    chunk_id: str
    doc_id: str

    case_name: str
    source_url: Optional[str] = None

    page: Optional[int] = None
    section: Optional[str] = None

    supporting_text: str


class PrecedentResult(BaseModel):
    doc_id: str
    case_name: str
    source_url: Optional[str] = None

    score: Optional[float] = None

    reasons: List[str] = []

    passages: List[Passage] = []


class ComparisonEvidence(BaseModel):
    citation_id: int
    quote: str


class ComparisonField(BaseModel):
    text: str
    evidence: List[ComparisonEvidence] = Field(default_factory=list)


class CaseComparison(BaseModel):
    doc_id: str
    case_name: str
    material_facts: ComparisonField
    outcome: ComparisonField
    governing_point: ComparisonField
    alignment_or_distinction: ComparisonField
    limits: ComparisonField


class GraphCandidate(BaseModel):
    """Citation-graph neighbor; an edge is discovery provenance, not proof of reliance."""
    doc_id: str
    case_name: Optional[str] = None
    source_url: Optional[str] = None
    relationship: str = "CITES"
    source_seed_ids: List[str] = Field(default_factory=list)
    graph_distance: int = 1
    metadata_verified: Optional[bool] = None
    has_text: Optional[bool] = None
    has_passage_evidence: bool = False
    provenance: List[str] = Field(default_factory=list)


class CaseAnalysisResponse(BaseModel):
    analysis: str

    precedents: List[PrecedentResult]

    citations: List[Citation]

    graph_candidates: List[GraphCandidate] = Field(default_factory=list)

    retrieval_mode: str
    warnings: List[str] = Field(default_factory=list)
    court_comparison: Optional[str] = None
    case_comparisons: List[CaseComparison] = Field(default_factory=list)
    generation_mode: str = "extractive"
    run_metadata: dict = Field(default_factory=dict)
    raw_model_output: Optional[str] = None

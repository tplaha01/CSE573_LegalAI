from typing import List, Optional

from pydantic import BaseModel, Field


class CaseAnalysisRequest(BaseModel):
    facts: str = ""
    legal_issues: str = ""
    petitioner_arguments: str = ""
    respondent_arguments: str = ""
    evidence: str = ""
    statutes: str = ""
    question: str = ""

    top_k: int = Field(default=5, ge=1, le=20)

    use_graph: bool = True


class LegalQuery(BaseModel):
    full_query: str

    facts_query: str = ""
    issues_query: str = ""
    arguments_query: str = ""
    evidence_query: str = ""
    statutes_query: str = ""


class Passage(BaseModel):
    chunk_id: str
    doc_id: str

    case_name: str

    page: Optional[int] = None
    section: Optional[str] = None

    text: str

    lexical_score: Optional[float] = None
    semantic_score: Optional[float] = None
    graph_score: Optional[float] = None
    combined_score: Optional[float] = None

    relevance_reasons: List[str] = Field(default_factory=list)


class Citation(BaseModel):
    citation_id: int

    chunk_id: str
    doc_id: str

    case_name: str

    page: Optional[int] = None
    section: Optional[str] = None

    supporting_text: str


class PrecedentResult(BaseModel):
    doc_id: str
    case_name: str

    score: Optional[float] = None

    reasons: List[str] = Field(default_factory=list)

    passages: List[Passage] = Field(default_factory=list)


class GraphCandidate(BaseModel):
    """A graph-discovered case, not evidence until passages are retrieved."""

    doc_id: str
    case_name: Optional[str] = None
    relationship: str = "CITES"
    source_seed_ids: List[str] = Field(default_factory=list)
    graph_distance: int = 1
    has_passage_evidence: bool = False
    metadata_verified: Optional[bool] = None
    has_text: Optional[bool] = None
    provenance: List[str] = Field(default_factory=list)


class CaseAnalysisResponse(BaseModel):
    analysis: str

    precedents: List[PrecedentResult]

    citations: List[Citation]

    graph_candidates: List[GraphCandidate] = Field(default_factory=list)

    retrieval_mode: str

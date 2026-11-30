from typing import List

from app.schemas import Citation, PrecedentResult


def validate_citations(
    citations: List[Citation],
    precedents: List[PrecedentResult],
) -> bool:

    allowed_passages = {}

    for precedent in precedents:

        for passage in precedent.passages:

            if passage.chunk_id in allowed_passages:
                return False
            allowed_passages[passage.chunk_id] = passage

    seen_citations = set()

    for citation in citations:

        if citation.citation_id in seen_citations:
            return False
        seen_citations.add(citation.citation_id)
        passage = allowed_passages.get(citation.chunk_id)
        if passage is None:
            return False
        if (
            citation.doc_id != passage.doc_id
            or citation.case_name != passage.case_name
            or citation.supporting_text != passage.text
            or citation.source_url != passage.source_url
            or citation.page != passage.page
            or citation.section != passage.section
        ):

            return False

    return set(allowed_passages) == {citation.chunk_id for citation in citations}

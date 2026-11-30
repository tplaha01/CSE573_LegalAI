"""Shared chronology rules for historical retrieval and citation labels."""
from datetime import date


def _decision_date(case: dict) -> date | None:
    try:
        return date.fromisoformat(case.get("decision_date"))
    except (TypeError, ValueError):
        return None


def strictly_earlier(candidate: dict, query: dict) -> bool:
    """Require a different, unambiguous judgment that predates the query.

    Compare exact dates when both are present. If either case has only year
    precision, only a strictly earlier year establishes order.
    """
    if str(candidate["doc_id"]) == str(query["doc_id"]):
        return False
    if candidate.get("metadata_conflicts") or query.get("metadata_conflicts"):
        return False
    candidate_date = _decision_date(candidate)
    query_date = _decision_date(query)
    if candidate_date is not None and query_date is not None:
        return candidate_date < query_date
    candidate_year = candidate.get("year")
    query_year = query.get("year")
    return candidate_year is not None and query_year is not None and candidate_year < query_year

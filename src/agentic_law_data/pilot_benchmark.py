"""Build a temporal benchmark from attributed, source-verified judgment passages."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .chronology import strictly_earlier
from .normalize import write_json, write_jsonl
from .text import redact_contacts


_CITATIONS = [
    r"https?://\S+",
    r"\bAIR\s+\d{4}\s+\w+\s+\d+",
    r"(?<!\w)\(?\d{4}\)?\s*\d*\s*(?:SCC(?:\s*\([^)]*\))?|SCR|SCALE|SCC\s+OnLine\s+SC)\s*\d+",
    r"\b(?:supra|ibid)\.?\b",
]


def mask_citations(text: str) -> str:
    """Mask common citation notation; source review must check residual clues."""
    for pattern in _CITATIONS:
        text = re.sub(pattern, "[CITATION REMOVED]", text, flags=re.I)
    return text


def _party_query(passages: list[dict], cited_names: set[str], citation_aliases: list[str]) -> str:
    names = {re.split(r"\s+on\s+\d{1,2}\s+\w+,?\s+\d{4}\b", name, maxsplit=1, flags=re.I)[0]
             for name in cited_names}
    terms = {name for name in names if len(name) > 12} | set(citation_aliases)
    patterns = [re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)", re.I)
                for name in sorted(terms, key=lambda value: (-len(value), value))]
    parts = []
    for passage in passages:
        text = " ".join(passage["text"].split())
        text, _ = redact_contacts(text)
        text = mask_citations(text)
        for pattern in patterns:
            text = pattern.sub("[CASE NAME REMOVED]", text)
        label = passage["role"].removeprefix("party_")
        parts.append(f'{passage["speaker"]} ({label}): {text}')
    return "\n\n".join(parts)


def build_benchmark(cases: list[dict], references: list[dict], annotations: dict[str, dict],
                    input_files: list[dict], out_dir: Path, cutoff_year: int = 2018,
                    refresh_splits: bool = False, include_draft_queries: bool = False) -> dict:
    lookup = {case["doc_id"]: case for case in cases}
    metadata_pool = [c for c in cases if c["is_land_dispute"] and c["has_citation_metadata"]]
    text_pool = [c for c in metadata_pool if c["has_text"] and c["year"] is not None]
    scope = "land_disputes"
    if not text_pool:
        text_pool = [c for c in cases if c["has_text"] and c["has_citation_metadata"] and c["year"] is not None]
        scope = "all_citation_sources" if text_pool else "pending"
    train = sorted((c["doc_id"] for c in cases if c["has_text"] and c["year"] is not None and c["year"] < cutoff_year), key=int)
    test_pool = sorted((c["doc_id"] for c in text_pool if c["year"] >= cutoff_year), key=int)
    development = sorted((c["doc_id"] for c in text_pool if c["year"] < cutoff_year), key=int)
    unknown = sorted((c["doc_id"] for c in cases if c["has_text"] and c["year"] is None), key=int)
    positives_by_query: dict[str, set[str]] = {}
    names_by_query: dict[str, set[str]] = {}
    selected = {ident: annotations[ident] for ident in test_pool if ident in annotations
                and (annotations[ident]["review_status"] == "approved" or include_draft_queries)}
    for ref in references:
        # Incoming-dataset observations alone are not outgoing citation supervision.
        source, target = ref["source_id"], ref["target_id"]
        if source not in selected or "precedents" not in ref.get("reference_sources", []):
            continue
        prior = lookup.get(target)
        name = (prior or {}).get("case_name") or ref.get("target_title")
        if name and re.search(r"\b(?:v\.|vs\.?|versus)\s+", name, re.I):
            names_by_query.setdefault(source, set()).add(name)
        if prior and prior["has_text"] and strictly_earlier(prior, lookup[source]):
            positives_by_query.setdefault(source, set()).add(target)

    queries, qrels, party_sources, court_references = [], [], [], []
    for ident, annotation in selected.items():
        positives = sorted(positives_by_query.get(ident, ()), key=int)
        if not positives:
            continue
        case = lookup[ident]
        context = {"query_id": ident, "doc_id": ident, "year": case["year"],
                   "decision_date": case["decision_date"], "review_status": annotation["review_status"]}
        query_text = _party_query(annotation["party"], names_by_query.get(ident, set()), annotation["citation_aliases"])
        queries.append({**context, "query": query_text,
                        "party_span_ids": [span["span_id"] for span in annotation["party"]],
                        "query_source": "attributed_party_passages",
                        "exclude_doc_ids": [ident], "temporal_policy": "strictly_earlier"})
        source = {**context, **{key: annotation[key] for key in
                              ("source_pdf", "source_pdf_sha256", "offset_basis")}}
        party_sources.append({**source, "passages": annotation["party"]})
        court_references.append({**source, "passages": annotation["court"]})
        qrels.extend({"query_id": ident, "doc_id": target, "relevance": 1,
                      "label_source": "historical_citation_silver"} for target in positives)

    draft_ids = [q["query_id"] for q in queries if q["review_status"] == "draft"]
    approved_ids = [q["query_id"] for q in queries if q["review_status"] == "approved"]
    identity = {"benchmark_version": "2.0", "inputs": input_files, "cutoff_year": cutoff_year,
                "text_hashes": sorted((c["doc_id"], c.get("text_fingerprint", "")) for c in cases if c["has_text"]),
                "queries": queries, "qrels": qrels, "party_sources": party_sources,
                "court_references": court_references, "train_ids": train,
                "test_case_ids": test_pool, "development_ids": development}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    split_path = out_dir / "split_manifest.json"
    if split_path.exists():
        old = json.loads(split_path.read_text(encoding="utf-8"))
        if old.get("frozen") and old.get("fingerprint") != fingerprint and not refresh_splits:
            raise ValueError("Frozen benchmark differs from current inputs. Use a new output directory or explicitly --refresh-splits.")
    if draft_ids:
        status = "draft_pilot_needs_human_review"
    elif approved_ids:
        status = "frozen_approved_queries"
    elif test_pool:
        status = "pending_approved_queries"
    elif train or unknown:
        status = "pending_eligible_test_cases"
    else:
        status = "pending_pdf_corpus" if not any(c["has_text"] for c in cases) else "pending_eligible_test_cases"
    result = {"schema_version": "2.0", "cutoff_year": cutoff_year, "status": status,
              "frozen": bool(approved_ids) and not draft_ids, "fingerprint": fingerprint, "scope": scope,
              "metadata_land_citation_candidate_ids": sorted(
                  (c["doc_id"] for c in metadata_pool if c["year"] is not None and c["year"] >= cutoff_year), key=int),
              "train_text_ids": train, "development_query_ids": development, "test_case_ids": test_pool,
              "text_ids_with_unknown_year": unknown, "approved_query_ids": approved_ids,
              "silver_query_ids_needing_review": draft_ids, "court_reference_count": len(court_references),
              "silver_qrels_count": len(qrels), "gold_review_complete": False,
              "notes": ["Citation relevance is partial silver supervision and does not establish passage support.",
                        "The published judgment can introduce hindsight even when the query uses attributed party passages.",
                        "Keep court_references.jsonl and party_sources.jsonl out of model input; use benchmark_queries.jsonl.",
                        "Keep query judgments and their citation edges out of their own retrieval runs.",
                        "Use the same strictly earlier policy across benchmark qrels, rankers, and graph expansion."]}
    write_json(split_path, result)
    write_jsonl(out_dir / "benchmark_queries.jsonl", queries)
    write_jsonl(out_dir / "qrels.jsonl", qrels)
    write_jsonl(out_dir / "party_sources.jsonl", party_sources)
    write_jsonl(out_dir / "court_references.jsonl", court_references)
    return result

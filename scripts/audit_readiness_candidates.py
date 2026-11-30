#!/usr/bin/env python3
"""Cross-check fresh query candidates against the local full-text corpus.

This verifies document identity/date metadata and creates a human source-review
queue. It does not determine legal scope, author queries, or certify judgments.
"""
import argparse
import csv
from datetime import date, datetime
import json
from pathlib import Path
import re
import sys


DEFAULT_CANDIDATES = Path("experiments/fresh_readiness_candidates.jsonl")
DEFAULT_CORPUS = Path(__file__).resolve().parents[3] / "supreme_court_judgments-20261128T034915Z-1-003" / "supreme_court_judgments" / "dataset_land_dispute" / "case_years_with_text.csv"


def parse_date(text):
    patterns = (
        r"DATE\s+OF\s+JUDGMENT\s*:?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})",
        r"\bon\s+(\d{1,2}\s+[A-Za-z]+,?\s+\d{4})",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        value = match.group(1).replace(",", " ").strip()
        for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d %B %Y", "%d %b %Y"):
            try:
                return datetime.strptime(value, fmt).date()
            except ValueError:
                pass
    return None


def read_candidates(path):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not row.get("doc_id"):
                raise ValueError(f"Candidate line {line_no} needs a doc_id")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output", type=Path, default=Path("experiments/fresh_readiness_source_audit.jsonl"))
    args = parser.parse_args()
    if not args.candidates.is_file() or not args.corpus.is_file():
        parser.error("Candidate file or corpus CSV was not found")

    candidates = read_candidates(args.candidates)
    wanted = {str(row["doc_id"]).strip() for row in candidates}
    field_limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(field_limit)
            break
        except OverflowError:
            field_limit //= 10

    corpus_rows = {}
    with args.corpus.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            doc_id = str(row.get("doc_id") or "").strip()
            if doc_id in wanted:
                corpus_rows[doc_id] = row

    audit = []
    for candidate in candidates:
        doc_id = str(candidate["doc_id"]).strip()
        row = corpus_rows.get(doc_id)
        query_date = date.fromisoformat(str(candidate["query_date"]))
        if not row:
            audit.append({"sample_id": candidate.get("sample_id"), "doc_id": doc_id,
                          "candidate_title": candidate.get("case_name"), "query_date": query_date.isoformat(),
                          "corpus_record_found": False, "source_id_match": False,
                          "date_matches_source_text": False, "scope_review": "pending_human_review"})
            continue
        text = str(row.get("text") or "")
        embedded_ids = re.findall(r"indiankanoon\.org/doc/(\d+)", text, flags=re.IGNORECASE)
        date_candidates = []
        header_match = re.search(r"DATE\s+OF\s+JUDGMENT\s*:?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})", text, flags=re.IGNORECASE)
        title_match = re.search(r"\bon\s+(\d{1,2}\s+[A-Za-z]+,?\s+\d{4})", text[:500], flags=re.IGNORECASE)
        for match in (header_match, title_match):
            if match:
                parsed = parse_date(match.group(0) if match is header_match else match.group(0))
                if parsed:
                    date_candidates.append(parsed)
        exact_date = query_date in date_candidates
        first_line = re.sub(r"\s+", " ", text.splitlines()[0]).strip() if text else ""
        candidate_title = str(candidate.get("case_name") or "")
        title_consistent = bool(first_line and candidate_title and (
            candidate_title.casefold() in first_line.casefold() or first_line.casefold() in candidate_title.casefold()
        ))
        source_id_match = bool(doc_id in embedded_ids)
        audit.append({
            "sample_id": candidate.get("sample_id"),
            "doc_id": doc_id,
            "candidate_title": candidate_title,
            "source_title": first_line,
            "source_url": candidate.get("source_url"),
            "query_date": query_date.isoformat(),
            "corpus_year": row.get("year"),
            "title_year": row.get("title_year"),
            "source_text_dates": sorted({value.isoformat() for value in date_candidates}),
            "corpus_record_found": True,
            "source_id_match": source_id_match,
            "title_consistent": title_consistent,
            "date_matches_source_text": exact_date,
            "scope_review": "pending_human_review",
            "query_status": "draft_only_not_ready_to_run",
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in audit:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "candidate_count": len(candidates),
        "corpus_records_found": sum(bool(row.get("corpus_record_found")) for row in audit),
        "source_id_matches": sum(bool(row.get("source_id_match")) for row in audit),
        "title_consistent": sum(bool(row.get("title_consistent")) for row in audit),
        "dates_verified_in_source_text": sum(bool(row.get("date_matches_source_text")) for row in audit),
        "scope_review_complete": False,
        "queries_ready_to_run": 0,
        "audit_output": str(args.output.resolve()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

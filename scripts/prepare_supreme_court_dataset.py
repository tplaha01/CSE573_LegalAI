#!/usr/bin/env python3
"""Prepare the supplied 6,954-case bundle for the project pipeline.

The bundle has case IDs and structured judgment text but no citation-ID arrays.
Citation edges are therefore derived only from case-name phrases found in the
precedent-analysis fields and are explicitly marked as silver/derived input.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd


FIELDS = (
    "precedent_analysis", "prec_relied_by_party", "prec_accepted_by_court",
    "prec_negatively_viewed", "prec_no_clear_sentiment",
)
STOP = {
    "a", "an", "and", "another", "are", "as", "at", "by", "co", "company",
    "for", "in", "india", "indian", "ltd", "of", "on", "ors", "others", "p", "the",
    "to", "vs", "v", "versus", "state", "union", "under", "anr",
}
MENTION = re.compile(
    r"([A-Z][A-Za-z0-9.'()&/,-]*(?:\s+[A-Za-z0-9.'()&/,-]+){0,25}\s+"
    r"(?:v\.?|vs\.?|versus)\s+"
    r"[A-Z][A-Za-z0-9.'()&/,-]*(?:\s+[A-Za-z0-9.'()&/,-]+){0,25})"
)


def clean(value) -> str:
    return " ".join(str(value or "").replace("_", " ").split())


def tokens(value: str) -> set[str]:
    text = re.sub(r"\bon\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\b", "", value, flags=re.I)
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return {token for token in text.split() if token not in STOP and len(token) > 1}


def date_from_title(value: str) -> str | None:
    match = re.search(r"\bon\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\b", value, re.I)
    if not match:
        return None
    for fmt in ("%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(" ".join(match.groups()), fmt).date().isoformat()
        except ValueError:
            pass
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args(argv)

    root = args.dataset_root
    index_path = root / "irac issues" / "index.csv"
    records_path = root / "dataset_land_dispute" / "land 2 (1).jsonl"
    if not index_path.is_file() or not records_path.is_file():
        parser.error("Expected irac issues/index.csv and dataset_land_dispute/land 2 (1).jsonl")

    with index_path.open(newline="", encoding="utf-8") as stream:
        index_rows = list(csv.DictReader(stream))
    records = {}
    with records_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            records[str(row["doc_id"])] = row

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    workbook_rows = []
    titles: dict[str, str] = {}
    years: dict[str, int | None] = {}
    urls: dict[str, str] = {}
    for row in index_rows:
        doc_id = str(row["doc_id"])
        title = clean(row.get("case_name") or records.get(doc_id, {}).get("title"))
        date = row.get("date") or date_from_title(title)
        year = int(row["year"]) if row.get("year") else (int(date[:4]) if date else None)
        drive_path = row.get("drive_path", "")
        filename = Path(drive_path).name or Path(row.get("file", "")).name
        relative_path = f"{year}/{filename}" if year and filename else filename
        titles[doc_id], years[doc_id] = title, year
        urls[doc_id] = f"https://indiankanoon.org/doc/{doc_id}/"
        workbook_rows.append({
            "filename": filename,
            "year": year or "",
            "path": drive_path,
            "url": urls[doc_id],
            "doc id": doc_id,
            "is_land_property_dispute": "yes",
        })

    alias_index: dict[str, set[str]] = defaultdict(set)
    for doc_id, title in titles.items():
        for token in tokens(title):
            alias_index[token].add(doc_id)

    citation_rows = []
    edge_count = 0
    for index_row in index_rows:
        source_id = str(index_row["doc_id"])
        record = records.get(source_id, {})
        text = "\n".join(str(record.get(field, "")) for field in FIELDS)
        references = {}
        for match in MENTION.finditer(text):
            phrase = clean(match.group(1)).rstrip(".,;:")
            phrase_tokens = tokens(phrase)
            candidates = set().union(*(alias_index.get(token, set()) for token in phrase_tokens))
            best_id, best_score = None, 0.0
            for candidate in candidates:
                target_tokens = tokens(titles[candidate])
                if len(phrase_tokens) < 2 or len(target_tokens) < 2:
                    continue
                score = len(phrase_tokens & target_tokens) / max(len(phrase_tokens), len(target_tokens))
                if score > best_score:
                    best_id, best_score = candidate, score
            if best_id and best_id != source_id and best_score >= 0.72:
                references[best_id] = {
                    "name": titles[best_id],
                    "doc_id": best_id,
                    "url": urls[best_id],
                    "match": "derived_case_name_phrase",
                }
        edge_count += len(references)
        citation_rows.append({
            "source_doc_id": source_id,
            "source_name": titles[source_id],
            "year": years[source_id],
            "url": urls[source_id],
            "precedents": list(references.values()),
            "cited_by": [],
            "derivation": "silver_edges_from_precedent_analysis_case_name_matching",
        })

    pd.DataFrame(workbook_rows).to_excel(args.raw_dir / "land_metadata.xlsx", index=False)
    (args.raw_dir / "citations_derived.json").write_text(
        json.dumps(citation_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "cases": len(workbook_rows),
        "citation_source_rows": len(citation_rows),
        "derived_edges": edge_count,
        "raw_dir": str(args.raw_dir),
        "warning": "Citation edges are silver/derived from case-name matching, not an authoritative citation file.",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

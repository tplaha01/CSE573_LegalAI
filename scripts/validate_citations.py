#!/usr/bin/env python3
"""Validate the supplied citation graph without treating derived edges as authoritative.

The current corpus does not contain an official citation-ID file.  This command
therefore validates the reproducibility and integrity of
``citations_derived.json`` and the graph exported from it, while reporting the
result as ``silver_derived``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-citations", type=Path, default=Path("data/raw/citations_derived.json"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)

    raw_rows = json.loads(args.raw_citations.read_text(encoding="utf-8"))
    cases = list(jsonl(args.processed_dir / "cases.jsonl"))
    references = list(jsonl(args.processed_dir / "references.jsonl"))
    case_ids = {str(row["doc_id"]) for row in cases}
    raw_ids = {str(row["source_doc_id"]) for row in raw_rows}
    if raw_ids != case_ids:
        raise ValueError(f"Raw citation rows do not cover cases: raw={len(raw_ids)} cases={len(case_ids)}")

    raw_edges = set()
    raw_observations = 0
    derivations = Counter()
    for row in raw_rows:
        derivation = row.get("derivation")
        derivations[derivation] += 1
        if derivation != "silver_edges_from_precedent_analysis_case_name_matching":
            raise ValueError(f"Unexpected citation derivation for {row['source_doc_id']}: {derivation!r}")
        for reference in row.get("precedents", []):
            source, target = str(row["source_doc_id"]), str(reference["doc_id"])
            if source == target:
                raise ValueError(f"Self-citation edge: {source}")
            if target not in case_ids:
                raise ValueError(f"Citation target is not a case: {source}->{target}")
            if reference.get("match") != "derived_case_name_phrase":
                raise ValueError(f"Unexpected match provenance: {reference.get('match')!r}")
            raw_edges.add((source, target))
            raw_observations += 1

    processed_edges = {(str(row["source_id"]), str(row["target_id"])) for row in references}
    if len(processed_edges) != len(references):
        raise ValueError("Processed references contain duplicate directed edges")
    if processed_edges != raw_edges:
        raise ValueError(
            f"Raw/processed citation mismatch: raw={len(raw_edges)} processed={len(processed_edges)}"
        )
    if any(source not in case_ids or target not in case_ids for source, target in processed_edges):
        raise ValueError("Processed references contain a dangling endpoint")
    if any(source == target for source, target in processed_edges):
        raise ValueError("Processed references contain a self-loop")

    print(json.dumps({
        "status": "passed",
        "citation_status": "silver_derived",
        "authoritative_source_present": False,
        "cases": len(case_ids),
        "source_rows": len(raw_rows),
        "derived_edges": len(processed_edges),
        "raw_observations_checked": raw_observations,
        "derivation_counts": dict(derivations),
        "warning": "Edges come from case-name matching in precedent-analysis fields; an official citation file is still required for authoritative validation.",
    }, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create a model-output-free issue annotation set for fresh cases with party input."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
DATA = WORKSPACE / "supreme_court_judgments-20261128T034915Z-1-003/supreme_court_judgments/dataset_land_dispute/land 2 (1).jsonl"
PILOT = ROOT / "experiments/evaluation_pilot"
CANDIDATES = ROOT / "experiments/curated_readiness_candidates.jsonl"
DEV_QUERIES = PILOT / "development_queries.jsonl"
TEST_QUERIES = PILOT / "locked_test_queries.jsonl"
OUTPUT = PILOT / "issue_gold_annotations.template.jsonl"
MANIFEST = PILOT / "issue_gold_annotations.manifest.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main():
    candidates = {str(row["doc_id"]): row for row in read_jsonl(CANDIDATES)}
    query_splits = {}
    for split, path in (("development", DEV_QUERIES), ("locked_test", TEST_QUERIES)):
        for query in read_jsonl(path):
            query_splits[str(query["doc_id"])] = split

    wanted = set(candidates)
    source_rows = {}
    with DATA.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = str(row.get("doc_id") or "")
            if doc_id in wanted:
                source_rows[doc_id] = row

    records = []
    excluded = []
    for doc_id, candidate in candidates.items():
        source = source_rows.get(doc_id)
        petitioner = str((source or {}).get("petitioners_arguments") or "").strip()
        respondent = str((source or {}).get("respondents_arguments") or "").strip()
        if max(len(petitioner), len(respondent)) < 80:
            excluded.append(doc_id)
            continue
        records.append({
            "sample_id": f"fresh-{doc_id}",
            "doc_id": doc_id,
            "split": query_splits.get(doc_id, "unassigned"),
            "case_name": candidate.get("case_name", ""),
            "source_url": candidate.get("source_url", ""),
            "model_input": {
                "case_id": doc_id,
                "case_title": str((source or {}).get("title") or candidate.get("case_name") or ""),
                "petitioners_arguments": petitioner,
                "respondents_arguments": respondent,
            },
            "annotation_status": "needs_independent_source_review",
            "annotator_1": {"reviewer_id": "", "gold_issues": [], "unscorable": None, "notes": ""},
            "annotator_2": {"reviewer_id": "", "gold_issues": [], "unscorable": None, "notes": ""},
            "adjudicated": {"adjudicator_id": "", "gold_issues": [], "unscorable": None, "resolution_notes": ""},
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists() or MANIFEST.exists():
        raise SystemExit("Issue annotation template already exists; refusing to overwrite it")
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    split_counts = {split: sum(row["split"] == split for row in records) for split in ("development", "locked_test", "unassigned")}
    manifest = {
        "candidate_count": len(candidates),
        "eligible_party_input_count": len(records),
        "excluded_short_or_missing_party_input_count": len(excluded),
        "eligible_by_existing_split": split_counts,
        "excluded_doc_ids": sorted(excluded),
        "annotation_file_sha256": sha256(OUTPUT),
        "candidate_file_sha256": sha256(CANDIDATES),
        "source_data_file": str(DATA),
        "source_data_sha256": sha256(DATA),
        "label_status": "blank; requires two independent source-based issue annotations and adjudication before model evaluation",
        "model_outputs_included": False,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("candidate_count", "eligible_party_input_count", "excluded_short_or_missing_party_input_count", "eligible_by_existing_split", "annotation_file_sha256", "model_outputs_included")}, indent=2))


if __name__ == "__main__":
    main()

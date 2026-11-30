#!/usr/bin/env python3
"""Create a separate model-output-free relevance-label template for retrieval."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/evaluation_pilot"
INPUTS = {
    "development": PILOT / "development_queries.jsonl",
    "locked_test": PILOT / "locked_test_queries.jsonl",
}
OUTPUT = PILOT / "retrieval_gold_annotations.template.jsonl"
MANIFEST = PILOT / "retrieval_gold_annotations.manifest.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    rows = []
    for split, path in INPUTS.items():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            query = json.loads(line)
            rows.append({
                "sample_id": query["sample_id"],
                "doc_id": str(query["doc_id"]),
                "split": split,
                "query_date": query["query_date"],
                "source_url": query.get("source_url", ""),
                "query": {
                    "facts": query.get("facts", ""),
                    "legal_issues": query.get("legal_issues", ""),
                    "question": query.get("question", ""),
                },
                "annotator_1": {"reviewer_id": "", "relevant_precedent_ids": [], "notes": ""},
                "annotator_2": {"reviewer_id": "", "relevant_precedent_ids": [], "notes": ""},
                "adjudicated": {"adjudicator_id": "", "relevant_precedent_ids": [], "resolution_notes": ""},
                "annotation_status": "needs_source_review_without_model_outputs",
            })

    if OUTPUT.exists() or MANIFEST.exists():
        raise SystemExit("Retrieval gold template already exists; refusing to overwrite")
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "query_count": len(rows),
        "development_count": sum(row["split"] == "development" for row in rows),
        "locked_test_count": sum(row["split"] == "locked_test" for row in rows),
        "annotation_template_sha256": sha256(OUTPUT),
        "development_query_sha256": sha256(INPUTS["development"]),
        "locked_test_query_sha256": sha256(INPUTS["locked_test"]),
        "model_outputs_included": False,
        "annotation_status": "blank; two source-based relevance reviews and adjudication required",
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

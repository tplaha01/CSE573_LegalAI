#!/usr/bin/env python3
"""Select fresh source cases for later human-authored readiness queries.

This creates candidate case records only. It does not create legal questions,
model outputs, gold labels, or a final evaluation split. Candidate IDs are
excluded if they appear in the local LoRA train/test or held-out JSONL files.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.dataset_retriever import _row_decision_metadata, _row_title


ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "training_audit"
DEFAULT_CORPUS = ROOT / "supreme_court_judgments-20261128T034915Z-1-003" / "supreme_court_judgments" / "dataset_land_dispute" / "case_years_with_text.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "experiments" / "fresh_readiness_candidates.jsonl"
SELECTION_VERSION = "fresh-land-property-candidates-v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def excluded_doc_ids(experiments_dir):
    excluded = set()
    sources = [
        AUDIT_DIR / "lora_train.jsonl",
        AUDIT_DIR / "lora_test.jsonl",
        *experiments_dir.glob("heldout*generations*.jsonl"),
    ]
    for source in sources:
        if not source.is_file():
            continue
        with source.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {source.name} line {line_no}: {exc}") from exc
                value = row.get("doc_id")
                if value is not None and str(value).strip():
                    excluded.add(str(value).strip())
    return excluded, sources


def candidates(corpus, excluded, corpus_hash):
    field_limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(field_limit)
            break
        except OverflowError:
            field_limit //= 10

    by_id = {}
    with corpus.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            doc_id = str(row.get("doc_id") or "").strip()
            text = str(row.get("text") or "").strip()
            if not doc_id or doc_id in excluded or len(text) < 40:
                continue
            if row.get("text_status", "ok").lower() not in {"ok", "success", ""}:
                continue
            decision_date, source, conflict = _row_decision_metadata(row)
            # A precise, internally consistent date is needed to run a
            # historical retrieval query without choosing a cutoff by guess.
            if conflict or decision_date is None or source == "year_metadata":
                continue
            title = _row_title(row, text) or f"Case {doc_id}"
            url = row.get("url") or (
                f"https://indiankanoon.org/doc/{doc_id}/" if doc_id.isdigit() else None
            )
            rank = hashlib.sha256(f"{SELECTION_VERSION}:{doc_id}".encode("utf-8")).hexdigest()
            by_id[doc_id] = {
                "sample_id": f"fresh-{doc_id}",
                "doc_id": doc_id,
                "case_name": title,
                "query_date": decision_date.isoformat(),
                "source_url": url,
                "facts": "",
                "legal_issues": "",
                "question": "",
                "candidate_status": "needs_human_source_review_and_query_authoring",
                "selection": {
                    "version": SELECTION_VERSION,
                    "rank_sha256": rank,
                    "corpus_sha256": corpus_hash,
                    "decision_date_source": source,
                },
            }
    return sorted(by_id.values(), key=lambda item: item["selection"]["rank_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if not args.corpus.is_file():
        parser.error(f"Corpus file not found: {args.corpus}")
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output already exists: {args.output}; choose another path or pass --overwrite")

    experiments_dir = args.output.parent
    try:
        excluded, exclusion_sources = excluded_doc_ids(experiments_dir)
        corpus_hash = sha256_file(args.corpus)
        pool = candidates(args.corpus, excluded, corpus_hash)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    if len(pool) < args.count:
        parser.error(f"Only {len(pool)} eligible fresh candidates are available; requested {args.count}")

    chosen = pool[:args.count]
    excluded_hash = hashlib.sha256("\n".join(sorted(excluded)).encode("utf-8")).hexdigest()
    source_names = [path.name for path in exclusion_sources if path.is_file()]
    for row in chosen:
        row["selection"].update({
            "candidate_pool_size": len(pool),
            "excluded_id_count": len(excluded),
            "excluded_ids_sha256": excluded_hash,
            "excluded_sources": source_names,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in chosen:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({
        "candidate_count": len(chosen),
        "eligible_pool_size": len(pool),
        "excluded_doc_ids": len(excluded),
        "corpus_sha256": corpus_hash,
        "output": str(args.output.resolve()),
        "note": "Candidates are not a final test set; a reviewer must verify the source and author each query before locking the set.",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

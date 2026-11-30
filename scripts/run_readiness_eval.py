#!/usr/bin/env python3
"""Capture one configured app run and a separate human-review worksheet.

Input is JSONL with one independently authored research query per line. This
script never compares models. `--use-llm` is an explicit opt-in that causes
submitted query material and retrieved passages to be sent to the configured
model endpoint. Use only approved, non-confidential evaluation queries.
"""
import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from contextlib import ExitStack
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4


QUERY_FIELDS = (
    "facts",
    "legal_issues",
    "petitioner_arguments",
    "respondent_arguments",
    "evidence",
    "statutes",
    "question",
    "query_date",
    "query_doc_id",
)


def request_json(url, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def load_queries(path):
    queries = []
    seen = set()
    seen_cases = set()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_no} must contain a JSON object")
            query_status = row.get("query_status")
            split = row.get("split")
            development_draft = (
                split == "development"
                and query_status in {"needs_human_review", "locked_dev"}
            )
            if query_status is not None and query_status != "approved_for_evaluation" and not development_draft:
                raise ValueError(
                    f"Line {line_no} query_status={query_status!r}; only approved queries or development drafts may run"
                )
            if split == "locked_test" and query_status != "approved_for_evaluation":
                raise ValueError(f"Line {line_no} is a locked-test query that has not been approved")
            sample_id = str(row.get("sample_id") or row.get("doc_id") or "").strip()
            if not sample_id:
                raise ValueError(f"Line {line_no} must include sample_id or doc_id")
            if sample_id in seen:
                raise ValueError(f"Duplicate sample_id on line {line_no}: {sample_id}")
            seen.add(sample_id)
            payload = {key: row[key] for key in QUERY_FIELDS if row.get(key) is not None}
            if not payload.get("query_doc_id") and row.get("doc_id") is not None:
                payload["query_doc_id"] = str(row["doc_id"])
            query_doc_id = str(payload.get("query_doc_id") or "").strip()
            if not query_doc_id:
                raise ValueError(f"Line {line_no} must identify the query case with doc_id or query_doc_id")
            if query_doc_id in seen_cases:
                raise ValueError(f"Duplicate query case ID on line {line_no}: {query_doc_id}")
            seen_cases.add(query_doc_id)
            payload["query_doc_id"] = query_doc_id
            query_date = str(payload.get("query_date") or "").strip()
            try:
                parsed_date = date.fromisoformat(query_date)
            except ValueError as exc:
                raise ValueError(f"Line {line_no} must include query_date in YYYY-MM-DD format") from exc
            if parsed_date.isoformat() != query_date:
                raise ValueError(f"Line {line_no} query_date must use YYYY-MM-DD format")
            payload["query_date"] = query_date
            if not any(str(payload.get(key) or "").strip() for key in QUERY_FIELDS[:7]):
                raise ValueError(f"Line {line_no} has no research query text")
            try:
                top_k = int(row.get("top_k") or 5)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Line {line_no} has an invalid top_k value") from exc
            if not 1 <= top_k <= 20:
                raise ValueError(f"Line {line_no} top_k must be between 1 and 20")
            payload.update(top_k=top_k, use_graph=False)
            queries.append((sample_id, payload))
    if not queries:
        raise ValueError("The input JSONL contains no queries")
    return queries


def human_review_row(run_id, sample_id, query_set_sha256, response, reviewer_slot, request_payload=None):
    request_payload = request_payload or {}
    review_request = {
        key: value for key, value in request_payload.items()
        if key not in {"use_llm", "include_raw_output"}
    }
    review_response = {
        key: value for key, value in response.items()
        if key not in {"run_metadata", "generation_mode", "raw_model_output"}
    }
    return {
        "run_id": run_id,
        "sample_id": sample_id,
        "query_set_sha256": query_set_sha256,
        "reviewer_slot": reviewer_slot,
        "reviewer_id": "",
        "query_for_review": review_request,
        "response_for_review": review_response,
        "claim_reviews": [],
        "claim_review_template": {
            "claim_text": "",
            "rating": None,
            "citation_ids": [],
            "source_quote": "",
            "source_location": "",
            "notes": "",
        },
        "citation_identity_valid": None,
        "citation_supports_claim": None,
        "legal_issue_relevance": None,
        "current_law_validity": None,
        "omitted_material_issues": [],
        "abstention_appropriate": None,
        "serious_error": None,
        "notes": "",
    }


def adjudication_row(run_id, sample_id, query_set_sha256):
    return {
        "run_id": run_id,
        "sample_id": sample_id,
        "query_set_sha256": query_set_sha256,
        "reviewer_1_id": "",
        "reviewer_2_id": "",
        "adjudicator_id": "",
        "disagreements": [],
        "resolution_notes": "",
        "final_review": {
            "claim_reviews": [],
            "citation_identity_valid": None,
            "citation_supports_claim": None,
            "legal_issue_relevance": None,
            "current_law_validity": None,
            "omitted_material_issues": [],
            "abstention_appropriate": None,
            "serious_error": None,
            "notes": "",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSONL of fresh, human-authored land/property research queries")
    parser.add_argument("--output", required=True, type=Path, help="JSONL to store the app responses and run metadata")
    parser.add_argument("--review-output", type=Path, help="Base path for separate reviewer and adjudication JSONL files")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Base URL of the running local app")
    parser.add_argument("--use-llm", action="store_true", help="Opt in to send each query and retrieved passages to the configured LLM endpoint")
    parser.add_argument("--include-raw-output", action="store_true", help="Store raw model JSON in the run file; requires --use-llm")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing output files")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    if args.include_raw_output and not args.use_llm:
        parser.error("--include-raw-output requires --use-llm")
    review_base = args.review_output or args.output.with_name(args.output.stem + ".human_review.jsonl")
    reviewer_1_path = review_base.with_name(review_base.stem + ".reviewer1" + review_base.suffix)
    reviewer_2_path = review_base.with_name(review_base.stem + ".reviewer2" + review_base.suffix)
    adjudication_path = review_base.with_name(review_base.stem + ".adjudication" + review_base.suffix)
    review_paths = [reviewer_1_path, reviewer_2_path, adjudication_path]
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    protected_paths = {args.input.resolve(), args.output.resolve(), manifest_path.resolve(), *(path.resolve() for path in review_paths)}
    if len(protected_paths) != 6:
        parser.error("Input, run, manifest, reviewer, and adjudication files must all be different")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.overwrite and (args.output.exists() or manifest_path.exists() or any(path.exists() for path in review_paths)):
        parser.error("An output file already exists; choose new names or pass --overwrite")
    for path in review_paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    try:
        health = request_json(args.base_url.rstrip("/") + "/health", timeout=min(args.timeout, 15))
        if health.get("status") != "ok":
            raise RuntimeError("The app health check did not return status=ok")
        if args.use_llm and not health.get("llm_configured"):
            raise RuntimeError("--use-llm requested, but the app has no configured model credentials")
        if args.use_llm and not health.get("llm_client_installed"):
            raise RuntimeError("--use-llm requested, but the app's OpenAI client dependency is unavailable")
        query_set_sha256 = sha256_file(args.input)
        queries = load_queries(args.input)
        if sha256_file(args.input) != query_set_sha256:
            raise RuntimeError("The query set changed while it was being loaded")
    except (OSError, ValueError, RuntimeError, URLError, HTTPError) as exc:
        print(f"Readiness evaluation could not start: {exc}", file=sys.stderr)
        return 2

    run_id = uuid4().hex
    captured_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "run_id": run_id,
        "status": "running",
        "started_at_utc": captured_at,
        "finished_at_utc": None,
        "query_set_sha256": query_set_sha256,
        "requested_samples": len(queries),
        "completed_samples": 0,
        "request_failures": 0,
        "use_llm": args.use_llm,
        "raw_output_enabled": args.include_raw_output,
        "app_health": health,
        "run_output": str(args.output.resolve()),
        "review_outputs": [str(path.resolve()) for path in review_paths],
    }
    write_manifest(manifest_path, manifest)
    with ExitStack() as stack:
        output = stack.enter_context(args.output.open("w", encoding="utf-8"))
        reviewer_1_file = stack.enter_context(reviewer_1_path.open("w", encoding="utf-8"))
        reviewer_2_file = stack.enter_context(reviewer_2_path.open("w", encoding="utf-8"))
        adjudication_file = stack.enter_context(adjudication_path.open("w", encoding="utf-8"))
        for sample_id, payload in queries:
            payload["use_llm"] = args.use_llm
            payload["include_raw_output"] = args.include_raw_output
            try:
                response = request_json(
                    args.base_url.rstrip("/") + "/api/analyze",
                    payload,
                    timeout=args.timeout,
                )
                record = {
                    "run_id": run_id,
                    "sample_id": sample_id,
                    "query_set_sha256": query_set_sha256,
                    "captured_at_utc": captured_at,
                    "app_health": health,
                    "request": payload,
                    "response": response,
                    "request_error": None,
                }
                review_rows = (
                    (reviewer_1_file, human_review_row(run_id, sample_id, query_set_sha256, response, "reviewer_1", payload)),
                    (reviewer_2_file, human_review_row(run_id, sample_id, query_set_sha256, response, "reviewer_2", payload)),
                    (adjudication_file, adjudication_row(run_id, sample_id, query_set_sha256)),
                )
                for review_file, review_row in review_rows:
                    review_file.write(json.dumps(review_row, ensure_ascii=False) + "\n")
                    review_file.flush()
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
                record = {
                    "run_id": run_id,
                    "sample_id": sample_id,
                    "query_set_sha256": query_set_sha256,
                    "captured_at_utc": captured_at,
                    "app_health": health,
                    "request": payload,
                    "response": None,
                    "request_error": f"{type(exc).__name__}: {exc}",
                }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            manifest["completed_samples"] += 1
            if record["request_error"]:
                manifest["request_failures"] += 1
            write_manifest(manifest_path, manifest)
            print(f"Captured {sample_id}: {'ok' if record['response'] else 'request_error'}")

    manifest["status"] = "complete" if manifest["request_failures"] == 0 else "complete_with_request_failures"
    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_manifest(manifest_path, manifest)
    print(f"Run {run_id} saved to {args.output}")
    print(f"Query set SHA-256: {query_set_sha256}")
    print(f"Run manifest saved to {manifest_path}")
    print(f"Independent reviewer worksheets saved to {reviewer_1_path} and {reviewer_2_path}")
    print(f"Adjudication worksheet saved to {adjudication_path}")
    print("This run is not a legal-accuracy or model-comparison result until human review is complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

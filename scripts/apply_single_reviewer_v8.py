#!/usr/bin/env python3
"""Write the assistant's single-pass source-excerpt review for the v8 dev runs."""
import argparse
import json
import re
import sys
from pathlib import Path


QWEN_RATINGS = {
    "fresh-1016981": ["supported"] * 4,
    "fresh-1173284": ["supported", "supported", "partly_supported"],
    "fresh-1319295": ["supported"] * 3,
    "fresh-1424394": ["partly_supported"] + ["supported"] * 4,
    "fresh-1448438": ["supported"] * 3,
    "fresh-1539874": ["supported"] * 2,
    "fresh-1622720": ["supported"] * 3,
    "fresh-1726678": ["supported"] * 5,
    "fresh-1730322": ["supported"] * 2,
    "fresh-1797739": ["supported"] * 3,
    "fresh-1966631": [],
    "fresh-21852": ["supported"] * 2,
    "fresh-719435": ["supported"] * 3,
    "fresh-760665": [],
    "fresh-82038": [],
    "fresh-908801": ["supported"],
    "fresh-948575": ["supported"] * 2,
}
GPT_RATINGS = {
    "fresh-1539874": ["supported"],
    "fresh-1966631": [],
    "fresh-719435": ["supported", "supported", "partly_supported", "supported"],
    "fresh-760665": [],
}


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return rows


def extract_claims(response):
    analysis = str(response.get("analysis") or "")
    lines = analysis.splitlines()
    citations = {int(c["citation_id"]): c for c in response.get("citations") or []}
    result = []
    for index, line in enumerate(lines):
        match = re.match(r"^\s*[-•]\s+(.*?)\s+\[(\d+)\]\s*$", line)
        if not match:
            continue
        citation_id = int(match.group(2))
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        quote_match = re.search(r"Evidence (?:passage|quote)\s+\[\d+\]:\s*\"(.*)\"\s*$", next_line.strip())
        citation = citations.get(citation_id, {})
        result.append({
            "claim_text": match.group(1).strip(),
            "citation_ids": [citation_id],
            "source_quote": quote_match.group(1) if quote_match else "",
            "source_location": f"{citation.get('case_name', '')} ({citation.get('doc_id', '')})",
            "notes": "Compared with the cited retrieved corpus excerpt; single reviewer, no current-law check.",
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system", choices=("qwen", "gpt"), required=True)
    args = parser.parse_args()
    ratings = QWEN_RATINGS if args.system == "qwen" else GPT_RATINGS
    run_rows = {str(row["sample_id"]): row for row in read_jsonl(args.run)}
    template_rows = {str(row["sample_id"]): row for row in read_jsonl(args.template)}
    if not set(template_rows) <= set(run_rows):
        raise ValueError("Every review template sample must exist in the run")
    if not set(ratings) <= set(run_rows):
        raise ValueError("Manual rating map contains sample IDs absent from the run")

    output_rows = []
    for sample_id, row in template_rows.items():
        captured = run_rows[sample_id]
        response = captured.get("response") or {}
        metadata = response.get("run_metadata") or {}
        mode = metadata.get("generation_mode")
        analysis = str(response.get("analysis") or "")
        claims = extract_claims(response) if mode == "llm" else []
        case_ratings = ratings.get(sample_id, [])
        if mode == "llm" and sample_id not in ratings:
            raise ValueError(f"{sample_id}: accepted LLM output is missing a manual rating")
        if len(claims) != len(case_ratings):
            raise ValueError(f"{sample_id}: parsed {len(claims)} claims but rating map has {len(case_ratings)}")
        for claim, rating in zip(claims, case_ratings):
            claim["rating"] = rating
        row["reviewer_id"] = "Codex (single reviewer)"
        row["claim_reviews"] = claims
        row["citation_identity_valid"] = bool(metadata.get("citation_metadata_validation") == "passed") if mode == "llm" else None
        row["citation_supports_claim"] = all(rating == "supported" for rating in case_ratings) if claims else None
        if mode == "llm" and not claims:
            row["legal_issue_relevance"] = "relevant"
            row["abstention_appropriate"] = analysis.startswith("No case comparison is stated")
            row["serious_error"] = False
        elif claims:
            row["legal_issue_relevance"] = "partly_relevant" if sample_id == "fresh-1448438" and args.system == "qwen" else "relevant"
            row["abstention_appropriate"] = False
            row["serious_error"] = False
        else:
            row["legal_issue_relevance"] = None
            row["abstention_appropriate"] = None
            row["serious_error"] = None
        row["current_law_validity"] = "uncertain"
        row["notes"] = (
            "Single-reviewer development assessment against retrieved corpus excerpts only. "
            "No second reviewer, adjudication, or current-law/subsequent-treatment review. "
            + ("Operational generation failure/fallback; not scored as a correct abstention." if mode != "llm" else "")
        )
        output_rows.append(row)

    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(output_rows)} reviewed cases to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"Cannot apply single-reviewer annotations: {exc}", file=sys.stderr)
        raise SystemExit(2)

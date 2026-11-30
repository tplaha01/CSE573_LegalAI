#!/usr/bin/env python3
"""Probe provider completion metadata for already-captured dev requests.

Replays selected development requests with the same prompt and decoding settings,
but prints only provider metadata and output lengths, never credentials or text.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.llm import MAX_OUTPUT_TOKENS, SYSTEM_INSTRUCTIONS


def build_query(request):
    pieces = []
    if request.get("legal_issues", "").strip():
        pieces.append(f"Legal issues: {request['legal_issues'].strip()}")
    if request.get("facts", "").strip():
        pieces.append(f"Material facts: {request['facts'].strip()}")
    if request.get("petitioner_arguments", "").strip():
        pieces.append(f"Petitioner position: {request['petitioner_arguments'].strip()}")
    if request.get("respondent_arguments", "").strip():
        pieces.append(f"Respondent position: {request['respondent_arguments'].strip()}")
    if request.get("evidence", "").strip():
        pieces.append(f"Evidence: {request['evidence'].strip()}")
    if request.get("statutes", "").strip():
        pieces.append(f"Relevant provisions: {request['statutes'].strip()}")
    if request.get("question", "").strip():
        pieces.append(f"Research question: {request['question'].strip()}")
    return "\n".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--list-models", action="store_true", help="List endpoint model IDs without generating text")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not configured")
    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        timeout=60.0,
    )

    if args.list_models:
        for model in client.models.list().data:
            print(json.dumps({"id": model.id, "owned_by": getattr(model, "owned_by", None)}))
        return
    if not args.run or not args.sample_id:
        parser.error("--run and at least one --sample-id are required unless --list-models is used")

    selected = set(args.sample_id)
    with args.run.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("sample_id") not in selected:
                continue
            request = row["request"]
            citations = row["response"]["citations"]
            evidence = [
                {
                    "citation_id": i,
                    "doc_id": str(citation.get("doc_id", "")),
                    "case_name": str(citation.get("case_name", "")),
                    "page": citation.get("page"),
                    "section": citation.get("section"),
                    "text": str(citation.get("supporting_text", "")),
                }
                for i, citation in enumerate(citations, 1)
            ]
            payload = {
                "research_question": build_query(request),
                "retrieved_passages": evidence,
                "required_output_shape": {
                    "claims": [
                        {
                            "text": "A single legal proposition supported by the supplied passage.",
                            "evidence": [{"citation_id": 1, "quote": "A verbatim excerpt from passage 1."}],
                        }
                    ],
                    "abstention_reason": None,
                },
            }
            response = client.chat.completions.create(
                model=os.getenv("LEGAL_AI_LLM_MODEL", "gpt-4o-mini"),
                temperature=0,
                max_tokens=MAX_OUTPUT_TOKENS,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                messages=[
                    {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            )
            choice = response.choices[0]
            message = choice.message
            reasoning = getattr(message, "reasoning_content", None)
            usage = response.usage
            print(json.dumps({
                "sample_id": row["sample_id"],
                "model": response.model,
                "system_fingerprint": getattr(response, "system_fingerprint", None),
                "finish_reason": choice.finish_reason,
                "message_fields": list(message.model_fields_set),
                "content_is_none": message.content is None,
                "content_chars": len(message.content or ""),
                "reasoning_content_chars": len(reasoning or ""),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }, ensure_ascii=False))
            selected.remove(row["sample_id"])

    if selected:
        raise SystemExit(f"Samples not found in run: {', '.join(sorted(selected))}")


if __name__ == "__main__":
    main()

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_JSONL_PATH = ROOT_DIR / "data" / "processed" / "chunks.jsonl"
EVAL_QUERIES_PATH = ROOT_DIR / "data" / "eval" / "queries.jsonl"

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def clean_text(text: str) -> str:
    # Fix line-break hyphenations (e.g., "execu-\ntion" -> "execution")
    text = re.sub(r"-\s*\n\s*", "", text)
    # Remove Indian Kanoon footer lines
    text = re.sub(r"Indian Kanoon\s*-\s*http\S+\s*\d*", "", text, flags=re.IGNORECASE)
    # Collapse whitespace
    return re.sub(r"\s+", " ", text).strip()


def extract_case_title(source_file: str) -> str:
    """Convert 'In_The_Supreme_Court_Of_India_vs_Kadar_Unnisa_Begum_..._1.PDF' to readable title."""
    stem = Path(source_file).stem
    stem = re.sub(r"_\d+$", "", stem)
    return stem.replace("_", " ").strip()


def extract_citations(text: str) -> list[str]:
    """Find Indian legal citations, acts, articles, and sections."""
    patterns = [
        r"\b\d{4}\s+AIR\s+\d+\b",
        r"\bAIR\s+\d{4}\s+[A-Za-z.]+\s+\d+\b",
        r"\b\d{4}\s+SCR\s+\d+\b",
        r"\b(?:Section|Article|Order|Rule)\s+\d+[A-Za-z0-9\(\)-]*",
        r"\bCivil\s+Appeal\s+No\.?\s*\d+\s+of\s+\d{4}\b",
    ]
    found = []
    for pat in patterns:
        found.extend(re.findall(pat, text, flags=re.IGNORECASE))
    # Deduplicate preserving order
    seen = set()
    unique = []
    for item in found:
        norm = item.lower()
        if norm not in seen:
            seen.add(norm)
            unique.append(item)
    return unique[:3]


def extract_legal_question(cleaned_text: str) -> str | None:
    """Extract a natural legal issue or headnote sentence suitable for semantic search."""
    # Look for explicit issue framing ("whether ...", "HEADNOTE:", "sole point for determination")
    issue_match = re.search(
        r"(?:HEADNOTE:\s*|sole point for determination[^.]*?is\s+)(whether\s+[^.]{30,220}\.)",
        cleaned_text,
        flags=re.IGNORECASE,
    )
    if issue_match:
        question = issue_match.group(1).strip().rstrip(".")
        return question[0].upper() + question[1:] + "?"

    # Fallback: pick a mid-length substantive sentence (90-200 chars) without boilerplate headers
    sentences = re.split(r"(?<=[.?!])\s+", cleaned_text)
    boilerplate = ("BENCH:", "PETITIONER:", "RESPONDENT:", "CITATION:", "EQUIVALENT CITATIONS:")
    for sent in sentences:
        if any(b in sent.upper() for b in boilerplate):
            continue
        if 90 <= len(sent) <= 210 and not sent.isupper():
            return sent.strip()
    return None


def build_eval_queries(
    chunks: list[dict], max_queries: int = 30, seed: int = 42
) -> list[dict]:
    rng = random.Random(seed)

    # Group valid chunks by doc_id so we sample across diverse cases
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in chunks:
        cid = row.get("chunk_id")
        text = row.get("text", "")
        if cid and len(text.split()) >= 60:
            by_doc[str(row.get("doc_id", "unknown"))].append(row)

    doc_ids = list(by_doc.keys())
    rng.shuffle(doc_ids)

    generated = []
    seen_queries = set()

    # Round-robin across documents until we reach max_queries
    idx = 0
    while len(generated) < max_queries and doc_ids:
        doc_id = doc_ids[idx % len(doc_ids)]
        doc_chunks = by_doc[doc_id]
        if not doc_chunks:
            doc_ids.remove(doc_id)
            continue

        chunk = doc_chunks.pop(rng.randrange(len(doc_chunks)))
        cid = str(chunk["chunk_id"])
        cleaned = clean_text(chunk["text"])

        # Alternate between lexical (citation/entity) and semantic (legal issue) queries
        if len(generated) % 2 == 0:
            citations = extract_citations(cleaned)
            case_title = extract_case_title(chunk.get("source_file", ""))
            if citations:
                query = f"{' '.join(citations)} {case_title}".strip()
            else:
                # Use top distinctive capitalized phrases + case title
                entities = re.findall(r"\b[A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{3,}){0,2}\b", cleaned)
                keywords = " ".join(dict.fromkeys(entities[:5]))
                query = f"{case_title} {keywords}".strip()
        else:
            issue_q = extract_legal_question(cleaned)
            if not issue_q:
                continue
            query = issue_q

        norm_q = query.lower()
        if len(query) >= 20 and norm_q not in seen_queries:
            seen_queries.add(norm_q)
            generated.append(
                {
                    "query": query,
                    "relevant_chunk_ids": [cid],
                }
            )

        idx += 1

    return generated


def main():
    parser = argparse.ArgumentParser(
        description="Generate starter evaluation queries mapped to exact chunk_ids."
    )
    parser.add_argument(
        "-n",
        "--num-queries",
        type=int,
        default=30,
        help="Number of evaluation queries to generate (default: 30).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing queries.jsonl instead of overwriting.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible chunk sampling (default: 42).",
    )
    args = parser.parse_args()

    chunks = read_jsonl(CHUNKS_JSONL_PATH)
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_JSONL_PATH}.")

    eval_pairs = build_eval_queries(chunks, max_queries=args.num_queries, seed=args.seed)

    EVAL_QUERIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    with EVAL_QUERIES_PATH.open(mode, encoding="utf-8") as f:
        for item in eval_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {len(eval_pairs)} evaluation queries to {EVAL_QUERIES_PATH}.")
    for sample in eval_pairs[:4]:
        print(f"  - {sample}")


if __name__ == "__main__":
    main()
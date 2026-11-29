import argparse
import json
from pathlib import Path
import bm25s
import Stemmer

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_DIR = ROOT_DIR / "models" / "bm25_index"
DEFAULT_CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chucks.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_index(
    records: list[dict],
    index_dir: Path = DEFAULT_INDEX_DIR,
    stemmer: Stemmer.Stemmer | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> bm25s.BM25:
    stemmer = stemmer or Stemmer.Stemmer("english")
    texts = [rec["text"] for rec in records]
    tokens = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer)

    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(tokens)
    Path(index_dir).parent.mkdir(parents=True, exist_ok=True)
    retriever.save(str(index_dir), corpus=records)
    return retriever


class Retriever:
    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR, stemmer: Stemmer.Stemmer | None = None) -> None:
        index_path = Path(index_dir)
        if not index_path.exists():
            raise FileNotFoundError(f"BM25 index directory not found: {index_path}")
        self.stemmer = stemmer or Stemmer.Stemmer("english")
        self.retriever = bm25s.BM25.load(str(index_path), load_corpus=True, mmap=True)

    def search(self, query: str, k: int = 5) -> list[dict]:
        corpus_size = len(self.retriever.corpus) if self.retriever.corpus is not None else 0
        top_k = min(k, corpus_size)
        if top_k <= 0 or not query.strip():
            return []

        q_tokens = bm25s.tokenize(query, stopwords="en", stemmer=self.stemmer)
        docs, scores = self.retriever.retrieve(q_tokens, k=top_k)

        hits: list[dict] = []
        for rank in range(docs.shape[1]):
            raw_item = docs[0, rank]
            item = dict(raw_item) if isinstance(raw_item, dict) else {"text": str(raw_item)}
            item["rank"] = rank + 1
            item["score"] = float(scores[0, rank])
            hits.append(item)
        return hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone BM25 retrieval script.")
    parser.add_argument("--query", type=str, required=True, help="Search query text")
    parser.add_argument("--k", type=int, default=5, help="Number of top results to return")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR, help="Path to saved BM25 index")
    parser.add_argument("--build-from", type=Path, default=None, help="Optional JSONL path to build index before querying")
    args = parser.parse_args()

    stemmer = Stemmer.Stemmer("english")
    if args.build_from is not None:
        records = load_jsonl(args.build_from)
        build_index(records, index_dir=args.index_dir, stemmer=stemmer)

    engine = Retriever(index_dir=args.index_dir, stemmer=stemmer)
    results = engine.search(args.query, k=args.k)

    print(f"Query: {args.query!r} | Top {len(results)} results")
    for hit in results:
        identifier = hit.get("chunk_id") or hit.get("doc_id") or f"result_{hit['rank']}"
        preview = hit["text"][:50].replace("\n", " ")
        print(f"  #{hit['rank']} | score={hit['score']:.4f} | id={identifier} | {preview}")

if __name__ == "__main__":
    main()
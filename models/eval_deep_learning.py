import argparse
import json
import math
import re
from pathlib import Path

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_JSONL_PATH = ROOT_DIR / "data" / "processed" / "chunks.jsonl"
FAISS_INDEX_PATH = ROOT_DIR / "models" / "deep_learning_index" / "inlegalbert_faiss.index"
METADATA_PATH = ROOT_DIR / "models" / "deep_learning_index" / "chunk_metadata.json"
EVAL_QUERIES_PATH = ROOT_DIR / "data" / "eval" / "queries_ollama.jsonl"
MODEL_NAME = "law-ai/InLegalBERT"


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer suitable for legal citations and terms."""
    return re.findall(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*", text.lower())


def mean_pooling(model_output, attention_mask):
    """Mean-pool token embeddings using the attention mask."""
    token_embeddings = model_output[0]
    input_mask_expanded = (
        attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    )
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask


class DenseRetriever:
    """FAISS IndexFlatIP retriever backed by InLegalBERT."""

    def __init__(self, index_path: Path, metadata: list[dict], model_name: str):
        self.index = faiss.read_index(str(index_path))
        self.metadata = metadata
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode_query(self, query: str) -> np.ndarray:
        with torch.no_grad():
            encoded = self.tokenizer(
                [query],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    output = self.model(**encoded)
            else:
                output = self.model(**encoded)

            pooled = mean_pooling(output, encoded["attention_mask"])
            normalized = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            return normalized.cpu().numpy().astype("float32")

    def search(self, query: str, top_k: int) -> list[str]:
        query_vec = self.encode_query(query)
        k = min(top_k, self.index.ntotal)
        if k <= 0:
            return []
        _, indices = self.index.search(query_vec, k)
        results = []
        for idx in indices[0]:
            if idx != -1:
                chunk_id = self.metadata[idx].get("chunk_id")
                if chunk_id is not None:
                    results.append(str(chunk_id))
        return results


class BM25Retriever:
    """Lexical BM25Okapi retriever over chunk texts."""

    def __init__(self, metadata: list[dict]):
        self.metadata = metadata
        self.chunk_ids = [str(item["chunk_id"]) for item in metadata]
        self.corpus_tokens = [tokenize(item["text"]) for item in metadata]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int) -> list[str]:
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        top_indices = np.argsort(scores)[::-1][:k]
        return [self.chunk_ids[i] for i in top_indices]


class HybridRRFRetriever:
    """Combines BM25 and Dense rankings via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        rrf_k: int = 60,
        candidate_multiplier: int = 4,
    ):
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

    def search(self, query: str, top_k: int) -> list[str]:
        pool_k = top_k * self.candidate_multiplier
        bm25_ranked = self.bm25.search(query, pool_k)
        dense_ranked = self.dense.search(query, pool_k)

        fused_scores: dict[str, float] = {}
        for rank, doc_id in enumerate(bm25_ranked, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (
                self.rrf_k + rank
            )
        for rank, doc_id in enumerate(dense_ranked, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (
                self.rrf_k + rank
            )

        ranked_ids = sorted(
            fused_scores.keys(), key=lambda d: fused_scores[d], reverse=True
        )
        return ranked_ids[:top_k]


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = ranked[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = ranked[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    hits = 0
    precisions = []
    for idx, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            hits += 1
            precisions.append(hits / idx)
    if not precisions:
        return 0.0
    denom = min(len(relevant), k)
    return sum(precisions) / denom


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top_k = ranked[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(top_k):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(idx + 2)

    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def load_metadata() -> list[dict]:
    if METADATA_PATH.exists():
        with METADATA_PATH.open(encoding="utf-8") as f:
            return json.load(f)

    if not CHUNKS_JSONL_PATH.exists():
        raise FileNotFoundError(
            f"Neither {METADATA_PATH} nor {CHUNKS_JSONL_PATH} was found."
        )

    metadata = []
    with CHUNKS_JSONL_PATH.open(encoding="utf-8") as f:
        idx = 0
        for line in f:
            if line.strip():
                item = json.loads(line)
                if item.get("text", "").strip():
                    metadata.append(
                        {
                            "faiss_id": idx,
                            "chunk_id": item.get("chunk_id"),
                            "doc_id": item.get("doc_id"),
                            "page": item.get("page"),
                            "text": item["text"],
                        }
                    )
                    idx += 1
    return metadata


def load_eval_queries(path: Path) -> list[dict]:
    """Expected JSONL format: {"query": "...", "relevant_chunk_ids": ["..."]}."""
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation queries file not found at {path}. "
            "Create it with 'query' and 'relevant_chunk_ids' per JSONL line."
        )
    queries = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                queries.append(
                    {
                        "query": row["query"],
                        "relevant_chunk_ids": {
                            str(cid) for cid in row["relevant_chunk_ids"]
                        },
                    }
                )
    return queries


def evaluate_retrievers(
    retrievers: dict, queries: list[dict], k: int = 10
) -> tuple[dict, dict]:
    metrics_by_model = {
        name: {
            "precision": [],
            "recall": [],
            "mrr": [],
            "map": [],
            "ndcg": [],
            "per_query": {},
        }
        for name in retrievers
    }

    for item in queries:
        query = item["query"]
        relevant = item["relevant_chunk_ids"]
        for name, retriever in retrievers.items():
            ranked = retriever.search(query, top_k=k)
            p = precision_at_k(ranked, relevant, k)
            r = recall_at_k(ranked, relevant, k)
            rr = reciprocal_rank(ranked, relevant)
            ap = average_precision_at_k(ranked, relevant, k)
            ndcg = ndcg_at_k(ranked, relevant, k)

            metrics_by_model[name]["precision"].append(p)
            metrics_by_model[name]["recall"].append(r)
            metrics_by_model[name]["mrr"].append(rr)
            metrics_by_model[name]["map"].append(ap)
            metrics_by_model[name]["ndcg"].append(ndcg)
            metrics_by_model[name]["per_query"][query] = {
                "precision": p,
                "recall": r,
                "mrr": rr,
                "map": ap,
                "ndcg": ndcg,
                "retrieved_top_k": ranked,
            }

    summary = {}
    for name, vals in metrics_by_model.items():
        summary[name] = {
            f"Precision@{k}": float(np.mean(vals["precision"])),
            f"Recall@{k}": float(np.mean(vals["recall"])),
            "MRR": float(np.mean(vals["mrr"])),
            f"MAP@{k}": float(np.mean(vals["map"])),
            f"nDCG@{k}": float(np.mean(vals["ndcg"])),
        }

    return summary, metrics_by_model


def assess_complementarity(
    queries: list[dict], per_query_metrics: dict, k: int = 10
) -> dict:
    bm25_q = per_query_metrics["bm25"]["per_query"]
    dense_q = per_query_metrics["dense"]["per_query"]
    hybrid_q = per_query_metrics["hybrid_rrf"]["per_query"]

    bm25_only_hits = 0
    dense_only_hits = 0
    both_hits = 0
    neither_hits = 0
    hybrid_zero_hits = 0

    for item in queries:
        q = item["query"]
        b_hit = bm25_q[q]["recall"] > 0
        d_hit = dense_q[q]["recall"] > 0
        h_hit = hybrid_q[q]["recall"] > 0
        if b_hit and d_hit:
            both_hits += 1
        elif b_hit and not d_hit:
            bm25_only_hits += 1
        elif d_hit and not b_hit:
            dense_only_hits += 1
        else:
            neither_hits += 1
        if not h_hit:
            hybrid_zero_hits += 1

    bm25_ndcg = float(np.mean(per_query_metrics["bm25"]["ndcg"]))
    dense_ndcg = float(np.mean(per_query_metrics["dense"]["ndcg"]))
    hybrid_ndcg = float(np.mean(per_query_metrics["hybrid_rrf"]["ndcg"]))

    best_single_ndcg = max(bm25_ndcg, dense_ndcg)
    complementary = (bm25_only_hits > 0 and dense_only_hits > 0) and (
        hybrid_ndcg > best_single_ndcg
    )

    return {
        "bm25_only_queries_with_hits": bm25_only_hits,
        "dense_only_queries_with_hits": dense_only_hits,
        "both_queries_with_hits": both_hits,
        "neither_queries_with_hits": neither_hits,
        "hybrid_zero_hit_queries": hybrid_zero_hits,
        f"bm25_ndcg@{k}": bm25_ndcg,
        f"dense_ndcg@{k}": dense_ndcg,
        f"hybrid_ndcg@{k}": hybrid_ndcg,
        "retain_hybrid": complementary,
    }


def query_retrievers(
    queries: list[str], retrievers: dict, metadata: list[dict], top_k: int = 5
) -> None:
    id_to_item = {str(item["chunk_id"]): item for item in metadata}

    for query in queries:
        print("\n" + "=" * 80)
        print(f"QUERY: {query}")
        for name, retriever in retrievers.items():
            print(f"\n--- {name} (Top {top_k}) ---")
            ranked_ids = retriever.search(query, top_k=top_k)
            for rank, cid in enumerate(ranked_ids, start=1):
                item = id_to_item.get(cid, {})
                snippet = item.get("text", "").replace("\n", " ")[:180]
                print(
                    f"  {rank}. [chunk_id={cid} | doc={item.get('doc_id')} | page={item.get('page')}] "
                    f"{snippet}..."
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query BM25, InLegalBERT Dense, and Hybrid RRF retrievers, or run benchmark evaluation."
    )
    parser.add_argument(
        "positional_queries",
        nargs="*",
        help="Optional query string(s) passed positionally.",
    )
    parser.add_argument(
        "-q",
        "--query",
        action="append",
        dest="queries",
        default=[],
        help="Query string to search (can be passed multiple times).",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=5,
        help="Number of top results to return per retriever (default: 5).",
    )
    parser.add_argument(
        "-r",
        "--retriever",
        choices=["all", "bm25", "dense", "hybrid"],
        default="all",
        help="Which retriever(s) to run (default: all).",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run benchmark evaluation using data/eval/queries.jsonl.",
    )
    return parser.parse_args()


def select_retrievers(
    choice: str, bm25: BM25Retriever, dense: DenseRetriever, hybrid: HybridRRFRetriever
) -> dict:
    if choice == "bm25":
        return {"bm25": bm25}
    if choice == "dense":
        return {"dense": dense}
    if choice == "hybrid":
        return {"hybrid_rrf": hybrid}
    return {"bm25": bm25, "dense": dense, "hybrid_rrf": hybrid}


def main():
    args = parse_args()
    metadata = load_metadata()

    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {FAISS_INDEX_PATH}. Run your indexing script first."
        )

    bm25_retriever = BM25Retriever(metadata)
    dense_retriever = DenseRetriever(FAISS_INDEX_PATH, metadata, MODEL_NAME)
    hybrid_retriever = HybridRRFRetriever(bm25_retriever, dense_retriever, rrf_k=60)

    active_retrievers = select_retrievers(
        args.retriever, bm25_retriever, dense_retriever, hybrid_retriever
    )

    cli_queries = args.queries + args.positional_queries
    if cli_queries and not args.eval:
        query_retrievers(cli_queries, active_retrievers, metadata, top_k=args.top_k)
        return

    top_k = args.top_k if args.eval else 10
    queries = load_eval_queries(EVAL_QUERIES_PATH)
    summary, per_query = evaluate_retrievers(active_retrievers, queries, k=top_k)

    print(f"\n=== Retrieval Benchmark (K={top_k}) ===")
    for model_name, scores in summary.items():
        print(
            f"{model_name:12s} | "
            f"P@{top_k}: {scores[f'Precision@{top_k}']:.4f} | "
            f"R@{top_k}: {scores[f'Recall@{top_k}']:.4f} | "
            f"MRR: {scores['MRR']:.4f} | "
            f"MAP@{top_k}: {scores[f'MAP@{top_k}']:.4f} | "
            f"nDCG@{top_k}: {scores[f'nDCG@{top_k}']:.4f}"
        )

    if {"bm25", "dense", "hybrid_rrf"}.issubset(per_query.keys()):
        complementarity = assess_complementarity(queries, per_query, k=top_k)
        print("\n=== Complementarity Check ===")
        for key, val in complementarity.items():
            print(f"{key}: {val}")

        selected_retriever = (
            "hybrid_rrf"
            if complementarity["retain_hybrid"]
            else (
                "dense"
                if complementarity[f"dense_ndcg@{top_k}"]
                >= complementarity[f"bm25_ndcg@{top_k}"]
                else "bm25"
            )
        )
        print(f"\nDecision: Retain '{selected_retriever}' for downstream retrieval.")

if __name__ == "__main__":
    main()

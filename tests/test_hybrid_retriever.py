import unittest

from app.schemas import LegalQuery, Passage
from app.services.hybrid_retriever import HybridRetriever


class StubRetriever:
    def __init__(self, doc_ids):
        self.passages = [
            Passage(
                chunk_id=f"{doc_id}:1",
                doc_id=doc_id,
                case_name=f"Case {doc_id}",
                text="Land possession and title evidence in the judgment.",
                relevance_reasons=["stub result"],
            )
            for doc_id in doc_ids
        ]
        self.requested_top_k = None

    def retrieve(self, query, top_k=5):
        self.requested_top_k = top_k
        return self.passages[:top_k]


class ShallowFullTextRetrievalTests(unittest.TestCase):
    def test_default_depth_includes_candidates_from_full_text_corpus(self):
        processed = StubRetriever(["chunk-1", "chunk-2", "chunk-3"])
        full_text = StubRetriever(["full-1", "full-2", "full-3"])

        retriever = object.__new__(HybridRetriever)
        retriever.lexical = processed
        retriever.dense = None
        retriever.full_text = full_text
        retriever.rrf_k = 60
        retriever.component_weights = {"BM25 chunks": 1.0, "Full-text BM25": 2.0}

        results = retriever.retrieve(LegalQuery(full_query="land possession title"), top_k=3)

        self.assertEqual(full_text.requested_top_k, 12)
        self.assertIn("full-1", {passage.doc_id for passage in results})


if __name__ == "__main__":
    unittest.main()

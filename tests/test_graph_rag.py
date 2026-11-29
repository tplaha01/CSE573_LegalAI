import unittest

from app.schemas import Passage
from app.services.graph_rag import GraphRAGService


class FakeGraph:
    def __init__(self, rows):
        self.rows = rows
        self.kwargs = None

    def expand(self, seed_ids, **kwargs):
        self.kwargs = kwargs
        return self.rows


class GraphRAGTests(unittest.TestCase):
    def test_deduplicates_candidates_and_excludes_seed_cases(self):
        graph = FakeGraph([
            {"doc_id": "seed", "case_name": "Seed", "hop": 1},
            {"doc_id": "2", "case_name": "Connected", "hop": 2, "source_id": "seed"},
            {"doc_id": "2", "case_name": "Connected", "hop": 1, "source_id": "seed"},
        ])
        passage = Passage(chunk_id="seed-1", doc_id="seed", case_name="Seed", text="evidence")

        candidates = GraphRAGService(graph).expand([passage])

        self.assertEqual([candidate.doc_id for candidate in candidates], ["2"])
        self.assertEqual(candidates[0].graph_distance, 1)
        self.assertFalse(candidates[0].has_passage_evidence)
        self.assertEqual(candidates[0].source_seed_ids, ["seed"])
        self.assertEqual(graph.kwargs["exclude_ids"], ["seed"])

    def test_no_graph_is_a_safe_noop(self):
        passage = Passage(chunk_id="1", doc_id="1", case_name="Case", text="evidence")
        self.assertEqual(GraphRAGService().expand([passage]), [])


if __name__ == "__main__":
    unittest.main()

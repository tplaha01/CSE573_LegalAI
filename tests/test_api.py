import unittest

from app.api import app
from app.services.mock_retriever import MockRetriever
from app.services.rag import RAGService
from app.schemas import CaseAnalysisRequest


class ApiServiceTests(unittest.TestCase):
    def test_graph_off_does_not_return_graph_candidates(self):
        response = RAGService(MockRetriever()).analyze(CaseAnalysisRequest(
            legal_issues="broker authority contract", use_graph=False))
        self.assertEqual(response.graph_candidates, [])
        self.assertTrue(response.citations)

    def test_health_route_is_registered(self):
        routes = {route.path for route in app.routes}
        self.assertIn("/health", routes)
        self.assertIn("/api/analyze", routes)


if __name__ == "__main__":
    unittest.main()

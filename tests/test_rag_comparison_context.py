import unittest
from datetime import date
from types import SimpleNamespace

from app.schemas import CaseAnalysisRequest, LegalQuery, Passage
from app.services.llm import InvalidModelResponse, LLMAnswer
from app.services.rag import GenerationValidationFailed, RAGService


class ContextRetriever:
    retrieval_mode = "test"

    def __init__(self):
        self.context_calls = []

    def retrieve(self, query: LegalQuery, top_k=5):
        return [Passage(chunk_id="primary", doc_id="case1", case_name="Case One", text="Rule passage about adverse possession.")]

    def retrieve_case_context(self, query, doc_ids, top_k_per_doc=1):
        self.context_calls.append(query.case_context_query)
        if "procedural history" in query.case_context_query:
            return [Passage(chunk_id="facts", doc_id="case1", case_name="Case One", text="The claimant cultivated the land from 2008.")]
        return [Passage(chunk_id="outcome", doc_id="case1", case_name="Case One", text="The appeal was dismissed.")]


class CapturingLLM:
    available = True
    configured = True
    model = "test-model"

    def answer(self, query, evidence):
        self.query = query
        self.evidence = evidence
        return LLMAnswer("structured analysis", "{}", {}, [])


class RepairingLLM(CapturingLLM):
    def __init__(self, always_invalid=False):
        self.calls = []
        self.always_invalid = always_invalid

    def answer(self, query, evidence, repair_feedback=None):
        self.calls.append(repair_feedback)
        if repair_feedback is None or self.always_invalid:
            raise InvalidModelResponse("quote does not match passage", "{}", {})
        return LLMAnswer("repaired structured analysis", "{}", {}, [])


class RAGComparisonContextTests(unittest.TestCase):
    def test_passes_user_fields_separately_and_supplies_context_passages(self):
        retriever = ContextRetriever()
        service = RAGService(retriever)
        service.llm = CapturingLLM()
        request = CaseAnalysisRequest(
            facts="Family cultivated land since 2008.",
            legal_issues="Whether permissive entry became adverse.",
            petitioner_arguments="Possession became hostile after notice.",
            respondent_arguments="Entry was permissive and no hostile notice was given.",
            use_graph=False,
        )
        response = service.analyze(request)

        self.assertEqual(service.llm.query["facts"], request.facts)
        self.assertEqual(service.llm.query["legal_issues"], request.legal_issues)
        self.assertEqual(service.llm.query["petitioner_arguments"], request.petitioner_arguments)
        self.assertEqual(service.llm.query["respondent_arguments"], request.respondent_arguments)
        self.assertEqual({item["chunk_id"] for item in service.llm.evidence}, {"primary", "facts", "outcome"})
        self.assertEqual(len(response.precedents), 1)
        self.assertEqual(len(response.precedents[0].passages), 3)
        self.assertEqual(len(response.citations), 3)
        self.assertEqual(len(retriever.context_calls), 2)

    def test_retries_invalid_generation_once_and_returns_llm_result(self):
        service = RAGService(ContextRetriever())
        service.llm = RepairingLLM()

        response = service.analyze(CaseAnalysisRequest(
            facts="Family cultivated land since 2008.",
            legal_issues="Whether permissive entry became adverse.",
            use_graph=False,
        ))

        self.assertEqual(response.generation_mode, "llm")
        self.assertEqual(response.run_metadata["generation_attempts"], 2)
        self.assertEqual(len(service.llm.calls), 2)
        self.assertIn("quote does not match passage", service.llm.calls[1])

    def test_does_not_silently_return_extractive_result_after_failed_repair(self):
        service = RAGService(ContextRetriever())
        service.llm = RepairingLLM(always_invalid=True)

        with self.assertRaises(GenerationValidationFailed):
            service.analyze(CaseAnalysisRequest(
                facts="Family cultivated land since 2008.",
                legal_issues="Whether permissive entry became adverse.",
                use_graph=False,
            ))

        self.assertEqual(len(service.llm.calls), 2)


if __name__ == "__main__":
    unittest.main()

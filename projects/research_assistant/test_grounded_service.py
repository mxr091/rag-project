from __future__ import annotations

import unittest

from document import Chunk
from grounded_service import GroundedRAGService, REFUSAL_TEXT, rewrite_follow_up
from vector_retriever import VectorSearchResult


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, *, top_k=3, filters=None):
        self.calls.append((query, top_k, filters))
        return self.results[:top_k]


class FakeGenerator:
    def __init__(self, answer):
        self.answer = answer
        self.call_count = 0

    def generate(self, prompt, results):
        self.call_count += 1
        return self.answer


def make_result():
    chunk = Chunk(
        chunk_id="jobs.csv#job-1#chunk-0",
        source="jobs.csv#job-1",
        text="深圳 AI Agent 工程师要求 Python、RAG 和模型评测能力。",
        start=0,
        end=40,
        metadata={"city": "深圳", "source_url": "https://example.test/job/1"},
    )
    return VectorSearchResult(chunk=chunk, score=0.91)


class GroundedRAGServiceTests(unittest.TestCase):
    def test_answer_keeps_valid_citation_and_source(self):
        service = GroundedRAGService(
            FakeRetriever([make_result()]),
            FakeGenerator("岗位要求 Python 和 RAG。[1]"),
        )
        answer = service.answer("深圳 Agent 岗位需要什么技能？", filters={"city": "深圳"})
        self.assertFalse(answer.refused)
        self.assertEqual(answer.citations[0].source, "jobs.csv#job-1")
        self.assertEqual(answer.citations[0].source_url, "https://example.test/job/1")

    def test_empty_retrieval_refuses_without_calling_generator(self):
        generator = FakeGenerator("不应被调用")
        service = GroundedRAGService(FakeRetriever([]), generator)
        answer = service.answer("不存在的岗位")
        self.assertTrue(answer.refused)
        self.assertEqual(answer.answer, REFUSAL_TEXT)
        self.assertEqual(answer.failure_type, "retrieval_empty")
        self.assertEqual(generator.call_count, 0)

    def test_invalid_citation_becomes_safe_refusal(self):
        service = GroundedRAGService(
            FakeRetriever([make_result()]),
            FakeGenerator("证据里没有的结论。[9]"),
        )
        answer = service.answer("问题")
        self.assertTrue(answer.refused)
        self.assertEqual(answer.failure_type, "citation_validation")

    def test_city_follow_up_reuses_previous_intent(self):
        rewritten = rewrite_follow_up("那广州呢？", "深圳的 AI Agent 岗位需要哪些技能？")
        self.assertEqual(rewritten, "广州的 AI Agent 岗位需要哪些技能？")

    def test_rejects_out_of_contract_inputs(self):
        service = GroundedRAGService(FakeRetriever([make_result()]))
        with self.assertRaises(ValueError):
            service.answer("问题", top_k=6)
        with self.assertRaises(ValueError):
            service.answer("问题", filters={"unknown": "x"})


if __name__ == "__main__":
    unittest.main()

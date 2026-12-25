"""Public, compositional checks for request planning, independent of retrieval."""
from itertools import permutations
import unittest
from unittest.mock import patch

from grounded_service import GroundedRAGService
from job_intent import IntentKind, plan_query
from market_analysis import MarketAwareJobService
from test_grounded_service import FakeRetriever, make_result


class JobIntentTests(unittest.TestCase):
    def test_order_and_output_position_are_independent_of_the_filter(self):
        for items in permutations(("检索增强生成", "Python", "生产部署")):
            for prompt in ("哪些岗位必须掌握{}？职责有何异同？", "请对照岗位的职责，三项缺一不可。{}"):
                q = prompt.format("、".join(items))
                with self.subTest(question=q):
                    plan = plan_query(q)
                    self.assertEqual(plan.conditions, {"RAG", "Python", "部署"})
                    self.assertEqual(plan.kind, IntentKind.COMPARE)

    def test_identifiers_have_boundaries_and_unicode_forms(self):
        for skill in ("GraphRAG", "RAGged", "MyRAG", "rag_helper"):
            self.assertNotIn("RAG", plan_query(f"岗位需要{skill}、Python及部署").conditions)
        self.assertEqual(plan_query("岗位必须掌握ＲＡＧ，ｐｙｔｈｏｎ 和 Deployment").kind, IntentKind.COMPARE)

    def test_same_scope_and_independent_populations(self):
        for question in ("一组要求RAG，另一组要求部署和Python，比较这两组职位的职责。",
                         "需要Python的职位与需要RAG和部署的职位都做什么？"):
            self.assertIn("multiple_targets", plan_query(question).blockers)
        self.assertEqual(plan_query("RAG、Python及部署都必备的岗位，这些岗位的职责如何？").kind,
                         IntentKind.COMPARE)

    def test_nonrepresentable_conditions_block_comparison(self):
        for extra in ("还要带团队", "必须有硕士学位", "每周远程一天", "地点不限于上海", "月薪过万",
                      "还要精通Rust", "要求两年经验", "不能要求部署", "Python是可选项"):
            plan = plan_query("挑出要求RAG、Python和模型部署的职位，" + extra + "，对照职责")
            with self.subTest(extra=extra):
                self.assertEqual(plan.kind, IntentKind.REJECT)
                self.assertTrue(plan.blockers)
        self.assertIn("alternative", plan_query("比较要求Python或RAG以及部署的岗位职责").blockers)

    def test_definition_selection_and_mixed_request(self):
        question = "用通俗的话解释职位描述里的RAG、Python和部署"
        self.assertEqual(plan_query(question + "，不用筛选").kind, IntentKind.DEFINE)
        self.assertEqual(plan_query(question + "，然后帮我找满足全部要求的岗位").kind, IntentKind.REJECT)

    def test_market_and_evidence_questions_have_different_targets(self):
        self.assertEqual(plan_query("比较各岗位中Python、RAG和部署的出现率").kind, IntentKind.MARKET)
        self.assertEqual(plan_query("行业里哪些岗位明确提到了Python？").kind, IntentKind.LOOKUP)
        self.assertEqual(plan_query("这些岗位的整体要求", filters={"company": "示例"}).kind, IntentKind.LOOKUP)

    def test_city_switch_is_the_only_inheritance(self):
        old = "深圳各技能出现率如何？"
        for q in ("那换到上海看看", "如果改成上海市呢？", "上海？"):
            self.assertEqual(plan_query(q, old).resolved_query, old.replace("深圳", "上海"))
        for q in ("广州还招Java吗？", "上海和广州呢？", "那广州应该先学什么？", "换成上海的岗位说明"):
            self.assertEqual(plan_query(q, old).resolved_query, q)

    def test_skill_is_bound_as_an_object_in_both_directions(self):
        for q in ("哪些职位明确要求掌握Rust？", "找把Rust当作硬性条件的岗位。"):
            plan = plan_query(q)
            self.assertEqual(plan.focus_term, "rust")
            self.assertTrue(plan.focus_required)
        self.assertIsNone(plan_query("某企业的Rust开发工程师岗位需要哪些技术？").focus_term)
        self.assertIsNone(plan_query("某岗位需要哪些RAG开发技能？").focus_term)

    def test_mentions_are_distinct_from_necessity(self):
        plan = plan_query("哪个岗位提及 C++？请附来源。")
        self.assertEqual(plan.focus_term, "c++")
        self.assertFalse(plan.focus_required)
        self.assertIsNone(plan_query("哪些岗位要求C++和Python？").focus_term)

    def test_one_plan_for_default_service(self):
        retriever = FakeRetriever([make_result()])
        service = MarketAwareJobService(lambda: GroundedRAGService(retriever), None)
        with patch("market_analysis.plan_query", wraps=plan_query) as planner, \
                patch("grounded_service.plan_query", side_effect=AssertionError("planned twice")):
            answer = service.answer("哪些岗位明确要求Rust？")
        planner.assert_called_once()
        self.assertEqual(answer.failure_type, "evidence_insufficient")
        self.assertFalse(answer.citations)

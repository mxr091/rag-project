from __future__ import annotations

from itertools import permutations
import unittest

from condition_comparison import build_comparison, query_route
from test_condition_comparison import result


def row(skills, requirements="工程基础", duties="整理资料"):
    return build_comparison([result(skills=skills, requirements=requirements, duties=duties)])["rows"][0]


class RequirementParserTests(unittest.TestCase):
    def test_compound_deployment_is_a_capability_only_with_a_supported_context(self):
        for text in ("容器化部署", "模型容器化部署经验", "自动化部署能力", "服务自动化部署"):
            check = row("RAG；Python/Go；" + text)["checks"]["部署"]
            self.assertEqual(check["status"], "required", text)
            self.assertEqual(check["evidence"][0]["term"]["quote"], "部署")
        for text, status in (("容器化部署优先", "preferred"), ("容器化部署讲座", "unknown"),
                             ("调研容器化部署", "unknown"), ("不需要容器化部署", "negated")):
            self.assertEqual(row(text)["checks"]["部署"]["status"], status, text)

    def test_cross_field_position_is_relative_to_the_full_list(self):
        for pos in ("第三项", "第3项", "末项"):
            note = "上述技能中的" + pos + "仅作为加分项"
            checks = row("Python；RAG；模型部署", note)["checks"]
            self.assertEqual([checks[k]["status"] for k in ("Python", "RAG", "部署")],
                             ["required", "required", "preferred"])
            self.assertIn(note, [s["quote"] for s in checks["部署"]["evidence"][0]["qualifiers"]])
        checks = row("沟通能力；RAG；Python；模型部署", "前述技能里第二项为加分项")["checks"]
        self.assertEqual(checks["RAG"]["status"], "preferred")
        self.assertEqual(checks["Python"]["status"], "required")
        for note in ("上述技能中的第九项为加分项", "上述技能中的第三项Python为加分项"):
            checks = row("Python；RAG；模型部署", note)["checks"]
            self.assertTrue(all(c["status"] == "unknown" for c in checks.values()))

    def test_comma_local_modifiers_do_not_pollute_siblings(self):
        item = row("Python和RAG均必需，部署经验加分")
        self.assertEqual([item["checks"][key]["status"] for key in ("Python", "RAG", "部署")],
                         ["required", "required", "preferred"])

    def test_named_and_remaining_references_keep_original_antecedents(self):
        item = row("Python、RAG、部署；其中Python为必需，其他两项为加分")
        self.assertEqual([item["checks"][key]["status"] for key in ("Python", "RAG", "部署")],
                         ["required", "preferred", "preferred"])
        proof = item["checks"]["部署"]["evidence"][0]
        self.assertIn("其他两项", proof["quote"])
        self.assertEqual(proof["term"]["quote"], "部署")
        self.assertTrue(proof["rule"].startswith("reference:"))

    def test_reference_counts_include_opaque_non_target_items(self):
        item = row("Python可选；RAG、沟通能力；后两项必需")
        self.assertEqual(item["checks"]["Python"]["status"], "preferred")
        self.assertEqual(item["checks"]["RAG"]["status"], "required")
        item = row("Python、Java、RAG、部署；后两项加分")
        self.assertEqual(item["checks"]["Python"]["status"], "required")
        self.assertEqual(item["checks"]["RAG"]["status"], "preferred")

    def test_reference_resets_at_sentence_and_rejects_unresolved_count(self):
        item = row("Python为加分项。RAG与部署均必需；上述两项为必需")
        self.assertEqual(item["checks"]["Python"]["status"], "preferred")
        for text in ("Python、RAG、部署；后两三项为必需", "Python、RAG；后三项可选", "Python、RAG；其中一项必需"):
            item = row(text)
            self.assertEqual(item["checks"]["Python"]["status"], "unknown")

    def test_other_subject_inherits_across_coordinated_actions(self):
        item = row("工程基础", duties="供应商负责Python开发和优化RAG；本岗完成模型部署")
        self.assertEqual(item["checks"]["Python"]["status"], "unknown")
        self.assertEqual(item["checks"]["RAG"]["status"], "unknown")
        self.assertEqual(item["checks"]["部署"]["status"], "required")
        item = row("Python、RAG", duties="客户团队负责模型部署")
        self.assertEqual(item["checks"]["部署"]["status"], "unknown")

    def test_subject_inherits_across_weak_boundary_and_explicit_role_resets(self):
        for duties in ("供应商负责模型训练，并掌握Python、RAG与部署",
                       "供应商负责模型训练，能够使用Python、开发RAG并完成部署"):
            item = row("工程基础", duties=duties)
            self.assertTrue(all(check["status"] == "unknown" for check in item["checks"].values()))
        item = row("工程基础", duties="供应商负责模型训练，本岗使用Python、开发RAG并完成部署")
        self.assertTrue(all(check["status"] == "required" for check in item["checks"].values()))

    def test_unresolved_negative_cannot_be_overridden_by_positive_substring(self):
        for text in ("部署能力不应作为硬性条件", "不能要求部署", "Python、RAG、部署；并不是所有技能都必须掌握"):
            item = row(text)
            self.assertNotEqual(item["checks"]["部署"]["status"], "required")

    def test_numbered_query_consumes_only_conditions_and_known_request_fragments(self):
        text = "帮我核对以下条件均为必需的岗位：\n1. Python\n2. RAG\n3. 模型部署\n最后对照这些岗位的职责，不补充摘要以外的信息。"
        self.assertEqual(query_route(text), "supported")
        for suffix in ("且必须具备工作经验", "只看深圳", "至少3年", "允许远程办公"):
            self.assertEqual(query_route("列出要求RAG、Python和部署的岗位，" + suffix), "unsupported")

    def test_independent_statements_are_order_invariant_and_keep_parentheses(self):
        for parts in permutations(("Python（必需）", "RAG（加分）", "部署（无需）")):
            item = row("；".join(parts))
            self.assertEqual([item["checks"][key]["status"] for key in ("Python", "RAG", "部署")],
                             ["required", "preferred", "negated"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from condition_evaluation import ROOT, evaluate, evaluate_case


def sample():
    return {"id": "separate-example", "kind": "evidence", "split": "dev",
            "skills": "Python、RAG", "requirements": "部署为加分项", "duties": "建设知识库",
            "expected_statuses": {"RAG": "required", "Python": "required", "部署": "preferred"},
            "expected_group": "存在择一或加分限定"}


class ConditionEvaluationTests(unittest.TestCase):
    def test_frozen_development_cases_remain_regressions(self):
        for name in ("condition_challenge_cases.json", "condition_challenge_v2_cases.json", "condition_challenge_v3_cases.json"):
            report = evaluate(ROOT / "eval" / name, split="dev")
            self.assertTrue(report["passed"], report["results"])
            self.assertEqual(report["real_api_calls"], 0)

    def test_implementation_fingerprint_includes_parser_dependency(self):
        cases = ROOT / "eval" / "condition_challenge_v3_cases.json"
        before = evaluate(cases)
        original_read = Path.read_bytes
        def changed_read(path):
            value = original_read(path)
            return value + b"# changed parser" if path.name == "requirement_parser.py" else value
        with patch.object(Path, "read_bytes", changed_read):
            after = evaluate(cases)
        self.assertNotEqual(before["implementation_sha256"], after["implementation_sha256"])
        self.assertNotEqual(before["implementation_files_sha256"]["requirement_parser.py"],
                            after["implementation_files_sha256"]["requirement_parser.py"])

    def test_safe_abstention_still_fails_exact_acceptance(self):
        case = sample()
        case["requirements"] = "工程经验"
        case["expected_statuses"]["部署"] = "required"
        case["expected_group"] = "条件满足"
        result = evaluate_case(case)
        self.assertFalse(result["passed"])
        self.assertFalse(result["unsafe_overclaim"])
        self.assertEqual(result["abstained_conditions"], ["部署"])

    def test_frozen_hash_is_checked_before_labels_are_used(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                evaluate(Path("frozen.json"), expected_sha256="different")

    def test_dev_selection_does_not_evaluate_holdout(self):
        hidden = {**sample(), "id": "reserved", "split": "holdout", "kind": "unsupported-probe"}
        dataset = {"schema_version": 1, "provenance": "Synthetic test", "cases": [sample(), hidden]}
        with patch.object(Path, "read_bytes", return_value=json.dumps(dataset).encode("utf-8")):
            report = evaluate(Path("cases.json"), split="dev")
        self.assertTrue(report["passed"])
        self.assertEqual(report["total"], 1)


if __name__ == "__main__":
    unittest.main()

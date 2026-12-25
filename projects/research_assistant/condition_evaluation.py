"""Offline condition/query probes with frozen labels and explicit abstentions.

The corpus is authored by an AI reviewer. It is not human gold or a population
sample. A label mismatch fails exact acceptance even when it safely abstains.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from condition_comparison import build_comparison, query_route

ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "eval" / "condition_challenge_cases.json"


def evaluate_case(case: dict) -> dict:
    if case["kind"] == "query":
        actual = query_route(case["question"])
        return {"id": case["id"], "kind": "query", "expected": case["expected_route"],
                "actual": actual, "passed": actual == case["expected_route"],
                "unsafe_overclaim": actual == "supported" and case["expected_route"] != "supported"}
    if case["kind"] != "evidence":
        raise ValueError("unsupported challenge kind")
    text = (f"岗位名称：挑战岗位 公司：合成测试 技能要求：{case['skills']} "
            f"职责摘要：{case['duties']} 任职要求摘要：{case['requirements']} 标准化技能：")
    chunk = SimpleNamespace(chunk_id=case["id"] + "#chunk", source=case["id"], text=text, start=0)
    row = build_comparison([SimpleNamespace(chunk=chunk)])["rows"][0]
    actual = {key: check["status"] for key, check in row["checks"].items()}
    mismatches = [key for key in actual if actual[key] != case["expected_statuses"][key]]
    overclaims = [key for key in actual if actual[key] == "required" and case["expected_statuses"][key] != "required"]
    return {"id": case["id"], "kind": "evidence", "expected": case["expected_statuses"],
            "actual": actual, "expected_group": case["expected_group"], "actual_group": row["group"],
            "passed": not mismatches and row["group"] == case["expected_group"],
            "status_mismatches": mismatches, "unsafe_overclaim": bool(overclaims),
            "overclaimed_conditions": overclaims,
            "abstained_conditions": [key for key in actual if actual[key] == "unknown" and case["expected_statuses"][key] == "required"]}


def evaluate(path: Path, split: str = "dev", expected_sha256: str | None = None) -> dict:
    raw = path.read_bytes()
    fingerprint = sha256(raw).hexdigest()
    if expected_sha256 and fingerprint != expected_sha256:
        raise ValueError("frozen challenge hash mismatch")
    dataset = json.loads(raw)
    if dataset["schema_version"] != 1 or split not in {"dev", "holdout", "all"}:
        raise ValueError("unsupported challenge schema or split")
    cases = dataset["cases"]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate challenge IDs")
    selected = [case for case in cases if split == "all" or case["split"] == split]
    if not selected:
        raise ValueError("challenge split is empty")
    results = [evaluate_case(case) for case in selected]
    implementation_files = {name: sha256((ROOT / name).read_bytes()).hexdigest()
                            for name in ("condition_comparison.py", "requirement_parser.py", "job_intent.py")}
    implementation_sha = sha256(json.dumps(implementation_files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema_version": 1, "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "dataset_sha256": fingerprint, "implementation_sha256": implementation_sha,
            "implementation_files_sha256": implementation_files,
            "provenance": dataset["provenance"], "split": split,
            "real_api_calls": 0, "total": len(results), "exact_passed": sum(item["passed"] for item in results),
            "unsafe_overclaims": sum(item["unsafe_overclaim"] for item in results),
            "passed": all(item["passed"] for item in results), "results": results}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("refusing to overwrite an evaluation")
    report = evaluate(args.cases, args.split, args.expected_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(json.dumps({key: report[key] for key in ("dataset_sha256", "implementation_sha256", "split", "total", "exact_passed", "unsafe_overclaims", "passed")} |
                     {"failures": [item for item in report["results"] if not item["passed"]], "report": str(args.output)},
                     ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

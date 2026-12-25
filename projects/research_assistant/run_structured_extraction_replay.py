"""Run source-bound synthetic replies through the real FastAPI ASGI contract.

Only ReplayConditionExtractor is constructed: no credentials, provider, model
downloads or external HTTP calls. Results are contract evidence, not quality.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from fastapi.testclient import TestClient

from api import create_app
from document import Chunk
from grounded_service import GroundedRAGService
from structured_extraction import JsonlExtractionAudit, ReplayConditionExtractor, build_extraction_request
from vector_retriever import VectorSearchResult

ROOT = Path(__file__).resolve().parent
DEFAULT_FIXTURE = ROOT / "eval" / "structured_extraction_replay.json"


def prepare_case(fixture: dict, case: dict):
    sources = deepcopy(fixture["sources"])
    for override in case.get("source_overrides", []):
        sources[override["index"]][override["field"]] = override["value"]
    results = []
    for source in sources:
        text = (f"岗位名称：{source['title']} 公司：合成回放 技能要求：{source['skills']} "
                f"职责摘要：{source['duties']} 任职要求摘要：{source['requirements']} 标准化技能：")
        results.append(VectorSearchResult(Chunk(source["id"] + "#chunk", source["id"], text, 0, len(text)), 1.0))
    reply = deepcopy(fixture["base_reply"])
    for mutation in case["mutations"]:
        node = reply
        for part in mutation["path"][:-1]:
            node = node[part]
        node[mutation["path"][-1]] = mutation["value"]
    raw = case.get("raw_response", json.dumps(reply, ensure_ascii=False))
    return tuple(results), raw


class FrozenFixtureRetriever:
    def __init__(self, question, results):
        self.question, self.results = question, results

    def search(self, query, *, top_k, filters=None):
        if query != self.question or top_k != len(self.results) or filters:
            raise ValueError("only the unfiltered synthetic fixture is allowed")
        return self.results


class NoGeneration:
    calls = 0

    def generate(self, *args):
        self.calls += 1
        raise AssertionError("structured replay must not fall back to generation")


class CountedReplay(ReplayConditionExtractor):
    calls = 0

    def extract(self, request):
        self.calls += 1
        return super().extract(request)


def run(fixture_path: Path, output: Path) -> dict:
    audit_path = output.with_suffix(".audit.jsonl")
    if any(path.exists() for path in (output, output.with_suffix(".trace.jsonl"), audit_path)):
        raise FileExistsError("refusing to overwrite replay evidence")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    if fixture["schema_version"] != 1:
        raise ValueError("unsupported replay fixture")
    output.parent.mkdir(parents=True, exist_ok=True)
    audit = JsonlExtractionAudit(audit_path)
    report = {"schema_version": 1, "started_at": datetime.now(timezone.utc).isoformat(),
              "verification_layer": "synthetic saved replies + real FastAPI ASGI; not provider, TCP, browser or accuracy validation",
              "fixture_sha256": sha256(fixture_path.read_bytes()).hexdigest(), "evidence_kind": fixture["evidence_kind"],
              "real_api_calls": 0, "provider_tokens_this_run": 0, "max_respond_calls_per_candidate_request": 1,
              "implementation_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in (
                  "structured_extraction.py", "condition_comparison.py", "requirement_parser.py", "job_intent.py",
                  "grounded_service.py", "api.py", "run_structured_extraction_replay.py")},
              "cases": []}
    for case in fixture["cases"]:
        results, raw = prepare_case(fixture, case)
        request = build_extraction_request(fixture["question"], results)
        extractor = CountedReplay(prompt_sha256="different" if case.get("wrong_prompt_hash") else request.prompt_sha256,
            manifest_sha256=request.manifest_sha256, content=raw, usage=case.get("usage"),
            finish_reason=case.get("finish_reason", "stop"))
        generator = NoGeneration()
        service = GroundedRAGService(FrozenFixtureRetriever(fixture["question"], results), generator,
                                     condition_extractor=extractor, condition_audit_sink=audit)
        app = create_app(service, strategy="lexical", trace_path=output.with_suffix(".trace.jsonl"))
        with TestClient(app) as client:
            response = client.post("/ask", json={"question": fixture["question"], "top_k": len(results)})
        payload = response.json()
        errors = []
        expected_failure = case.get("expected_failure")
        if expected_failure:
            if response.status_code != 503 or payload.get("detail", {}).get("failure_type") != expected_failure:
                errors.append("expected structured safe failure")
        else:
            if response.status_code != 200 or payload.get("answer_mode") != "structured_candidate":
                errors.append("expected structured candidate response")
            structured = payload.get("structured_extraction") or {}
            if structured.get("semantic_review") != "pending":
                errors.append("mechanical contract cannot approve semantics")
            if [row["group"] for row in structured.get("rows", [])] != case["expected_groups"]:
                errors.append("scripted proposal grouping mismatch")
        if extractor.calls != 1 or generator.calls:
            errors.append("unexpected retry or generic generation")
        report["cases"].append({"id": case["id"], "passed": not errors, "failures": errors,
             "expected_failure": expected_failure, "http_status": response.status_code,
             "replay_calls": extractor.calls, "generic_generation_calls": generator.calls,
             "request": {"question": request.question, "prompt": request.prompt,
                         "prompt_sha256": request.prompt_sha256, "manifest_sha256": request.manifest_sha256,
                         "manifest": json.loads(request.manifest_json)},
             "scripted_raw_reply": raw, "scripted_usage": case.get("usage"), "response": payload})
    events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    audit_errors = []
    if len(events) != len(report["cases"]) or len({event["audit_id"] for event in events}) != len(events):
        audit_errors.append("audit event coverage")
    for case, event in zip(report["cases"], events):
        if (event["prompt_sha256"] != case["request"]["prompt_sha256"] or
                event["manifest_sha256"] != case["request"]["manifest_sha256"] or
                event["failure_type"] != case["expected_failure"] or
                event["validation_passed"] != (case["expected_failure"] is None)):
            audit_errors.append(case["id"] + ": audit binding")
        if case["expected_failure"] != "structured_replay_mismatch" and event["raw_reply"] != case["scripted_raw_reply"]:
            audit_errors.append(case["id"] + ": raw reply preservation")
    report["audit"] = {"path": str(audit_path), "sha256": sha256(audit_path.read_bytes()).hexdigest(),
                       "events": len(events), "failures": audit_errors}
    report["passed"] = all(case["passed"] for case in report["cases"]) and not audit_errors
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.fixture, args.output)
    print(json.dumps({"passed": report["passed"], "cases": len(report["cases"]), "real_api_calls": 0,
                      "failures": [case["id"] for case in report["cases"] if not case["passed"]],
                      "report": str(args.output)}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

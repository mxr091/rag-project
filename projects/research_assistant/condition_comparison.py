"""Conservative, local condition checking for fielded job summaries.

This is a finite grammar, not a general semantic entailment model. All proofs
are spans in retrieved text; metadata and normalized tags cannot supply proofs.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any
from types import SimpleNamespace

from job_intent import parse_query
from requirement_parser import parse_requirement_fields

CONDITIONS = ("RAG", "Python", "部署")
COMPARISON_QUESTION = "找出同时要求 RAG、Python 和部署能力的岗位，比较它们的职责差异；没有证据的内容不要推断。"
GROUPS = ("条件满足", "存在择一或加分限定", "证据不足")
LABELS = {
    "required": "明确支持", "alternative": "择一或斜杠列法",
    "preferred": "加分/优先/了解", "negated": "明确否定",
    "unknown": "未提及或无法确定", "conflict": "原文限定冲突",
}
_FIELDS = re.compile(
    r"(岗位名称|公司|城市|岗位类别|薪资|经验要求|技能要求|学历要求|职责摘要|任职要求摘要|标准化技能)[：:]"
)


def query_route(question: str) -> str:
    return parse_query(question)


def _fields(text: str) -> dict[str, tuple[str, int, int]]:
    matches = list(_FIELDS.finditer(text))
    if len({m[1] for m in matches}) != len(matches):
        return {}  # Repeated labels could be two records, not one job.
    fields = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        start = match.end()
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        fields[match[1]] = (text[start:end], start, end)
    return fields


def _proof(number: int, chunk: Any, field: str, start: int, end: int, **extra: Any) -> dict[str, Any]:
    return {"citation": number, "chunk_id": chunk.chunk_id, "source": chunk.source,
            "field": field, "start": start, "end": end,
            "quote": chunk.text[start:end], **extra}


def _group(checks: dict[str, Any]) -> str:
    statuses = {check["status"] for check in checks.values()}
    if statuses & {"unknown", "negated", "conflict"}:
        return GROUPS[2]
    if statuses & {"alternative", "preferred"}:
        return GROUPS[1]
    return GROUPS[0]


def build_comparison(results: Sequence[Any]) -> dict[str, Any]:
    counts = Counter(result.chunk.source for result in results)
    rows = []
    seen_sources = set()
    for number, result in enumerate(results, 1):
        chunk = result.chunk
        if chunk.source in seen_sources:
            continue
        seen_sources.add(chunk.source)
        members = [index for index, item in enumerate(results, 1) if item.chunk.source == chunk.source]
        fields = _fields(chunk.text)
        # This path deliberately supports complete fielded summaries only.
        complete = (chunk.start == 0 and all(name in fields for name in (
            "岗位名称", "技能要求", "职责摘要", "任职要求摘要", "标准化技能"
        )) and fields["标准化技能"][1] > fields["任职要求摘要"][1])
        usable = complete and counts[chunk.source] == 1
        observations = []
        if usable:
            for field, atom in parse_requirement_fields(fields):
                observations.append((atom.condition, _proof(
                    number, chunk, field, atom.context_start, atom.context_end,
                    modality=atom.modality, rule=atom.rule,
                    term={"start": atom.start, "end": atom.end, "quote": chunk.text[atom.start:atom.end]},
                    qualifiers=[{"start": start, "end": end, "quote": chunk.text[start:end]}
                                for start, end in atom.qualifiers],
                )))
        checks = {}
        for condition in CONDITIONS:
            proofs = [proof for name, proof in observations if name == condition]
            modalities = {proof["modality"] for proof in proofs}
            if "negated" in modalities and "required" in modalities:
                status = "conflict"
            else:
                direct = {proof["modality"] for proof in proofs if proof["field"] != "职责摘要"}
                if direct and not (modalities & {"negated", "preferred"}):
                    modalities = direct
                status = next((value for value in ("negated", "unknown", "preferred", "alternative", "required")
                               if value in modalities), "unknown")
            checks[condition] = {"status": status, "evidence": proofs}
        note = ("同来源多片段，未合并推断" if counts[chunk.source] > 1 else
                "摘要字段不完整或格式不支持" if not complete else "")
        duties = []
        if usable and fields["职责摘要"][0]:
            _, start, end = fields["职责摘要"]
            duties.append(_proof(number, chunk, "职责摘要", start, end))
        title = fields.get("岗位名称")
        identity = _proof(number, chunk, "岗位名称", title[1], title[2]) if title else None
        company = fields.get("公司")
        rows.append({"citation": number, "chunk_id": chunk.chunk_id, "source": chunk.source,
                     "citations": members,
                     "identity": identity,
                     "company": _proof(number, chunk, "公司", company[1], company[2]) if company else None,
                     "group": _group(checks), "checks": checks,
                     "duties": duties, "note": note})
    return {"schema_version": 1, "conditions": list(CONDITIONS),
            "scope": "仅核对本次检索的完整岗位摘要；不是全库筛选或当前招聘认证",
            "model_calls": 0,
            "sources": [{"citation": number, "chunk_id": result.chunk.chunk_id,
                         "source": result.chunk.source, "text": result.chunk.text,
                         "start": result.chunk.start} for number, result in enumerate(results, 1)],
            "rows": rows}


def validate_comparison(payload: Any, results: Sequence[Any]) -> list[str]:
    """Recheck the entire evidence contract, including omissions and qualifiers.

    Exact canonical equality also rejects unsupported added claims, forged spans,
    duplicated groups/rows and a quote copied from another job's valid citation.
    It does not prove this finite parser understands arbitrary natural language.
    """
    if payload != build_comparison(results):
        return ["condition comparison differs from canonical source-bound checks"]
    return []


def render_comparison(payload: dict[str, Any]) -> str:
    lines = [payload["scope"] + "。", "明确支持表示摘要中技能要求或职责有直接依据；限定不等于必需。"]
    rows = payload["rows"]
    for group in GROUPS:
        selected = [row for row in rows if row["group"] == group]
        if not selected:
            continue
        lines.append(group + "：")
        for row in selected:
            markers = "".join(f"[{value}]" for value in row["citations"])
            title = row["identity"]["quote"] if row["identity"] else "岗位名称未提供"
            if row["company"]:
                title = row["company"]["quote"] + " / " + title
            items = []
            for condition in CONDITIONS:
                check = row["checks"][condition]
                excerpts = []
                for proof in check["evidence"]:
                    excerpts.append(proof["quote"])
                    excerpts.extend(span["quote"] for span in proof["qualifiers"]
                                    if span["start"] < proof["start"] or span["end"] > proof["end"])
                quotes = "；".join(dict.fromkeys(excerpts))
                items.append(condition + "=" + LABELS[check["status"]] + (f"（原文：{quotes}）" if quotes else ""))
            lines.append(f"- {title}：" + "；".join(items) + (f"；{row['note']}" if row["note"] else "") + f" {markers}")
    matched = sum(row["group"] == GROUPS[0] for row in rows)
    lines.append(f"职责摘引对照（本次仅{matched}条条件满足；其余为限定或证据不足候选）：")
    for row in rows:
        duty = "；".join(proof["quote"] for proof in row["duties"]) or "未获得可核对的完整职责摘要"
        lines.append(f"- [{row['citation']}] {row['group']}：{duty}")
    return "\n".join(lines)


def validate_response_comparison(response: dict[str, Any]) -> list[str]:
    """Audit the serializable API contract without claiming independent labels."""
    try:
        payload = response["condition_comparison"]
        sources = payload["sources"]
        if not 1 <= len(sources) <= 5:
            return ["invalid comparison source count"]
        results = [SimpleNamespace(chunk=SimpleNamespace(**source)) for source in sources]
        failures = validate_comparison(payload, results)
        if response["answer"] != render_comparison(payload):
            failures.append("comparison text is incomplete or contains unsupported additions")
        expected = [(index, result.chunk.chunk_id, result.chunk.source) for index, result in enumerate(results, 1)]
        actual = [(item["number"], item["chunk_id"], item["source"]) for item in response["citations"]]
        if actual != expected:
            failures.append("comparison citation ownership or coverage mismatch")
        retrieved = {(item["chunk_id"], item["source"]) for item in response["retrieved"]}
        if {(item[1], item[2]) for item in expected} != retrieved:
            failures.append("comparison omits or adds retrieved evidence")
        if response.get("model_usage") is not None or payload["model_calls"] != 0:
            failures.append("local comparison unexpectedly reports model usage")
        return failures
    except (KeyError, TypeError, ValueError, AttributeError):
        return ["invalid condition comparison structure"]

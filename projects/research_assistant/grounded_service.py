"""Grounded RAG answer service with refusal and citation validation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

from condition_comparison import build_comparison, render_comparison, validate_comparison
from job_intent import JobIntent, plan_query, rewrite_follow_up as rewrite_follow_up
from prompt import build_grounded_prompt
from security import is_safe_evidence
from structured_extraction import ConditionExtractor, extract_conditions, render_extraction

REFUSAL_TEXT = "资料中没有足够证据。"
_ALLOWED_FILTERS = frozenset({"city", "category", "job_title", "company"})
_CITATION_PATTERN = re.compile(r"\[(\d+)]")
_TECH = r"[A-Za-z][A-Za-z0-9_+#-]*(?:\.[A-Za-z0-9_+#-]+)*"
_HARD_CLAIM = re.compile(
    rf"(?<![不未无])(?:要求|需要|必须|还需|至少需)(?:具备|掌握|熟悉|有)?\s*"
    rf"(?:(?P<years>\d+|[一二两三四五六七八九十])\s*年(?:以上)?\s*)?(?P<term>{_TECH})"
)
_YEAR_NUMBERS = dict(zip("一二两三四五六七八九十", ("1", "2", "2", "3", "4", "5", "6", "7", "8", "9", "10")))


def _skill_pattern(term: str) -> re.Pattern[str]:
    aliases = {"rag": r"RAG|检索增强生成", "python": r"Python(?:[23](?:\.\d+)?)?",
               "k8s": r"K8s|Kubernetes", "kubernetes": r"K8s|Kubernetes"}
    pattern = aliases.get(term.casefold(), re.escape(term))
    return re.compile(rf"(?<![a-z0-9_+#])(?:{pattern})(?![a-z0-9_+#])", re.I)


def _evidence_body(text: str) -> str:
    return re.split(r"标准化技能[：:]", text, maxsplit=1)[0]


def _supports_skill(result: SearchResultLike, term: str, *, required: bool) -> bool:
    body = _evidence_body(result.chunk.text)
    pattern = _skill_pattern(term)
    if not pattern.search(body):
        return False
    if not required:
        return True
    # Reuse the source-bound check when the complete summary is available,
    # including qualifiers elsewhere in the same job.
    name = {"rag": "RAG", "python": "Python"}.get(term.casefold())
    if name and "任职要求摘要" in body and hasattr(result.chunk, "start"):
        row = build_comparison([result])["rows"][0]
        if not row["note"]:
            return row["checks"][name]["status"] == "required"
    # Older summaries and other technologies only support a literal check
    # with a conservative veto for explicit restrictions in the same clause.
    clauses = re.split(r"[。，,；;\n]|(?:技能要求|职责摘要|任职要求摘要)[：:]", body)
    restrictions = r"不(?:要求|需要|必|作为)|无需|无须|非必|加分|优先|可选|任选|择一|[二两2]选[一1]"
    for clause in clauses:
        for match in pattern.finditer(clause):
            if (re.search(restrictions, clause) or re.search(r"(?:或(?:者)?|[/／])\s*$", clause[:match.start()])
                    or re.match(r"\s*(?:或|[/／])", clause[match.end():])):
                return False
    return True


def _has_unsupported_claim(answer: str, results: Sequence[SearchResultLike]) -> bool:
    """Check explicit requirement phrases against their own numbered sources.

    A literal guard for single technology / year claims, not general entailment.
    The caller has already checked the bounds of all citation numbers.
    """
    # Allow a final stop before [n], but never borrow a later sentence's source.
    text = re.sub(r"。[ \t]*(?=\[)", " ", answer)
    for sentence in re.split(r"[。！？!?；;\n]", text):
        for claim in _HARD_CLAIM.finditer(sentence):
            years = claim["years"]
            for number in _CITATION_PATTERN.findall(sentence[claim.end():]):
                result = results[int(number) - 1]
                if not _supports_skill(result, claim["term"], required=True):
                    continue
                if years:
                    body = _evidence_body(result.chunk.text)
                    durations = re.findall(r"(\d+|[一二两三四五六七八九十]+)\s*年", body)
                    if _YEAR_NUMBERS.get(years, years) not in {_YEAR_NUMBERS.get(d, d) for d in durations}:
                        continue
                break
            else:
                return True
    return False


class _ChunkLike(Protocol):
    chunk_id: str
    source: str
    text: str
    metadata: Mapping[str, str]


class SearchResultLike(Protocol):
    chunk: _ChunkLike
    score: float


class Retriever(Protocol):
    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        filters: Mapping[str, str] | None = None,
    ) -> Sequence[SearchResultLike]: ...


class AnswerGenerator(Protocol):
    def generate(self, prompt: str, results: Sequence[SearchResultLike]) -> str: ...


@dataclass(frozen=True)
class Citation:
    number: int
    chunk_id: str
    source: str
    source_url: str = ""


@dataclass(frozen=True)
class RetrievedEvidence:
    chunk_id: str
    source: str
    score: float
    city: str = ""
    initial_rank: int | None = None
    initial_score: float | None = None
    rerank_score: float | None = None
    rerank_latency_ms: float | None = None


@dataclass(frozen=True)
class GroundedAnswer:
    question: str
    resolved_query: str
    answer: str
    refused: bool
    citations: tuple[Citation, ...] = ()
    retrieved: tuple[RetrievedEvidence, ...] = ()
    failure_type: str | None = None
    latency_ms: float = 0.0
    answer_mode: str = "rag"
    market_analysis: Mapping[str, Any] | None = None
    model_usage: Mapping[str, int] | None = None
    condition_comparison: Mapping[str, Any] | None = None
    structured_extraction: Mapping[str, Any] | None = None


def unsupported_comparison(question: str, resolved_query: str, *,
                           retrieved: tuple[RetrievedEvidence, ...] = (), latency_ms: float = 0.0) -> GroundedAnswer:
    return GroundedAnswer(
        question=question, resolved_query=resolved_query,
        answer="当前条件核对仅支持 RAG、Python、部署三项合取及职责对照；此问法或附加条件尚未支持，请明确筛选范围。",
        refused=True, retrieved=retrieved, failure_type="unsupported_condition_query",
        answer_mode="condition_comparison", latency_ms=latency_ms,
    )


class ExtractiveGroundedGenerator:
    """Deterministic offline generator used for local smoke tests and fallback."""

    def generate(self, prompt: str, results: Sequence[SearchResultLike]) -> str:
        del prompt
        return self.excerpts(results)

    def excerpts(self, results: Sequence[SearchResultLike], focus: re.Pattern[str] | None = None) -> str:
        statements: list[str] = []
        for number, result in enumerate(results, start=1):
            text = result.chunk.text
            if focus:
                text = _evidence_body(text)
            text = " ".join(text.split())
            if text:
                match = focus.search(text) if focus else None
                start = max(0, match.end() - 200) if match and match.end() > 260 else 0
                statements.append(f"{'…' if start else ''}{text[start:start + 260]} [{number}]")
        return "\n".join(statements) if statements else REFUSAL_TEXT


class ModelGroundedGenerator:
    """Adapter for a model exposing respond(messages, tools)."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def generate(self, prompt: str, results: Sequence[SearchResultLike]) -> str:
        return self.generate_with_usage(prompt, results)[0]

    def generate_with_usage(
        self, prompt: str, results: Sequence[SearchResultLike],
    ) -> tuple[str, Mapping[str, int] | None]:
        del results
        response = self._model.respond([{"role": "user", "content": prompt}], [])
        if getattr(response, "tool_call", None) is not None:
            raise RuntimeError("grounded answer model must return text, not a tool call")
        content = getattr(response, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("grounded answer model returned no text")
        return content.strip(), getattr(response, "usage", None)


class BoundVectorRetriever:
    """Bind an embedder to JsonVectorStore so the service sees one search interface."""

    def __init__(self, vector_store: Any, embedder: Any) -> None:
        self._vector_store = vector_store
        self._embedder = embedder

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        filters: Mapping[str, str] | None = None,
    ) -> Sequence[SearchResultLike]:
        return self._vector_store.search(
            query,
            embedder=self._embedder,
            top_k=top_k,
            filters=filters,
        )


class GroundedRAGService:
    def __init__(self, retriever: Retriever, generator: AnswerGenerator | None = None,
                 *, prompt_builder=build_grounded_prompt, condition_comparison_enabled: bool = True,
                 condition_extractor: ConditionExtractor | None = None, condition_audit_sink=None) -> None:
        if condition_extractor is not None and not condition_comparison_enabled:
            raise ValueError("condition extraction requires the explicit condition route")
        self._retriever = retriever
        self._generator = generator or ExtractiveGroundedGenerator()
        self._prompt_builder = prompt_builder
        self._condition_comparison_enabled = condition_comparison_enabled
        self._condition_extractor = condition_extractor
        self._condition_audit_sink = condition_audit_sink

    def answer(
        self,
        question: str,
        *,
        top_k: int = 3,
        filters: Mapping[str, str] | None = None,
        previous_query: str | None = None,
    ) -> GroundedAnswer:
        started = perf_counter()
        cleaned_question = validate_question(question)
        if not 1 <= top_k <= 5:
            raise ValueError("top_k must be between 1 and 5")
        normalized_filters = validate_filters(filters)
        plan = plan_query(cleaned_question, previous_query, normalized_filters)
        return self._answer_planned(plan, top_k, normalized_filters, started)

    def _answer_planned(self, plan: JobIntent, top_k: int, normalized_filters: dict[str, str],
                        started: float) -> GroundedAnswer:
        cleaned_question, resolved_query = plan.question, plan.resolved_query
        if self._condition_comparison_enabled and plan.location:
            if normalized_filters.setdefault("city", plan.location) != plan.location:
                raise ValueError("问题中的地点与城市筛选不一致，请指定同一城市。")
        raw_results = tuple(
            self._retriever.search(
                resolved_query,
                top_k=top_k,
                filters=normalized_filters,
            )
        )
        results = tuple(result for result in raw_results if is_safe_evidence(result.chunk.text))
        retrieved = tuple(
            RetrievedEvidence(
                chunk_id=result.chunk.chunk_id,
                source=result.chunk.source,
                score=float(result.score),
                city=result.chunk.metadata.get("city", ""),
                initial_rank=getattr(result, "initial_rank", None),
                initial_score=getattr(result, "initial_score", None),
                rerank_score=getattr(result, "rerank_score", None),
                rerank_latency_ms=getattr(result, "rerank_latency_ms", None),
            )
            for result in raw_results
        )
        if raw_results and not results:
            return GroundedAnswer(
                question=cleaned_question,
                resolved_query=resolved_query,
                answer=REFUSAL_TEXT,
                refused=True,
                retrieved=retrieved,
                failure_type="prompt_injection",
                latency_ms=(perf_counter() - started) * 1000,
            )
        if not results:
            return GroundedAnswer(
                question=cleaned_question,
                resolved_query=resolved_query,
                answer=REFUSAL_TEXT,
                refused=True,
                retrieved=retrieved,
                failure_type="retrieval_empty",
                latency_ms=(perf_counter() - started) * 1000,
            )

        route = plan.condition_route if self._condition_comparison_enabled else "unrelated"
        if route == "unsupported":
            return unsupported_comparison(cleaned_question, resolved_query, retrieved=retrieved,
                                          latency_ms=(perf_counter() - started) * 1000)
        if route == "supported":
            if len(results) != len(raw_results):
                return GroundedAnswer(
                    question=cleaned_question, resolved_query=resolved_query, answer=REFUSAL_TEXT,
                    refused=True, retrieved=retrieved, failure_type="comparison_unsafe_evidence",
                    answer_mode="condition_comparison", latency_ms=(perf_counter() - started) * 1000,
                )
            if self._condition_extractor is not None:
                outcome = extract_conditions(self._condition_extractor, resolved_query, results,
                                             audit_sink=self._condition_audit_sink)
                return GroundedAnswer(
                    question=cleaned_question, resolved_query=resolved_query,
                    answer=render_extraction(outcome.payload), refused=False,
                    citations=tuple(Citation(number, result.chunk.chunk_id, result.chunk.source,
                        result.chunk.metadata.get("source_url", "")) for number, result in enumerate(results, 1)),
                    retrieved=retrieved, answer_mode="structured_candidate", structured_extraction=outcome.payload,
                    model_usage=outcome.usage, latency_ms=(perf_counter() - started) * 1000,
                )
            comparison = build_comparison(results)
            if validate_comparison(comparison, results):
                raise RuntimeError("condition comparison validation failed")
            return GroundedAnswer(
                question=cleaned_question, resolved_query=resolved_query,
                answer=render_comparison(comparison), refused=False,
                citations=tuple(Citation(number, result.chunk.chunk_id, result.chunk.source,
                    result.chunk.metadata.get("source_url", "")) for number, result in enumerate(results, 1)),
                retrieved=retrieved, answer_mode="condition_comparison",
                condition_comparison=comparison, latency_ms=(perf_counter() - started) * 1000,
            )

        focus = None
        if self._condition_comparison_enabled and plan.focus_term:
            focus = _skill_pattern(plan.focus_term)
            results = tuple(r for r in results if _supports_skill(r, plan.focus_term, required=plan.focus_required))
            if not results:
                return GroundedAnswer(
                    question=cleaned_question, resolved_query=resolved_query, answer=REFUSAL_TEXT,
                    refused=True, retrieved=retrieved, failure_type="evidence_insufficient",
                    latency_ms=(perf_counter() - started) * 1000,
                )
        prompt = self._prompt_builder(resolved_query, results)
        if focus and isinstance(self._generator, ExtractiveGroundedGenerator):
            generated, model_usage = self._generator.excerpts(results, focus), None
        elif isinstance(self._generator, ModelGroundedGenerator):
            generated, model_usage = self._generator.generate_with_usage(prompt, results)
        else:
            generated = self._generator.generate(prompt, results).strip()
            model_usage = getattr(self._generator, "last_usage", None)
        if not generated or REFUSAL_TEXT.rstrip("。") in generated:
            return GroundedAnswer(
                question=cleaned_question,
                resolved_query=resolved_query,
                answer=REFUSAL_TEXT,
                refused=True,
                retrieved=retrieved,
                failure_type="evidence_insufficient",
                latency_ms=(perf_counter() - started) * 1000,
                model_usage=model_usage,
            )

        numbers = sorted({int(value) for value in _CITATION_PATTERN.findall(generated)})
        failure = None
        if not numbers or any(number < 1 or number > len(results) for number in numbers):
            failure = "citation_validation"
        elif (self._condition_comparison_enabled and not isinstance(self._generator, ExtractiveGroundedGenerator)
              and _has_unsupported_claim(generated, results)):
            failure = "claim_evidence_mismatch"
        if failure:
            return GroundedAnswer(
                question=cleaned_question,
                resolved_query=resolved_query,
                answer=REFUSAL_TEXT,
                refused=True,
                retrieved=retrieved,
                failure_type=failure,
                latency_ms=(perf_counter() - started) * 1000,
                model_usage=model_usage,
            )

        citations = tuple(
            Citation(
                number=number,
                chunk_id=results[number - 1].chunk.chunk_id,
                source=results[number - 1].chunk.source,
                source_url=results[number - 1].chunk.metadata.get("source_url", ""),
            )
            for number in numbers
        )
        return GroundedAnswer(
            question=cleaned_question,
            resolved_query=resolved_query,
            answer=generated,
            refused=False,
            citations=citations,
            retrieved=retrieved,
            latency_ms=(perf_counter() - started) * 1000,
            model_usage=model_usage,
        )


def validate_question(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    cleaned = question.strip()
    if len(cleaned) > 500:
        raise ValueError("question must not exceed 500 characters")
    if any(ord(character) < 32 and character not in "\t\n\r" for character in cleaned):
        raise ValueError("question contains unsupported control characters")
    return cleaned


def validate_filters(filters: Mapping[str, str] | None) -> dict[str, str]:
    if filters is None:
        return {}
    normalized: dict[str, str] = {}
    for key, value in filters.items():
        if key not in _ALLOWED_FILTERS:
            raise ValueError(f"unsupported metadata filter: {key}")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"metadata filter {key} must be a non-empty string")
        normalized[key] = value.strip()
    return normalized


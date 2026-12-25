"""Build one deterministic request plan for the job assistant.

Request scope, predicates and requested output are separate from evidence
interpretation. A comparison can only express the conjunction of three
requirements on one job. Never drop a detected incompatible constraint.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from unicodedata import normalize


class IntentKind(str, Enum):
    LOOKUP = "rag"
    DEFINE = "definition"
    COMPARE = "condition_comparison"
    REJECT = "unsupported"
    MARKET = "market_analysis"


@dataclass(frozen=True)
class JobIntent:
    question: str
    resolved_query: str
    kind: IntentKind
    conditions: frozenset[str]
    blockers: tuple[str, ...] = ()
    location: str | None = None
    focus_term: str | None = None
    focus_required: bool = False

    @property
    def condition_route(self) -> str:
        return {IntentKind.COMPARE: "supported", IntentKind.REJECT: "unsupported"}.get(
            self.kind, "unrelated"
        )


_CONDITIONS = frozenset({"RAG", "Python", "部署"})
_ALIASES = {"rag": "RAG", "检索增强生成": "RAG", "python": "Python", "部署": "部署", "deployment": "部署"}
_CONTEXT = {"ai", "agent", "jd", "llm", "top", "topk", "top-k", "it", "hr"}
_CITIES = ("上海", "广州", "深圳")
# A turn that inherits the topic must consist entirely of discourse, a
# location and a switch. Unknown content in this one slot cancels inheritance.
_ELLIPSIS = frozenset("那么 那 如果 要是 假如 改 换 切换 到 成 为 在 市 再 也 帮我 请 看看 看 一下 呢 吗 怎么样 如何 的话 地点 城市 地区 换个 换到 试试".split())
_JOBS = ("岗位", "职位", "招聘", "工作", "职缺", "职务", "招人", "用人", "jd")
_REQUIRE = ("要求", "需要", "必须", "必需", "必备", "硬性", "门槛", "必要", "不可少", "不可或缺",
            "得会", "要会", "具备", "掌握", "满足", "少不了", "缺一不可", "都要", "都得", "得有",
            "均需", "都需", "须会", "硬指标", "硬条件", "缺一项都不行")
_MENTION = ("提到", "提及", "写到", "涉及", "使用", "用到", "出现", "包含", "写明")
_SELECT = ("筛", "找", "挑", "选出", "哪些", "哪家", "哪份", "哪个", "哪几个", "哪几家", "符合")
_COMPARE = ("对照", "比较", "对比", "差异", "区别", "差别", "异同", "不同", "横向")
_DUTY = ("职责", "任务", "做什么", "干什么", "负责", "工作内容", "日常工作", "分工")
_DEFINE = ("解释", "释义", "定义", "意思", "含义", "指什么", "指的是", "什么是",
           "怎么理解", "如何理解", "通俗", "大白话", "概念", "术语", "讲解")
_SCOPE = ("整体", "总体", "全量", "全市场", "行业", "市场需求", "普遍", "全样本")
_STATISTICS = ("高频", "中频", "低频", "占比", "比例", "频率", "频次", "统计", "常见", "常不常",
               "多少次", "多少个岗位", "几条岗位", "多少个职位", "几条职位", "覆盖率", "出现率",
               "排行", "排名", "分布", "排个名", "出现最多", "提及最多")
# Known dimensional limits of the three-condition comparison schema.
_DIMENSIONS = {
    "location": (*_CITIES, "城市", "地点", "地区", "坐标", "北京", "杭州", "成都", "南京", "武汉"),
    "work_mode": ("远程", "居家", "办公", "到岗", "双休", "全职", "兼职", "实习", "出差", "加班", "外包"),
    "experience": ("年", "工作经验", "从业经验", "项目经验", "应届", "资深", "高级", "初级"),
    "qualification": ("学历", "学位", "本科", "硕士", "博士", "大专", "英语", "证书", "专业背景"),
    "compensation": ("薪", "工资", "待遇", "奖金", "福利", "收入"),
    "employer": ("公司", "国企", "大厂", "企业规模", "外企"),
    "other_skill": ("微调", "向量库", "数据库", "容器", "运维经验", "前端", "后端", "算法基础"),
}
_ALTERNATIVE = ("或", "/", "任选", "选一", "择一", "任一", "至少一", "至少两", "加分", "优先", "可选")
_NEGATIVE = ("不要求", "不需要", "不要", "不能", "排除", "无需", "无须", "非必", "未要求", "没有",
             "不强制", "不必", "无关", "不含", "不是", "不具备")
_SETS = ("另一", "另外一", "两类", "两组", "两批", "两种岗位", "分别要求", "分开列", "各一组")
_BREAKS = frozenset("。?!;，,\n")


def _has(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _compact(text: str) -> str:
    return "".join(normalize("NFKC", text).casefold().split())


def _cities(text: str) -> list[str]:
    return [city for city in _CITIES for _ in range(text.count(city))]


def rewrite_follow_up(question: str, previous_query: str | None) -> str:
    if not previous_query:
        return question
    turn = _compact(question)
    new, old = _cities(turn), _cities(previous_query)
    if len(new) != 1 or len(old) != 1:
        return question
    remaining = turn.replace(new[0], " ", 1)
    # Segment each side separately, so a word can't straddle the new city.
    for part in remaining.split():
        while part:
            if part[0] in _BREAKS:
                part = part[1:]
                continue
            word = max((w for w in _ELLIPSIS if part.startswith(w)), key=len, default="")
            if not word:
                return question
            part = part[len(word):]
    return previous_query.replace(old[0], new[0], 1)


def _location(text: str) -> str | None:
    cities = _cities(text)
    if len(cities) == 1:
        prefix, _, tail = text.partition(cities[0])
        # A location inside a company name isn't an implicit metadata filter.
        if not prefix or prefix.endswith(("在", "请问", "请", "帮我", "那", "看看", "查找", "找出", "哪些")):
            if tail.removeprefix("市").startswith(("有哪些", "有什么", "哪些", "的岗位", "的职位", "岗位", "职位")):
                return cities[0]
    return None


def _terms(text: str) -> Iterator[str]:
    """Keep identifier boundaries (GraphRAG, C++, C#, Node.js), even with Chinese adjacent."""
    i = 0
    while i < len(text):
        if text[i].isascii() and text[i].isalpha():
            start = i
            i += 1
            while i < len(text) and text[i].isascii() and (text[i].isalnum() or text[i] in "_+#.-"):
                i += 1
            yield text[start:i].rstrip(".-")
        elif text.startswith("检索增强生成", i):
            yield "检索增强生成"
            i += len("检索增强生成")
        elif text.startswith("部署", i):
            yield "部署"
            i += 2
        else:
            i += 1


@dataclass(frozen=True)
class _Slots:
    conditions: frozenset[str]
    other_terms: tuple[str, ...]
    selection: bool
    definition: bool
    duties: bool
    requirement: bool
    multiple_targets: bool
    limits: tuple[str, ...]


def _multiple_targets(text: str) -> bool:
    if _has(text, _SETS):
        return True
    # Distinct noun phrases with their own conditions, in either word order.
    # A repeated noun in the request for duties carries no new condition.
    parts = text.replace("职位", "岗位").split("岗位")
    return len(parts) > 2 and sum(
        any(term in _ALIASES for term in _terms(part)) for part in parts
    ) > 1


def has_multiple_condition_targets(question: str) -> bool:
    return _multiple_targets(normalize("NFKC", question).casefold())


def _clauses(text: str) -> Iterator[str]:
    start = 0
    for i, ch in enumerate(text):
        if ch in _BREAKS:
            yield text[start:i]
            start = i + 1
    yield text[start:]


def _slots(question: str) -> _Slots:
    normalized = normalize("NFKC", question).casefold()
    terms = dict.fromkeys(_terms(normalized))
    conditions = frozenset(_ALIASES[t] for t in terms if t in _ALIASES)
    other = tuple(t for t in terms if t not in _ALIASES and t not in _CONTEXT)
    text = _compact(normalized)
    # Mask skill spans before matching dimensions across word boundaries.
    context = text
    for alias in _ALIASES:
        context = context.replace(alias, " ")
    limits = [name for name, words in _DIMENSIONS.items() if _has(context, words)]
    if other:
        limits.append("additional_term")
    selection = False
    for clause in _clauses(normalized):
        clause = _compact(clause)
        negative = _has(clause, _NEGATIVE)
        # Negated output instructions do not negate a qualification.
        if negative and not any(t in _ALIASES for t in _terms(clause)):
            if _has(clause, ("证据", "依据", "推断", "推测", "猜", "补充", "脑补", "臆测", "编造")):
                continue
            if _has(clause, ("不做", "不要", "无需", "不用")) and _has(clause, _SELECT):
                continue
        selection |= _has(clause, _SELECT) and "不做" not in clause and "不用" not in clause
        if negative and "缺一不可" not in clause:
            limits.append("negation")
        if _has(clause.replace("不可或缺", ""), _ALTERNATIVE):
            limits.append("alternative")
        # An unbound extra predicate cannot be represented, even if its
        # object has no entry in the dimension vocabulary.
        if (_has(clause, ("还需", "还要", "还得", "另需", "额外要求", "并且要", "同时还", "并能"))
                and not _has(clause, _DUTY + _COMPARE + ("引用", "给出", "来源", "证据", "三项"))
                and not any(t in _ALIASES for t in _terms(clause))):
            limits.append("unbound_constraint")
    duties = _has(text, _DUTY)
    definition = _has(text, _DEFINE) or ("是什么" in text and not duties)
    return _Slots(conditions, other, selection, definition, duties,
                  _has(text, _REQUIRE), _multiple_targets(normalized), tuple(dict.fromkeys(limits)))


def _skill_target(text: str, slots: _Slots) -> str | None:
    """Bind the object of a requirement/mention, never a title used as subject."""
    terms = (*slots.other_terms, *slots.conditions)
    if len(terms) != 1 or _has(text, _NEGATIVE + _ALTERNATIVE):
        return None
    term = terms[0]
    spellings = [k for k, v in _ALIASES.items() if v == term] or [term]
    for spelling in spellings:
        left, sep, right = text.partition(spelling)
        if not sep:
            continue
        # Asking which technical skills a named employer needs leaves the
        # object open, even when a technology qualifies the question.
        if _has(left, ("需要哪些", "需要什么", "要求哪些", "要求什么", "掌握哪些", "掌握什么")):
            continue
        if _has(left, _REQUIRE + _MENTION):
            return term
        if _has(right, _REQUIRE) and (_has(left, _SELECT) or _has(right, ("列为", "作为", "必备", "硬性"))):
            return term
    return None


def plan_query(question: str, previous_query: str | None = None,
               filters: Mapping[str, str] | None = None) -> JobIntent:
    resolved = rewrite_follow_up(question, previous_query)
    text = _compact(resolved)
    slots = _slots(resolved)
    filters = filters or {}
    job = _has(text, _JOBS)
    comparison = job and slots.conditions == _CONDITIONS
    specific = bool(filters.get("job_title") or filters.get("company") or
                    _has(text, ("原文", "证据", "哪些岗位", "哪些职位", "哪个岗位", "哪个职位")))
    statistics = _has(text, _STATISTICS)
    blockers: list[str] = []
    focus = None
    if (slots.definition and (slots.conditions or slots.other_terms) and not slots.selection
            and not slots.duties and not statistics):
        kind = IntentKind.DEFINE
    elif statistics and not (comparison and (slots.duties or slots.selection and slots.requirement)):
        kind = IntentKind.MARKET
    elif comparison:
        blockers.extend(slots.limits)
        if slots.multiple_targets:
            blockers.append("multiple_targets")
        if slots.definition or statistics:
            blockers.append("mixed_task")
        if not slots.requirement:
            blockers.append("missing_requirement")
        kind = IntentKind.REJECT if blockers else IntentKind.COMPARE
    elif not specific and _has(text, _SCOPE):
        kind = IntentKind.MARKET
    else:
        kind = IntentKind.LOOKUP
        # Only bind one requested skill. A technology in a job title or a
        # request for a list of skills doesn't imply a mandatory requirement.
        focus = _skill_target(text, slots) if job else None
    return JobIntent(question, resolved, kind, slots.conditions, tuple(blockers),
                     _location(text), focus, bool(focus and slots.requirement))


def parse_query(question: str) -> str:
    """Compatibility view for the condition comparison API."""
    return plan_query(question).condition_route

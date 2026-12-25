"""Small compositional grammar for source-bound capability statements.

Items, predicates, subjects and list references are resolved before reduction.
This is still a finite local grammar, not general natural-language entailment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

CONDITIONS = ("RAG", "Python", "部署")
TERMS = {
    "RAG": re.compile(r"(?<![A-Za-z])RAG(?![A-Za-z])|检索增强生成", re.I),
    "Python": re.compile(r"(?<![A-Za-z])Python(?![A-Za-z])", re.I),
    "部署": re.compile(r"部署|(?<![A-Za-z])deployment(?![A-Za-z])", re.I),
}
_TASK_NEG = re.compile(r"无需|无须|不(?:要求|需要|涉及|使用|负责|承担|执行|强制)|未要求|暂无|不在.{0,8}职责|不属于.{0,8}职责")
_NECESSITY_NEG = re.compile(
    r"不必|非(?:硬性|必需|必须|必要)|不是.{0,3}(?:必[须需]|硬性)|不作.{0,6}要求|不作为|有无.{0,12}均可"
    r"|不(?:纳入|列入|计入|列为|设为|计为).{0,6}(?:要求|条件|门槛|必[需须备])"
)
_PREFERRED = re.compile(r"加分|优先|可选|了解|最好|为佳|更佳|优待|亮点|只需了解|建议|希望|鼓励|推荐")
_HARD = re.compile(r"必需|必须|必备|硬性|门槛|均要求|都要求|本岗必做")
_DISJUNCTION = re.compile(r"[/／]|或者|或")
_LANGUAGE = (
    r"(?<![A-Za-z0-9_+#])(?:Python|Java(?:Script)?|TypeScript|C(?:\+\+|#)?|Golang|Go|Rust|Ruby|Kotlin|Scala|Swift|PHP)"
    r"(?![A-Za-z0-9_+#])"
)
_LANGUAGE_SLASH = re.compile(rf"{_LANGUAGE}\s*(?P<slash>[/／])\s*{_LANGUAGE}", re.I)
# Match the two operands before splitting list punctuation. The qualifier
# applies to the pair, not to preceding or following skills in the same list.
_LANGUAGE_PAIR_CHOICE = re.compile(
    rf"{_LANGUAGE}\s*(?:、|和|与|以及)\s*{_LANGUAGE}\s*"
    r"(?P<choice>(?:二|两|2)选(?:一|1)|(?:两者|二者|两种语言)?"
    r"(?:(?:中)?(?:任选(?:其)?一|任意一)|其中一|中的一)(?:门|种|个)?)", re.I,
)
_BOTH_REQUIRED = re.compile(r"\s*(?:两者|二者)?(?:均|都)(?:必[需须备]|要求|需|要|得)")
_CHOICE_ITEM = "|".join([pattern.pattern for pattern in TERMS.values()] + [_LANGUAGE])
_EXPLICIT_OR = re.compile(
    rf"(?:{_CHOICE_ITEM})(?:经验|能力|语言|开发|编程|实践)?\s*(?P<after_item>或者|或(?!许))"
    rf"|(?P<before_item>或者|或(?!许))\s*(?:{_CHOICE_ITEM})",
    re.I,
)
_UNCERTAIN = re.compile(r"未明确|未提及|是否|可能|计划|未来|后续|后期|仅供|参考|缺少|缺乏|没有|不确定")
_EXTERNAL_PARTY = r"(?:供应商|客户|外包方|第三方|服务商|合作方|合作伙伴|托管方|承包商|(?:[一-龥]{1,6})?同事)"
_EXTERNAL_ACTION = r"(?:统一|独立|全权)?(?:完成|负责|承担|执行|实施|接手|接管|处理)"
_OTHER_SUBJECT = re.compile(
    r"其他团队|(?:交?由).{0,16}(?:负责|执行|承担|决定)"
    r"|(?:供应商|客户|[一-龥]{1,8}(?:团队|部门)).{0,10}(?:完成|负责|承担)"
    rf"|(?:交给|交由|由|委托)\s*{_EXTERNAL_PARTY}\s*{_EXTERNAL_ACTION}"
    rf"|^\s*{_EXTERNAL_PARTY}\s*{_EXTERNAL_ACTION}"
)
_MENTION_ONLY = re.compile(r"调研|评审|讨论|探讨|对接|沟通|教程|培训|讲座|曾经|历史上")
_CAPABILITY = re.compile(
    r"熟悉|熟练|掌握|精通|具备|具有|拥有|能够|能独立|负责|承担|完成|实施|执行|开发|建设|优化|推进|使用|用于|作为|要求|需要"
    r"|^\s*(?:独立(?:编写|实现)|(?:编写|实现)\s*(?=Python|RAG|检索增强生成|(?:模型|服务)?部署)"
    r"|(?:以|用)\s*Python\s*(?:来)?编写)",
    re.I,
)
_OWN_ROLE = r"本岗位?|该岗位|我们|本团队"
_DIRECT_DUTIES = {
    name: re.compile(rf"\s*(?:(?:{_OWN_ROLE})\s*)?(?:独立\s*)?(?:{task})\s*", re.I)
    for name, task in {
        "RAG": (r"(?:搭建|构建|落地)\s*(?:基于\s*)?(?:RAG|检索增强生成)\s*的?\s*"
                r"(?:问答|检索|生成)?(?:系统|流程|链路|管线|模块|应用)"),
        "Python": r"(?:以|用)\s*Python\s*(?:撰写|编制)\s*[一-龥]{0,12}(?:脚本|工具)",
        "部署": r"(?:将|把)\s*(?:模型(?:服务)?|推理服务|应用服务|检索服务)\s*部署(?:到|至)\s*(?:生产|线上|预生产|测试)环境",
    }.items()
}
_QUANTITY = re.compile(r"至少(?:掌握|具备|会)?[一二两三四五\d]+(?:项|种|门)|任意|任一|任选|择一|其中一种|会一种即可"
                       r"|满足(?:其中)?(?:一|1)项即可")
_REFERENCE = re.compile(r"(?:以上|上述|这些|前述)(?:[一二两三四五\d]+项)?|所有(?:技能|能力|条件)|后者|前者|后[一二两三四五\d]+项|前[一二两三四五\d]+项|其他[一二两三四五\d]*项|其余")
_SKILL_REFERENCE = re.compile(
    r"\s*(?:以上|上述|这些|前述)"
    r"(?:(?P<count>[一二两三四五\d]+)项(?:技能|能力|条件)?|(?:技能|能力|条件)|(?=均|都))"
    r"(?P<subset>中的|里的|其中|中|里)?"
)
_COLLECTIVE_SKILLS = re.compile(
    r"\s*(?:(?:技能(?:清单|列表|栏|要求)(?:中|里|内)?(?:的)?(?:所列)?(?:内容|技能)?|所列(?:技能|能力))"
    r"(?:(?P<count>[一二两三四五\d]+)项)?|(?P<pronoun>[二两三四五\d]+)者)(?=均|都|仅|只|不|非|任|满足|为|是)"
)
_SKILL_LIST = re.compile(r"\s*(?:以上|上述|前述|该)?技能(?:要求|清单|列表|栏)(?:中|内|里)?的?")
_POSITION = re.compile(
    r"(?P<position>第(?P<ordinal>[一二两三四五六七八九十0-9]+)项|首项|最后一项|末项)"
)
_IMPLICIT_FOOTER = re.compile(r"^(?:均可|仅供|仅作|不作为|不属于|不是硬性|非必需|任一|任选|至少|其中)")
_NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
            "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_UNRESOLVED_MODALITY = re.compile(r"不|无|非|未|否|能否|是否")


@dataclass
class Atom:
    condition: str
    start: int
    end: int
    context_start: int
    context_end: int
    modality: str
    rule: str
    qualifiers: list[tuple[int, int]] = field(default_factory=list)


def _segments(text: str, separators: str):
    """Do not split punctuation inside parentheses."""
    depth = 0
    start = 0
    for index, character in enumerate(text):
        if character in "（([【":
            depth += 1
        elif character in "）)]】":
            depth = max(0, depth - 1)
        elif not depth and character in separators:
            if text[start:index].strip():
                yield start, index
            start = index + 1
    if text[start:].strip():
        yield start, len(text)


def _qualifier(text: str) -> tuple[str | None, str, list[tuple[int, int]]]:
    if match := _TASK_NEG.search(text):
        return "negated", "task_or_requirement_negation", [match.span()]
    if match := _other_subject(text):
        return "unknown", "other_subject", [match.span()]
    if match := _UNCERTAIN.search(text):
        return "unknown", "uncertain_or_future", [match.span()]
    if match := _PREFERRED.search(text):
        return "preferred", "preference", [match.span()]
    if match := _NECESSITY_NEG.search(text):
        return "negated", "necessity_negation", [match.span()]
    if match := _QUANTITY.search(text):
        return "alternative", "partial_list_requirement", [match.span()]
    hard = _HARD.search(text)
    if not hard and (disjunctions := list(_DISJUNCTION.finditer(text))):
        return "alternative", "disjunction", [match.span() for match in disjunctions]
    remaining = re.sub(r"不只是|不仅|不但", "", text)
    if match := _UNRESOLVED_MODALITY.search(remaining):
        return "unknown", "unresolved_modality", []
    if hard:
        # Scope the choice to a skill item. An "or" between purposes or a
        # slash in a technical name need not make the skill itself optional.
        operators = [match.span(match.lastgroup) for match in _EXPLICIT_OR.finditer(text)]
        operators.extend(match.span("slash") for match in _LANGUAGE_SLASH.finditer(text)
                         if not _BOTH_REQUIRED.match(text, match.end()))
        if operators:
            return "alternative", "disjunction", sorted([hard.span(), *operators])
        return "required", "explicit_requirement", [hard.span()]
    return None, "", []


def _other_subject(text: str):
    match = _OTHER_SUBJECT.search(text)
    if match and not re.search(_OWN_ROLE, match[0]):
        return match
    return None


def _positive(text: str, condition: str, *, direct_duty: bool) -> tuple[str, str]:
    if _MENTION_ONLY.search(text):
        return "unknown", "mention_without_capability"
    if _CAPABILITY.search(text):
        return "required", "capability_predicate"
    if direct_duty:
        return "required", "direct_duty_task"
    # Bare capability nouns are valid in fielded requirements. Extra narrative
    # is not accepted just because it happens to contain a target word.
    noun = {
        "RAG": r"(?:RAG|检索增强生成)(?:项目)?(?:调优|优化|开发|应用|经验|实践)?(?:能力)?",
        "Python": r"Python\s*(?:API|编程|开发|语言|经验|实践|脚本)?(?:能力)?",
        "部署": (r"(?:(?:模型|服务|训练|生产级|生产|线上|应用|的)\s*)*"
               r"(?:容器化|自动化)?(?:部署|deployment)(?:运维|上线)?(?:能力|经验|实践)?"),
    }[condition]
    compact = re.sub(r"^(?:不只是|不仅|不但)", "", re.sub(r"[\s（）()]", "", text))
    return ("required", "capability_noun") if re.fullmatch(noun, compact, re.I) else ("unknown", "unsupported_predicate")


def _item_spans(text: str):
    # A conjunction that introduces a fresh predicate starts a new unit too.
    boundaries = re.compile(r"、|以及|和|与|并且|并(?=掌握|负责|完成|具备|使用|不|由)|但|而")
    start = 0
    for match in boundaries.finditer(text):
        if text[start:match.start()].strip():
            yield start, match.start()
        start = match.end()
    if text[start:].strip():
        yield start, len(text)


def _bind_skill_reference(items, reference, conditions, status, rule, start, end):
    atoms = [atom for item in items for atom in item]
    selectors = reference.groupdict()
    if position := selectors.get("position"):
        if ordinal := selectors["ordinal"]:
            index = _NUMBERS.get(ordinal, int(ordinal) if len(ordinal) <= 6 and ordinal.isascii() else 0)
        else:
            index = 1 if position == "首项" else len(items)
        # Opaque skills still occupy a position. Selecting one with no target
        # atoms must not update the other items.
        if 1 <= index <= len(items) and conditions <= {atom.condition for atom in items[index - 1]}:
            atoms = items[index - 1]
        else:
            status, rule = "unknown", "ambiguous_reference"
    else:
        count = selectors.get("count") or selectors.get("pronoun")
        count_mismatch = count and _NUMBERS.get(count, int(count) if count.isdigit() else 0) != len(items)
        named_subset = selectors.get("subset") and conditions and conditions <= {atom.condition for atom in atoms}
        if count_mismatch or (not named_subset and (selectors.get("subset") or conditions)):
            status, rule = "unknown", "ambiguous_reference"
        elif named_subset:
            atoms = [atom for atom in atoms if atom.condition in conditions]
    if status == "required":
        return  # A broad assertion cannot upgrade a narrower skill qualifier.
    for atom in atoms:
        if atom.modality not in {"unknown", "negated"}:
            atom.modality = status or "unknown"
            atom.rule = "cross_field_reference:" + (rule or "unsupported_qualifier")
            atom.qualifiers.append((start, end))


def _parse_field(text: str, offset: int, prior_skills=None, *, is_duties=False) -> tuple[list[Atom], list[list[Atom]]]:
    atoms: list[Atom] = []
    items: list[list[Atom]] = []
    history: list[list[Atom]] = []  # Non-target items occupy a slot too.
    selected: set[int] = set()
    heading: tuple[str, int, int] | None = None
    inherited_actor: tuple[int, int] | None = None
    previous_end = 0
    for seg_start, seg_end in _segments(text, "；;。\n，,"):
        boundary = text[previous_end:seg_start]
        if "。" in boundary:
            history, selected, heading = [], set(), None
        if any(character in boundary for character in "；;。\n"):
            inherited_actor = None
        previous_end = seg_end
        segment = text[seg_start:seg_end]
        found = [(name, match) for name, pattern in TERMS.items() for match in pattern.finditer(segment)]
        own_actor = re.search(_OWN_ROLE, segment)
        if own_actor and (not found or own_actor.start() < min(match.start() for _, match in found)):
            inherited_actor = None
        local_actor = _other_subject(segment)
        if local_actor:
            inherited_actor = (offset + seg_start + local_actor.start(), offset + seg_start + local_actor.end())
        status, rule, qualifiers = _qualifier(segment)
        # A named skill-list position resolves against the skill field even
        # after local requirements. Generic references prefer local history.
        # Resolve the list first, then its optional position. Keep a counted
        # or ambiguous subset on the conservative reference path below.
        explicit_list = _SKILL_LIST.match(segment)
        reference = _SKILL_REFERENCE.match(segment)
        source = explicit_list or (reference if reference and not reference["count"] else None)
        skill_position = _POSITION.match(segment, source.end()) if source else None
        collective = _COLLECTIVE_SKILLS.match(segment) if not found else None
        skill_reference = skill_position or collective or reference
        if prior_skills and skill_reference and ((explicit_list and skill_position) or not any(history)):
            if inherited_actor is not None:
                status, rule = "unknown", "other_subject"
            _bind_skill_reference(prior_skills, skill_reference, {name for name, _ in found}, status, rule,
                                  offset + seg_start, offset + seg_end)
            continue
        # A named selection or list reference updates its antecedent, not a new
        # requirement assertion. This avoids manufacturing a positive/negative conflict.
        named_reference = segment.strip().startswith("其中") and bool(found) and bool(history)
        implicit = not found and _IMPLICIT_FOOTER.search(segment.strip())
        reference = _REFERENCE.search(segment)
        if history and (named_reference or reference or implicit):
            indices = list(range(len(history)))
            if named_reference:
                names = {name for name, _ in found}
                indices = [index for index, item in enumerate(history) if any(atom.condition in names for atom in item)]
                selected = set(indices)
            elif reference and re.search(r"其他|其余", reference[0]):
                indices = [index for index in indices if index not in selected]
                if number := re.search(r"([一二两三四五\d]+)项", reference[0]):
                    count = _NUMBERS.get(number[1], int(number[1]) if number[1].isdigit() else 0)
                    if count != len(indices):
                        status, rule = "unknown", "ambiguous_reference"
            elif reference and reference[0] in {"后者", "前者"}:
                indices = [indices[-1] if reference[0] == "后者" else indices[0]]
            elif reference and (number := re.search(r"([一二两三四五\d]+)项", reference[0])):
                count = _NUMBERS.get(number[1], int(number[1]) if number[1].isdigit() else 0)
                if not count or count > len(indices):
                    status, rule = "unknown", "ambiguous_reference"
                else:
                    indices = indices[:count] if reference[0].startswith("前") else indices[-count:]
            elif implicit and segment.strip().startswith("其中"):
                status, rule = "unknown", "ambiguous_reference"
            for index in indices:
                for atom in history[index]:
                    atom.modality = status or "unknown"
                    atom.rule = "reference:" + (rule or "unsupported_qualifier")
                    atom.context_end = offset + seg_end
                    atom.qualifiers.extend((offset + seg_start + start, offset + seg_start + end) for start, end in qualifiers)
            continue
        if match := re.match(r"\s*(加分项|优先项|可选(?:项|能力)|必需项|必须项)[：:]", segment):
            heading = ("required" if match[1] in {"必需项", "必须项"} else "preferred", offset + seg_start, offset + seg_start + match.end())
        spans = list(_item_spans(segment))
        pairs = list(_LANGUAGE_PAIR_CHOICE.finditer(segment))
        item_details = []
        for start, end in spans:
            unit = segment[start:end]
            unit_status, unit_rule, unit_qualifiers = _qualifier(unit)
            item_details.append((start, end, unit_status, unit_rule, unit_qualifiers))
        explicit = [item for item in item_details if item[2] is not None]
        subject = _other_subject(segment)
        inherited_subject = subject and found and subject.start() < min(match.start() for _, match in found)
        # A lone prefix/suffix qualifier on a coordinated list also governs bare
        # siblings; explicit predicates/qualifiers keep their local scope.
        shared = (explicit[0] if not pairs and len(explicit) == 1 and explicit[0] in (item_details[0], item_details[-1])
                  and explicit[0][3] != "disjunction" else None)
        for start, end, unit_status, unit_rule, unit_qualifiers in item_details:
            unit = segment[start:end]
            unit_found = [(name, match) for name, pattern in TERMS.items() for match in pattern.finditer(unit)]
            item_atoms = []
            for name, match in unit_found:
                direct_duty = is_duties and _DIRECT_DUTIES[name].fullmatch(unit) is not None
                modality, why = unit_status, unit_rule
                bound_qualifiers = [(offset + seg_start + start + a, offset + seg_start + start + b) for a, b in unit_qualifiers]
                context_start, context_end = offset + seg_start + start, offset + seg_start + end
                if modality is None and shared and not (direct_duty or _CAPABILITY.search(unit)):
                    modality, why = shared[2], "coordinated:" + shared[3]
                    context_start, context_end = offset + seg_start, offset + seg_end
                    bound_qualifiers = [(offset + seg_start + shared[0] + a, offset + seg_start + shared[0] + b) for a, b in shared[4]]
                if modality is None and heading:
                    modality, why = heading[0], "section_heading"
                    context_start = heading[1]
                    bound_qualifiers.append((heading[1], heading[2]))
                for pair in pairs:
                    if (name == "Python" and pair.start() <= start + match.start() < pair.end()
                            and modality in {None, "required", "alternative"}):
                        modality, why = "alternative", "language_pair_choice"
                        context_start = min(context_start, offset + seg_start + pair.start())
                        context_end = max(context_end, offset + seg_start + pair.end())
                        bound_qualifiers.append((offset + seg_start + pair.start("choice"),
                                                 offset + seg_start + pair.end("choice")))
                if modality is None:
                    modality, why = _positive(unit, name, direct_duty=direct_duty)
                if inherited_subject:
                    modality, why = "unknown", "coordinated:other_subject"
                    context_start, context_end = offset + seg_start, offset + seg_end
                    bound_qualifiers.append((offset + seg_start + subject.start(), offset + seg_start + subject.end()))
                if inherited_actor:
                    modality, why = "unknown", "inherited_other_subject"
                    context_start = min(context_start, inherited_actor[0])
                    bound_qualifiers.append(inherited_actor)
                atom = Atom(name, offset + seg_start + start + match.start(), offset + seg_start + start + match.end(),
                            context_start, context_end, modality, why, bound_qualifiers)
                atoms.append(atom)
                item_atoms.append(atom)
            # Every nonempty constituent occupies a list position, including
            # opaque Chinese capabilities that are outside the three targets.
            history.append(item_atoms)
            items.append(item_atoms)
    return atoms, items


def parse_requirement_fields(fields: dict[str, tuple[str, int, int]]) -> list[tuple[str, Atom]]:
    skill_text, skill_start, skill_end = fields["技能要求"]
    skill_atoms, skill_items = _parse_field(skill_text, skill_start)
    observations = [("技能要求", atom) for atom in skill_atoms]
    for name in ("职责摘要", "任职要求摘要"):
        text, start, _ = fields[name]
        atoms, _ = _parse_field(text, start, skill_items if skill_end <= start else None, is_duties=name == "职责摘要")
        observations.extend((name, atom) for atom in atoms)
    return observations

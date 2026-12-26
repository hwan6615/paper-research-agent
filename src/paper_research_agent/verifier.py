"""Verifier의 코드 검사. 모델을 부르지 않고, 에이전트가 쓴 답이 질문과 근거에 맞는지 코드로 봅니다(docs/DESIGN.md).

검사는 두 갈래로 실패를 나눕니다.
- rewrite: 같은 질의 결과로 답을 다시 쓰면 고쳐질 문제(근거 번호 빠짐, 근거에 없는 수치나 이름, 한자 섞임)
- replan: 질의 자체가 질문과 다른 문제(지표, 방향, 데이터셋, 방법 이름). 질의부터 다시 고르게 합니다.

공통 검사는 기존 kb_ask의 unsupported()와 attach_sources()가 만든 점검 결과(citations)를 그대로 읽고,
여기서 더하는 것은 한자/깨진 문장, 근거에 없는 수치, 의도별 검사입니다.
예산(재시도 2회)을 다 쓰고도 실패하면 salvage()가 확인된 항목만 남깁니다.
"""
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from . import kb_ask, names, reading

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")  # 한자
# 같은 덩어리의 반복: 8자 이상은 4번, 3자 이상은 6번 이어짐. 단어 문자로 시작해야 해서 표 구분선(|---|)은 걸리지 않음
REPEAT = re.compile(r"([^\W_].{7,}?)\1{3,}|([^\W_].{2,}?)\2{5,}", re.S)
UNKNOWN = re.compile(r"do not know|don't know|no information|모릅니다|알 수 없|확인할 수 없|찾을 수 없|답할 수 없|정보가 없|정보는 없|"
                     r"존재하지 않|찾지 못|확인되지 않|제공되지 않|언급되지 않", re.I)
# 방법 이름처럼 보이는 낱말: 첫 글자 뒤에 대문자나 숫자가 있고 4자 이상(CLIP4Clip, DiffusionRet, BERT)
NAME_TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][a-z]*[A-Z0-9][A-Za-z0-9\-]{2,}(?![A-Za-z0-9])")  # 한글 조사가 붙어도 잡도록 \b를 쓰지 않음
BODY_END = ("\n\nReference values", "\n\nCheck (added by code)", "\n\nSources\n")
SALVAGE_NOTICE = "확인된 항목만 남겼습니다. 근거를 확인하지 못한 항목은 제외했고, 나머지는 모릅니다."
LISTED_NOTICE = "모델이 쓴 답에 빠진 방법이 있어, 조회한 결과를 코드가 그대로 적었습니다."
SALVAGE_NOTHING = "근거로 확인된 내용이 없어 답하지 못합니다. 모릅니다."


@dataclass
class Failure:
    kind: str
    detail: str            # 모델에게 되돌려 주는 말(영어, 프롬프트에 그대로 들어감)
    fix: str = "rewrite"   # rewrite, replan, reclassify(detail에 새 의도를 담음)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verdict:
    failures: list = field(default_factory=list)
    judge: Optional[dict] = None   # 판단 모델의 출력(불렀을 때만)

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def needs_replan(self) -> bool:
        return any(f.fix == "replan" for f in self.failures)

    @property
    def new_intent(self) -> Optional[str]:
        """판단 모델이 다른 의도라고 본 경우의 그 의도(재분류 대상)."""
        return next((f.detail for f in self.failures if f.fix == "reclassify"), None)

    def feedback(self, fix: Optional[str] = None) -> str:
        return "\n".join(f"- {f.detail}" for f in self.failures if fix is None or f.fix == fix)

    def as_dict(self) -> dict:
        return {"passed": self.passed, "failures": [f.as_dict() for f in self.failures], "judge": self.judge}


def model_body(answer: str) -> str:
    """모델이 쓴 부분. 코드가 붙인 기준값, 점검 표시, 근거 목록은 뺍니다."""
    cuts = [answer.find(m) for m in BODY_END if answer.find(m) >= 0]
    return answer[:min(cuts)] if cuts else answer


# 조회한 자료가 하나도 없을 때만 '모른다'로 받아들이는 표현. 자료가 있을 때는 근거 검사를 건너뛰게 되므로 쓰지 않습니다.
NO_MATERIAL = re.compile(r"(?:포함|수록|등록|기재|명시|나열)(?:되어|돼)?\s*(?:있지\s*않|되지\s*않)|(?:베이스|기반|자료|위키|데이터)에(?:는)?\s*없")


def says_unknown(text: str) -> bool:
    """모른다는 답인가. 근거 번호가 붙은 문장이 하나라도 있으면 사실을 말하는 답이라 모른다로 보지 않습니다."""
    return bool(UNKNOWN.search(text)) and not kb_ask.cited_ids(text)


def material_text(material: dict, notes: list) -> str:
    return " ".join(list(material.values()) + list(notes))


# ---------- 질문과 질의가 맞는가 ----------

def dataset_resolver(datasets: dict):
    """KnowledgeBase.dataset과 같은 규칙으로 이름을 데이터셋 키로. datasets는 kb.json의 {키: [이름들]}."""
    alias = {names.key(label): k for k, labels in datasets.items() for label in labels}
    alias.update({k: k for k in datasets})

    def resolve(name):
        if not name or not names.key(name):
            return None
        k = names.key(name)
        if k in alias:
            return alias[k]
        prefix = [d for d in datasets if k.startswith(d) or d.startswith(k)]
        return min(prefix, key=len) if prefix else None
    return resolve


def datasets_in(question: str, datasets: dict) -> set:
    """질문에 이름이 나온 데이터셋 키. 더 긴 이름 안에 들어 있는 것(MSRVTT->DiDeMo 안의 DiDeMo)은 뺍니다."""
    qk = names.key(question)
    hits = {}
    for k, labels in datasets.items():
        found = [x for x in (names.key(label) for label in list(labels) + [k]) if x and x in qk]
        if found:
            hits[k] = max(found, key=len)
    return {k for k, m in hits.items() if not any(m != m2 and m in m2 for m2 in hits.values())}


def asked_metric(question: str) -> str:
    found = re.findall(r"R\s*@\s*(1|5|10)(?!\d)", question, re.I)
    return f"R@{found[0]}" if len(set(found)) == 1 else ("R@1" if not found else "")


def asked_direction(question: str) -> str:
    q = question.lower()
    v2t = re.search(r"video[\s-]*to[\s-]*text|v2t|비디오\s*[-→]?\s*(?:to\s*)?텍스트|비디오에서\s*텍스트", q)
    t2v = re.search(r"text[\s-]*to[\s-]*video|t2v|텍스트\s*[-→]?\s*(?:to\s*)?비디오|텍스트에서\s*비디오", q)
    if v2t and t2v:
        return ""
    return "video-to-text" if v2t else "text-to-video"


def name_in_question(catalog, question: str, name: str) -> bool:
    """영어로 옮긴 이름도 질문이 부른 방법이면 통과. 질문에서 아는 이름을 하나도 찾지 못했고 지식 베이스에 있는 이름이면
    (표에 없는 한글 표기) 모델을 믿습니다. 단, 질문에 코드가 모르는 영어 방법 이름이 있으면 믿지 않습니다."""
    if reading.HANGUL.search(name) and reading.ko_key(name) in reading.ko_key(question):
        return True
    ident = catalog.method(name)
    if ident is None:
        return False
    found = catalog.methods_in(question)
    if found:
        return ident in found
    return all(catalog.dataset(token) for token in NAME_TOKEN.findall(question))


def plan_failures(intent: str, question: str, plan: dict, datasets: dict, catalog=None) -> list:
    """질의(plan)가 질문과 어긋난 곳. 모두 질의부터 다시 고르면 고쳐질 수 있는 것입니다.
    catalog(reading.Catalog)가 있으면 풀어 쓴 지표와 방향, 한글 이름을 읽습니다(5단계). 없으면 4단계까지의 검사입니다."""
    out, qk = [], names.key(question)
    needs_method = intent in ("relation", "explanation") or plan["tool"] == "higher_than"
    if needs_method and not plan.get("method"):
        how = "as written in the question" if catalog is None else "the question names"
        out.append(Failure("method_missing", "The query has no method name, but this question is about a named method. "
                           f"Give the method name {how}.", "replan"))
    for field_name in ("method", "other_method"):
        name = plan.get(field_name)
        if not name or (names.key(name) and names.key(name) in qk):
            continue
        if catalog is None and names.key(name):
            out.append(Failure("method_not_in_question", f'The {field_name} "{name}" does not appear in the question. '
                               "Use a name as written in the question.", "replan"))
        elif catalog is not None and not name_in_question(catalog, question, name):
            out.append(Failure("method_not_in_question", f'The {field_name} "{name}" is not a method the question names. '
                               "Give the method the question names.", "replan"))
    if intent == "comparison":
        if catalog is None:
            metric, direction = asked_metric(question), asked_direction(question)
        else:
            metric, direction = reading.expected_metric(question), reading.expected_direction(question)
        if metric and plan["metric"] != metric:
            out.append(Failure("metric_mismatch", f'The question asks {metric} but the query uses {plan["metric"]}.', "replan"))
        if direction and plan["direction"] != direction:
            out.append(Failure("direction_mismatch", f'The question asks {direction} but the query uses {plan["direction"]}.',
                               "replan"))
        if catalog is None:
            asked, chosen = datasets_in(question, datasets), dataset_resolver(datasets)(plan.get("dataset"))
        else:
            asked, chosen = set(catalog.datasets_in(question)), catalog.dataset(plan.get("dataset"))
        if asked and chosen not in asked:
            out.append(Failure("dataset_mismatch", f'The question names {", ".join(sorted(asked))} but the query uses '
                               f'{plan.get("dataset") or "no dataset"}.', "replan"))
    return out


# ---------- 답이 근거와 맞는가 ----------

def numbers_outside(body: str, allowed_text: str) -> list:
    allowed = kb_ask.numbers_in(allowed_text)
    return sorted(n for n in kb_ask.numbers_in(re.sub(r"\[[^\]]*\]", " ", body)) if n not in allowed)


def names_outside(body: str, source_text: str, list_items_only: bool) -> list:
    """답에 나온 방법 이름 중 근거 글에 없는 것."""
    have = names.key(source_text)
    found = []
    if list_items_only:
        for item in kb_ask.answer_items(body):
            name = kb_ask.item_name(item) if re.match(r"\s*([*\-•]|\d+\.)\s", item) else ""
            if name and len(names.key(name)) >= 3 and names.key(name) not in have:
                found.append(name)
    else:
        found = [t for t in NAME_TOKEN.findall(body) if len(names.key(t)) >= 4 and names.key(t) not in have]
    return list(dict.fromkeys(found))


def answer_failures(intent: str, question: str, plan: dict, rows: list, notes: list, answer: str, citations: dict,
                    material: dict) -> list:
    body = model_body(answer)
    unknown = says_unknown(body)
    out = []
    if not body.strip():
        return [Failure("empty", "The answer is empty.")]
    if CJK.search(body) and not CJK.search(question):
        out.append(Failure("hanja", "The answer contains Chinese characters "
                           f'({"".join(dict.fromkeys(CJK.findall(body)))[:10]}). Write the answer without them.'))
    if "\ufffd" in body or REPEAT.search(body[:6000]):
        out.append(Failure("garbled", "The answer has a broken or repeating passage. Write it again clearly."))
    if citations.get("unknown_ids"):
        out.append(Failure("unknown_id", f'The answer cites ids that were not given: {", ".join(citations["unknown_ids"])}.'))
    has_material = bool(citations.get("rows_given") or citations.get("pages_given"))
    if not has_material and not unknown and not (NO_MATERIAL.search(body) and not kb_ask.cited_ids(body)):
        out.append(Failure("answered_without_material", "No rows or wiki pages were found for this question. "
                           "Say that you do not know instead of answering."))
    if has_material and not unknown:
        if not citations.get("cited"):
            out.append(Failure("no_citation", "The answer cites no row or page id. Put the id after each fact."))
        elif citations.get("uncited_items"):
            out.append(Failure("uncited_items", f'{citations["uncited_items"]} list items have no source id. '
                               "Put the id of the row or page after every item."))
    for p in citations.get("unsupported", []):
        parts = ([f'numbers {", ".join(f"{n:g}" for n in p["numbers"])}'] if p["numbers"] else []) + \
                ([f'name {p["name"]}'] if p["name"] else [])
        out.append(Failure("unsupported", f'The item "{p["item"][:100].strip()}" has {", ".join(parts)} that is not in '
                           f'the cited material [{", ".join(p["cited"])}].'))
    context = f'{material_text(material, notes)} {question}'
    missing = numbers_outside(body, context)
    if missing:
        out.append(Failure("number_not_in_material", f'These numbers are not in any given row or page: '
                           f'{", ".join(f"{n:g}" for n in missing)}. Use only numbers from the material.'))
    rows_text = " ".join(json.dumps(r, ensure_ascii=False) for r in rows) + " " + " ".join(notes) + " " + question
    wiki_text = " ".join(v for k, v in material.items() if k.startswith("W")) + " " + question
    if intent == "relation":
        bad = names_outside(body, rows_text, list_items_only=True)
        if bad:
            out.append(Failure("name_not_in_rows", f'These methods are not in any relation row: {", ".join(bad)}. '
                               "List only methods that appear in the rows."))
    elif intent in ("explanation", "topic"):
        if citations.get("pages_given") and not unknown and not any(i.startswith("W") for i in kb_ask.cited_ids(body)):
            out.append(Failure("wiki_not_cited", "The answer cites no wiki page. Put the page id (W1) after each fact."))
        bad = names_outside(body, wiki_text, list_items_only=False)
        if bad:
            out.append(Failure("name_not_in_wiki", f'These names are not in the wiki pages: {", ".join(bad)}. '
                               "Mention only names that appear in the pages."))
    elif intent == "comparison":
        refs = [r for r in rows if r.get("role") == "the asked method (reference)"]
        if plan["tool"] == "higher_than" and rows and refs and "Reference values" not in answer:
            out.append(Failure("reference_missing", "The reference value of the asked method is missing."))
    return out


def missing_rows(question: str, plan: dict, rows: list, answer: str) -> list:
    """맞는 방법을 모두 물었는데 답이 인용하지 않은 방법의 가장 좋은 행 [(번호, 행)]. 1위를 물었으면 빈 목록.
    두 단계 질문과 한 단계 'X보다 높은 방법' 질문에만 씁니다."""
    metric = plan["metric"]
    if plan.get("among") is None and (plan["tool"] != "higher_than" or reading.ASKS_FIRST.search(question)):
        return []
    if not reading.asks_every(question, plan):
        return []
    best = {}
    for n, r in enumerate(rows, 1):
        if r.get("role") == kb_ask.REFERENCE_ROLE or r.get(metric) is None:
            continue
        k = names.key(r["method"])
        if k not in best or kb_ask.score(r, metric) > kb_ask.score(best[k][1], metric):
            best[k] = (n, r)
    cited = {names.key(rows[int(i) - 1]["method"]) for i in kb_ask.cited_ids(model_body(answer))
             if i.isdigit() and 1 <= int(i) <= len(rows)}
    return [x for k, x in sorted(best.items(), key=lambda kv: -kb_ask.score(kv[1][1], metric)) if k not in cited]


def missing_rows_failure(missing: list) -> list:
    listed = ", ".join(f'{r["method"]} [{n}]' for n, r in missing)
    return [Failure("rows_missing", "The question asks for every method that fits, and every row given fits (code already "
                    f"checked). The answer leaves out: {listed}. List them too, each with its value and id.")] if missing else []


def list_rows(question: str, plan: dict, rows: list, pages: dict) -> str:
    """모델이 끝내 빠뜨린 목록을 코드가 조회한 행으로 씁니다."""
    metric = plan["metric"]
    lines = [f'- {r["method"]}: {metric} {r[metric]:g} [{n}]' for n, r in missing_rows(question, plan, rows, "")]
    text, _ = kb_ask.attach_sources(f"{LISTED_NOTICE}\n\n" + "\n".join(lines), rows, pages)
    return kb_ask.with_reference(text, rows, metric)


def check(intent: str, question: str, plan: dict, rows: list, notes: list, answer: str, citations: dict,
          material: dict, datasets: dict, catalog=None) -> Verdict:
    """질의와 답을 검사합니다. rows는 모델에게 준 행(MAX_ROWS 이내), material은 id -> 근거 글."""
    failures = plan_failures(intent, question, plan, datasets, catalog)
    failures += answer_failures(intent, question, plan, rows, notes, answer, citations, material)
    return Verdict(failures)


# ---------- 예산을 다 쓴 뒤 ----------

def salvage(answer: str, question: str, rows: list, notes: list, metric: str, given: list, pages: dict,
            material: dict, pair: dict = None) -> tuple:
    """확인된 항목만 남긴 답과 (남긴 수, 제외한 수). 항목마다: 유효한 근거 id가 있고, 그 자료에 수치와 이름이 있고,
    한자가 없고, 수치가 어떤 근거에도 있어야 남깁니다. 번호가 없어도 되는 줄(kb_ask.follower_lines)은 근거를 주는 줄을 따릅니다."""
    body = model_body(answer)
    allowed = f"{material_text(material, notes)} {question}"
    clean = lambda item: not (CJK.search(item) and not CJK.search(question)) and not numbers_outside(item, allowed)
    good, free = {}, kb_ask.follower_lines(body, given)
    lines = [(n, item, line) for n, line in enumerate(body.split("\n")) for item in kb_ask.answer_items(line)]
    for n, item, _ in lines:
        good[n, item] = bool([i for i in kb_ask.cited_ids(item) if i in material] and clean(item)
                             and not kb_ask.unsupported(item, material, pair))
    kept, dropped = [], 0
    for n, item, line in lines:
        root = n
        while root in free:  # 제목 아래의 제목처럼 이어질 수 있음
            root = free[root]
        if good[n, item] or (n in free and clean(item) and any(ok for (m, _), ok in good.items() if m == root)):
            kept.append(line.rstrip() if n in free or kb_ask.FAIR_CHECKS and kb_ask.BULLET.match(line) else item)
        else:
            dropped += 1
    if not kept:
        return SALVAGE_NOTHING, (0, dropped)
    text, _ = kb_ask.attach_sources("\n".join(kept), given, pages)
    return f"{SALVAGE_NOTICE}\n\n{kb_ask.with_reference(text, rows, metric)}", (len(kept), dropped)

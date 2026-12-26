"""의도별 에이전트와 Verifier를 잇는 LangGraph 그래프.

질문 -> route -> (되묻기 | 거절 | 없는 지표 안내 | 의도별 에이전트 -> verify -> (통과 | 재시도 | 포기)).

- 에이전트는 의도마다 하위 그래프(plan -> query -> write)입니다. 쓸 수 있는 질의가 의도마다 달라서(INTENT_TOOLS)
  작은 모델이 고를 것이 2~4개로 줄고, Verifier의 검사 기준도 의도별로 갈립니다.
- 답 쓰기 프롬프트(ANSWER_SYSTEM)는 기존 kb_ask와 같습니다. 근거 번호는 코드가 붙입니다.
- 재시도는 두 가지입니다. 질의가 질문과 어긋나면(replan) 질의부터, 답만 문제면(rewrite) 같은 질의 결과로 답을 다시 씁니다.
  합쳐 MAX_RETRIES번까지. 그래도 실패하면 확인된 항목만 남기고 모른다고 답합니다(status partial/unknown).
- 도구 호출은 MCP 클라이언트(KBClient)를 거칩니다. 기본은 한 질문에 한 번 부릅니다.
- chain=True(3-4)이면 Router가 조회 순서를 판정하고, 섞인 질문은 첫 조회(lookup)의 결과를 둘째 에이전트에 넘깁니다.
  관계 후 비교: 첫 조회가 찾은 방법 목록(among)으로 둘째 질의의 후보를 좁힙니다.
  비교 후 관계: 첫 조회의 1위(또는 기준보다 높은 방법 몇 개)를 방법 이름(entities)으로 넘겨 관계를 조회합니다.
  같은 관계를 두 방법에 묻는 질문(둘 다 비교한 논문)은 관계 에이전트가 두 번 조회해 겹치는 방법만 남깁니다.
- 결과 표에 없는 지표(R@2, Rsum 등)만 물은 비교 질문은 조회하지 않고 코드가 안내합니다(status no_metric).
- MdR, MnR을 물었는데 조회한 값이 없으면 답을 쓰지 않고 코드가 안내합니다(status no_value).
  모델에 맡기면 다른 지표로 바꿔 조회하고, 그 순위를 물은 지표의 답처럼 내기도 했습니다.
- 되묻기는 지금은 되묻는 문장을 답으로 돌려줍니다(status ask_back). LangGraph의 interrupt는 화면 단계에서 붙입니다.
"""
import json
import operator
import re
import time
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from . import compare, judge as judge_mod, kb_ask, llm, memory as memory_mod, names, reading, router as router_mod, verifier
from .kbdefs import RUNS
from .mcp_client import KBClient

MAX_RETRIES = 2
INTENT_TOOLS = {
    "relation": ["methods_built_on_method", "bases_of_method", "papers_using_method_as_baseline", "baselines_of_method"],
    "comparison": ["results", "higher_than", "best"],
    "explanation": ["describe"],
}


class AgentState(TypedDict, total=False):
    """하위 그래프(의도별 에이전트)의 상태."""
    question: str
    intent: str
    plan: Optional[dict]
    plan_feedback: str
    write_feedback: str
    rows: list
    papers: list
    notes: list
    wiki: dict
    given: list
    pages: dict
    material: dict
    answer: str
    error: str
    citations: dict
    trace: list
    among: Optional[list]      # 3-4: 앞 조회가 찾은 방법 이름(둘째 질의의 후보). 없으면 좁히지 않음
    entities: Optional[list]   # 3-4: 앞 조회가 고른 방법 이름(관계를 조회할 대상)
    found_by: Optional[tuple]  # 두 단계 질문: 후보를 찾은 관계(답 쓰기에 알려 줌)


class State(TypedDict, total=False):
    """전체 그래프의 상태. 하위 그래프의 필드를 그대로 두고 라우팅과 검증 결과를 더합니다."""
    question: str
    intent: str
    decision: dict
    plan: Optional[dict]
    plan_feedback: str
    write_feedback: str
    rows: list
    papers: list
    notes: list
    wiki: dict
    given: list
    pages: dict
    material: dict
    answer: str
    error: str
    citations: dict
    verdicts: Annotated[list, operator.add]
    drafts: Annotated[list, operator.add]  # 시도마다 쓴 답(첫 답이 Verifier 없는 조건의 답)
    attempts: int
    reclassified: bool
    among: Optional[list]
    entities: Optional[list]
    found_by: Optional[tuple]
    chain: dict                # 3-4: 첫 조회가 한 일(질의, 찾은 수)
    final: dict
    trace: Annotated[list, operator.add]


AGENT_FIELDS = ("plan", "plan_feedback", "write_feedback", "rows", "papers", "notes", "wiki", "given", "pages",
                "material", "answer", "error", "citations", "among", "entities", "found_by")


# LangGraph의 stream으로 받으면, 모델 호출이 이벤트 루프를 막는 동안 앞 단계의 알림이 밀립니다. 그래서 span에서 바로 부릅니다.
ON_STEP: ContextVar = ContextVar("on_step", default=None)


def span(name: str, started: float, usage: dict, **info) -> dict:
    """한 노드가 쓴 시간과 모델 호출, 토큰. 노드마다 끝날 때 한 번 부릅니다."""
    record = {"node": name, "seconds": round(time.perf_counter() - started, 3),
              "llm_calls": llm.USAGE["calls"] - usage["calls"],
              "prompt_tokens": llm.USAGE["prompt"] - usage["prompt"],
              "output_tokens": llm.USAGE["output"] - usage["output"], **info}
    if ON_STEP.get():
        ON_STEP.get()(record)
    return record


# 에이전트가 질의를 고를 때만 덧붙이는 설명(기존 kb_ask의 TOOLS는 그대로). 3-3/3-3b에서 본 오류에서 왔습니다:
# 두 방법을 비교하는 질문에 higher_than을 고르고, "X를 기반으로 한 방법"의 방향을 반대로 고름.
TOOL_HINTS = {
    "results": ("the reported results of a method on one dataset. Use it, with the second method as other_method, for ANY "
                "question that compares two named methods (e.g. 'Which is higher, A or B?', 'Compare A and B on D')"),
    "higher_than": ("methods whose reported result is higher than ONE given method's (e.g. 'Which methods are higher than X?'). "
                    "Never use it when the question names two methods to compare"),
    "methods_built_on_method": ("X is the base; others build on X. e.g. 'Which methods build on X?'. In Korean, "
                                "'X를/을 기반으로 한(삼은, 바탕으로 한) 방법' asks for methods built on X (X is the object)"),
    "bases_of_method": ("X builds on others. e.g. 'What does X build on?', 'What is X based on?'. In Korean, "
                        "'X는/가 무엇을(어떤 방법을) 기반으로 했어/만들어졌어?' asks what X is based on (X is the subject)"),
}


# 3-4: 앞 조회의 결과로 후보를 좁히는 둘째 질의가 쓸 수 있는 질의와 그 설명(among을 받는 것은 best와 higher_than)
CHAIN_TOOLS = {"comparison": ["best", "higher_than"]}
CHAIN_HINTS = {
    "best": ("ranks the candidate methods found by the earlier lookup on a dataset. Use it also to list the candidates' "
             "results on a dataset (e.g. 'what R@1 did they report on D?')"),
    "higher_than": ("candidates of the earlier lookup that are higher than ONE named method (e.g. 'Among them, which are "
                    "higher than X on D?')"),
    "papers_using_method_as_baseline": (kb_ask.TOOLS["papers_using_method_as_baseline"] + ". If the question asks for papers "
                                        "that compared with BOTH X and Y, set method=X and other_method=Y"),
}
RELATION_TOOLS = set(INTENT_TOOLS["relation"])
# True면 3-4 측정 때의 동작(한 단계 질문에도 chain 설명)입니다. 고치기 전후를 같은 질문에서 견주는 평가만 켭니다.
LEGACY_CHAIN_HINTS = False
# 섞인 질문은 질의를 두 번 고릅니다. 질문 전체를 보여 주면 모델이 두 부분을 한 질의에 섞으므로, 지금 고를 부분을 질문 뒤에 적습니다.
STEP_NOTES = {
    ("first", "relation"): ("(Plan only the FIRST lookup now: the relation of the named method. Ignore the dataset and the "
                            "ranking part of the question; the dataset is not the method.)"),
    ("first", "comparison"): ("(Plan only the FIRST lookup now: the ranking on the dataset. Ignore the relation part of the "
                              "question.)"),
    ("second", "comparison"): ("(The candidate methods were already found by an earlier lookup. Plan only the numbers part: "
                               "dataset, metric, direction. Use best for 'the highest' or for listing results. Use higher_than "
                               "only if the question asks for methods higher than a named method.)"),
    ("second", "relation"): ("(The method was already found by an earlier lookup. Plan only the relation part: choose the "
                             "lookup that matches the relation asked.)"),
}
# 답 쓰기에 덧붙이는 안내(질문과 근거 행은 그대로)
WRITE_NOTES = {
    "candidates": ("The rows are only the candidate methods found by an earlier lookup, ranked by value, highest first. If the "
                   "question asks only for the highest (best, first place), answer with that method (and ties) alone. If it "
                   "asks for the numbers or a list, give every row."),
    "both": ("Every row is a method whose paper compared against BOTH {a} and {b}; the rows were already filtered by code. "
             "Answer by listing the rows."),
    "found": ("The rows are the relations of {names}, the method found by an earlier lookup. Answer about that method."),
    "known_only": ("The knowledge base has nothing about {names}; code already tells the user so. Do not compare and do not say "
                   "anything about {names}. Describe {known} from its wiki page instead, with citations."),
}
# MdR, MnR은 낮을수록 좋아 후보 안내의 말을 바꿉니다.
RANK_CANDIDATES = ("The rows are only the candidate methods found by an earlier lookup, ranked by {metric}, best (lowest) first. If "
                   "the question asks only for the best (first place), answer with that method (and ties) alone. If it asks for "
                   "the numbers or a list, give every row.")
# 두 단계 질문의 답 쓰기: 행에는 관계가 적혀 있지 않아, 모델이 "X가 자료에 없다"고 답하던 것을 막습니다.
FOUND_BY = {"papers_using_method_as_baseline": "the methods whose papers compared against {x}",
            "baselines_of_method": "the methods that {x} compared against",
            "methods_built_on_method": "the methods built on {x}", "bases_of_method": "the methods that {x} is based on"}
FOUND_NOTE = ("Every row below was selected by code as one of {found}. The relation to {x} is already confirmed, so do not check it "
              "and do not say that {x} or the relation is missing from the material.")
EVERY_NOTE = " The question asks for all of them: list every one of these methods with its value and id: {names}."
REFERENCE_ROLE = kb_ask.REFERENCE_ROLE


def apply_relation(catalog, question: str, plan: dict) -> dict:
    """질문이 말한 관계를 코드가 읽었으면 모델이 고른 질의 이름과 방법을 덮어씁니다."""
    read = reading.relation_read(catalog, question)
    return {**plan, "tool": read[0], "method": catalog.method_label(read[1]), "other_method": None} if read else plan


def found_note(s: dict) -> str:
    plan, x = s["plan"], s["found_by"]
    note = FOUND_NOTE.format(found=FOUND_BY[x[0]].format(x=x[1]), x=x[1])
    every = verifier.missing_rows(s["question"], plan, s["rows"][:kb_ask.MAX_ROWS], "")
    return note + (EVERY_NOTE.format(names=", ".join(f'{r["method"]} [{n}]' for n, r in every)) if every else "")


def tool_set(intent: str, hints: bool = True, chain: bool = False, narrowed: bool = False) -> dict:
    """에이전트가 고를 수 있는 질의와 설명. narrowed(앞 조회의 후보가 있는 둘째 질의)면 후보를 받는 질의만 줍니다."""
    base = {name: (TOOL_HINTS.get(name, kb_ask.TOOLS[name]) if hints else kb_ask.TOOLS[name]) for name in INTENT_TOOLS[intent]}
    if chain:
        # best/higher_than의 chain 설명은 후보가 있을 때(둘째 질의)만 씁니다. 한 단계 질문에 쓰면 results 질문이 best로 갑니다(3-4 측정).
        base = {name: (CHAIN_HINTS[name] if name in CHAIN_HINTS and (name in RELATION_TOOLS or LEGACY_CHAIN_HINTS) else text)
                for name, text in base.items()}
        if narrowed and intent in CHAIN_TOOLS:
            base = {name: CHAIN_HINTS.get(name, kb_ask.TOOLS[name]) for name in CHAIN_TOOLS[intent]}
    return base


def repair_relation_plan(plan: dict, datasets: dict) -> tuple:
    """관계 질의의 method 칸에 데이터셋 이름이 들어갔으면(질문에 방법과 데이터셋이 함께 있을 때 나온 오류) other_method의 방법과
    바꿉니다. 바꿨는지를 함께 돌려줍니다."""
    labels = {names.key(x) for v in datasets.values() for x in v} | {names.key(k) for k in datasets}
    method, other = plan.get("method"), plan.get("other_method")
    if method and other and names.key(method) in labels and names.key(other) not in labels:
        return {**plan, "method": other, "other_method": None}, True
    return plan, False


def entity_name(label: str) -> str:
    """'CLIP-ViP (2209.06430)' -> 'CLIP-ViP'. 관계 조회에는 이름만 넘깁니다."""
    return re.sub(r"\s*\(\d{4}\.\d{4,5}\)\s*$", "", label)


def pick_entities(plan: dict, rows: list, limit: int = 3) -> list:
    """비교 조회의 결과에서 관계를 물을 방법: best면 1위(공동 1위 포함), higher_than이면 기준보다 높은 방법 위에서부터."""
    rows = [r for r in rows if r.get("role") != REFERENCE_ROLE and r.get(plan["metric"]) is not None]
    if plan["tool"] == "best" and rows:
        top = max(kb_ask.score(r, plan["metric"]) for r in rows)
        rows = [r for r in rows if kb_ask.score(r, plan["metric"]) == top]
    return list(dict.fromkeys(entity_name(r["method"]) for r in rows))[:limit]


def normalize_plan(intent: str, question: str, plan: dict) -> tuple:
    """두 방법을 비교하는 질문인데 results가 아닌 도구를 골랐으면 results로 바꿉니다. 두 이름이 모두 질문에 있어야 합니다
    (other_method를 잘못 채운 경우를 걸러냄). 바꿨는지를 함께 돌려줍니다."""
    if intent != "comparison" or plan["tool"] == "results" or not plan.get("method") or not plan.get("other_method"):
        return plan, False
    qk = names.key(question)
    if names.key(plan["method"]) in qk and names.key(plan["other_method"]) in qk:
        return {**plan, "tool": "results"}, True
    return plan, False


async def run_lookup(client: KBClient, p: dict, entities: Optional[list], chain: bool) -> tuple:
    """plan 하나를 실행합니다. chain일 때만 둘을 다룹니다: 앞 조회가 고른 방법(entities)마다 관계를 조회하고 이어 붙임,
    관계 질의에 other_method가 있으면 두 방법에 모두 나오는 방법만 남김."""
    if chain and entities and p["tool"] in RELATION_TOOLS:
        rows, papers, notes = [], [], []
        for name in entities:
            r, pp, nn = await client.run_plan({**p, "method": name, "other_method": None})
            rows += r
            papers += [x for x in pp if x not in papers]
            notes += nn
        return rows, papers[:3], notes + [f"relations of the methods found by the earlier lookup: {', '.join(entities)}"]
    if chain and p["tool"] in RELATION_TOOLS and p.get("method") and p.get("other_method"):
        first, papers, notes1 = await client.run_plan({**p, "other_method": None})
        second, _, notes2 = await client.run_plan({**p, "method": p["other_method"], "other_method": None})
        both = {names.key(r["method"]) for r in second}
        rows = [r for r in first if names.key(r["method"]) in both]
        return rows, papers, notes1 + notes2 + [f"only methods that appear in the relations of both {p['method']} and "
                                                f"{p['other_method']} are listed ({len(rows)} of {len(first)})"]
    return await client.run_plan(p)


def no_rank_value(s: dict, datasets: dict, catalog) -> bool:
    """MdR, MnR을 물었는데 맞는 행이 하나도 없는가. 질의가 질문과 어긋났으면 아닙니다(Verifier가 다시 고르게 함)."""
    p = s.get("plan")
    return bool(catalog and s["intent"] == "comparison" and p and p["metric"] in kb_ask.RANK_METRICS and not s.get("rows")
                and not verifier.plan_failures("comparison", s["question"], p, datasets, catalog))


def absent_in_plan(s: dict, catalog) -> list:
    """조회한 자료가 없고, 모델이 방법 칸에 적은 이름이 질문에 있는데 자료에 없으면 그 이름. 코드가 질문에서 읽지 못한 이름(한글 등)을 잡습니다."""
    p = s.get("plan")
    if not p or s.get("rows") or s.get("wiki") or s.get("among") is not None or s.get("entities"):
        return []
    asked = reading.ko_key(s["question"])
    return [{"word": v} for v in (p.get("method"), p.get("other_method")) if catalog.absent(v) and reading.ko_key(v) in asked]


def drop_absent(catalog, question: str, p: dict) -> dict:
    """아는 방법과 자료에 없는 방법을 함께 물은 질문에서, 없는 이름(모델이 비슷한 방법으로 바꿔 적은 것 포함)을 질의에서 제외합니다."""
    gone = [w for w in catalog.odd_words(question) if not w["id"]]
    if not gone:
        return p
    asked, keys = set(catalog.methods_in(question)), {names.key(w["word"]) for w in gone}
    like = {w["like"] for w in gone} - {None} - asked
    bad = lambda v: bool(v) and (names.key(v) in keys or catalog.method(v) in like)
    left = [v for v in (p.get("method"), p.get("other_method")) if v and not bad(v)]
    if len(left) == sum(bool(p.get(k)) for k in ("method", "other_method")):
        return p
    left += [catalog.method_label(i) for i in asked if not left][:1]
    tool = "results" if p["tool"] in INTENT_TOOLS["comparison"] else p["tool"]
    return {**p, "tool": tool, "method": left[0] if left else None, "other_method": None}


def pair_outcome(catalog, s: dict, intent: str, given: list) -> Optional[dict]:
    """두 방법 비교의 결론을 조회한 행으로 계산한 것. 비교가 아니거나 섞인 질문이거나 설정을 지정한 질문이면 None."""
    if intent != "comparison" or s["plan"].get("among") is not None or s.get("entities") or compare.SETTING.search(s["question"]):
        return None
    gone = [w["word"] for w in catalog.odd_words(s["question"]) if not w["id"]]
    return compare.outcome(s["plan"], given, gone, catalog)


def plan_extra(catalog) -> dict:
    """catalog가 있으면 질의 고르기에 읽는 법과 방법 이름 목록을 덧붙입니다(5단계). 없으면 프롬프트가 예전과 같습니다."""
    return {"guide": kb_ask.reading_guide(catalog.reported)} if catalog else {}


def build_agent(intent: str, client: KBClient, datasets: dict, hints: bool = True, chain: bool = False, lessons=None,
                catalog=None, chain_rules: bool = False, name_check: bool = False, pair_write: bool = False,
                ask_less: bool = False):
    """의도 하나의 하위 그래프: plan -> query -> write. 다시 불렸을 때 plan_feedback이 있으면 plan부터, 없으면 write부터.
    hints가 False면 3-3b까지의 질의 선택(설명과 규칙 없음)입니다. chain이 True면 3-4의 섞인 질문 처리(후보 좁히기,
    관계 대상 넘기기, 두 방법의 관계 교집합)를 씁니다. lessons가 있으면(4단계 피드백 메모리) 질의 선택과 답 쓰기
    프롬프트에 교훈을 덧붙이고, 없으면 프롬프트가 예전과 같습니다. catalog(reading.Catalog)가 있으면 5단계의 질의 고르기
    (읽는 법을 덧붙인 프롬프트와 코드 보정)를 씁니다. pair_write면 값만으로 답이 정해지는 비교는 코드가 씁니다."""
    holder = SimpleNamespace(kb={"datasets": datasets})
    tools = tool_set(intent, hints, chain)
    narrowed_tools = tool_set(intent, hints, chain, narrowed=True) if chain else tools

    async def plan(s: AgentState) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        narrowed = chain and s.get("among") is not None
        note = STEP_NOTES.get(("second", intent)) if chain and (narrowed or s.get("entities")) else None
        asked = s["question"] + (f"\n{note}" if note else "")
        chosen = narrowed_tools if narrowed else tools
        lesson, used = lessons.for_plan(s["question"], list(chosen), datasets) if lessons else ("", [])
        p = kb_ask.plan(holder, asked, tools=chosen, feedback=s.get("plan_feedback", ""), memory=lesson, **plan_extra(catalog))
        changed, corrected, model_tool = False, [], None
        if hints and not narrowed:
            p, changed = normalize_plan(intent, s["question"], p)
        if catalog:  # 섞인 질문의 둘째 질의에서는 도구를 바꾸지 않습니다.
            before = p
            p = reading.correct(catalog, intent, s["question"], p, compare=not (narrowed or s.get("entities")),
                                narrowed=narrowed)
            if chain_rules and intent == "relation" and not s.get("entities"):
                p = apply_relation(catalog, s["question"], p)
            corrected = sorted(k for k in p if p[k] != before.get(k))
            model_tool = before["tool"] if before["tool"] != p["tool"] else None
        if name_check:
            p = drop_absent(catalog, s["question"], p)
        if (ask_less and intent == "comparison" and not narrowed and not s.get("entities") and not catalog.methods_in(s["question"])
                and p["tool"] != "best" and (not p.get("method") or catalog.dataset(p["method"]))):
            # 방법이 없고 데이터셋만 있는 질문. 모델이 방법 칸에 데이터셋을 적기도 해서 순위 질의로 바꿉니다
            model_tool, p = model_tool or p["tool"], {**p, "tool": "best", "method": None, "other_method": None}
        if narrowed:  # 후보는 앞 조회가 찾은 것입니다(모델이 정하지 않음). 질문의 다른 방법 이름은 후보와 상관없음
            p = {**p, "among": s["among"], "other_method": None, **({"method": None} if p["tool"] == "best" else {})}
        return {"plan": p, "plan_feedback": "",
                "trace": s.get("trace", []) + [span("plan", t0, u0, tool=p["tool"], normalized=changed,
                                                    **({"corrected": corrected} if catalog else {}),
                                                    **({"model_tool": model_tool} if model_tool else {}),
                                                    **({"memory": used} if lessons else {}))]}

    async def query(s: AgentState) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        rows, papers, notes = await run_lookup(client, s["plan"], s.get("entities"), chain)
        wiki = await client.wiki(papers)
        return {"rows": rows, "papers": papers, "notes": notes, "wiki": wiki,
                "trace": s["trace"] + [span("query", t0, u0, rows=len(rows), papers=len(papers))]}

    async def write(s: AgentState) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        a = kb_ask.answer_request(s["question"], s["plan"], s["rows"], s["papers"], list(s["notes"]), s["wiki"])
        o = pair_outcome(catalog, s, intent, a["given"]) if pair_write else None
        if pair_write and compare.settled(catalog, o, s["question"]):  # 조회한 값만으로 답이 정해지는 비교는 모델을 부르지 않음
            answer, check = compare.written(o, a["given"], a["pages"], compare.BY_CODE)
            return {"given": a["given"], "pages": a["pages"], "material": a["material"], "write_feedback": "", "answer": answer,
                    "citations": check, "error": "", "trace": s["trace"] + [span("write", t0, u0, rewrite=False, error="", by_code=o["kind"])]}
        request = a["request"]
        if chain:
            plan_ = s["plan"]
            if s.get("among") is not None:
                candidates = (RANK_CANDIDATES.format(metric=plan_["metric"]) if plan_["metric"] in kb_ask.RANK_METRICS
                              else WRITE_NOTES["candidates"])
                request += f"\n\n# Lookup note\n{candidates}" + (f"\n{found_note(s)}" if s.get("found_by") else "")
            elif s.get("entities"):
                request += f"\n\n# Lookup note\n{WRITE_NOTES['found'].format(names=', '.join(s['entities']))}"
            elif plan_["tool"] in RELATION_TOOLS and plan_.get("other_method"):
                request += f"\n\n# Lookup note\n{WRITE_NOTES['both'].format(a=plan_['method'], b=plan_['other_method'])}"
        if name_check and intent == "explanation" and s["plan"]["method"]:
            gone = [w["word"] for w in catalog.odd_words(s["question"]) if not w["id"]]
            if gone:
                request += f"\n\n# Lookup note\n{WRITE_NOTES['known_only'].format(names=', '.join(gone), known=s['plan']['method'])}"
        used = []
        if lessons:
            lesson, used = lessons.for_write(s["plan"]["tool"])
            if lesson:
                request += f"\n\n# Lessons from earlier mistakes\n{lesson}"
        if s.get("write_feedback"):
            before = f"# Your previous answer\n{verifier.model_body(s['answer'])}\n\n" if s.get("answer") else ""
            request += (f"\n\n{before}# Check result\n{s['write_feedback']}\nWrite the answer again so that these "
                        "problems are fixed. Use only the given rows and wiki pages.")
        result = {"given": a["given"], "pages": a["pages"], "material": a["material"], "write_feedback": ""}
        try:
            answer, check = kb_ask.compose(kb_ask.ANSWER_SYSTEM, request, a["given"], a["pages"], a["material"],
                                           pair=kb_ask.pair_numbers(s["plan"], a["given"]))
            result.update(answer=kb_ask.with_reference(answer, s["rows"], s["plan"]["metric"]), citations=check, error="")
        except (RuntimeError, ValueError, KeyError) as e:  # 생성 실패(반복 한도, 잘림, JSON 오류)는 Verifier가 실패로 다룹니다
            result.update(answer="", citations={}, error=f"{type(e).__name__}: {e}"[:200])
        result["trace"] = s["trace"] + [span("write", t0, u0, rewrite=bool(s.get("write_feedback")), error=result["error"],
                                             **({"memory": used} if lessons else {}))]
        return result

    def entry(s: AgentState) -> str:
        return "plan" if (not s.get("plan") or s.get("plan_feedback")) else "write"

    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("query", query)
    g.add_node("write", write)
    g.add_conditional_edges(START, entry, {"plan": "plan", "write": "write"})
    g.add_edge("plan", "query")
    g.add_conditional_edges("query", lambda s: END if no_rank_value(s, datasets, catalog) or (name_check and absent_in_plan(s, catalog))
                            else "write", {END: END, "write": "write"})
    g.add_edge("write", END)
    return g.compile()


TOPIC_REQUEST = ("The pages were found by a topic search and some of them may not fit. Use only the pages that really answer the "
                 "question; for a question about which methods or papers, list each one that fits with one sentence on how, and "
                 "leave out the rest. Answer in Korean, and keep method names as written.")


def build_topic_agent(client: KBClient):
    """이름이 없는 질문: 위키를 주제로 검색하고(query) 찾은 페이지로 답합니다(write). 질의는 질문 그대로라 고를 것이 없습니다."""
    async def query(s: AgentState) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        p = {"tool": "search", "query": s["question"], "method": None, "other_method": None, "dataset": None, "metric": "R@1",
             "direction": "text-to-video"}
        wiki, notes = await client.search(p)
        return {"plan": p, "plan_feedback": "", "rows": [], "papers": list(wiki), "notes": notes, "wiki": wiki,
                "trace": s.get("trace", []) + [span("query", t0, u0, rows=0, papers=len(wiki))]}

    async def write(s: AgentState) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        a = kb_ask.answer_request(s["question"], s["plan"], [], s["papers"], list(s["notes"]), s["wiki"])
        request = f"{a['request']}\n\n# Lookup note\n{TOPIC_REQUEST}"
        if s.get("write_feedback"):
            before = f"# Your previous answer\n{verifier.model_body(s['answer'])}\n\n" if s.get("answer") else ""
            request += (f"\n\n{before}# Check result\n{s['write_feedback']}\nWrite the answer again so that these "
                        "problems are fixed. Use only the given pages.")
        result = {"given": [], "pages": a["pages"], "material": a["material"], "write_feedback": ""}
        try:
            answer, check = kb_ask.compose(kb_ask.ANSWER_SYSTEM, request, [], a["pages"], a["material"])
            result.update(answer=answer, citations=check, error="")
        except (RuntimeError, ValueError, KeyError) as e:
            result.update(answer="", citations={}, error=f"{type(e).__name__}: {e}"[:200])
        result["trace"] = s["trace"] + [span("write", t0, u0, rewrite=bool(s.get("write_feedback")), error=result["error"])]
        return result

    g = StateGraph(AgentState)
    g.add_node("query", query)
    g.add_node("write", write)
    g.add_conditional_edges(START, lambda s: "write" if s.get("plan") else "query", {"query": "query", "write": "write"})
    g.add_edge("query", "write")
    g.add_edge("write", END)
    return g.compile()


class Agent:
    """질문 하나를 그래프로 처리합니다. verify=False이면 Verifier 없이 첫 답을 그대로 냅니다(비교 조건)."""

    def __init__(self, client: KBClient, datasets: dict, router: Optional[router_mod.Router], mode: str = "hybrid",
                 verify: bool = True, max_retries: int = MAX_RETRIES, judge: bool = False, judge_chat=None,
                 hints: bool = True, chain: bool = False, lessons=None, catalog=None, metric_guard: bool = True,
                 chain_rules: bool = True, list_check: bool = True, name_check: bool = True,
                 pair_check: bool = True, ask_less: bool = True):
        """metric_guard: 결과 표에 없는 지표(R@2, MdR 등)를 물은 비교 질문을 코드가 안내합니다. catalog가 있을 때만 씁니다.
        chain_rules: 두 단계 질문의 관계와 단계를 코드가 읽고, 답에서 빠진 방법을 검사합니다. chain과 catalog가 있을 때만 씁니다.
        name_check: 자료에 없는 이름은 코드가 안내하고, 다르게 읽은 이름과 '최고 성능'의 기준 시점을 답에 적습니다. catalog가 있을 때만 씁니다.
        list_check: 한 단계 'X보다 높은 방법' 질문에서도 답에서 빠진 방법을 검사합니다. catalog가 있을 때만 씁니다."""
        self.catalog = catalog
        self.metric_guard = bool(catalog) and metric_guard
        self.chain_rules = bool(catalog) and chain and chain_rules
        self.list_check = bool(catalog) and list_check
        self.name_check = bool(catalog) and name_check
        self.ask_less = bool(catalog) and ask_less  # 되묻기 전에 조회할 것을 찾고, 이름이 없으면 위키를 주제로 검색
        self.pair_check = bool(catalog) and pair_check  # 두 방법 비교의 결론을 코드가 계산한 것과 대조
        self.client, self.datasets, self.router, self.mode = client, datasets, router, mode
        self.lessons = lessons
        self.verify, self.max_retries = verify, max_retries
        self.use_judge, self.judge_chat = judge, judge_chat or llm.chat
        self.hints, self.chain = hints, chain
        self.agents = {i: build_agent(i, client, datasets, hints, chain, lessons, catalog, self.chain_rules,
                                      self.name_check, self.pair_check and verify, self.ask_less)
                       for i in INTENT_TOOLS}
        self.agents["topic"] = build_topic_agent(client)
        self.graph = self._build()

    # ---------- 노드 ----------
    async def route(self, s: State) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        d = self.router.route(s["question"], self.mode, split=True) if self.chain else self.router.route(s["question"], self.mode)
        if d.action != "route" or d.intent == "explanation":
            # '평균 순위'로 물으면 예시와 멀어 범위 밖이나 모호한 질문으로 갔습니다. 지표와 이름이 확인되면 코드가 비교로 보냅니다.
            if self.metric_guard and reading.asks_rank_value(self.catalog, s["question"]):
                d = replace(d, intent="comparison", action="route", source="metric", message=None, steps=["comparison"])
        if self.chain_rules and d.action == "route" and reading.two_steps(self.catalog, s["question"]):
            d = replace(d, intent="relation", steps=["relation", "comparison"])
        if self.name_check and d.action != "route" and any(not w["id"] and w["like"] for w in self.catalog.odd_words(s["question"])):
            d = replace(d, action="route", intent="explanation", steps=["explanation"], message=None, source="name")
        if self.name_check and reading.explains_known(self.catalog, s["question"]):  # 'UCoFiA와 MetaCLIP은 뭐가 달라?'
            d = replace(d, action="route", intent="explanation", steps=["explanation"], message=None, source="name")
        if self.ask_less:
            d = self.resolve(s["question"], d)
        return {"decision": d.as_dict(), "intent": d.intent,
                "trace": [span("route", t0, u0, intent=d.intent, action=d.action, source=d.source, steps=d.steps)]}

    def resolve(self, question: str, d):
        """되묻기로 끝나거나 조회할 방법 이름이 없는 질문을, 질문에 실제로 있는 이름에 맞는 길로 보냅니다."""
        methods, datasets = self.catalog.methods_in(question), self.catalog.datasets_in(question)
        if (d.action == "reject" or d.source in ("metric", "name") or len(d.steps or []) == 2 or (methods and d.action == "route")
                or any(not w["id"] for w in self.catalog.odd_words(question))):
            return d
        choice = router_mod.llm_resolve(question, router_mod.resolve_choices(methods, datasets), self.router.chat)
        if choice in ("ranking", "earlier"):
            text = router_mod.NO_DATASET_TEXT if choice == "ranking" else router_mod.EARLIER_TEXT
            return replace(d, intent="ambiguous", action="ask_back", source="resolve", message=text, steps=[])
        if choice == "out_of_scope":
            return replace(d, intent=choice, action="reject", source="resolve", message=router_mod.REJECT_TEXT, steps=[])
        return replace(d, intent=choice, action="route", source="resolve", message=None, steps=[choice])

    async def lookup(self, s: State) -> dict:
        """섞인 질문의 첫 조회(plan -> query, 답은 쓰지 않음). 결과를 둘째 에이전트가 쓸 수 있게 넘기고 의도를 둘째로 바꿉니다."""
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        first, second = s["decision"]["steps"]
        holder = SimpleNamespace(kb={"datasets": self.datasets})
        tools = tool_set(first, self.hints, True, narrowed=True)  # 비교가 첫 조회면 1위를 가리는 질의(best, higher_than)만
        lesson, used = self.lessons.for_plan(s["question"], list(tools), self.datasets) if self.lessons else ("", [])
        p = kb_ask.plan(holder, f"{s['question']}\n{STEP_NOTES[('first', first)]}", tools=tools, memory=lesson,
                        **plan_extra(self.catalog))
        if self.catalog:
            p = reading.correct(self.catalog, first, s["question"], p, compare=False, narrowed=first == "comparison")
        if self.chain_rules and first == "relation":
            p = apply_relation(self.catalog, s["question"], p)
        p, repaired = repair_relation_plan(p, self.datasets) if first == "relation" else (p, False)
        rows, papers, notes = await self.client.run_plan(p)
        if first == "relation":
            found = list(dict.fromkeys(r["method"] for r in rows if r.get("role") != REFERENCE_ROLE))
            hand = {"among": found, "entities": None,
                    **({"found_by": (p["tool"], p["method"])} if self.chain_rules and p.get("method") else {})}
        else:
            found = pick_entities(p, rows)
            hand = {"among": None, "entities": found}
        return {"intent": second, **hand, "chain": {"first": first, "second": second, "plan": p, "found": found,
                                                       **({"notes": notes} if p["metric"] in kb_ask.RANK_METRICS else {})},
                "trace": [span("lookup", t0, u0, first=first, tool=p["tool"], found=len(found), repaired=repaired,
                               **({"memory": used} if self.lessons else {}))]}

    async def ask_back(self, s: State) -> dict:
        return {"final": {"status": "ask_back", "answer": s["decision"]["message"], "intent": s["intent"]}}

    async def reject(self, s: State) -> dict:
        return {"final": {"status": "rejected", "answer": s["decision"]["message"], "intent": s["intent"]}}

    def missing_metrics(self, s: State) -> tuple:
        """비교가 들어간 질문이 말한 지표 (있는 것, 없는 것). 끄거나 비교가 없으면 빈 목록."""
        d = s["decision"]
        if not self.metric_guard or d["action"] != "route" or "comparison" not in (d.get("steps") or [d["intent"]]):
            return [], []
        return reading.metrics_in(s["question"])

    def absent_names(self, s: State) -> list:
        """이 질문에 답할 수 없게 하는, 자료에 없는 이름. 아는 방법도 함께 물은 비교와 설명은 아는 쪽을 답하므로 빈 목록입니다."""
        gone = [w for w in self.catalog.odd_words(s["question"]) if not w["id"]] if self.name_check else []
        d = s["decision"]
        if not gone or (self.catalog.methods_in(s["question"]) and d["intent"] != "relation" and len(d.get("steps") or []) < 2):
            return []
        return gone

    async def not_found(self, s: State) -> dict:
        words = self.absent_names(s) or absent_in_plan(s, self.catalog)
        return {"final": {"status": "not_found", "answer": reading.not_found_text(self.catalog, words), "intent": s["intent"]}}

    def with_name_notes(self, s: State, answer: str) -> str:
        """자료에 없는 이름과 다르게 읽은 이름은 답 앞에, 최고 성능의 기준 시점은 본문 끝에 적습니다."""
        if not self.name_check:
            return answer
        gone = [w["word"] for w in self.catalog.odd_words(s["question"]) if not w["id"]]
        read = reading.read_as(self.catalog, s["question"])
        body = verifier.model_body(answer)
        if s["intent"] != "comparison" and reading.needs_as_of(body):  # 'VLAB은 어떤 방법이야?'는 관계로 가기도 함. 비교 답의 1위는 지금 자료 기준
            answer = answer.replace(body, f"{body.rstrip()}\n\n{reading.AS_OF_NOTE}", 1)
        lines = ([f"참고: 자료에서 다음 이름을 찾지 못해 이 이름에 대해서는 답하지 못합니다: {', '.join(gone)}"] if gone else [])
        lines += ["참고: 질문의 이름을 이렇게 읽었습니다: " + ", ".join(f"{a} → {b}" for a, b in read)] if read else []
        return "\n".join(lines) + f"\n\n{answer}" if lines else answer

    async def no_metric(self, s: State) -> dict:
        return {"final": {"status": "no_metric", "answer": reading.missing_metric_text(s["question"], self.missing_metrics(s)[1]),
                          "intent": s["intent"]}}

    async def no_value(self, s: State) -> dict:
        chain = s.get("chain") or {}
        metric = chain["plan"]["metric"] if chain.get("first") == "comparison" else s["plan"]["metric"]
        return {"final": {"status": "no_value", "answer": reading.no_value_text(metric), "intent": s["intent"],
                          "attempts": s.get("attempts", 0)}}

    def with_metric_note(self, s: State, answer: str) -> str:
        """답 앞에 붙이는 코드의 안내: 결과 표에 없는 지표, MdR과 MnR의 읽는 법과 값이 있는 논문 수."""
        missing, lines = self.missing_metrics(s)[1], []
        if self.ask_less and s.get("intent") == "topic":
            lines.append(reading.TOPIC_NOTE)
        elif (self.ask_less and s.get("intent") == "comparison" and s["plan"]["tool"] == "best" and s["plan"]["metric"] == "R@1"
              and not reading.stated_metric(s["question"]) and not missing):
            lines.append(reading.NO_METRIC_NOTE)
        if missing:
            lines.append(reading.missing_metric_note(missing))
        chain = s.get("chain") or {}
        for plan, notes in ((chain.get("plan"), chain.get("notes")), (s.get("plan"), s.get("notes"))):
            if self.catalog and plan and plan["tool"] in INTENT_TOOLS["comparison"] and plan["metric"] in kb_ask.RANK_METRICS:
                lines.append(reading.rank_note(plan["metric"], kb_ask.coverage_in(notes or [])))
        return "\n".join(dict.fromkeys(lines)) + f"\n\n{answer}" if lines else answer

    def agent_node(self, intent: str):
        async def run(s: State) -> dict:
            out = await self.agents[intent].ainvoke({
                "question": s["question"], "intent": intent, "trace": [],
                **{k: s[k] for k in AGENT_FIELDS if k in s and s[k] not in (None, "")}})
            update = {k: out[k] for k in AGENT_FIELDS if k in out}
            update.setdefault("plan_feedback", "")
            update["write_feedback"] = ""
            update["trace"] = out["trace"]
            return update
        return run

    def missing(self, s: State, answer: str) -> list:
        """답에서 빠진 방법. 두 단계 질문은 chain_rules, 한 단계 질문은 list_check가 켜져 있을 때만 봅니다."""
        on = self.list_check if s["plan"].get("among") is None else self.chain_rules
        return verifier.missing_rows(s["question"], s["plan"], s["given"], answer) if on else []

    def outcome(self, s: State) -> Optional[dict]:
        """두 방법 비교의 결론을 조회한 행으로 계산한 것. 비교가 아니거나 섞인 질문이면 None."""
        return pair_outcome(self.catalog, s, s["intent"], s["given"]) if self.pair_check else None

    async def verify_node(self, s: State) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        if s.get("error"):  # 답을 쓰지 못함. Verifier 없는 조건에서도 답이 없는 것으로 남습니다
            verdict = verifier.Verdict([verifier.Failure("generation_error", "The previous attempt failed to produce an "
                                                         "answer. Write a short answer with the facts and their ids.")]
                                       if self.verify else [])
        else:
            verdict = (verifier.check(s["intent"], s["question"], s["plan"], s["given"], s["notes"], s["answer"],
                                      s["citations"], s["material"], self.datasets, self.catalog)
                       if self.verify else verifier.Verdict())
            if self.verify:
                verdict.failures += verifier.missing_rows_failure(self.missing(s, s["answer"]))
                wrong = compare.problem(self.catalog, self.outcome(s), verifier.model_body(s["answer"]))
                verdict.failures += [verifier.Failure("wrong_conclusion", wrong)] if wrong else []
        if self.verify and self.use_judge and verdict.passed and not s.get("error"):
            # 코드 검사를 통과한 답에만 판단 모델을 부릅니다. 판단 호출이 실패하면 코드 검사 결과를 따릅니다.
            try:
                verdict.judge = judge_mod.ask_judge(s["question"], s["plan"], s["notes"], s["answer"], self.judge_chat)
                verdict.failures += judge_mod.judge_failures(verdict.judge, s["intent"], verifier.model_body(s["answer"]),
                                                             can_reclassify=not s.get("reclassified"),
                                                             can_replan=len(INTENT_TOOLS[s["intent"]]) > 1)
            except (RuntimeError, ValueError, KeyError) as e:
                verdict.judge = {"error": f"{type(e).__name__}: {e}"[:200]}
        draft = {"attempt": s.get("attempts", 0), "answer": s["answer"], "plan": s["plan"], "given": s["given"],
                 "pages": s["pages"], "material": s["material"], "notes": s["notes"], "citations": s["citations"],
                 "error": s.get("error", "")}
        return {"verdicts": [verdict.as_dict()], "drafts": [draft],
                "trace": [span("verify", t0, u0, passed=verdict.passed, failures=[f.kind for f in verdict.failures])]}

    async def retry(self, s: State) -> dict:
        v = s["verdicts"][-1]
        failures = [verifier.Failure(**f) for f in v["failures"]]
        verdict = verifier.Verdict(failures)
        update = {"attempts": s.get("attempts", 0) + 1, "write_feedback": verdict.feedback()}
        if verdict.needs_replan:
            update["plan_feedback"] = verdict.feedback("replan")
        return update

    async def reclassify(self, s: State) -> dict:
        """판단 모델이 다른 의도라고 본 질문을 그 의도의 에이전트로 다시 보냅니다(한 번). 이전 시도의 결과는 비웁니다."""
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        new = verifier.Verdict([verifier.Failure(**f) for f in s["verdicts"][-1]["failures"]]).new_intent
        return {"intent": new, "reclassified": True, "plan": None, "plan_feedback": "", "write_feedback": "", "rows": [],
                "papers": [], "notes": [], "wiki": {}, "given": [], "pages": {}, "material": {}, "answer": "", "error": "",
                "citations": {}, "among": None, "entities": None, "found_by": None, "trace": [span("reclassify", t0, u0, from_intent=s["intent"], to_intent=new)]}

    async def finish(self, s: State) -> dict:
        note = compare.split_note(self.catalog, self.outcome(s), verifier.model_body(s["answer"])) if self.pair_check else ""
        answer = f"{note}\n\n{s['answer']}" if note else s["answer"]
        return {"final": {"status": "answered", "answer": self.with_metric_note(s, self.with_name_notes(s, answer)), "intent": s["intent"],
                          "attempts": s.get("attempts", 0), "reclassified": s.get("reclassified", False)}}

    async def give_up(self, s: State) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        text, (kept, dropped) = verifier.salvage(s["answer"], s["question"], s["rows"], s["notes"], s["plan"]["metric"],
                                                 s["given"], s["pages"], s["material"],
                                                 pair=kb_ask.pair_numbers(s["plan"], s["given"]))
        status, listed = "partial" if kept else "unknown", 0
        if self.missing(s, text):
            text, status = verifier.list_rows(s["question"], s["plan"], s["given"], s["pages"]), "answered"
            listed = len(self.missing(s, ""))
        o = self.outcome(s)
        if o:  # 확인된 항목만 남기면 맞는 결론도 지워지므로, 두 방법의 비교는 코드가 값과 결론을 씁니다
            wrong = any(f["kind"] == "wrong_conclusion" for f in s["verdicts"][-1]["failures"])
            by_code = (s.get("answer") or "").startswith(compare.BY_CODE)
            notice = compare.WRITTEN if wrong else compare.BY_CODE if by_code else compare.WRITTEN_UNCHECKED
            text = compare.written(o, s["given"], s["pages"], notice)[0]
            status, kept, dropped = "answered", 0, 0
        return {"final": {"status": status, "answer": self.with_metric_note(s, self.with_name_notes(s, text)), "intent": s["intent"], "attempts": s.get("attempts", 0),
                          "reclassified": s.get("reclassified", False), "kept_items": kept, "dropped_items": dropped},
                "trace": [span("give_up", t0, u0, kept=kept, dropped=dropped, **({"listed": listed} if listed else {}))]}

    # ---------- 그래프 ----------
    def _build(self):
        g = StateGraph(State)
        for name, fn in (("route", self.route), ("lookup", self.lookup), ("ask_back", self.ask_back), ("reject", self.reject),
                         ("no_metric", self.no_metric), ("no_value", self.no_value), ("not_found", self.not_found),
                         ("verify", self.verify_node), ("retry", self.retry), ("reclassify", self.reclassify),
                         ("finish", self.finish), ("give_up", self.give_up)):
            g.add_node(name, fn)
        for intent in (*INTENT_TOOLS, "topic"):
            g.add_node(f"agent_{intent}", self.agent_node(intent))
            g.add_conditional_edges(f"agent_{intent}", lambda s: "no_value" if no_rank_value(s, self.datasets, self.catalog)
                                    else "not_found" if self.name_check and absent_in_plan(s, self.catalog) else "verify",
                                    {"no_value": "no_value", "not_found": "not_found", "verify": "verify"})
        agent_nodes = {f"agent_{i}": f"agent_{i}" for i in (*INTENT_TOOLS, "topic")}

        def after_route(s: State) -> str:
            action = s["decision"]["action"]
            known, missing = self.missing_metrics(s)
            if missing and not known:
                return "no_metric"
            if action == "route" and self.absent_names(s):
                return "not_found"
            if self.chain and action == "route" and len(s["decision"].get("steps") or []) == 2:
                return "lookup"
            return {"ask_back": "ask_back", "reject": "reject"}.get(action, f"agent_{s['intent']}")

        def after_verify(s: State) -> str:
            v = s["verdicts"][-1]
            if v["passed"]:
                return "finish"
            if any(f["fix"] == "reclassify" for f in v["failures"]) and not s.get("reclassified"):
                return "reclassify"
            return "retry" if s.get("attempts", 0) < self.max_retries else "give_up"

        g.add_edge(START, "route")
        g.add_conditional_edges("route", after_route, {"ask_back": "ask_back", "reject": "reject", "lookup": "lookup",
                                                       "no_metric": "no_metric", "not_found": "not_found",
                                                       **agent_nodes})

        def after_lookup(s: State) -> str:
            c = s["chain"]
            empty = self.catalog and c["first"] == "comparison" and c["plan"]["metric"] in kb_ask.RANK_METRICS and not c["found"]
            return "no_value" if empty else f"agent_{s['intent']}"

        g.add_conditional_edges("lookup", after_lookup, {"no_value": "no_value", **agent_nodes})
        g.add_conditional_edges("verify", after_verify, {"finish": "finish", "retry": "retry", "give_up": "give_up",
                                                         "reclassify": "reclassify"})
        g.add_conditional_edges("retry", lambda s: f"agent_{s['intent']}", agent_nodes)
        g.add_conditional_edges("reclassify", lambda s: f"agent_{s['intent']}", agent_nodes)
        for end in ("ask_back", "reject", "no_metric", "no_value", "not_found", "finish", "give_up"):
            g.add_edge(end, END)
        return g.compile()

    async def ask(self, question: str, on_step=None) -> dict:
        """on_step을 주면 노드가 끝날 때마다 그 기록(trace의 한 줄)을 바로 넘깁니다(화면의 진행 표시)."""
        began = time.perf_counter()
        token = ON_STEP.set(on_step)
        try:
            out = await self.graph.ainvoke({"question": question, "attempts": 0})
        finally:
            ON_STEP.reset(token)
        trace = out["trace"]
        return {"question": question, "reclassified": False, **out["final"], "decision": out["decision"], "plan": out.get("plan"),
                "chain": out.get("chain"), "citations": out.get("citations"), "verdicts": out.get("verdicts", []),
                "drafts": out.get("drafts", []), "trace": trace,
                "seconds": round(time.perf_counter() - began, 3),
                "llm_calls": sum(t["llm_calls"] for t in trace),
                "tokens": sum(t["prompt_tokens"] + t["output_tokens"] for t in trace)}


def load_router(mode: str = "hybrid", path: Path = RUNS / "router_dev.json", prompt: str = "v2") -> router_mod.Router:
    """2단계에서 dev로 정한 설정(k, 임계값)으로 Router를 만듭니다. 예시 임베딩에 bge-m3가 필요합니다."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    s = cfg["settings"][mode]
    return router_mod.build_router(s["min_score"], s["min_margin"], k=cfg["k"], prompt=prompt)


async def open_agent(client: KBClient, mode: str = "hybrid", verify: bool = True, router: Optional[router_mod.Router] = None,
                     max_retries: int = MAX_RETRIES, chain: bool = False, lessons=None, read: bool = True) -> Agent:
    """read=False면 4단계까지의 질의 고르기와 검사를 씁니다(비교 조건)."""
    datasets = await client.datasets()
    catalog = reading.Catalog(await client.methods(), datasets) if read else None
    return Agent(client, datasets, router or load_router(mode), mode, verify, max_retries, chain=chain,
                 lessons=lessons, catalog=catalog)


def main() -> None:
    import argparse
    import asyncio
    import sys

    from .mcp_server import mcp
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--mode", default="hybrid", choices=["embedding", "hybrid", "llm"])
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--chain", action="store_true", help="3-4: 섞인 질문을 두 번 조회로 처리")
    parser.add_argument("--memory", choices=["retrieve", "static"], help="4단계: 피드백 메모리의 교훈을 프롬프트에 넣음")
    parser.add_argument("--old-reading", action="store_true", help="4단계까지의 질의 고르기와 검사(5단계 전 동작)")
    args = parser.parse_args()

    async def go():
        async with KBClient(mcp) as client:
            lessons = memory_mod.Lessons(memory_mod.Memory(), args.memory) if args.memory else None
            agent = await open_agent(client, args.mode, verify=not args.no_verify, chain=args.chain, lessons=lessons,
                                     read=not args.old_reading)
            out = await agent.ask(args.question)
        print(f'status {out["status"]}  intent {out["intent"]}  attempts {out.get("attempts", 0)}  '
              f'{out["seconds"]}s  llm {out["llm_calls"]}')
        for t in out["trace"]:
            print("  ", json.dumps(t, ensure_ascii=False))
        print("\n" + out["answer"])
    asyncio.run(go())


if __name__ == "__main__":
    main()

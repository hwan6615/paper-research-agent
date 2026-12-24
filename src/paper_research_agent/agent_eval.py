"""3-2: 기존 단일 단계 kb_ask와 에이전트(+ Verifier)를 같은 질문으로 비교합니다.

질문은 data/agent/questions.json의 30개(기존 판정 질문 m01~m30의 한국어판, 그중 19개가 사람 판정을 받은 것)입니다.
정답(gold)은 사람이 정한 질의(gold_plan)를 지식 베이스에 실행한 행에서 코드가 계산합니다.
  gold_kind set: 질의가 돌려준 행의 방법 집합(기준 행은 제외). 관계, 'X보다 높은', 두 방법 비교
  gold_kind top: 지표값이 가장 높은 행의 방법(들). 'X에서 가장 높은 방법', 두 방법 중 높은 쪽
  설명 질문은 정답 집합을 만들 수 없어 코드 검사만 합니다.
답이 주장한 방법은 답에 붙은 근거 번호([n], [W1])가 가리키는 행의 방법으로 읽습니다(번호는 코드가 붙이고 존재를 확인함).

조건(모델은 qwen3.5:9b, 온도 0):
  kb_ask        기존 단일 단계(질의 고르기 1번 + 답 쓰기)
  agent         Router + 의도별 에이전트, Verifier 없음. agent_verify 실행의 첫 답입니다(검증은 첫 답에 영향이 없음).
  agent_verify  Router + 의도별 에이전트 + 코드 Verifier(재시도 2회)
  oracle        agent와 같되 Router 대신 정답 의도로 보냄(Router 오류와 에이전트 효과를 나누려고)
  oracle_verify 위에 Verifier
"""
import asyncio
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from . import agents, kb_ask, llm, memory as memory_mod, multistep, names, reading, router as router_mod, verifier
from .kbdefs import ROOT, RUNS, WIKI, page_body

QUESTIONS = ROOT / "data" / "agent" / "questions.json"
REFERENCE = "the asked method (reference)"
ANSWERED = ("answered", "partial", "unknown")
# 질문 세트마다 질문 파일, 실행 파일, 조건, 짝지어 비교할 것. "첫 답" 조건(agent, oracle)은 Verifier 조건 실행의 첫 답에서 얻습니다.
SUITES = {
    "3-2": {
        "questions": QUESTIONS,
        "runs": {"kb_ask": "agent_eval_kb_ask.jsonl", "agent_verify": "agent_eval_agent_verify.jsonl",
                 "oracle_verify": "agent_eval_oracle_verify.jsonl"},
        "first": {"agent": "agent_verify", "oracle": "oracle_verify"},
        "conditions": ("kb_ask", "agent", "agent_verify", "oracle", "oracle_verify"),
        "pairs": (("kb_ask", "agent"), ("agent", "agent_verify"), ("kb_ask", "oracle"), ("agent", "oracle"),
                  ("oracle", "oracle_verify")),
        "effects": (("agent", "agent_verify"), ("oracle", "oracle_verify")),
        "report": "agent_eval_report.json"},
    "3-3": {
        "questions": ROOT / "data" / "agent" / "questions_33.json",
        "runs": {"kb_ask": "agent_eval33_kb_ask.jsonl", "agent_verify": "agent_eval33_agent_verify.jsonl",
                 "agent_judge": "agent_eval33_agent_judge.jsonl"},
        "first": {"agent": "agent_verify"},
        "conditions": ("kb_ask", "agent", "agent_verify", "agent_judge"),
        "pairs": (("kb_ask", "agent"), ("agent", "agent_verify"), ("agent", "agent_judge"), ("agent_verify", "agent_judge"),
                  ("kb_ask", "agent_judge")),
        "effects": (("agent", "agent_verify"), ("agent", "agent_judge")),
        "report": "agent_eval33_report.json"},
}
# 3-3b: 3-3의 시험 질문으로 본 문제를 고친 규칙을 새 질문 36개로 다시 잼(판단 프롬프트는 그대로)
SUITES["3-3b"] = {**SUITES["3-3"], "questions": ROOT / "data" / "agent" / "questions_33b.json",
                  "runs": {"kb_ask": "agent_eval33b_kb_ask.jsonl", "agent_verify": "agent_eval33b_agent_verify.jsonl",
                           "agent_judge": "agent_eval33b_agent_judge.jsonl"},
                  "report": "agent_eval33b_report.json"}
# 3-3c: Router 프롬프트(v2), 두 방법 비교 규칙, 질의 선택 안내를 3-3b까지의 에이전트(old)와 같은 새 질문 36개에서 견줌
SUITES["3-3c"] = {
    "questions": ROOT / "data" / "agent" / "questions_33c.json",
    "runs": {"kb_ask": "agent_eval33c_kb_ask.jsonl", "agent_old": "agent_eval33c_agent_old.jsonl",
             "agent_new": "agent_eval33c_agent_new.jsonl"},
    "first": {}, "conditions": ("kb_ask", "agent_old", "agent_new"),
    "pairs": (("kb_ask", "agent_old"), ("kb_ask", "agent_new"), ("agent_old", "agent_new")), "effects": (),
    "report": "agent_eval33c_report.json"}
# 3-3 / 3-3b 질문(개발용)에 고친 에이전트만 다시 돌려 같은 질문에서 전후를 짝지어 봄. kb_ask와 이전 에이전트는 저장된 실행을 씀
for _src, _tag in (("3-3", "33"), ("3-3b", "33b")):
    SUITES[f"{_src}-redo"] = {**SUITES["3-3c"], "questions": SUITES[_src]["questions"],
                             "runs": {"kb_ask": SUITES[_src]["runs"]["kb_ask"], "agent_old": SUITES[_src]["runs"]["agent_verify"],
                                      "agent_new": f"agent_eval{_tag}_agent_new.jsonl"},
                             "report": f"agent_eval{_tag}_redo_report.json"}
# 3-4: 섞인 질문(관계 후 비교 27, 교집합 6)과 한 단계 대조 10개의 봉인한 test 43개. 한 번만 잼.
# single은 한 질문에 질의 하나(3-3c의 고친 에이전트와 같음), chain은 조회 순서를 판정해 두 번 조회합니다.
SUITES["3-4"] = {
    "questions": ROOT / "data" / "agent" / "questions_34.json",
    "runs": {"kb_ask": "agent_eval34_kb_ask.jsonl", "agent_single": "agent_eval34_agent_single.jsonl",
             "agent_chain": "agent_eval34_agent_chain.jsonl"},
    "first": {"single_first": "agent_single", "chain_first": "agent_chain"},
    "conditions": ("kb_ask", "single_first", "agent_single", "chain_first", "agent_chain"),
    "pairs": (("kb_ask", "agent_single"), ("kb_ask", "agent_chain"), ("agent_single", "agent_chain"),
              ("single_first", "agent_single"), ("chain_first", "agent_chain")),
    "effects": (("single_first", "agent_single"), ("chain_first", "agent_chain")),
    "groups": {"mixed": lambda e: e["kind"] != "control", "control": lambda e: e["kind"] == "control"},
    "report": "agent_eval34_report.json"}
# 3-4b: 3-4에서 한 단계 대조가 낮아진 원인(chain 설명이 한 단계 질문에도 쓰임)을 고친 뒤 새 질문 38개(섞인 12, 한 단계 26)에서 잼.
# chain_old는 고치기 전 동작(agents.LEGACY_CHAIN_HINTS)이라 같은 질문에서 전후를 짝지어 봅니다. 질문은 한 번만 잼.
SUITES["3-4b"] = {
    "questions": ROOT / "data" / "agent" / "questions_34b.json",
    "runs": {"kb_ask": "agent_eval34b_kb_ask.jsonl", "agent_single": "agent_eval34b_agent_single.jsonl",
             "agent_chain": "agent_eval34b_agent_chain.jsonl", "chain_old": "agent_eval34b_chain_old.jsonl"},
    "first": {"single_first": "agent_single", "chain_first": "agent_chain"},
    "conditions": ("kb_ask", "single_first", "agent_single", "chain_first", "agent_chain", "chain_old"),
    "pairs": (("chain_old", "agent_chain"), ("agent_single", "agent_chain"), ("agent_single", "chain_old"),
              ("kb_ask", "agent_single"), ("kb_ask", "agent_chain"), ("single_first", "agent_single"),
              ("chain_first", "agent_chain")),
    "effects": (("single_first", "agent_single"), ("chain_first", "agent_chain")),
    "groups": SUITES["3-4"]["groups"],
    "report": "agent_eval34b_report.json"}
# 4단계: 피드백 메모리. 세 조건 모두 순차 에이전트 + 코드 Verifier(3-4b의 agent_chain과 같은 설정)이고 교훈만 다릅니다.
# base: 교훈 없음, memory: 저장소에서 검색한 교훈, static: 같은 규칙을 검색 없이 항상 모두. 주 지표는 첫 답에서 Verifier가 실패를 낸 질문의 비율.
# 4-dev는 프롬프트가 깨지지 않는지 보는 개발용(질문을 보고 고쳐도 됨), 4는 봉인한 질문(한 번만).
_MEMORY_SUITE = {
    "first": {"base_first": "base", "memory_first": "memory", "static_first": "static"},
    "conditions": ("base_first", "memory_first", "static_first", "base", "memory", "static"),
    "pairs": (("base_first", "memory_first"), ("base_first", "static_first"), ("static_first", "memory_first"),
              ("base", "memory"), ("base", "static"), ("static", "memory")),
    "effects": (("base_first", "base"), ("memory_first", "memory"), ("static_first", "static")),
    "groups": {"video_to_text": lambda e: verifier.asked_direction(e["question"]) == "video-to-text",
               "other": lambda e: verifier.asked_direction(e["question"]) != "video-to-text"},
    "memory": {"base": "base", "others": ("memory", "static")}}
SUITES["4-dev"] = {**_MEMORY_SUITE, "questions": ROOT / "data" / "agent" / "questions_4_dev.json",
                   "runs": {"base": "agent_eval4dev_base.jsonl", "memory": "agent_eval4dev_memory.jsonl",
                            "static": "agent_eval4dev_static.jsonl"},
                   "report": "agent_eval4dev_report.json"}
SUITES["4"] = {**_MEMORY_SUITE, "questions": ROOT / "data" / "agent" / "questions_4.json",
               "runs": {"base": "agent_eval4_base.jsonl", "memory": "agent_eval4_memory.jsonl",
                        "static": "agent_eval4_static.jsonl"},
               "report": "agent_eval4_report.json"}
# 5단계: 질의 고르기를 고치기 전(4단계까지의 순차 에이전트 + 코드 Verifier)과 후(읽는 법을 덧붙인 프롬프트, 코드 보정,
# 풀어 쓴 표현과 한글 이름을 읽는 Verifier). 5는 코드를 고정한 뒤 쓴 새 질문 96개, 5-reg는 4단계 질문 71개(전은 저장된 실행).
_READING_SUITE = {
    "first": {"before_first": "before", "after_first": "after"},
    "conditions": ("before_first", "before", "after_first", "after"),
    "pairs": (("before", "after"), ("before_first", "after_first"), ("before_first", "before"), ("after_first", "after")),
    "effects": (("before_first", "before"), ("after_first", "after"))}
SUITES["5"] = {**_READING_SUITE, "questions": ROOT / "data" / "agent" / "questions_5.json",
               "runs": {"before": "agent_eval5_before.jsonl", "after": "agent_eval5_after.jsonl"},
               "groups": {"paraphrase": lambda e: e["kind"] in ("dir", "met", "mix"),
                          "korean": lambda e: e["kind"] == "ko", "control": lambda e: e["kind"] == "ctl"},
               "report": "agent_eval5_report.json"}
SUITES["5-reg"] = {**_READING_SUITE, "questions": ROOT / "data" / "agent" / "questions_4.json",
                   "runs": {"before": "agent_eval4_base.jsonl", "after": "agent_eval5reg_after.jsonl"},
                   "report": "agent_eval5reg_report.json"}
# 5b: 고친 뒤 도구 선택이 나빠진 두 경우에 코드 규칙을 넣고 쓴 새 질문 66개. 5b-reg는 4단계 질문 71개를 다시 실행(전은 저장된 실행).
SUITES["5b"] = {**_READING_SUITE, "questions": ROOT / "data" / "agent" / "questions_5b.json",
                "runs": {"before": "agent_eval5b_before.jsonl", "after": "agent_eval5b_after.jsonl"},
                "groups": {"higher": lambda e: e["kind"] == "higher", "control": lambda e: e["kind"] == "control",
                           "chain": lambda e: e["kind"].startswith("chain")},
                "report": "agent_eval5b_report.json"}
SUITES["5b-reg"] = {**SUITES["5-reg"], "runs": {"before": "agent_eval4_base.jsonl", "after": "agent_eval5breg_after.jsonl"},
                    "report": "agent_eval5breg_report.json"}
CONDITIONS = SUITES["3-2"]["conditions"]
RUN_FILES = SUITES["3-2"]["runs"]  # 3-2의 기본값(판단 모델 점검 등이 씀)


def load_questions(path: Path = QUESTIONS) -> list:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- 정답과 채점 ----------

def method_key(row: dict) -> str:
    return names.key(row["method"])


def gold(kb: kb_ask.KnowledgeBase, entry: dict):
    """{'keys': 정답 방법 키 집합, 'rows': 정답 행}. 설명 질문은 None."""
    if not entry["gold_kind"]:
        return None
    if entry.get("gold_steps"):  # 3-4: 여러 단계 질문
        return multistep.gold(kb, entry["gold_steps"])
    rows, _, _ = kb_ask.run(kb, entry["gold_plan"])
    rows = [r for r in rows if r.get("role") != REFERENCE]
    if entry["gold_kind"] == "top" and rows:
        metric = entry["gold_plan"]["metric"]
        rows = [r for r in rows if r.get(metric) is not None]
        best = max((kb_ask.score(r, metric) for r in rows), default=None)
        rows = [r for r in rows if kb_ask.score(r, metric) == best]
    return {"keys": {method_key(r) for r in rows}, "rows": rows}


def cited_keys(answer: str, given: list, pages: dict) -> set:
    """답의 근거 번호가 가리키는 행의 방법 키. 위키 번호(W1)는 그 논문이 낸 행의 방법으로 읽습니다."""
    keys = set()
    for i in kb_ask.cited_ids(verifier.model_body(answer)):
        if i.isdigit() and 1 <= int(i) <= len(given):
            if given[int(i) - 1].get("role") != REFERENCE:
                keys.add(method_key(given[int(i) - 1]))
        elif i in pages:
            keys |= {method_key(r) for r in given if r.get("paper") == pages[i] and r.get("role") != REFERENCE}
    return keys


def score(answered: set, want: set) -> dict:
    """정밀도, 재현율, F1, 정확히 같은가. 정답이 비어 있으면(KB에 없음) 아무것도 인용하지 않아야 맞습니다.
    아무것도 인용하지 못한 경우(답 못 냄 포함)는 정밀도 0으로 셉니다."""
    hit = len(answered & want)
    if not want:
        ok = float(not answered)
        return {"precision": ok, "recall": ok, "f1": ok, "exact": bool(ok)}
    return {"precision": hit / len(answered) if answered else 0.0, "recall": hit / len(want),
            "f1": 2 * hit / (len(answered) + len(want)), "exact": answered == want}


def plan_ok(kb: kb_ask.KnowledgeBase, plan: dict, want: dict) -> dict:
    """질의가 정답 질의와 같은가. tool_ok: 질의 이름, args_ok: 이름이 같고 방법, 데이터셋(비교는 지표, 방향도)이 같음."""
    if not plan:
        return {"tool_ok": False, "args_ok": False}
    tool_ok = plan["tool"] == want["tool"]
    same = lambda key: (kb.method(plan.get(key)) == kb.method(want.get(key))) if want.get(key) else True
    args = tool_ok and same("method") and same("other_method")
    if want["dataset"]:
        args = args and kb.dataset(plan.get("dataset")) == kb.dataset(want["dataset"])
    if want["tool"] in ("results", "higher_than", "best"):
        args = args and plan["metric"] == want["metric"] and plan["direction"] == want["direction"]
    return {"tool_ok": tool_ok, "args_ok": bool(args)}


FINAL_TOOL = {"top": "best", "list": "best", "higher_than": "higher_than"}


def steps_plan_ok(kb: kb_ask.KnowledgeBase, steps: list, plan: dict, chain) -> dict:
    """여러 단계 질문의 질의가 정답 단계와 같은가. 두 질의가 모두 맞아야 합니다(한 질의만 내는 조건은 섞인 질문에서 틀림).
    tool_ok: 첫 질의와 마지막 질의의 이름, args_ok: 이름이 같고 방법, 데이터셋, 지표, 방향(기준 방법)도 같음.
    교집합 질문은 질의 하나로, 관계 질의의 method와 other_method가 두 방법(순서 무관)이면 맞습니다."""
    if not plan:
        return {"tool_ok": False, "args_ok": False}
    first, last = steps[0], steps[-1]
    if "tool" in last:
        want = {kb.method(first["method"]), kb.method(last["method"])}
        got = {kb.method(plan.get("method")), kb.method(plan.get("other_method"))}
        tool_ok = plan["tool"] == first["tool"]
        return {"tool_ok": tool_ok, "args_ok": bool(tool_ok and got == want)}
    if not chain:
        return {"tool_ok": False, "args_ok": False}
    first_plan = chain["plan"]
    tool_ok = first_plan["tool"] == first["tool"] and plan["tool"] == FINAL_TOOL[last["op"]]
    args = (tool_ok and kb.method(first_plan.get("method")) == kb.method(first["method"])
            and kb.dataset(plan.get("dataset")) == kb.dataset(last["dataset"])
            and plan["metric"] == last["metric"] and plan["direction"] == last["direction"])
    if last["op"] == "higher_than":
        args = args and kb.method(plan.get("method")) == kb.method(last["method"])
    return {"tool_ok": tool_ok, "args_ok": bool(args)}


def audit(question: str, text: str, material: dict, notes: list) -> dict:
    """답 글만 보고 하는 점검(모든 조건에 같은 규칙). Verifier의 검사와 같은 규칙이라, Verifier 조건에서 낮아지는 것은
    예상된 결과입니다. 이 지표는 조건 사이의 비교보다 '검사가 놓친 것이 남았는가'를 보는 데 씁니다."""
    body = verifier.model_body(text)
    unknown = verifier.says_unknown(body)
    items = [l for l in body.split("\n") if re.match(r"\s*([*\-]|\d+\.)\s", l)]
    flags = {
        "hanja": bool(verifier.CJK.search(body) and not verifier.CJK.search(question)),
        "garbled": "�" in body or bool(verifier.REPEAT.search(body[:6000])),
        "unknown_id": any(i not in material for i in kb_ask.cited_ids(body)),
        "uncited": bool(items) and not unknown and any(not kb_ask.cited_ids(l) for l in items),
        "unsupported": bool(kb_ask.unsupported(body, material)),
        "number_outside": bool(verifier.numbers_outside(body, f"{verifier.material_text(material, notes)} {question}")),
    }
    flags["flagged"] = any(flags.values())
    return flags


# ---------- 실행 ----------

def usage_span(t0: float, u0: dict) -> dict:
    return {"seconds": round(time.perf_counter() - t0, 3), "llm_calls": llm.USAGE["calls"] - u0["calls"],
            "tokens": llm.USAGE["prompt"] + llm.USAGE["output"] - u0["prompt"] - u0["output"]}


class OracleRouter:
    """정답 의도로 보내는 Router(Router 오류를 떼어 내려는 대조 조건)."""

    def __init__(self, intents: dict):
        self.intents = intents

    def route(self, question: str, mode: str = "hybrid") -> router_mod.Decision:
        return router_mod.Decision(intent=self.intents[question], action="route", source="oracle",
                                   guess=self.intents[question])


def error_record(entry: dict, error: Exception, t0: float, u0: dict) -> dict:
    """질문 하나가 예외로 끝난 기록. 답을 내지 못한 것으로 셉니다."""
    return {"id": entry["id"], "status": "error", "answer": "", "attempts": 0, "drafts": [], "trace": [], "verdicts": [],
            "decision": None, "error": f"{type(error).__name__}: {error}"[:200], **usage_span(t0, u0)}


def slim(draft: dict) -> dict:
    """저장할 때 위키 본문이 든 material은 뺍니다(행과 위키 id에서 rebuild_material로 되살림)."""
    return {k: v for k, v in draft.items() if k != "material"}


def rebuild_material(given: list, pages: dict) -> dict:
    """답 쓰기에 준 자료(id -> 글)를 행과 위키 id에서 다시 만듭니다. kb_ask.answer_request와 같은 글입니다."""
    material = {str(n): json.dumps(r, ensure_ascii=False) for n, r in enumerate(given, 1)}
    for w, a in pages.items():
        body = page_body((WIKI / "papers" / f"{a}.md").read_text(encoding="utf-8"))[:kb_ask.WIKI_CHARS]
        material[w] = f"## [{w}] wiki page of {a}\n" + body
    return material


def run_kb_ask(kb: kb_ask.KnowledgeBase, entry: dict) -> dict:
    """기존 단일 단계 경로(kb_ask.ask와 같은 순서)."""
    t0, u0 = time.perf_counter(), dict(llm.USAGE)
    q = entry["question"]
    try:
        p = kb_ask.plan(kb, q)
        rows, papers, notes = kb_ask.run(kb, p)
        wiki = {a: page_body((WIKI / "papers" / f"{a}.md").read_text(encoding="utf-8"))[:kb_ask.WIKI_CHARS]
                for a in papers if (WIKI / "papers" / f"{a}.md").exists()}
        a = kb_ask.answer_request(q, p, rows, papers, list(notes), wiki)
        out = kb_ask.answer_with(q, p, rows, papers, notes, wiki)
    except (RuntimeError, ValueError, KeyError) as e:  # 생성 실패(반복 한도, 잘림, JSON 오류). 서버 연결 오류는 그대로 멈춤
        return error_record(entry, e, t0, u0)
    draft = {"answer": out["answer"], "plan": p, "given": a["given"], "pages": a["pages"], "notes": out["notes"],
             "citations": out["citations"]}
    return {"id": entry["id"], "status": "answered", "answer": out["answer"], "attempts": 0, "drafts": [draft],
            "trace": [], "decision": None, **usage_span(t0, u0)}


async def run_agent(agent: agents.Agent, entry: dict) -> dict:
    t0, u0 = time.perf_counter(), dict(llm.USAGE)
    try:
        out = await agent.ask(entry["question"])
    except (RuntimeError, ValueError, KeyError) as e:
        return error_record(entry, e, t0, u0)
    return {"id": entry["id"], "status": out["status"], "answer": out["answer"], "attempts": out.get("attempts", 0),
            "drafts": [slim(d) for d in out["drafts"]], "trace": out["trace"], "verdicts": out["verdicts"],
            "decision": {k: out["decision"].get(k) for k in ("intent", "action", "source", "guess", "steps")},
            "chain": out.get("chain"), "kept_items": out.get("kept_items"), "dropped_items": out.get("dropped_items"),
            "seconds": out["seconds"], "llm_calls": out["llm_calls"], "tokens": out["tokens"]}


def read_run(path: Path) -> dict:
    if not path.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())}


async def run_all(suite: str = "3-2", conditions=None, out_dir: Path = RUNS) -> None:
    """실행하고 질문마다 한 줄씩 저장합니다(이미 한 질문은 건너뜀)."""
    from .mcp_client import KBClient
    from .mcp_server import mcp
    cfg = SUITES[suite]
    conditions = conditions or tuple(cfg["runs"])
    entries = load_questions(cfg["questions"])
    kb = kb_ask.KnowledgeBase()
    out_dir.mkdir(parents=True, exist_ok=True)

    def append(path: Path, rec: dict) -> None:
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if "kb_ask" in conditions:
        path = out_dir / cfg["runs"]["kb_ask"]
        done = read_run(path)
        for e in entries:
            if e["id"] not in done:
                append(path, run_kb_ask(kb, e))
                print("kb_ask", e["id"], flush=True)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        oracle = OracleRouter({e["question"]: e.get("intent") or e["intents"][0] for e in entries})
        built = {"agent_verify": lambda: agents.Agent(client, datasets, agents.load_router(), "hybrid", verify=True),
                 "agent_judge": lambda: agents.Agent(client, datasets, agents.load_router(), "hybrid", verify=True, judge=True),
                 "agent_old": lambda: agents.Agent(client, datasets, agents.load_router(prompt="v1"), "hybrid", verify=True,
                                                   hints=False),
                 "agent_new": lambda: agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True,
                                                   hints=True),
                 "oracle_verify": lambda: agents.Agent(client, datasets, oracle, "hybrid", verify=True),
                 "agent_single": lambda: agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True,
                                                      hints=True),
                 "agent_chain": lambda: agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True,
                                                     hints=True, chain=True)}
        built["chain_old"] = built["before"] = built["agent_chain"]
        built["after"] = lambda: agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True,
                                              hints=True, chain=True, catalog=catalog)

        def with_lessons(mode):
            if not memory_mod.DEFAULT_DB.exists():
                raise SystemExit("저장소가 없습니다. 먼저 python -m paper_research_agent.memory seed")
            lessons = memory_mod.Lessons(memory_mod.Memory(memory_mod.DEFAULT_DB), mode, exclude_same=True)
            return lambda: agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True,
                                        chain=True, lessons=lessons)
        built["base"] = built["agent_chain"]
        built["memory"], built["static"] = with_lessons("retrieve"), with_lessons("static")
        for name in cfg["runs"]:
            if name == "kb_ask" or name not in conditions:
                continue
            path = out_dir / cfg["runs"][name]
            done = read_run(path)
            agents.LEGACY_CHAIN_HINTS = name == "chain_old"  # 고치기 전 동작은 이 조건만
            try:
                agent = built[name]()
                for e in entries:
                    if e["id"] not in done:
                        append(path, await run_agent(agent, e))
                        print(name, e["id"], flush=True)
            finally:
                agents.LEGACY_CHAIN_HINTS = False


# ---------- 채점과 집계 ----------

def first_draft_cost(trace: list) -> dict:
    """첫 답까지 쓴 비용(첫 verify 앞의 노드들). Verifier 없는 조건의 비용입니다."""
    used = []
    for t in trace:
        if t["node"] == "verify":
            break
        used.append(t)
    return {"seconds": round(sum(t["seconds"] for t in used), 3), "llm_calls": sum(t["llm_calls"] for t in used),
            "tokens": sum(t["prompt_tokens"] + t["output_tokens"] for t in used), "attempts": 0}


def judge(kb, entry: dict, want, draft, answer: str, status: str, chain=None) -> dict:
    """한 질문의 한 조건 결과를 채점합니다. draft가 없으면(되묻기, 거절) 답을 내지 못한 것입니다."""
    out = {"id": entry["id"], "status": status, "answered": status in ANSWERED}
    if draft:
        material = rebuild_material(draft["given"], draft["pages"])
        out["plan"] = draft["plan"]
        out.update(steps_plan_ok(kb, entry["gold_steps"], draft["plan"], chain) if entry.get("gold_steps")
                   else plan_ok(kb, draft["plan"], entry["gold_plan"]))
        out["audit"] = audit(entry["question"], answer, material, draft["notes"]) if answer else None
        keys = cited_keys(answer, draft["given"], draft["pages"])
    else:
        out.update({"tool_ok": False, "args_ok": False, "audit": None})
        keys = set()
    out["cited"] = sorted(keys)
    out["score"] = score(keys, want["keys"]) if want is not None else None
    return out


def cost(rec: dict) -> dict:
    return {"seconds": rec["seconds"], "llm_calls": rec["llm_calls"], "tokens": rec["tokens"], "attempts": rec.get("attempts", 0)}


def condition_rows(kb, entries: list, runs: dict, suite: str = "3-2") -> dict:
    """실행 기록(실행 이름 -> 질문 id -> 기록)에서 조건마다 질문별 채점 결과를 만듭니다."""
    cfg = SUITES[suite]
    golds = {e["id"]: gold(kb, e) for e in entries}
    table = {c: [] for c in cfg["conditions"]}
    for e in entries:
        w = golds[e["id"]]
        rec = runs.get("kb_ask", {}).get(e["id"])
        if rec:
            d = rec["drafts"][0] if rec["drafts"] else None
            table["kb_ask"].append({**judge(kb, e, w, d, rec["answer"], "answered" if d else rec["status"]), **cost(rec)})
        for name in cfg["runs"]:
            if name == "kb_ask":
                continue
            rec = runs[name].get(e["id"])
            if not rec:
                continue
            d0, d1 = (rec["drafts"][0], rec["drafts"][-1]) if rec["drafts"] else (None, None)
            table[name].append({**judge(kb, e, w, d1, rec["answer"], rec["status"], rec.get("chain")), **cost(rec),
                                "reclassified": any(t["node"] == "reclassify" for t in rec["trace"])})
            for first, source in cfg["first"].items():
                if source != name:
                    continue
                # Verifier 없는 조건은 첫 답입니다. 되묻기와 거절은 Verifier 앞에서 끝나 두 조건이 같습니다.
                status0 = ("error" if d0.get("error") else "answered") if d0 else rec["status"]
                table[first].append({**judge(kb, e, w, d0, d0["answer"] if d0 else rec["answer"], status0, rec.get("chain")),
                                     **(first_draft_cost(rec["trace"]) if d0 else cost(rec)), "reclassified": False})
    return table


def bootstrap(values: list, rounds: int = 10000, seed: int = 0) -> tuple:
    """평균의 질문 단위 부트스트랩 95% 구간."""
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def mean(values: list) -> float:
    return sum(values) / len(values) if values else float("nan")


def summarize(rows: list) -> dict:
    graded = [r for r in rows if r["score"] is not None]
    f1 = [r["score"]["f1"] for r in graded]
    exact = [float(r["score"]["exact"]) for r in graded]
    audited = [r["audit"] for r in rows if r["audit"] is not None]
    kinds = ("hanja", "garbled", "unknown_id", "uncited", "unsupported", "number_outside")
    return {
        "n": len(rows), "n_gold": len(graded),
        "f1": mean(f1), "f1_ci": bootstrap(f1), "exact": mean(exact), "exact_ci": bootstrap(exact),
        "precision": mean([r["score"]["precision"] for r in graded]), "recall": mean([r["score"]["recall"] for r in graded]),
        "answered": mean([float(r["answered"]) for r in rows]),
        "tool_ok": mean([float(r["tool_ok"]) for r in rows]), "args_ok": mean([float(r["args_ok"]) for r in rows]),
        "n_audited": len(audited), "flagged": sum(a["flagged"] for a in audited),
        "flag_kinds": {k: sum(a[k] for a in audited) for k in kinds},
        "seconds": mean([r["seconds"] for r in rows]), "llm_calls": mean([r["llm_calls"] for r in rows]),
        "tokens": mean([r["tokens"] for r in rows]), "attempts": mean([r["attempts"] for r in rows]),
    }


def paired(a_rows: list, b_rows: list, key) -> dict:
    """b - a의 질문 단위 짝지은 차이와 95% 구간(a, b는 같은 질문 순서). 정답이 있는 질문만."""
    diffs = [key(b) - key(a) for a, b in zip(a_rows, b_rows) if a["score"] is not None]
    return {"diff": mean(diffs), "ci": bootstrap(diffs), "n": len(diffs)}


def verifier_effect(first: list, final: list) -> dict:
    """Verifier가 첫 답을 어떻게 바꿨나. 정답이 있는 질문에서 첫 답과 최종 답의 F1을 견줍니다."""
    pairs = [(a, b) for a, b in zip(first, final) if a["score"] is not None]
    retried = [(a, b) for a, b in zip(first, final) if b["attempts"] > 0]
    return {
        "retried": len(retried), "n": len(final),
        "statuses": {s: sum(b["status"] == s for b in final) for s in ("answered", "partial", "unknown", "ask_back", "rejected", "error")},
        "false_rejection": sum(a["score"]["exact"] for a, b in pairs if b["attempts"] > 0),  # 첫 답이 정확했는데 재시도함
        "fixed": sum(b["score"]["f1"] > a["score"]["f1"] for a, b in pairs),
        "worse": sum(b["score"]["f1"] < a["score"]["f1"] for a, b in pairs),
        "unchanged": sum(b["score"]["f1"] == a["score"]["f1"] for a, b in pairs),
        "wrong_first": sum(not a["score"]["exact"] for a, b in pairs),  # 첫 답이 틀렸던 질문(정답이 있는 것)
        "wrong_first_retried": sum(not a["score"]["exact"] and b["attempts"] > 0 for a, b in pairs),
        "flagged_first": sum(bool(a["audit"] and a["audit"]["flagged"]) for a in first),
        "flagged_final": sum(bool(b["audit"] and b["audit"]["flagged"]) for b in final),
    }


def routing(entries: list, run: dict) -> dict:
    """Router가 정답 의도로 보냈는지. 되묻기와 거절은 그 의도로 보내지 못한 것입니다."""
    rows = []
    for e in entries:
        rec = run.get(e["id"])
        if rec and rec["decision"]:
            steps = e.get("intents") or [e["intent"]]
            rows.append({"id": e["id"], "want": steps[0], "got": rec["decision"]["intent"], "action": rec["decision"]["action"],
                         "want_steps": steps, "got_steps": rec["decision"].get("steps")})
    out = {"correct": sum(r["want"] == r["got"] for r in rows), "n": len(rows),
           "wrong": [r for r in rows if r["want"] != r["got"]]}
    if any(r["got_steps"] for r in rows):  # 조회 순서를 판정한 실행(chain)
        out["steps_correct"] = sum(r["got_steps"] == r["want_steps"] for r in rows)
        out["steps_wrong"] = [r for r in rows if r["got_steps"] != r["want_steps"]]
    return out


def judge_effect(runs: dict, first: list, final: list, run_name: str) -> dict:
    """판단 모델이 한 일. 판단 호출 수, 판단이 낸 실패 종류, 재분류, 첫 답이 정확했는데 판단 때문에 재시도한 질문."""
    kinds = Counter()
    calls = 0
    first_exact_flagged = 0
    for a, b in zip(first, final):
        rec = runs[run_name].get(a["id"])
        if not rec:
            continue
        for v in rec["verdicts"]:
            calls += bool(v.get("judge") and "error" not in v["judge"])
            kinds.update(f["kind"] for f in v["failures"] if f["kind"].startswith("judge_"))
        v0 = rec["verdicts"][0] if rec["verdicts"] else None
        if v0 and a["score"] and a["score"]["exact"] and any(f["kind"].startswith("judge_") for f in v0["failures"]):
            first_exact_flagged += 1
    # 점수가 없는 설명 질문까지 포함해, 코드 Verifier만 쓸 때 답을 냈는데 판단 모델을 더하자 답이 깎인 질문
    base = runs["agent_verify"]
    downgraded = sorted(i for i, r in runs[run_name].items()
                        if i in base and base[i]["status"] == "answered" and r["status"] != "answered")
    return {"judge_calls": calls, "judge_failures": dict(kinds), "reclassified": sum(b.get("reclassified", False) for b in final),
            "first_exact_but_judge_flagged": first_exact_flagged, "downgraded": downgraded}


def first_verdict(rec: dict) -> Optional[list]:
    """첫 답에 대한 Verifier의 실패들. 되묻기와 거절처럼 Verifier에 가지 않은 질문은 None."""
    return rec["verdicts"][0]["failures"] if rec and rec.get("verdicts") else None


def lesson_use(rec: dict) -> dict:
    """이 질문에서 교훈이 붙었는가(질의 선택/답 쓰기). trace의 memory 항목으로 압니다."""
    plan = any(any(u.startswith("row:") or u.startswith("rule:") for u in t.get("memory", []))
               for t in rec["trace"] if t["node"] in ("plan", "lookup"))
    write = any(t.get("memory") for t in rec["trace"] if t["node"] == "write")
    return {"plan": plan, "write": write}


def memory_effect(entries: list, runs: dict, spec: dict, groups: dict) -> dict:
    """첫 답에서 Verifier가 실패를 낸 질문의 비율을 조건마다, 질문 묶음마다 셉니다. 기준(base)은 같은 질문의 교훈 없는 실행입니다.
    짝지은 차이는 (조건 - base)이고 질문 단위 부트스트랩 구간을 붙입니다. helped는 base에서 실패했고 조건에서 통과한 질문,
    hurt는 반대(기억이 해가 된 경우)입니다."""
    base = runs[spec["base"]]
    ids = [e["id"] for e in entries if first_verdict(base.get(e["id"])) is not None
           and all(first_verdict(runs[n].get(e["id"])) is not None for n in spec["others"])]
    sets = {"all": set(ids), **{g: {e["id"] for e in entries if m(e)} & set(ids) for g, m in groups.items()}}
    out = {"conditions": {}, "paired": {}}
    for name in (spec["base"], *spec["others"]):
        out["conditions"][name] = {}
        for g, members in sets.items():
            recs = [runs[name][i] for i in ids if i in members]
            fails = [first_verdict(r) for r in recs]
            kinds = Counter(k for f in fails for k in {x["kind"] for x in f})
            use = [lesson_use(r) for r in recs]
            out["conditions"][name][g] = {
                "n": len(recs), "failed": sum(bool(f) for f in fails),
                "plan_failed": sum(any(x["fix"] == "replan" for x in f) for f in fails),
                "write_failed": sum(any(x["fix"] == "rewrite" for x in f) for f in fails),
                "kinds": dict(kinds.most_common()), "lessons_plan": sum(u["plan"] for u in use),
                "lessons_write": sum(u["write"] for u in use)}
    for name in spec["others"]:
        out["paired"][name] = {}
        for g, members in sets.items():
            qs = [i for i in ids if i in members]
            fb = [first_verdict(base[i]) for i in qs]
            fc = [first_verdict(runs[name][i]) for i in qs]
            if not qs:
                out["paired"][name][g] = {"n": 0}
                continue
            d_any = [float(bool(c)) - float(bool(b)) for b, c in zip(fb, fc)]
            d_plan = [float(any(x["fix"] == "replan" for x in c)) - float(any(x["fix"] == "replan" for x in b)) for b, c in zip(fb, fc)]
            out["paired"][name][g] = {
                "n": len(qs), "diff_failed": mean(d_any), "ci_failed": bootstrap(d_any),
                "diff_plan_failed": mean(d_plan), "ci_plan_failed": bootstrap(d_plan),
                "helped": sum(bool(b) and not c for b, c in zip(fb, fc)), "hurt": sum((not b) and bool(c) for b, c in zip(fb, fc))}
    return out


def evaluate(suite: str = "3-2", out_dir: Path = RUNS) -> dict:
    cfg = SUITES[suite]
    entries = load_questions(cfg["questions"])
    kb = kb_ask.KnowledgeBase()
    runs = {name: read_run(out_dir / file) for name, file in cfg["runs"].items()}
    table = condition_rows(kb, entries, runs, suite)
    summary = {c: summarize(rows) for c, rows in table.items() if rows}
    key = lambda r: r["score"]["f1"]
    comparisons = {f"{b} - {a}": paired(table[a], table[b], key) for a, b in cfg["pairs"] if table[a] and table[b]}
    effects = {f"{first} -> {final}": verifier_effect(table[first], table[final]) for first, final in cfg["effects"]
               if table[first] and table[final]}
    result = {"suite": suite, "summary": summary, "comparisons": comparisons, "verifier": effects,
              "routing": {name: routing(entries, runs[name]) for name in cfg["runs"] if name != "kb_ask" and runs[name]},
              "rows": table}
    if cfg.get("groups"):  # 질문 묶음(섞인 질문, 한 단계 대조)마다 따로 집계
        result["groups"] = {}
        for gname, member in cfg["groups"].items():
            ids = {e["id"] for e in entries if member(e)}
            part = {c: [r for r in rows if r["id"] in ids] for c, rows in table.items()}
            result["groups"][gname] = {
                "n": len(ids), "summary": {c: summarize(rows) for c, rows in part.items() if rows},
                "comparisons": {f"{b} - {a}": paired(part[a], part[b], key) for a, b in cfg["pairs"] if part[a] and part[b]
                                and any(r["score"] is not None for r in part[a])}}
    if cfg.get("memory") and all(runs.get(n) for n in (cfg["memory"]["base"], *cfg["memory"]["others"])):
        result["memory"] = memory_effect(entries, runs, cfg["memory"], cfg.get("groups", {}))
        result["memory_rows"] = (memory_mod.Memory(memory_mod.DEFAULT_DB).count() if memory_mod.DEFAULT_DB.exists() else None)
    if "agent_judge" in runs and runs["agent_judge"]:
        result["judge"] = judge_effect(runs, table["agent"], table["agent_judge"], "agent_judge")
        a = {r["id"]: r["drafts"][0]["answer"] if r["drafts"] else None for r in runs["agent_verify"].values()}
        b = {r["id"]: r["drafts"][0]["answer"] if r["drafts"] else None for r in runs["agent_judge"].values()}
        result["first_drafts_differ"] = sum(a.get(i) != b.get(i) for i in a if i in b)
    return result


NAMES_KO = {"kb_ask": "기존 단일 단계 kb_ask", "agent": "에이전트(Verifier 없음)", "agent_verify": "에이전트 + 코드 Verifier",
            "oracle": "정답 의도로 보낸 에이전트", "oracle_verify": "정답 의도 + 코드 Verifier",
            "agent_judge": "에이전트 + 코드 Verifier + 판단 모델/재분류",
            "agent_old": "이전 에이전트(3-3b까지: Router v1, 질의 안내 없음) + 코드 Verifier",
            "agent_new": "고친 에이전트(Router v2, 두 방법 비교 규칙, 질의 안내) + 코드 Verifier",
            "single_first": "한 질의 에이전트(Verifier 없음)", "agent_single": "한 질의 에이전트 + 코드 Verifier",
            "chain_first": "순차 에이전트(Verifier 없음)", "agent_chain": "순차 에이전트 + 코드 Verifier",
            "chain_old": "순차 에이전트 고치기 전 + 코드 Verifier",
            "base_first": "교훈 없음(Verifier 없음)", "base": "교훈 없음 + 코드 Verifier",
            "memory_first": "검색한 교훈(Verifier 없음)", "memory": "검색한 교훈 + 코드 Verifier",
            "static_first": "정적 규칙(Verifier 없음)", "static": "정적 규칙 + 코드 Verifier",
            "before_first": "고치기 전(Verifier 없음)", "before": "고치기 전 + 코드 Verifier",
            "after_first": "고친 뒤(Verifier 없음)", "after": "고친 뒤 + 코드 Verifier"}


def memory_report(m: dict, rows) -> str:
    """첫 답에서 Verifier가 실패를 낸 질문의 비율(교훈이 일으키는 변화의 주 지표)."""
    lines = [f"피드백 메모리(저장소 {rows}줄). 첫 답에서 코드 Verifier가 실패를 낸 질문(모든 조건이 같은 질문으로 셈):"]
    for g in next(iter(m["conditions"].values())):
        lines += ["", f"묶음 {g}:", "",
                  "| 조건 | 질문 | 실패한 질문 | 질의 선택 실패 | 답 쓰기 실패 | 교훈이 붙은 질문(질의/답) | 종류별 |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, by in m["conditions"].items():
            x = by[g]
            kinds = ", ".join(f"{k} {v}" for k, v in x["kinds"].items()) or "없음"
            lines.append(f'| {NAMES_KO[name]} | {x["n"]} | {x["failed"]} | {x["plan_failed"]} | {x["write_failed"]} | '
                         f'{x["lessons_plan"]}/{x["lessons_write"]} | {kinds} |')
        lines += ["", "| 비교(조건 - 교훈 없음) | 실패한 질문 비율 차이 [95% 구간] | 질의 선택 실패 비율 차이 | 실패가 사라진 질문 / 새로 생긴 질문 |",
                  "| --- | --- | --- | --- |"]
        for name, by in m["paired"].items():
            x = by[g]
            if not x["n"]:
                continue
            lines.append(f'| {NAMES_KO[name]} | {x["diff_failed"]:+.2f} [{x["ci_failed"][0]:+.2f}, {x["ci_failed"][1]:+.2f}] | '
                         f'{x["diff_plan_failed"]:+.2f} [{x["ci_plan_failed"][0]:+.2f}, {x["ci_plan_failed"][1]:+.2f}] | '
                         f'{x["helped"]} / {x["hurt"]} |')
    return "\n".join(lines)


def report(result: dict) -> str:
    f = lambda x: f"{x:.2f}"
    ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"
    s = result["summary"]
    first = next(iter(s.values()))
    lines = ["정답이 있는 질문(관계, 비교) 기준:", "",
             "| 조건 | F1 [95% 구간] | 정확히 맞음 [95% 구간] | 정밀도 | 재현율 | 답을 냄 | 질의 정확(이름/인자) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in SUITES[result["suite"]]["conditions"]:
        if c in s:
            x = s[c]
            lines.append(f'| {NAMES_KO[c]} | {f(x["f1"])} {ci(x["f1_ci"])} | {f(x["exact"])} {ci(x["exact_ci"])} | '
                         f'{f(x["precision"])} | {f(x["recall"])} | {x["answered"]:.2f} | {x["tool_ok"]:.2f} / {x["args_ok"]:.2f} |')
    lines += ["", f'질문 {first["n"]}개 중 정답이 있는 것 {first["n_gold"]}개. 답을 냄과 질의 정확은 전체 질문 기준입니다.', "",
              "짝지은 차이(앞 조건에서 뒤 조건을 뺌, F1, 정답이 있는 질문):", "",
              "| 비교 | 차이 [95% 구간] |", "| --- | --- |"]
    for name, c in result["comparisons"].items():
        lines.append(f'| {name} | {c["diff"]:+.2f} [{c["ci"][0]:+.2f}, {c["ci"][1]:+.2f}] |')
    lines += ["", "코드 점검(답 글만 보고, 모든 조건에 같은 규칙)과 비용(질문당 평균):", "",
              "| 조건 | 점검에 걸린 답 | 종류별 | 지연(초) | LLM 호출 | 토큰 | 재시도 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in SUITES[result["suite"]]["conditions"]:
        if c in s:
            x = s[c]
            kinds = ", ".join(f"{k} {v}" for k, v in x["flag_kinds"].items() if v) or "없음"
            lines.append(f'| {NAMES_KO[c]} | {x["flagged"]}/{x["n_audited"]} | {kinds} | {x["seconds"]:.1f} | '
                         f'{x["llm_calls"]:.1f} | {x["tokens"]:.0f} | {x["attempts"]:.2f} |')
    if result["verifier"]:
        lines += ["", "Verifier가 첫 답을 바꾼 결과:", "",
                  "| 첫 답 -> 최종 | 재시도한 질문 | 첫 답이 틀렸던 질문 중 재시도 | 첫 답이 정확했는데 재시도 | F1 오름 / 내림 / 그대로 | 최종 상태 | 점검 걸린 답(첫 답 -> 최종) |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, v in result["verifier"].items():
            st = ", ".join(f"{k} {n}" for k, n in v["statuses"].items() if n)
            lines.append(f'| {name} | {v["retried"]}/{v["n"]} | {v["wrong_first_retried"]}/{v["wrong_first"]} | {v["false_rejection"]} | '
                         f'{v["fixed"]} / {v["worse"]} / {v["unchanged"]} | '
                         f'{st} | {v["flagged_first"]} -> {v["flagged_final"]} |')
    if "judge" in result:
        j = result["judge"]
        lines += ["", f'판단 모델: 호출 {j["judge_calls"]}회, 낸 실패 {j["judge_failures"] or "없음"}, 재분류 {j["reclassified"]}개, '
                      f'첫 답이 정확했는데 판단 때문에 재시도한 질문 {j["first_exact_but_judge_flagged"]}개. '
                      f'코드 Verifier만 쓸 때는 답을 냈는데 판단 모델을 더하자 answered가 아니게 된 질문 {len(j["downgraded"])}개({", ".join(j["downgraded"]) or "없음"}). '
                      f'(두 실행의 첫 답이 다른 질문 {result["first_drafts_differ"]}개)']
    for gname, g in result.get("groups", {}).items():
        lines += ["", f'묶음 {gname}({g["n"]}개): F1 [95% 구간] / 정확히 맞음 / 질의 정확(이름/인자)', "",
                  "| 조건 | F1 [95% 구간] | 정확히 맞음 | 질의 정확 |", "| --- | --- | --- | --- |"]
        for c in SUITES[result["suite"]]["conditions"]:
            if c in g["summary"]:
                x = g["summary"][c]
                lines.append(f'| {NAMES_KO[c]} | {f(x["f1"])} {ci(x["f1_ci"])} | {f(x["exact"])} | '
                             f'{x["tool_ok"]:.2f} / {x["args_ok"]:.2f} |')
        lines += ["", "짝지은 차이:", "", "| 비교 | 차이 [95% 구간] |", "| --- | --- |"]
        for name, c in g["comparisons"].items():
            lines.append(f'| {name} | {c["diff"]:+.2f} [{c["ci"][0]:+.2f}, {c["ci"][1]:+.2f}] |')
    if "memory" in result:
        lines += ["", memory_report(result["memory"], result.get("memory_rows"))]
    for name, r in result["routing"].items():
        lines += ["", f'Router({name}): 정답 의도로 보낸 것 {r["correct"]}/{r["n"]}. 틀린 것: ' +
                  (", ".join(f'{w["id"]}({w["want"]}->{w["got"]})' for w in r["wrong"]) or "없음")]
        if "steps_correct" in r:
            lines += [f'조회 순서가 정답과 같은 것 {r["steps_correct"]}/{r["n"]}. 다른 것: ' +
                      (", ".join(f'{w["id"]}({w["want_steps"]}->{w["got_steps"]})' for w in r["steps_wrong"]) or "없음")]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    which = sys.argv[1] if len(sys.argv) > 1 else "report"
    suite = sys.argv[2] if len(sys.argv) > 2 else "3-2"
    if which == "run":
        asyncio.run(run_all(suite))
    else:
        result = evaluate(suite)
        (RUNS / SUITES[suite]["report"]).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=list), encoding="utf-8")
        print(report(result))


if __name__ == "__main__":
    main()

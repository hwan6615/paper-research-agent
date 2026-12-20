"""의도별 에이전트와 Verifier를 잇는 LangGraph 그래프.

질문 -> route -> (되묻기 | 거절 | 의도별 에이전트 -> verify -> (통과 | 재시도 | 포기)).

- 에이전트는 의도마다 하위 그래프(plan -> query -> write)입니다. 쓸 수 있는 질의가 의도마다 달라서(INTENT_TOOLS)
  작은 모델이 고를 것이 2~4개로 줄고, Verifier의 검사 기준도 의도별로 갈립니다.
- 답 쓰기 프롬프트(ANSWER_SYSTEM)는 기존 kb_ask와 같습니다. 근거 번호는 코드가 붙입니다.
- 재시도는 두 가지입니다. 질의가 질문과 어긋나면(replan) 질의부터, 답만 문제면(rewrite) 같은 질의 결과로 답을 다시 씁니다.
  합쳐 MAX_RETRIES번까지. 그래도 실패하면 확인된 항목만 남기고 모른다고 답합니다(status partial/unknown).
- 도구 호출은 MCP 클라이언트(KBClient)를 거칩니다. 한 질문에 도구는 한 번 부릅니다(여러 번 부르는 흐름은 섞인 질문과 함께).
- 되묻기는 지금은 되묻는 문장을 답으로 돌려줍니다(status ask_back). LangGraph의 interrupt는 화면 단계에서 붙입니다.
"""
import json
import operator
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from . import kb_ask, llm, router as router_mod, verifier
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
    final: dict
    trace: Annotated[list, operator.add]


AGENT_FIELDS = ("plan", "plan_feedback", "write_feedback", "rows", "papers", "notes", "wiki", "given", "pages",
                "material", "answer", "error", "citations")


def span(name: str, started: float, usage: dict, **info) -> dict:
    """한 노드가 쓴 시간과 모델 호출, 토큰."""
    return {"node": name, "seconds": round(time.perf_counter() - started, 3),
            "llm_calls": llm.USAGE["calls"] - usage["calls"],
            "prompt_tokens": llm.USAGE["prompt"] - usage["prompt"],
            "output_tokens": llm.USAGE["output"] - usage["output"], **info}


def build_agent(intent: str, client: KBClient, datasets: dict):
    """의도 하나의 하위 그래프: plan -> query -> write. 다시 불렸을 때 plan_feedback이 있으면 plan부터, 없으면 write부터."""
    holder = SimpleNamespace(kb={"datasets": datasets})
    tools = {name: kb_ask.TOOLS[name] for name in INTENT_TOOLS[intent]}

    async def plan(s: AgentState) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        p = kb_ask.plan(holder, s["question"], tools=tools, feedback=s.get("plan_feedback", ""))
        return {"plan": p, "plan_feedback": "", "trace": s.get("trace", []) + [span("plan", t0, u0, tool=p["tool"])]}

    async def query(s: AgentState) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        rows, papers, notes = await client.run_plan(s["plan"])
        wiki = await client.wiki(papers)
        return {"rows": rows, "papers": papers, "notes": notes, "wiki": wiki,
                "trace": s["trace"] + [span("query", t0, u0, rows=len(rows), papers=len(papers))]}

    async def write(s: AgentState) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        a = kb_ask.answer_request(s["question"], s["plan"], s["rows"], s["papers"], list(s["notes"]), s["wiki"])
        request = a["request"]
        if s.get("write_feedback"):
            before = f"# Your previous answer\n{verifier.model_body(s['answer'])}\n\n" if s.get("answer") else ""
            request += (f"\n\n{before}# Check result\n{s['write_feedback']}\nWrite the answer again so that these "
                        "problems are fixed. Use only the given rows and wiki pages.")
        result = {"given": a["given"], "pages": a["pages"], "material": a["material"], "write_feedback": ""}
        try:
            answer, check = kb_ask.compose(kb_ask.ANSWER_SYSTEM, request, a["given"], a["pages"], a["material"])
            result.update(answer=kb_ask.with_reference(answer, s["rows"], s["plan"]["metric"]), citations=check, error="")
        except (RuntimeError, ValueError, KeyError) as e:  # 생성 실패(반복 한도, 잘림, JSON 오류)는 Verifier가 실패로 다룹니다
            result.update(answer="", citations={}, error=f"{type(e).__name__}: {e}"[:200])
        result["trace"] = s["trace"] + [span("write", t0, u0, rewrite=bool(s.get("write_feedback")), error=result["error"])]
        return result

    def entry(s: AgentState) -> str:
        return "plan" if (not s.get("plan") or s.get("plan_feedback")) else "write"

    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("query", query)
    g.add_node("write", write)
    g.add_conditional_edges(START, entry, {"plan": "plan", "write": "write"})
    g.add_edge("plan", "query")
    g.add_edge("query", "write")
    g.add_edge("write", END)
    return g.compile()


class Agent:
    """질문 하나를 그래프로 처리합니다. verify=False이면 Verifier 없이 첫 답을 그대로 냅니다(비교 조건)."""

    def __init__(self, client: KBClient, datasets: dict, router: Optional[router_mod.Router], mode: str = "hybrid",
                 verify: bool = True, max_retries: int = MAX_RETRIES):
        self.client, self.datasets, self.router, self.mode = client, datasets, router, mode
        self.verify, self.max_retries = verify, max_retries
        self.agents = {i: build_agent(i, client, datasets) for i in INTENT_TOOLS}
        self.graph = self._build()

    # ---------- 노드 ----------
    async def route(self, s: State) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        d = self.router.route(s["question"], self.mode)
        return {"decision": d.as_dict(), "intent": d.intent,
                "trace": [span("route", t0, u0, intent=d.intent, action=d.action, source=d.source)]}

    async def ask_back(self, s: State) -> dict:
        return {"final": {"status": "ask_back", "answer": s["decision"]["message"], "intent": s["intent"]}}

    async def reject(self, s: State) -> dict:
        return {"final": {"status": "rejected", "answer": s["decision"]["message"], "intent": s["intent"]}}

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

    async def verify_node(self, s: State) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        if s.get("error"):  # 답을 쓰지 못함. Verifier 없는 조건에서도 답이 없는 것으로 남습니다
            verdict = verifier.Verdict([verifier.Failure("generation_error", "The previous attempt failed to produce an "
                                                         "answer. Write a short answer with the facts and their ids.")]
                                       if self.verify else [])
        else:
            verdict = (verifier.check(s["intent"], s["question"], s["plan"], s["given"], s["notes"], s["answer"],
                                      s["citations"], s["material"], self.datasets) if self.verify else verifier.Verdict())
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

    async def finish(self, s: State) -> dict:
        return {"final": {"status": "answered", "answer": s["answer"], "intent": s["intent"],
                          "attempts": s.get("attempts", 0)}}

    async def give_up(self, s: State) -> dict:
        t0, u0 = time.perf_counter(), dict(llm.USAGE)
        text, (kept, dropped) = verifier.salvage(s["answer"], s["question"], s["rows"], s["notes"], s["plan"]["metric"],
                                                 s["given"], s["pages"], s["material"])
        status = "partial" if kept else "unknown"
        return {"final": {"status": status, "answer": text, "intent": s["intent"], "attempts": s.get("attempts", 0),
                          "kept_items": kept, "dropped_items": dropped},
                "trace": [span("give_up", t0, u0, kept=kept, dropped=dropped)]}

    # ---------- 그래프 ----------
    def _build(self):
        g = StateGraph(State)
        for name, fn in (("route", self.route), ("ask_back", self.ask_back), ("reject", self.reject),
                         ("verify", self.verify_node), ("retry", self.retry), ("finish", self.finish),
                         ("give_up", self.give_up)):
            g.add_node(name, fn)
        for intent in INTENT_TOOLS:
            g.add_node(f"agent_{intent}", self.agent_node(intent))
            g.add_edge(f"agent_{intent}", "verify")
        agent_nodes = {f"agent_{i}": f"agent_{i}" for i in INTENT_TOOLS}

        def after_route(s: State) -> str:
            action = s["decision"]["action"]
            return {"ask_back": "ask_back", "reject": "reject"}.get(action, f"agent_{s['intent']}")

        def after_verify(s: State) -> str:
            if s["verdicts"][-1]["passed"]:
                return "finish"
            return "retry" if s.get("attempts", 0) < self.max_retries else "give_up"

        g.add_edge(START, "route")
        g.add_conditional_edges("route", after_route, {"ask_back": "ask_back", "reject": "reject", **agent_nodes})
        g.add_conditional_edges("verify", after_verify, {"finish": "finish", "retry": "retry", "give_up": "give_up"})
        g.add_conditional_edges("retry", lambda s: f"agent_{s['intent']}", agent_nodes)
        for end in ("ask_back", "reject", "finish", "give_up"):
            g.add_edge(end, END)
        return g.compile()

    async def ask(self, question: str) -> dict:
        began = time.perf_counter()
        out = await self.graph.ainvoke({"question": question, "attempts": 0})
        trace = out["trace"]
        return {"question": question, **out["final"], "decision": out["decision"], "plan": out.get("plan"),
                "citations": out.get("citations"), "verdicts": out.get("verdicts", []),
                "drafts": out.get("drafts", []), "trace": trace,
                "seconds": round(time.perf_counter() - began, 3),
                "llm_calls": sum(t["llm_calls"] for t in trace),
                "tokens": sum(t["prompt_tokens"] + t["output_tokens"] for t in trace)}


def load_router(mode: str = "hybrid", path: Path = RUNS / "router_dev.json") -> router_mod.Router:
    """2단계에서 dev로 정한 설정(k, 임계값)으로 Router를 만듭니다. 예시 임베딩에 bge-m3가 필요합니다."""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    s = cfg["settings"][mode]
    return router_mod.build_router(s["min_score"], s["min_margin"], k=cfg["k"])


async def open_agent(client: KBClient, mode: str = "hybrid", verify: bool = True, router: Optional[router_mod.Router] = None,
                     max_retries: int = MAX_RETRIES) -> Agent:
    return Agent(client, await client.datasets(), router or load_router(mode), mode, verify, max_retries)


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
    args = parser.parse_args()

    async def go():
        async with KBClient(mcp) as client:
            agent = await open_agent(client, args.mode, verify=not args.no_verify)
            out = await agent.ask(args.question)
        print(f'status {out["status"]}  intent {out["intent"]}  attempts {out.get("attempts", 0)}  '
              f'{out["seconds"]}s  llm {out["llm_calls"]}')
        for t in out["trace"]:
            print("  ", json.dumps(t, ensure_ascii=False))
        print("\n" + out["answer"])
    asyncio.run(go())


if __name__ == "__main__":
    main()

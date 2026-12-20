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
from pathlib import Path

from . import agents, kb_ask, llm, names, router as router_mod, verifier
from .kbdefs import ROOT, RUNS, WIKI, page_body

QUESTIONS = ROOT / "data" / "agent" / "questions.json"
REFERENCE = "the asked method (reference)"
CONDITIONS = ("kb_ask", "agent", "agent_verify", "oracle", "oracle_verify")
RUN_FILES = {"kb_ask": "agent_eval_kb_ask.jsonl", "agent_verify": "agent_eval_agent_verify.jsonl",
             "oracle_verify": "agent_eval_oracle_verify.jsonl"}  # agent와 oracle은 위 실행의 첫 답에서 얻음
ANSWERED = ("answered", "partial", "unknown")


def load_questions(path: Path = QUESTIONS) -> list:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- 정답과 채점 ----------

def method_key(row: dict) -> str:
    return names.key(row["method"])


def gold(kb: kb_ask.KnowledgeBase, entry: dict):
    """{'keys': 정답 방법 키 집합, 'rows': 정답 행}. 설명 질문은 None."""
    if not entry["gold_kind"]:
        return None
    rows, _, _ = kb_ask.run(kb, entry["gold_plan"])
    rows = [r for r in rows if r.get("role") != REFERENCE]
    if entry["gold_kind"] == "top" and rows:
        metric = entry["gold_plan"]["metric"]
        best = max(r[metric] for r in rows if r.get(metric) is not None)
        rows = [r for r in rows if r.get(metric) == best]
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
            "decision": {k: out["decision"][k] for k in ("intent", "action", "source", "guess")},
            "kept_items": out.get("kept_items"), "dropped_items": out.get("dropped_items"),
            "seconds": out["seconds"], "llm_calls": out["llm_calls"], "tokens": out["tokens"]}


def read_run(path: Path) -> dict:
    if not path.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())}


async def run_all(conditions=("kb_ask", "agent_verify", "oracle_verify"), out_dir: Path = RUNS) -> None:
    """실행하고 질문마다 한 줄씩 저장합니다(이미 한 질문은 건너뜀)."""
    from .mcp_client import KBClient
    from .mcp_server import mcp
    entries = load_questions()
    kb = kb_ask.KnowledgeBase()
    out_dir.mkdir(parents=True, exist_ok=True)

    def append(path: Path, rec: dict) -> None:
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if "kb_ask" in conditions:
        path = out_dir / RUN_FILES["kb_ask"]
        done = read_run(path)
        for e in entries:
            if e["id"] not in done:
                append(path, run_kb_ask(kb, e))
                print("kb_ask", e["id"], flush=True)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        built = {"agent_verify": lambda: agents.Agent(client, datasets, agents.load_router(), "hybrid", verify=True),
                 "oracle_verify": lambda: agents.Agent(client, datasets, OracleRouter({e["question"]: e["intent"] for e in entries}),
                                                       "hybrid", verify=True)}
        for name in ("agent_verify", "oracle_verify"):
            if name not in conditions:
                continue
            path = out_dir / RUN_FILES[name]
            done = read_run(path)
            agent = built[name]()
            for e in entries:
                if e["id"] not in done:
                    append(path, await run_agent(agent, e))
                    print(name, e["id"], flush=True)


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


def judge(kb, entry: dict, want, draft, answer: str, status: str) -> dict:
    """한 질문의 한 조건 결과를 채점합니다. draft가 없으면(되묻기, 거절) 답을 내지 못한 것입니다."""
    out = {"id": entry["id"], "status": status, "answered": status in ANSWERED}
    if draft:
        material = rebuild_material(draft["given"], draft["pages"])
        out["plan"] = draft["plan"]
        out.update(plan_ok(kb, draft["plan"], entry["gold_plan"]))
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


def condition_rows(kb, entries: list, runs: dict) -> dict:
    """실행 기록(실행 이름 -> 질문 id -> 기록)에서 다섯 조건의 질문별 채점 결과."""
    golds = {e["id"]: gold(kb, e) for e in entries}
    table = {c: [] for c in CONDITIONS}
    for e in entries:
        w = golds[e["id"]]
        rec = runs["kb_ask"].get(e["id"])
        if rec:
            d = rec["drafts"][0] if rec["drafts"] else None
            table["kb_ask"].append({**judge(kb, e, w, d, rec["answer"], "answered" if d else rec["status"]), **cost(rec)})
        for first, verified in (("agent", "agent_verify"), ("oracle", "oracle_verify")):
            rec = runs[verified].get(e["id"])
            if not rec:
                continue
            d0, d1 = (rec["drafts"][0], rec["drafts"][-1]) if rec["drafts"] else (None, None)
            # Verifier 없는 조건은 첫 답입니다. 되묻기와 거절은 Verifier 앞에서 끝나 두 조건이 같습니다.
            status0 = ("error" if d0.get("error") else "answered") if d0 else rec["status"]
            table[first].append({**judge(kb, e, w, d0, d0["answer"] if d0 else rec["answer"], status0),
                                 **(first_draft_cost(rec["trace"]) if d0 else cost(rec))})
            table[verified].append({**judge(kb, e, w, d1, rec["answer"], rec["status"]), **cost(rec)})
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
        "flagged_first": sum(bool(a["audit"] and a["audit"]["flagged"]) for a in first),
        "flagged_final": sum(bool(b["audit"] and b["audit"]["flagged"]) for b in final),
    }


def routing(entries: list, run: dict) -> dict:
    """Router가 정답 의도로 보냈는지. 되묻기와 거절은 그 의도로 보내지 못한 것입니다."""
    rows = []
    for e in entries:
        rec = run.get(e["id"])
        if rec and rec["decision"]:
            rows.append({"id": e["id"], "want": e["intent"], "got": rec["decision"]["intent"], "action": rec["decision"]["action"]})
    return {"correct": sum(r["want"] == r["got"] for r in rows), "n": len(rows),
            "wrong": [r for r in rows if r["want"] != r["got"]]}


def evaluate(out_dir: Path = RUNS) -> dict:
    entries = load_questions()
    kb = kb_ask.KnowledgeBase()
    runs = {name: read_run(out_dir / RUN_FILES[name]) for name in RUN_FILES}
    table = condition_rows(kb, entries, runs)
    summary = {c: summarize(rows) for c, rows in table.items() if rows}
    key = lambda r: r["score"]["f1"]
    comparisons = {"agent - kb_ask": paired(table["kb_ask"], table["agent"], key),
                   "agent_verify - agent": paired(table["agent"], table["agent_verify"], key),
                   "oracle - kb_ask": paired(table["kb_ask"], table["oracle"], key),
                   "oracle - agent": paired(table["agent"], table["oracle"], key),
                   "oracle_verify - oracle": paired(table["oracle"], table["oracle_verify"], key)}
    return {"summary": summary, "comparisons": comparisons,
            "verifier": {"agent": verifier_effect(table["agent"], table["agent_verify"]),
                         "oracle": verifier_effect(table["oracle"], table["oracle_verify"])},
            "routing": routing(entries, runs["agent_verify"]), "rows": table}


def report(result: dict) -> str:
    f = lambda x: f"{x:.2f}"
    ci = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"
    names_ko = {"kb_ask": "기존 단일 단계 kb_ask", "agent": "에이전트(Verifier 없음)", "agent_verify": "에이전트 + 코드 Verifier",
                "oracle": "정답 의도로 보낸 에이전트", "oracle_verify": "정답 의도 + 코드 Verifier"}
    s = result["summary"]
    lines = ["정답이 있는 질문(관계, 비교) 기준:", "",
             "| 조건 | F1 [95% 구간] | 정확히 맞음 [95% 구간] | 정밀도 | 재현율 | 답을 냄 | 질의 정확(이름/인자) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in CONDITIONS:
        if c in s:
            x = s[c]
            lines.append(f'| {names_ko[c]} | {f(x["f1"])} {ci(x["f1_ci"])} | {f(x["exact"])} {ci(x["exact_ci"])} | '
                         f'{f(x["precision"])} | {f(x["recall"])} | {x["answered"]:.2f} | {x["tool_ok"]:.2f} / {x["args_ok"]:.2f} |')
    lines += ["", f'질문 {s["kb_ask"]["n"]}개 중 정답이 있는 것 {s["kb_ask"]["n_gold"]}개. 답을 냄과 질의 정확은 30개 전체입니다.', "",
              "짝지은 차이(앞 조건에서 뒤 조건을 뺌, F1, 정답이 있는 질문):", "",
              "| 비교 | 차이 [95% 구간] |", "| --- | --- |"]
    for name, c in result["comparisons"].items():
        lines.append(f'| {name} | {c["diff"]:+.2f} [{c["ci"][0]:+.2f}, {c["ci"][1]:+.2f}] |')
    lines += ["", "코드 점검(답 글만 보고, 모든 조건에 같은 규칙)과 비용(질문당 평균):", "",
              "| 조건 | 점검에 걸린 답 | 종류별 | 지연(초) | LLM 호출 | 토큰 | 재시도 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in CONDITIONS:
        if c in s:
            x = s[c]
            kinds = ", ".join(f"{k} {v}" for k, v in x["flag_kinds"].items() if v) or "없음"
            lines.append(f'| {names_ko[c]} | {x["flagged"]}/{x["n_audited"]} | {kinds} | {x["seconds"]:.1f} | '
                         f'{x["llm_calls"]:.1f} | {x["tokens"]:.0f} | {x["attempts"]:.2f} |')
    lines += ["", "Verifier가 첫 답을 바꾼 결과:", "",
              "| 실행 | 재시도한 질문 | 첫 답이 정확했는데 재시도 | F1 오름 / 내림 / 그대로 | 최종 상태 | 점검 걸린 답(첫 답 -> 최종) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, v in result["verifier"].items():
        st = ", ".join(f"{k} {n}" for k, n in v["statuses"].items() if n)
        lines.append(f'| {name} | {v["retried"]}/{v["n"]} | {v["false_rejection"]} | {v["fixed"]} / {v["worse"]} / {v["unchanged"]} | '
                     f'{st} | {v["flagged_first"]} -> {v["flagged_final"]} |')
    r = result["routing"]
    lines += ["", f'Router: 정답 의도로 보낸 것 {r["correct"]}/{r["n"]}. 틀린 것: ' +
              (", ".join(f'{w["id"]}({w["want"]}->{w["got"]})' for w in r["wrong"]) or "없음")]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    which = sys.argv[1] if len(sys.argv) > 1 else "report"
    if which == "run":
        asyncio.run(run_all())
    else:
        result = evaluate()
        rows = result.pop("rows")
        (RUNS / "agent_eval_report.json").write_text(json.dumps({**result, "rows": rows}, ensure_ascii=False, indent=1,
                                                                 default=list), encoding="utf-8")
        print(report({**result, "rows": rows}))


if __name__ == "__main__":
    main()

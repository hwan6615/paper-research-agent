"""4단계(피드백 메모리)에서 첫 답의 검증 실패가 줄어든 폭이 -0.30에서 -0.13으로 작아진 이유를 찾습니다.
옛 코드와 옛 그래프/위키는 4단계를 잰 커밋에서 꺼내 둡니다: git archive 12829d4 | tar -x -C eval/runs/memory_cause/old

  python experiments/memory_cause_eval.py replay OUT  저장된 질의로 에이전트를 다시 돌려 프롬프트만 적습니다(답은 만들지 않음).
                                                      PYTHONPATH와 PRA_ROOT로 코드와 그래프/위키를 고릅니다
  python experiments/memory_cause_eval.py run [pilot]   목록만 옛것, 행과 위키만 옛것, 둘 다 옛것: 71개씩 두 조건
  python experiments/memory_cause_eval.py lists [pilot] 데이터셋 목록을 무작위 순서 5가지로 바꿔 첫 질의만
  python experiments/memory_cause_eval.py report        저장된 기록만 집계
  touch eval/runs/memory_cause/STOP                     돌던 질문까지만 하고 멈춥니다
"""
import asyncio
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval/runs/memory_cause"
OLD = OUT / "old"
QUESTIONS = ROOT / "data/agent/questions_4.json"
DB = ROOT / "eval/runs/after_fix/feedback.db"
CONDITIONS = ("base", "memory")
CELLS = {"list_old": (True, False), "data_old": (False, True), "both_old": (True, True)}  # (목록이 옛것, 행과 위키가 옛것)
LIST_SEEDS = (1, 2, 3, 4, 5)


def questions() -> list:
    order = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    order = order["questions"] if isinstance(order, dict) else order
    random.Random(1).shuffle(order)  # 다시 잰 측정의 순서 1과 같음
    return order


def read(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}


def make_agent(agents, memory, client, datasets, c: str, **kw):
    lessons = memory.Lessons(memory.Memory(DB), "retrieve", exclude_same=True) if c == "memory" else None
    return agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True, chain=True,
                        lessons=lessons, **kw)


async def replay(out: Path) -> None:
    from paper_research_agent import agent_eval as AE, agents, llm, memory, router
    from paper_research_agent.mcp_client import KBClient
    from paper_research_agent.mcp_server import mcp
    log, state = [], {}

    def chat(system, user, schema=None, **kw):
        if "tool" in (schema or {}).get("properties", {}):
            log.append(["plan", system, user, schema, kw])
            return {"text": json.dumps(state["plans"].pop(0))}
        log.append(["write", system, user, schema, kw])
        raise RuntimeError("replay")
    llm.chat = chat
    fields = ("tool", "method", "other_method", "dataset", "metric", "direction")
    result = {}
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        for c in CONDITIONS:
            old = read(ROOT / f"eval/runs/agent_eval4_{c}.jsonl")
            agent = make_agent(agents, memory, client, datasets, c, max_retries=0)
            for e in questions():
                r = old[e["id"]]
                d = r["decision"]
                agent.router.route = lambda q, *a, **k: router.Decision(intent=d["intent"], action=d["action"], source=d["source"],
                                                                         guess=d["guess"], steps=d["steps"])
                chain = [r["chain"]["plan"]] if r.get("chain") else []
                state["plans"] = [{k: p.get(k) for k in fields} for p in chain + [r["drafts"][0]["plan"]]]
                log.clear()
                await AE.run_agent(agent, e)
                result[f"{c}/{e['id']}"] = json.loads(json.dumps(log))
    out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(out.name, len(result))


async def measure(kind: str, pilot: bool) -> None:
    import variance_eval as V
    from paper_research_agent import agent_eval as AE, agents, kb_ask, kbtools, mcp_server, memory
    from paper_research_agent.mcp_client import KBClient
    folder = OUT / "pilot" if pilot else OUT
    folder.mkdir(parents=True, exist_ok=True)
    (OUT / "STOP").unlink(missing_ok=True)
    new, wiki = kb_ask.KnowledgeBase(), kb_ask.WIKI
    new_list, here = new.kb["datasets"], kb_ask.KB
    kb_ask.KB = OLD / "kb"
    old = kb_ask.KnowledgeBase()
    kb_ask.KB = here
    old_list = old.kb["datasets"]
    if kind == "run":
        jobs = [(name, c, old_list if a else new_list, old if b else new, OLD / "wiki/text_all" if b else wiki, {})
                for name, (a, b) in CELLS.items() for c in CONDITIONS]
    else:
        def no_answer(*a, **k):  # 첫 질의만 봅니다
            raise RuntimeError("plan only")
        kb_ask.compose = no_answer
        jobs = []
        for seed in LIST_SEEDS:
            items = list(new_list.items())
            random.Random(100 + seed).shuffle(items)
            jobs += [(f"list_r{seed}", c, dict(items), new, wiki, {"max_retries": 0}) for c in CONDITIONS]
    if pilot:
        jobs = jobs[:4]
    for name, c, datasets, kb, pages, kw in jobs:
        order = questions()[:3] if pilot else questions()
        path = folder / f"{name}_{c}.jsonl"
        done = read(path)
        if len(done) == len(order):
            continue
        kb.kb["datasets"] = datasets
        mcp_server.kb = lambda kb=kb: kb
        kb_ask.WIKI = kbtools.WIKI = pages
        async with KBClient(mcp_server.mcp) as client:
            assert list(await client.datasets()) == list(datasets)
            agent = make_agent(agents, memory, client, datasets, c, **kw)
            V.fresh()
            for i, e in enumerate(order):
                if e["id"] in done:
                    continue
                if (OUT / "STOP").exists() or V.ui_running():
                    print("STOP", flush=True)
                    return
                t0 = time.perf_counter()
                rec = await AE.run_agent(agent, e)
                rec.update(at=time.strftime("%Y-%m-%d %H:%M:%S"), position=i, wall=round(time.perf_counter() - t0, 1))
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(name, c, i + 1, len(order), e["id"], rec["status"], rec["wall"], flush=True)
    print("DONE", flush=True)


def report() -> None:
    from paper_research_agent import agent_eval as AE, verifier
    datasets = json.loads((ROOT / "kb/kb.json").read_text(encoding="utf-8"))["datasets"]
    qs = {e["id"]: e["question"] for e in questions()}
    fix = ROOT / "eval/runs/after_fix"
    runs = {"old": {c: ROOT / f"eval/runs/agent_eval4_{c}.jsonl" for c in CONDITIONS},
            "new_s1": {c: fix / f"4_{c}_s1.jsonl" for c in CONDITIONS}, "new_s2": {c: fix / f"4_{c}_s2.jsonl" for c in CONDITIONS}}
    for name in [*CELLS, *(f"list_r{s}" for s in LIST_SEEDS)]:
        runs[name] = {c: OUT / f"{name}_{c}.jsonl" for c in CONDITIONS}

    def failed(r: dict) -> bool:
        return bool(AE.first_verdict(r))

    def plan_failed(r: dict) -> bool:
        intent = (r.get("chain") or {}).get("second") or r["decision"]["intent"]
        return bool(verifier.plan_failures(intent, qs[r["id"]], r["drafts"][0]["plan"], datasets)) if r["drafts"] else False

    result = {}
    didemo = {i for i, q in qs.items() if "didemo" in q.lower()}
    for name, paths in runs.items():
        recs = {c: read(p) for c, p in paths.items()}
        if any(set(r) != set(qs) for r in recs.values()):
            print(name, "덜 끝남", {c: len(r) for c, r in recs.items()})
            continue
        out = {"errors": sum(r["status"] == "error" for x in recs.values() for r in x.values())}
        for key, f in (("first_answer", failed), ("first_query", plan_failed)):
            if key == "first_answer" and name.startswith("list_r"):
                continue
            v = {c: {i: int(f(recs[c][i])) for i in qs} for c in CONDITIONS}
            diff = [v["memory"][i] - v["base"][i] for i in qs]
            out[key] = {"base": sum(v["base"].values()), "memory": sum(v["memory"].values()), "diff": AE.mean(diff),
                        "ci": AE.bootstrap(diff), "didemo": [sum(v[c][i] for i in didemo) for c in CONDITIONS]}
        result[name] = out
        print(name, *(f'| {k}: {x["base"]} / {x["memory"]}, 차이 {x["diff"]:+.2f} [{x["ci"][0]:+.2f}, {x["ci"][1]:+.2f}], DiDeMo {x["didemo"]}'
                      for k, x in out.items() if k != "errors"), "| 오류", out["errors"])
    (OUT / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        asyncio.run(replay(Path(sys.argv[2]).resolve()))
    elif sys.argv[1] == "report":
        report()
    else:
        asyncio.run(measure(sys.argv[1], "pilot" in sys.argv[2:]))

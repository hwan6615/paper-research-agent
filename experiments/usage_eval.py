"""자연스러운 질문으로 실패를 원인별로 세고, 되묻기를 줄이고 주제 검색을 넣기 전과 후를 잽니다(2026-12-26).

  python experiments/usage_eval.py run      새 질문 40개(usage_questions2.json), 전과 후, 순서 두 가지. 끊기면 이어서 함
  python experiments/usage_eval.py keep     전에 의도를 맞힌 기존 질문 60개의 의도가 바뀌는지(답은 쓰지 않음)
  python experiments/usage_eval.py dev      이미 본 질문 30개(usage_questions.json, 실패의 원인을 센 질문)를 지금 코드로
  python experiments/usage_eval.py report   저장된 기록과 판정(judged2.json)으로 표를 만듦(모델 없음)
"""
import asyncio
import json
import random
import sys

import variance_eval as V
from paper_research_agent import agent_eval as AE, agents, reading, topic_search, ui
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp

OUT, DATA = V.ROOT / "eval/runs/usage", V.ROOT / "data"
SEEDS = (1, 2)
load = lambda path: json.loads((DATA / path).read_text(encoding="utf-8"))


def save(path, rec: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


async def answer(agent, items: list, path) -> bool:
    done = AE.read_run(path)
    for e in items:
        if e["id"] in done:
            continue
        if V.ui_running():
            print("STOP 화면(kb-ui)이 켜져 있습니다", flush=True)
            return False
        try:
            rec = ui.record_of(await agent.ask(e["question"]))
        except Exception as x:  # 오류도 결과로 남깁니다
            rec = {"question": e["question"], "status": "error", "answer": f"{type(x).__name__}: {x}"}
        save(path, {"id": e["id"], **rec})
        print(path.stem, e["id"], rec["status"], rec.get("seconds"), flush=True)
    return True


async def main(what: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog, router = reading.Catalog(await client.methods(), datasets), agents.load_router(prompt="v2")
        topic_search.index()
        make = lambda after: agents.Agent(client, datasets, router, "hybrid", chain=True, catalog=catalog, ask_less=after)
        if what == "dev":
            await answer(make(True), load("agent/usage_questions.json"), OUT / "dev.jsonl")
        elif what == "run":
            for seed in SEEDS:
                order = load("agent/usage_questions2.json")
                random.Random(seed).shuffle(order)
                for c in ("before", "after"):
                    V.fresh()
                    if not await answer(make(c == "after"), order, OUT / f"new_{c}_s{seed}.jsonl"):
                        return
        elif what == "keep":
            pool, kept = load("router/keep_pool.json"), {i: [] for i in ("relation", "comparison", "explanation")}
            random.Random(1).shuffle(pool)
            before, after = make(False), make(True)
            for e in pool:
                if len(kept[e["intent"]]) == 20:
                    continue
                d = (await before.route({"question": e["question"]}))["decision"]
                if (d["action"], d["intent"]) == ("route", e["intent"]):
                    n = after.resolve(e["question"], agents.router_mod.Decision(**d))
                    kept[e["intent"]].append({**e, "after": n.intent, "action": n.action, "asked": n.source == "resolve"})
            rows = [r for v in kept.values() for r in v]
            changed = [r for r in rows if (r["action"], r["after"]) != ("route", r["intent"])]
            (OUT / "keep.json").write_text(json.dumps({"n": len(rows), "asked": sum(r["asked"] for r in rows), "changed": changed},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
            print(len(rows), "바뀜", changed)
    print("DONE", flush=True)


def report() -> None:
    """judged2.json: {조건_s순서: {id: 0/1}}. 답을 읽고 적은 것입니다."""
    judged, out = json.loads((OUT / "judged2.json").read_text(encoding="utf-8")), {}
    qs = load("agent/usage_questions2.json")
    for kind in dict.fromkeys(e["kind"] for e in qs):
        ids = [e["id"] for e in qs if e["kind"] == kind]
        b, a = ([AE.mean([judged[f"{c}_s{s}"][i] for s in SEEDS]) for i in ids] for c in ("before", "after"))
        diff = [y - x for x, y in zip(b, a)]
        out[kind] = {"n": len(ids), "right": [sum(b), sum(a)], "diff": AE.mean(diff), "ci": AE.bootstrap(diff),
                     "newly_wrong": [i for i, d in zip(ids, diff) if d < 0]}
        print(kind, json.dumps(out[kind], ensure_ascii=False))
    (OUT / "report2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else asyncio.run(main(sys.argv[1]))

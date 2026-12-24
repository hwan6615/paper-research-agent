"""MdR, MnR 질문 40개(data/agent/rank_questions.json)에 에이전트가 바르게 답하는지 잽니다. 질문은 코드를 고정한 뒤 썼습니다.
첫 40개(first)는 기준에 못 미쳤고, 두 가지를 고친 뒤 새 40개(_b)로 다시 쟀습니다. 마지막 인자로 고릅니다(기본 _b).

  python experiments/rank_metric_eval.py run      순서를 섞어 두 번. 질문마다 저장하고, 다시 부르면 이어서 합니다
  python experiments/rank_metric_eval.py report   저장된 기록을 채점합니다(모델을 쓰지 않음)

통과 기준(미리 정함): F1 0.80 이상, 값이 없는 질문(nodata)에 다른 지표로 답한 것 0개.
값을 묻는 질문(value)은 방법이 맞아도 답에 정답 값이 없으면 0점입니다.
값이 없는 질문은 코드의 안내(no_value)면 정답이고, 모델이 쓴 답은 읽고 judged.json({회차: {id: 0 또는 1}})에 적습니다.
"""
import asyncio
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_research_agent import agent_eval, agents, kb_ask, reading, verifier  # noqa: E402
from paper_research_agent.mcp_client import KBClient  # noqa: E402
from paper_research_agent.mcp_server import mcp  # noqa: E402

SET = sys.argv[2] if len(sys.argv) > 2 else "_b"  # first: 고치기 전 코드로 잰 첫 40개, _b: 고친 뒤 쓴 새 40개
OUT = ROOT / "eval/runs/rank_metrics" / SET
QUESTIONS = ROOT / f"data/agent/rank_questions{SET.removeprefix('first')}.json"
SEEDS = (1, 2)


async def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = agent_eval.load_questions(QUESTIONS)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        for seed in SEEDS:
            order = list(entries)
            random.Random(seed).shuffle(order)
            path = OUT / f"s{seed}.jsonl"
            done = agent_eval.read_run(path)
            agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True, chain=True,
                                 catalog=catalog)
            for e in order:
                if e["id"] in done:
                    continue
                rec = await agent_eval.run_agent(agent, e)
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(seed, e["id"], rec["status"], rec["seconds"], flush=True)
    print("DONE", flush=True)


def grade(kb, e: dict, rec: dict, judged: dict) -> dict:
    want, draft = agent_eval.gold(kb, e), rec["drafts"][-1] if rec["drafts"] else None
    cited = agent_eval.cited_keys(rec["answer"], draft["given"], draft["pages"]) if draft else set()
    f1 = agent_eval.score(cited, want["keys"])["f1"]
    plan = e["gold_plan"]
    if e["kind"] == "value":
        metric = "MnR" if plan.get("ranks") else plan["metric"]
        body = verifier.model_body(rec["answer"])
        numbers = {float(x) for x in agent_eval.re.findall(r"(?<![\w.@])\d+(?:\.\d+)?(?![\w.]*\d)", agent_eval.re.sub(r"\[[^\]]*\]", " ", body))}
        f1 *= any(r[metric] in numbers for r in want["rows"] if r["direction"] == plan["direction"])
    if e["kind"] == "nodata":
        ok = rec["status"] == "no_value"
        return {"f1": float(ok or judged[e["id"]]), "args_ok": ok or agent_eval.plan_ok(kb, draft["plan"] if draft else None, plan)["args_ok"]}
    return {"f1": f1, "args_ok": agent_eval.plan_ok(kb, draft["plan"] if draft else None, plan)["args_ok"]}


def report() -> None:
    kb, entries = kb_ask.KnowledgeBase(), agent_eval.load_questions(QUESTIONS)
    runs = {s: agent_eval.read_run(OUT / f"s{s}.jsonl") for s in SEEDS}
    path = OUT / "judged.json"
    judged = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    g = {s: {e["id"]: grade(kb, e, runs[s][e["id"]], judged.get(f"s{s}", {})) for e in entries} for s in SEEDS}
    avg = {e["id"]: agent_eval.mean([g[s][e["id"]]["f1"] for s in SEEDS]) for e in entries}
    with_gold = [avg[e["id"]] for e in entries if e["kind"] != "nodata"]
    out = {"n": len(entries), "f1": agent_eval.mean(list(avg.values())), "ci95": agent_eval.bootstrap(list(avg.values())),
           "f1_with_gold": agent_eval.mean(with_gold), "ci95_with_gold": agent_eval.bootstrap(with_gold),
           "by_order": [agent_eval.mean([x["f1"] for x in g[s].values()]) for s in SEEDS],
           "plan_ok": agent_eval.mean([float(x["args_ok"]) for s in SEEDS for x in g[s].values()]),
           "by_kind": {k: agent_eval.mean([avg[e["id"]] for e in entries if e["kind"] == k]) for k in dict.fromkeys(e["kind"] for e in entries)},
           "seconds": agent_eval.mean([r["seconds"] for s in SEEDS for r in runs[s].values()]),
           "below_1": {i: v for i, v in avg.items() if v < 1}}
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(run()) if sys.argv[1] == "run" else report()

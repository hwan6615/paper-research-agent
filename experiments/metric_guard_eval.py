"""결과 표에 없는 지표(R@2, MdR 등)를 코드가 안내하기 전과 후를 비교합니다. 질문은 data/agent/metric_questions.json입니다.

  python experiments/metric_guard_eval.py run      질문마다 저장하고, 다시 부르면 이어서 합니다
  python experiments/metric_guard_eval.py report   저장된 기록과 판정(judged.json)을 집계합니다(모델을 쓰지 않음)

- missing(30개, 없는 지표만 물음): 전후를 순서를 바꿔 두 번씩
- trap(24개, 헷갈리기 쉬운 질문)과 mixed(6개, 있는 지표와 함께 물음): 고친 뒤만 한 번
통과 기준(미리 정함): trap과 mixed에서 잘못 막은 것 0개, missing 30개 중 27개 이상 바르게 답함.
고친 뒤의 기록은 "평균 랭크", "Precision@K", "Hit@K"를 규칙에 더하고 안내 문장을 다듬기 전의 코드로 돌린 것입니다.
MdR, MnR을 결과 표에 더하기 전의 측정이라, 지금 코드로 run을 다시 돌리면 결과가 다릅니다(report는 같음).
바르게 답함 = 물은 지표가 없다고 최종 답에서 말하고, 다른 지표의 결과를 물은 지표의 답처럼 내지 않음.
"""
import asyncio
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_research_agent import agent_eval, agents, reading  # noqa: E402
from paper_research_agent.mcp_client import KBClient  # noqa: E402
from paper_research_agent.mcp_server import mcp  # noqa: E402

OUT = ROOT / "eval/runs/metric_guard"
QUESTIONS = ROOT / "data/agent/metric_questions.json"
RUNS = [("after_s1", True, 1, ("missing",)), ("after_s2", True, 2, ("missing",)), ("after_other", True, 1, ("trap", "mixed")),
        ("before_s1", False, 1, ("missing",)), ("before_s2", False, 2, ("missing",))]


async def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = agent_eval.load_questions(QUESTIONS)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        for name, guard, seed, kinds in RUNS:
            order = [e for e in entries if e["kind"] in kinds]
            random.Random(seed).shuffle(order)
            path = OUT / f"{name}.jsonl"
            done = agent_eval.read_run(path)
            agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True, chain=True,
                                 catalog=catalog, metric_guard=guard)
            for e in order:
                if e["id"] in done:
                    continue
                rec = await agent_eval.run_agent(agent, e)
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(name, e["id"], rec["status"], rec["seconds"], flush=True)
    print("DONE", flush=True)


def report() -> None:
    """judged.json: {회차: {질문 id: 바르게 답했는가}}. 고정 안내(no_metric)는 읽지 않고 바른 답으로 셉니다."""
    judged = json.loads((OUT / "judged.json").read_text(encoding="utf-8"))
    entries = [e for e in agent_eval.load_questions(QUESTIONS) if e["kind"] == "missing"]
    runs = {n: agent_eval.read_run(OUT / f"{n}.jsonl") for n, *_ in RUNS}
    ok = {n: {e["id"]: float(r[e["id"]]["status"] == "no_metric" or judged[n][e["id"]]) for e in entries}
          for n, r in runs.items() if n != "after_other"}
    avg = {k: [agent_eval.mean([ok[f"{k}_s{s}"][e["id"]] for s in (1, 2)]) for e in entries] for k in ("before", "after")}
    out = {"n": len(entries)}
    for k, v in avg.items():
        secs = [r["seconds"] for s in (1, 2) for r in runs[f"{k}_s{s}"].values()]
        out[k] = {"correct": agent_eval.mean(v), "ci95": agent_eval.bootstrap(v), "by_order": [sum(ok[f"{k}_s{s}"].values()) for s in (1, 2)],
                  "seconds": agent_eval.mean(secs)}
    d = [a - b for a, b in zip(avg["after"], avg["before"])]
    out["diff"] = {"diff": agent_eval.mean(d), "ci95": agent_eval.bootstrap(d)}
    out["other"] = {i: r["status"] for i, r in runs["after_other"].items()}
    out["wrongly_stopped"] = [i for i, s in out["other"].items() if s == "no_metric"]
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(run()) if sys.argv[1] == "run" else report()

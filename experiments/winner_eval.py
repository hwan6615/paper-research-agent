"""두 방법 비교의 결론을 코드가 대조하기 전과 후를 새 질문 40개로 잽니다(2026-12-26).
끝에 2를 붙이면(run 2, report 2) 네 가지를 더 고친 뒤의 새 질문 20개, 3을 붙이면 승자가 없는 비교를
코드가 쓰게 한 뒤의 새 질문 12개입니다. 전(before)은 세 측정 모두 결론 대조가 없는 조건입니다.

  python experiments/winner_eval.py run      전과 후, 순서 두 가지. 끊기면 이어서 함
  python experiments/winner_eval.py report   저장된 기록과 판정(judged.json)으로 표를 만듦(모델 없음)
"""
import asyncio
import json
import random
import sys
import time

import chain_eval as C
import variance_eval as V
from paper_research_agent import agent_eval as AE, agents, kb_ask, reading
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp

OUT = V.ROOT / "eval/runs/winner"
SEEDS = (1, 2)
ROUND = sys.argv[2] if sys.argv[2:] in (["2"], ["3"]) else ""
path_of = lambda c, s: OUT / f"new{ROUND}_{c}_s{s}.jsonl"  # SETS: questions_winner, questions_winner2, questions_winner3


async def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        for seed in SEEDS:
            order = C.load(f"questions_winner{ROUND}")
            random.Random(seed).shuffle(order)
            for c in ("before", "after"):
                kb_ask.PAIR_ROWS = reading.TWO_NAMES = c == "after"
                done = AE.read_run(path_of(c, seed))
                agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True, chain=True,
                                     catalog=catalog, pair_check=c == "after")
                V.fresh()
                for i, e in enumerate(order):
                    if e["id"] in done:
                        continue
                    if V.ui_running():
                        print("STOP 화면(kb-ui)이 켜져 있습니다", flush=True)
                        return
                    t0 = time.perf_counter()
                    rec = await AE.run_agent(agent, e)
                    rec.update(at=time.strftime("%Y-%m-%d %H:%M:%S"), position=i, wall=round(time.perf_counter() - t0, 1))
                    with path_of(c, seed).open("a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(c, seed, i + 1, len(order), e["id"], rec["status"], rec["wall"], flush=True)
    print("DONE", flush=True)


def report() -> None:
    """judged.json: {조건_s순서: {id: {"ok": 0/1, "claim": 0/1}}}. 답을 읽고 적은 것입니다. claim은 근거 없는 1위나 틀린 결론을 말함."""
    judged, qs, out = json.loads((OUT / f"judged{ROUND}.json").read_text(encoding="utf-8")), C.load(f"questions_winner{ROUND}"), {}
    for kind in dict.fromkeys(e["kind"] for e in qs):
        ids = [e["id"] for e in qs if e["kind"] == kind]
        get = lambda c, k: [AE.mean([judged[f"{c}_s{s}"][i][k] for s in SEEDS]) for i in ids]
        b, a = get("before", "ok"), get("after", "ok")
        diff = [y - x for x, y in zip(b, a)]
        out[kind] = {"n": len(ids), "right": [sum(b), sum(a)], "diff": AE.mean(diff), "ci": AE.bootstrap(diff),
                     "wrong_claims": [sum(get(c, "claim")) for c in ("before", "after")],
                     "seconds": [AE.mean([r["wall"] for s in SEEDS for i, r in AE.read_run(path_of(c, s)).items() if i in ids]) for c in ("before", "after")]}
        print(kind, json.dumps(out[kind], ensure_ascii=False))
    (OUT / f"report{ROUND}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else asyncio.run(run())

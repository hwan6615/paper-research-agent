"""자료에 없는 이름, 비슷한 다른 이름, 오타, 최고 성능의 기준 시점을 고치기 전과 후로 잽니다(2026-12-26).

  python experiments/absent_eval.py run      새 질문 48개를 전과 후, 순서 두 가지로 돌림. 끊기면 이어서 함
  python experiments/absent_eval.py report   저장된 기록만 채점(모델 없음)
  python experiments/absent_eval.py run2 first|second    남은 두 가지(기준 시점, 한쪽만 아는 설명)를 고치기 전(first)과 후(second) 코드로
                                                        새 질문 16개를 돌림. 스위치가 없어 first는 고치기 전 코드에서 돌린 기록임
"""
import asyncio
import json
import random
import re
import sys
import time

import chain_eval as C
import variance_eval as V
from paper_research_agent import agent_eval as AE, agents, near, reading, verifier
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp

OUT = V.ROOT / "eval/runs/absent"
SEEDS = (1, 2)
NO_MATERIAL, NEVER = verifier.NO_MATERIAL, re.compile(r"(?!)")
path_of = lambda c, s: OUT / f"new_{c}_s{s}.jsonl"


async def run2(label: str) -> None:
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True, chain=True, catalog=catalog)
        for seed in SEEDS:
            order, path = C.load("questions_absent2"), OUT / f"new2_{label}_s{seed}.jsonl"
            random.Random(seed).shuffle(order)
            done = AE.read_run(path)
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
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(label, seed, i + 1, len(order), e["id"], rec["status"], rec["wall"], flush=True)
    print("DONE", flush=True)


async def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        for seed in SEEDS:
            order = C.load("questions_absent")
            random.Random(seed).shuffle(order)
            for c in ("before", "after"):
                near.GUARD = c == "after"  # 전: 이름 잇기, 안내, Verifier의 '자료에 없음' 인정을 모두 끔
                verifier.NO_MATERIAL = NO_MATERIAL if c == "after" else NEVER
                done = AE.read_run(path_of(c, seed))
                agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True, chain=True,
                                     catalog=catalog, name_check=c == "after")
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
    """judged.json: {조건_s순서: {id: 0 또는 1}}. 자료에 없는 이름과 비슷한 이름은 답을 읽고 판정해 적습니다(코드의 안내는 1)."""
    grade, qs = C.Grader(), C.load("questions_absent")
    path = OUT / "judged.json"
    judged = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    marks, wall, todo = {}, {}, []
    for c in ("before", "after"):
        for s in SEEDS:
            runs = AE.read_run(path_of(c, s))
            for e in qs:
                r = runs[e["id"]]
                wall.setdefault((c, e["kind"]), []).append(r["wall"])
                if e["kind"] in ("absent", "variant"):
                    ok = 1.0 if r["status"] == "not_found" else judged.get(f"{c}_s{s}", {}).get(e["id"])
                    if ok is None:
                        todo.append((c, s, e["id"], e["question"], r["status"], r["answer"][:300]))
                elif e["kind"] == "describe" or not e["gold_kind"]:
                    body = agents.verifier.model_body(r["answer"])
                    text = body.replace(reading.AS_OF_NOTE, "")
                    ok = float(r["status"] == "answered" and (e["kind"] == "control" or reading.AS_OF_NOTE in body or not reading.needs_as_of(text)))
                else:
                    ok = grade(e, r)
                marks.setdefault((c, e["id"]), []).append(ok or 0.0)
    for t in todo:
        print("판정 필요", *t)
    out = {}
    for kind in dict.fromkeys(e["kind"] for e in qs):
        ids = [e["id"] for e in qs if e["kind"] == kind]
        b, a = ([AE.mean(marks[c, i]) for i in ids] for c in ("before", "after"))
        diff = [y - x for x, y in zip(b, a)]
        out[kind] = {"n": len(ids), "before": AE.mean(b), "after": AE.mean(a), "diff": AE.mean(diff), "ci": AE.bootstrap(diff),
                     "right": [sum(x == 1 for x in b), sum(x == 1 for x in a)],
                     "seconds": [AE.mean(wall[c, kind]) for c in ("before", "after")],
                     "below_1": {c: {i: marks[c, i] for i in ids if min(marks[c, i]) < 1} for c in ("before", "after")}}
        print(kind, json.dumps(out[kind], ensure_ascii=False))
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else asyncio.run(run2(sys.argv[2]) if sys.argv[1] == "run2" else run())

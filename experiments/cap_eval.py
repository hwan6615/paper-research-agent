"""'X보다 높은 방법' 조회의 상한(15행)을 고친 효과를 재는 실험입니다.

조건 세 가지
  before  고치기 전: 기준 행을 모두 주고 15행에서 자름
  lookup  조회만 고침: 기준 행은 분할마다 하나, 맞는 방법은 모두(60행까지)
  after   조회를 고치고, 한 단계 질문에서도 빠진 방법을 검사

  python experiments/cap_eval.py dev      이미 본 질문 중 관련된 것을 after로(개발용)
  python experiments/cap_eval.py new      새 질문을 세 조건으로, 순서를 섞어 두 번씩
  python experiments/cap_eval.py check4 / check5 / check_chain   이미 쓴 질문을 after로(나빠진 것이 없는지)
  python experiments/cap_eval.py report   저장된 기록만 채점(모델을 쓰지 않음)
  touch eval/runs/cap/STOP                돌던 질문까지만 하고 멈춥니다. 다시 부르면 이어서 합니다

정답은 모두 고친 조회로 계산합니다. 부작용 점검의 고치기 전 기록은 eval/runs/chain/의 것을 씁니다.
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

OUT = V.ROOT / "eval/runs/cap"
CONDITIONS = {"before": (False, False), "lookup": (True, False), "after": (True, True)}  # (FULL_LISTS, list_check)
DEV = {"m14", "m15", "w13", "t55", "t33", "s036", "h01", "h03", "h07", "h12", "h16", "h20", "h21", "h23", "h24", "m10", "k09", "k10", "k11"}
PLAN = {"dev": (lambda: [e for e in C.load("questions", "questions_33c", "questions_4", "questions_5", "questions_5b", "questions_chain")
                         if e["id"] in DEV], ("after",), (1,)),
        "new": (lambda: C.load("questions_cap"), ("before", "lookup", "after"), (1, 2)),
        "check4": (lambda: C.load("questions_4"), ("after",), (1,)),
        "check5": (lambda: C.load("questions_5b"), ("after",), (1,)),
        "check_chain": (lambda: C.load("questions_chain"), ("after",), (1,))}


def path_of(name: str, c: str, seed: int):
    return OUT / f"{name}_{c}_s{seed}.jsonl"


async def run(name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STOP").unlink(missing_ok=True)
    questions, conditions, seeds = PLAN[name]
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        for seed in seeds:
            order = questions()
            random.Random(seed).shuffle(order)
            for c in conditions:
                path = path_of(name, c, seed)
                done = AE.read_run(path)
                if len(done) == len(order):
                    continue
                kb_ask.FULL_LISTS, check = CONDITIONS[c]
                agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True,
                                     chain=True, catalog=catalog, list_check=check)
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
                    print(name, c, seed, i + 1, len(order), e["id"], rec["status"], rec["wall"], flush=True)
    print("DONE", flush=True)


def report() -> None:
    kb_ask.FULL_LISTS = True  # 정답은 고친 조회로
    grade, results = C.Grader(), []
    runs = lambda name, c, seeds: [AE.read_run(path_of(name, c, s)) for s in seeds]
    new = C.load("questions_cap") if (C.DATA / "questions_cap.json").exists() else []
    groups = (("잘리는 질문", ("higher_long",)), ("잘리지 않는 X보다 높은 질문", ("higher_short",)), ("다른 한 단계 질문", ("control",)),
              ("부작용을 보는 새 질문", ("higher_short", "control")))
    sets = [(f"{n}: {a} / {b}", [e for e in new if e["kind"] in kinds], runs("new", a, (1, 2)), runs("new", b, (1, 2)))
            for n, kinds in groups for a, b in (("before", "after"), ("before", "lookup"), ("lookup", "after"))]
    chain = lambda f: [AE.read_run(C.OUT / f"{f}.jsonl")]
    graded = lambda f: [e for e in C.load(f) if e["gold_kind"]]
    sets += [("4단계 질문", graded("questions_4"), chain("check4_after_s1"), runs("check4", "after", (1,))),
             ("5단계 질문", graded("questions_5b"), chain("check5_after_s1"), runs("check5", "after", (1,))),
             ("두 단계 고침의 질문", graded("questions_chain"), chain("new_after_s1"), runs("check_chain", "after", (1,)))]
    for name, qs, b, a in sets:
        if all(b) and all(a):
            results.append(C.compare(name, qs, b, a, grade))
    (OUT / "report.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] in PLAN:
        asyncio.run(run(sys.argv[1]))
    else:
        raise SystemExit(__doc__)

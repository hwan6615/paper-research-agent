"""두 단계 질문(관계로 방법을 찾고, 그 안에서 결과를 묻는 질문)의 고침을 재는 실험입니다.

  python experiments/chain_eval.py seen     이미 쓴 두 단계 질문 75개를 고치기 전 에이전트로(실패를 모으는 용도, 순서 1)
  python experiments/chain_eval.py seen_after  같은 질문을 고친 에이전트로(개발용)
  python experiments/chain_eval.py new      새 질문을 고치기 전과 후로, 순서를 섞어 두 번씩
  python experiments/chain_eval.py check4   4단계 질문 71개를 고치기 전과 후로(나빠진 것이 없는지)
  python experiments/chain_eval.py check5   5단계 질문 66개를 고친 에이전트로(고치기 전은 이미 잰 기록을 씀)
  python experiments/chain_eval.py report   저장된 기록만 채점(모델을 쓰지 않음)
  touch eval/runs/chain/STOP                돌던 질문까지만 하고 멈춥니다. 다시 부르면 이어서 합니다

회차마다 모델을 내리고 시작합니다. 화면(kb-ui)이 켜져 있으면 돌지 않습니다.
"""
import asyncio
import json
import random
import sys
import time

import variance_eval as V
from paper_research_agent import agent_eval as AE, agents, answer_score, kb_ask, reading
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp

OUT = V.ROOT / "eval/runs/chain"
DATA = V.ROOT / "data/agent"


def load(*files) -> list:
    return [e for f in files for e in AE.load_questions(DATA / f"{f}.json")]


def seen() -> list:
    return [e for e in load("questions_34", "questions_34b", "questions_4", "questions_34_dev") if e.get("gold_steps")]


# 이름: (질문, 조건들, 순서 시드들)
PLAN = {"seen": (seen, ("before",), (1,)), "seen_after": (seen, ("after",), (1,)),
        "new": (lambda: load("questions_chain"), ("before", "after"), (1, 2)),
        # 5단계 질문의 고치기 전 기록은 eval/runs/after_fix/5b_after_s*.jsonl에 있어 다시 돌지 않습니다.
        "check4": (lambda: load("questions_4"), ("before", "after"), (1,)),
        "check5": (lambda: load("questions_5b"), ("after",), (1,))}


def path_of(name: str, c: str, seed: int):
    return OUT / f"{name.removesuffix('_after')}_{c}_s{seed}.jsonl"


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
                more = {} if c == "after" else {"chain_rules": False}
                agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True,
                                     chain=True, catalog=catalog, **more)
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


class Grader:
    def __init__(self):
        self.kb = kb_ask.KnowledgeBase()
        self.scorer = answer_score.Scorer(self.kb)

    def __call__(self, e: dict, r: dict) -> float:
        """1위, 두 방법 비교, 값은 맞음/틀림, 나머지는 인용한 방법의 F1."""
        if answer_score.question_of(e):
            return float(self.scorer.score(e, r["answer"])["ok"])
        d = r["drafts"][-1] if r["drafts"] else None
        keys = AE.cited_keys(r["answer"], d["given"], d["pages"]) if d else set()
        return AE.score(keys, AE.gold(self.kb, e)["keys"])["f1"]


def compare(name: str, questions: list, before: list, after: list, grade: Grader) -> dict:
    """질문마다 순서들의 점수를 평균한 뒤 차이를 냅니다."""
    per = {c: {e["id"]: AE.mean([grade(e, r[e["id"]]) for r in runs]) for e in questions if all(e["id"] in r for r in runs)}
           for c, runs in (("before", before), ("after", after))}
    ids = [e["id"] for e in questions if e["id"] in per["before"] and e["id"] in per["after"]]
    diff = [per["after"][i] - per["before"][i] for i in ids]
    out = {"set": name, "n": len(ids), "before": AE.mean([per["before"][i] for i in ids]), "after": AE.mean([per["after"][i] for i in ids]),
           "diff": AE.mean(diff), "ci": AE.bootstrap(diff) if ids else None,
           "worse": [i for i, d in zip(ids, diff) if d < -1e-9], "better": [i for i, d in zip(ids, diff) if d > 1e-9]}
    ci = "[{:+.2f}, {:+.2f}]".format(*out["ci"]) if ids else ""
    print(f'{name}: n={out["n"]} {out["before"]:.2f} -> {out["after"]:.2f} ({out["diff"]:+.2f} {ci}) 나아짐 {len(out["better"])} 나빠짐 {len(out["worse"])}')
    for i in out["worse"] + out["better"]:
        print(f'   {i} {per["before"][i]:.2f} -> {per["after"][i]:.2f}')
    return out


def report() -> None:
    grade, results = Grader(), []
    runs = lambda name, c, seeds: [AE.read_run(path_of(name, c, s)) for s in seeds]
    after_fix = [AE.read_run(V.ROOT / f"eval/runs/after_fix/5b_after_s{s}.jsonl") for s in (1, 2, 3)]
    sets = [("이미 쓴 두 단계 질문", seen(), runs("seen", "before", (1,)), runs("seen", "after", (1,)))]
    if (DATA / "questions_chain.json").exists():
        new = load("questions_chain")
        b, a = (runs("new", c, (1, 2)) for c in ("before", "after"))
        sets += [("새 두 단계 질문", [e for e in new if e.get("gold_steps")], b, a),
                 ("새 한 단계 질문", [e for e in new if not e.get("gold_steps")], b, a)]
    four, five = [e for e in load("questions_4") if e["gold_kind"]], [e for e in load("questions_5b") if e["gold_kind"]]
    sets += [("4단계 질문", four, runs("check4", "before", (1,)), runs("check4", "after", (1,))),
             ("5단계 질문", five, after_fix, runs("check5", "after", (1,)))]
    for name, qs, b, a in sets:
        if all(b) and all(a):
            results.append(compare(name, qs, b, a, grade))
    (OUT / "report.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] in PLAN:
        asyncio.run(run(sys.argv[1]))
    else:
        raise SystemExit(__doc__)

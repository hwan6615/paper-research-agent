"""이름이 같은 두 대상(LAFF, CLIP)을 바르게 찾게 고친 효과를 재는 실험입니다.

조건 두 가지
  before  고치기 전 그래프(커밋 90a1f9d의 kb.json, graph.ttl)와 이름이 이어진 대상만 보는 조회
  after   LAFF와 MDMMT의 겹친 노드를 합친 그래프와, CLIP을 질문에 따라 고르는 조회

  python experiments/name_eval.py dev      이미 본 질문을 after로(개발용)
  python experiments/name_eval.py new      새 질문 30개를 두 조건으로 한 번씩(중간에 꺼도 이어짐)
  python experiments/name_eval.py lookup   이미 쓴 질문의 정답이 고치기 전후로 달라지는지(모델 없음)
  python experiments/name_eval.py report   저장된 기록만 채점(모델 없음)
  touch eval/runs/names/STOP               돌던 질문까지만 하고 멈춥니다

고치기 전 그래프는 eval/runs/names/old_kb/에 git show 90a1f9d:kb/kb.json 과 graph.ttl로 꺼내 둡니다.
정답은 모두 고친 그래프와 조회로 계산합니다.
"""
import asyncio
import json
import random
import sys
import time

import chain_eval as C
import variance_eval as V
from paper_research_agent import agent_eval as AE, agents, kb_ask, mcp_server, reading
from paper_research_agent.mcp_client import KBClient

OUT = V.ROOT / "eval/runs/names"
FOLDERS = {"before": OUT / "old_kb", "after": kb_ask.KB}
DEV = {"y39", "v08", "t25", "e06", "y01", "m06"}


def dev() -> list:
    plan = lambda tool, m, ds=None, o=None: dict(tool=tool, method=m, other_method=o, dataset=ds, metric="R@1", direction="text-to-video")
    mine = [("d01", "CLIP의 MSR-VTT R@1은 얼마야?", "comparison", "set", plan("results", "CLIP", "msrvtt")),
            ("d02", "MSR-VTT R@1은 CLIP과 CLIP4Clip 중 어느 쪽이 높아?", "comparison", "top", plan("results", "CLIP", "msrvtt", "CLIP4Clip")),
            ("d03", "MSVD에서 CLIP보다 R@1이 높은 방법은?", "comparison", "set", plan("higher_than", "CLIP", "msvd")),
            ("d04", "CLIP의 비교 대상을 알려줘.", "relation", "set", plan("baselines_of_method", "CLIP"))]
    old = [e for e in C.load("questions", "questions_33b", "questions_34", "questions_4", "questions_fair") if e["id"] in DEV
           and (e["id"] != "v08" or "LAFF" in e["question"])]  # v08은 두 파일에 있음
    return old + [dict(id=i, question=q, intent=t, kind="dev", gold_kind=g, gold_plan=p, judged=False) for i, q, t, g, p in mine]


PLAN = {"dev": (dev, ("after",)), "new": (lambda: C.load("questions_names"), ("before", "after"))}


def use(condition: str) -> kb_ask.KnowledgeBase:
    kb_ask.KB, kb_ask.SAME_NAME = FOLDERS[condition], condition == "after"
    mcp_server.kb.cache_clear()
    return mcp_server.kb()


async def run(name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STOP").unlink(missing_ok=True)
    questions, conditions = PLAN[name]
    for c in conditions:
        path, order = OUT / f"{name}_{c}.jsonl", questions()
        random.Random(1).shuffle(order)
        done = AE.read_run(path)
        if len(done) == len(order):
            continue
        use(c)
        async with KBClient(mcp_server.mcp) as client:
            datasets = await client.datasets()
            agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True, chain=True,
                                 catalog=reading.Catalog(await client.methods(), datasets))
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


def lookup() -> None:
    """이미 쓴 질문 전부의 정답 행을 두 조건으로 계산해 달라지는 질문을 보입니다."""
    files = sorted(p for p in C.DATA.glob("*questions*.json") if p.stem != "questions_names")
    entries = [(p.stem, e) for p in files for e in AE.load_questions(p) if e.get("gold_kind")]
    rows = {}
    for c in FOLDERS:
        kb = use(c)
        rows[c] = [[json.dumps(r, sort_keys=True, ensure_ascii=False) for r in AE.gold(kb, e)["rows"]] for _, e in entries]
    changed = 0
    for (f, e), b, a in zip(entries, rows["before"], rows["after"]):
        if a != b:
            changed += 1
            print(f, e["id"], len(b), "->", len(a), "(순서만)" if sorted(a) == sorted(b) else "", e["question"])
    print(f"질문 {len(entries)}개 중 달라진 것 {changed}개")


def report() -> None:
    use("after")
    grade, new = C.Grader(), C.load("questions_names")
    b, a = (AE.read_run(OUT / f"new_{c}.jsonl") for c in ("before", "after"))
    out = [C.compare(n, [e for e in new if e["kind"] in kinds], [b], [a], grade)
           for n, kinds in (("LAFF", ("LAFF",)), ("CLIP", ("CLIP",)), ("LAFF와 CLIP", ("LAFF", "CLIP")), ("달라지면 안 되는 질문", ("control",)))]
    for r, c in ((b, "before"), (a, "after")):
        marks = {e["id"]: round(grade(e, r[e["id"]]), 2) for e in new}
        out.append({"set": c, "marks": marks, "right": sum(v == 1 for i, v in marks.items() if i[0] != "o")})
        print(c, "24개 중 바른 답", out[-1]["right"], {i: v for i, v in marks.items() if v < 1})
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] in ("report", "lookup"):
        globals()[sys.argv[1]]()
    elif sys.argv[1] in PLAN:
        asyncio.run(run(sys.argv[1]))
    else:
        raise SystemExit(__doc__)

"""위키와 지식 그래프를 고친 뒤(2026-12-24) 주요 비교 4가지를 같은 질문으로 다시 잽니다. 질문은 이미 쓴 것이라 새 성능이 아니라
결론이 유지되는지를 봅니다. 조건은 그때와 같게 만들고, 질문 순서는 시드로 섞습니다.

  python experiments/rerun_eval.py pilot    비교마다 질문 2개나 3개로 저장, 이어하기, 채점을 확인
  python experiments/rerun_eval.py run      질문마다 저장하고, 다시 부르면 이어서 합니다
  python experiments/rerun_eval.py report   저장된 기록만 채점합니다(모델을 쓰지 않음). 덜 끝난 비교는 건너뜀
  touch eval/runs/after_fix/STOP            돌던 질문까지만 하고 멈춥니다

회차마다 모델을 내리고 시작합니다. 화면(kb-ui)이 켜져 있으면 돌지 않습니다.
"""
import asyncio
import json
import random
import shutil
import sys
import time

import rank_metric_eval as rank
import variance_eval as V
from paper_research_agent import agent_eval as AE, agents, kb_ask, memory, reading
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp

OUT = V.ROOT / "eval/runs/after_fix"
DATA = V.ROOT / "data/agent"
# 비교 이름: (질문 파일, 채점에 쓰는 묶음, 조건들, 순서 시드, 시험 실행의 질문 수)
PLAN = {"5b": ("questions_5b.json", "5b", ("before", "after"), (1, 2, 3), 2),
        "3-4": ("questions_34.json", "3-4", ("kb_ask", "agent_chain"), (1, 2), 2),
        "3-4b": ("questions_34b.json", "3-4b", ("kb_ask", "agent_chain"), (1, 2), 1),
        "4": ("questions_4.json", "4", ("base", "memory"), (1, 2), 2),
        "rank": ("rank_questions_b.json", None, ("after",), (1, 2), 3)}


def jobs(pilot: bool):
    for name, (file, _, conditions, seeds, few) in PLAN.items():
        entries = AE.load_questions(DATA / file)
        for seed in seeds[:1] if pilot else seeds:
            order = list(entries)
            random.Random(seed).shuffle(order)
            for c in conditions:
                yield name, c, seed, order[:few] if pilot else order


async def main(pilot: bool) -> None:
    out = OUT / "pilot" if pilot else OUT
    out.mkdir(parents=True, exist_ok=True)
    stop = OUT / "STOP"
    stop.unlink(missing_ok=True)
    db = OUT / "feedback.db"  # 원래 저장소에 임베딩 캐시가 쓰이지 않게 사본을 씁니다
    if not db.exists():
        shutil.copy(memory.DEFAULT_DB, db)
    kb = kb_ask.KnowledgeBase()
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        for name, c, seed, order in jobs(pilot):
            path = out / f"{name}_{c}_s{seed}.jsonl"
            done = AE.read_run(path)
            if len(done) == len(order):
                continue
            more = {"catalog": catalog} if c == "after" else {}
            if c == "memory":
                more["lessons"] = memory.Lessons(memory.Memory(db), "retrieve", exclude_same=True)
            agent = None if c == "kb_ask" else agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True,
                                                            hints=True, chain=True, **more)
            V.fresh()
            for i, e in enumerate(order):
                if e["id"] in done:
                    continue
                if stop.exists() or V.ui_running():
                    print("STOP", "화면(kb-ui)이 켜져 있습니다" if V.ui_running() else "", flush=True)
                    return
                t0 = time.perf_counter()
                rec = AE.run_kb_ask(kb, e) if agent is None else await AE.run_agent(agent, e)
                rec.update(at=time.strftime("%Y-%m-%d %H:%M:%S"), position=i, wall=round(time.perf_counter() - t0, 1))
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(name, c, seed, i + 1, len(order), e["id"], rec["status"], rec["wall"], flush=True)
    print("DONE", flush=True)


# ---------- 집계: 질문마다 순서별 점수를 평균하고, 질문 단위로 부트스트랩 ----------

def stat(values: list) -> dict:
    return {"n": len(values), "mean": AE.mean(values), "ci": AE.bootstrap(values)}


def compare(a: dict, b: dict, ids) -> dict:
    """a, b: {질문: 순서별 평균}. 뒤 조건에서 앞 조건을 뺀 차이."""
    ids = [i for i in ids if i in a and i in b]
    return {"first": stat([a[i] for i in ids]), "second": stat([b[i] for i in ids]), "diff": stat([b[i] - a[i] for i in ids])}


def analyse(out) -> dict:
    kb, result = kb_ask.KnowledgeBase(), {}
    for name, (file, suite, conditions, seeds, _) in PLAN.items():
        entries = AE.load_questions(DATA / file)
        runs = {(c, s): AE.read_run(out / f"{name}_{c}_s{s}.jsonl") for c in conditions for s in seeds}
        ids = [e["id"] for e in entries]
        if any(set(r) != set(ids) for r in runs.values()):
            print(name, "덜 끝남:", {f"{c}_s{s}": len(r) for (c, s), r in runs.items()})
            continue
        res = {"errors": sum(r["status"] == "error" for run in runs.values() for r in run.values()),
               "minutes": sum(r["wall"] for run in runs.values() for r in run.values()) / 60}
        if suite is None:
            path = out / "judged.json"  # {시드: {id: 0 또는 1}}. 값이 없는 질문에 모델이 답을 썼을 때 읽고 적음
            judged = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            f1 = {}
            for s in seeds:
                for e in entries:
                    rec = runs["after", s][e["id"]]
                    if e["kind"] == "nodata" and rec["status"] != "no_value" and e["id"] not in judged.get(str(s), {}):
                        print("판정 필요", s, e["id"], e["question"], "->", rec["answer"][:400])
                        judged.setdefault(str(s), {})[e["id"]] = 0
                    f1.setdefault(e["id"], []).append(rank.grade(kb, e, rec, judged.get(str(s), {}))["f1"])
            res["f1"] = stat([AE.mean(v) for v in f1.values()])
            res["by_seed"] = [AE.mean([v[k] for v in f1.values()]) for k in range(len(seeds))]
            res["by_kind"] = {k: stat([AE.mean(f1[e["id"]]) for e in entries if e["kind"] == k]) for k in dict.fromkeys(e["kind"] for e in entries)}
            res["below_1"] = {i: v for i, v in f1.items() if min(v) < 1}
            result[name] = res
            continue
        f1 = {}
        for (c, s), run in runs.items():
            empty = {k: {} for k in AE.SUITES[suite]["runs"]}
            rows = AE.condition_rows(kb, entries, {**empty, c: run}, suite)[c]
            f1[c, s] = {r["id"]: r["score"]["f1"] for r in rows if r["score"] is not None}
        avg = {c: {i: AE.mean([f1[c, s][i] for s in seeds]) for i in f1[c, seeds[0]]} for c in conditions}
        a, b = conditions
        res["f1"] = compare(avg[a], avg[b], ids)
        res["by_seed"] = {s: [AE.mean(list(f1[c, s].values())) for c in conditions] for s in seeds}
        res["groups"] = {g: compare(avg[a], avg[b], [e["id"] for e in entries if m(e)])
                         for g, m in AE.SUITES[suite].get("groups", {}).items()}
        res["moved"] = {c: sum(len({f1[c, s][i] for s in seeds}) > 1 for i in avg[c]) for c in conditions}
        if name == "4":  # 첫 답에서 코드 Verifier가 실패를 낸 질문. Verifier까지 가지 않은 회차가 있는 질문은 제외
            fail = {c: {i: [AE.first_verdict(runs[c, s][i]) for s in seeds] for i in ids} for c in conditions}
            ok = [i for i in ids if all(v is not None for c in conditions for v in fail[c][i])]
            res["first_failed"] = compare(*({i: AE.mean([float(bool(v)) for v in fail[c][i]]) for i in ok} for c in conditions), ok)
        result[name] = res
    return result


def report(out) -> None:
    r = analyse(out)
    (out / "report.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    t = lambda x: f'{x["mean"]:.2f} [{x["ci"][0]:.2f}, {x["ci"][1]:.2f}]'
    for name, x in r.items():
        print(f'\n{name}: {x["minutes"]:.0f}분, 오류 {x["errors"]}, 순서별', x["by_seed"], "순서에 따라 점수가 바뀐 질문", x.get("moved", ""))
        if "diff" not in x["f1"]:
            print("  F1", t(x["f1"]), {k: t(v) for k, v in x["by_kind"].items()}, x["below_1"])
            continue
        for g, c in {"F1 전체": x["f1"], **x["groups"], **({"첫 답 실패": x["first_failed"]} if "first_failed" in x else {})}.items():
            print(f'  {g} ({c["diff"]["n"]}개): {t(c["first"])} / {t(c["second"])}, 차이 {c["diff"]["mean"]:+.3f} '
                  f'[{c["diff"]["ci"][0]:+.3f}, {c["diff"]["ci"][1]:+.3f}]')


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(OUT)
    else:
        asyncio.run(main(sys.argv[1] == "pilot"))

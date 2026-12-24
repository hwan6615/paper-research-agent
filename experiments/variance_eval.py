"""같은 질문을 다시 물었을 때 답이 얼마나 달라지는지 잽니다. 질문은 5단계의 66개(questions_5b.json)입니다.

  python experiments/variance_eval.py run [--pilot]     질문마다 저장하고, 다시 부르면 이어서 합니다
  python experiments/variance_eval.py report [--pilot]  저장된 기록만 읽어 집계합니다(모델을 쓰지 않음)
  touch eval/runs/variance/STOP                         돌던 질문까지만 하고 멈춥니다(컴퓨터를 바로 꺼도 됩니다)

회차마다 모델을 내리고 시작해, 앞 회차가 남긴 캐시가 섞이지 않게 합니다.
화면(kb-ui)이 켜져 있으면 돌지 않습니다. 화면의 질문이 같은 모델을 쓰면 캐시와 시간이 섞이기 때문입니다.
"""
import asyncio
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_research_agent import agent_eval, agents, kb_ask, llm, reading  # noqa: E402
from paper_research_agent.mcp_client import KBClient  # noqa: E402
from paper_research_agent.mcp_server import mcp  # noqa: E402

OUT = ROOT / "eval/runs/variance"
QUESTIONS = ROOT / "data/agent/questions_5b.json"
# (이름, 에이전트, 순서 시드(None이면 파일 순서), 질문마다 모델을 새로 올림, 질문 수)
RUNS = [("same_1", "after", None, False, 66), ("same_2", "after", None, False, 66),
        *[(f"after_s{s}", "after", s, False, 66) for s in (1, 2, 3)],
        *[(f"before_s{s}", "before", s, False, 66) for s in (1, 2, 3)],
        ("cold_1", "after", None, True, 66), ("cold_2", "after", None, True, 20)]
PILOT = [("same_1", "after", None, False, 10), ("same_2", "after", None, False, 10),
         ("cold_1", "after", None, True, 10), ("cold_2", "after", None, True, 10)]


def loaded() -> list:
    import urllib.request
    with urllib.request.urlopen(llm.URL.replace("/api/chat", "/api/ps"), timeout=30) as r:
        return [m["name"] for m in json.load(r)["models"]]


def fresh() -> None:
    """두 모델을 모두 내리고, 정말 내려갔는지 봅니다."""
    for model in loaded():
        llm.unload(model)
    for _ in range(20):
        if not loaded():
            return
        time.sleep(1)
    raise SystemExit(f"모델이 내려가지 않습니다: {loaded()}")


def ui_running() -> bool:
    import socket
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", 8765)) == 0


async def main(pilot: bool) -> None:
    out = OUT / "pilot" if pilot else OUT
    out.mkdir(parents=True, exist_ok=True)
    stop = OUT / "STOP"
    stop.unlink(missing_ok=True)
    if ui_running():
        raise SystemExit("화면(kb-ui)이 켜져 있습니다. 끄고 다시 실행하세요")
    entries = agent_eval.load_questions(QUESTIONS)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        for name, kind, seed, cold, count in PILOT if pilot else RUNS:
            order = list(entries)
            if seed is not None:
                random.Random(seed).shuffle(order)
            order = order[:count]
            path = out / f"{name}.jsonl"
            done = agent_eval.read_run(path)
            if len(done) == len(order):
                continue
            if done and name.startswith("same"):  # 순서가 끊기면 견줄 수 없으므로 처음부터
                path.unlink()
                done = {}
            agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True, chain=True,
                                 **({"catalog": catalog} if kind == "after" else {}))
            fresh()
            if done and not cold:  # 이어서 할 때는 바로 앞 질문을 한 번 물어 캐시를 비슷하게 만듭니다(저장하지 않음)
                await agent_eval.run_agent(agent, order[len(done) - 1])
            for i, e in enumerate(order):
                if e["id"] in done:
                    continue
                if stop.exists() or ui_running():
                    print("STOP", "화면(kb-ui)이 켜져 있습니다" if ui_running() else "", flush=True)
                    return
                t0 = time.perf_counter()
                if cold:
                    fresh()
                rec = await agent_eval.run_agent(agent, e)
                rec.update(at=time.strftime("%Y-%m-%d %H:%M:%S"), position=i, resumed=bool(done), wall=round(time.perf_counter() - t0, 1))
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(name, i + 1, len(order), e["id"], rec["status"], rec["wall"], flush=True)
    print("DONE", flush=True)


# ---------- 집계 ----------

STAGES = ("route", "first_plan", "plan", "rows", "draft", "retry")  # 앞에서부터 처음 달라진 단계
STAGE_KO = {"route": "Router", "first_plan": "섞인 질문의 첫 질의", "plan": "질의", "rows": "조회한 행",
            "draft": "첫 답의 문장", "retry": "다시 쓰기"}


def stage_values(rec: dict) -> dict:
    first = rec["drafts"][0] if rec["drafts"] else {}
    return {"route": rec.get("decision"), "first_plan": (rec.get("chain") or {}).get("plan"), "plan": first.get("plan"),
            "rows": first.get("given"), "draft": first.get("answer"), "retry": rec["answer"]}


def compare(a: dict, b: dict, rows_a: dict, rows_b: dict) -> dict:
    """두 회차에 모두 있는 질문에서 최종 답, 인용한 방법, 상태가 같은 수와 처음 달라진 단계."""
    ids = [i for i in a if i in b]
    out = {"n": len(ids), "answer": 0, "cited": 0, "status": 0, "f1": 0, "stages": dict.fromkeys(STAGES, 0), "differ": []}
    for i in ids:
        out["answer"] += a[i]["answer"] == b[i]["answer"]
        out["cited"] += rows_a[i]["cited"] == rows_b[i]["cited"]
        out["status"] += a[i]["status"] == b[i]["status"]
        out["f1"] += rows_a[i]["score"] == rows_b[i]["score"]
        va, vb = stage_values(a[i]), stage_values(b[i])
        stage = next((s for s in STAGES if va[s] != vb[s]), None)
        if stage:
            out["stages"][stage] += 1
            out["differ"].append([i, stage])
    return out


def analyse(out: Path) -> dict:
    kb = kb_ask.KnowledgeBase()
    entries = agent_eval.load_questions(QUESTIONS)
    runs = {name: agent_eval.read_run(out / f"{name}.jsonl") for name, *_ in RUNS}
    runs = {n: r for n, r in runs.items() if r}
    kinds = {name: kind for name, kind, *_ in RUNS}
    rows = {}
    for name, run in runs.items():
        table = agent_eval.condition_rows(kb, entries, {"before": {}, "after": {}, kinds[name]: run}, "5b")
        rows[name] = {r["id"]: r for r in table[kinds[name]]}
    f1 = {n: {i: r["score"]["f1"] for i, r in rs.items() if r["score"] is not None} for n, rs in rows.items()}
    result = {"runs": {n: {"n": len(rs), "f1": agent_eval.mean(list(f1[n].values())),
                           "tool_ok": agent_eval.mean([float(r["tool_ok"]) for r in rs.values()]),
                           "args_ok": agent_eval.mean([float(r["args_ok"]) for r in rs.values()]),
                           "wall": sum(runs[n][i].get("wall", 0) for i in runs[n])} for n, rs in rows.items()}, "pairs": {}}
    names = list(runs)
    for x, a in enumerate(names):
        for b in names[x + 1:]:
            if kinds[a] == kinds[b]:
                result["pairs"][f"{a} / {b}"] = compare(runs[a], runs[b], rows[a], rows[b])
    seeds = [s for s in (1, 2, 3) if len(f1.get(f"after_s{s}", {})) == len(f1.get(f"before_s{s}", {})) == len(entries)]
    if seeds:
        diffs = {s: {i: f1[f"after_s{s}"][i] - f1[f"before_s{s}"][i] for i in f1[f"after_s{s}"]} for s in seeds}
        per_seed = {s: {"diff": agent_eval.mean(list(d.values())), "ci": agent_eval.bootstrap(list(d.values()))} for s, d in diffs.items()}
        avg = [agent_eval.mean([diffs[s][e["id"]] for s in seeds]) for e in entries]
        result["effect"] = {"per_seed": per_seed, "mean": agent_eval.mean(avg), "ci": agent_eval.bootstrap(avg), "n": len(avg)}
    for kind in ("after", "before"):  # 순서를 바꾼 세 번에서 점수가 움직인 질문
        s = [f1[f"{kind}_s{k}"] for k in (1, 2, 3) if len(f1.get(f"{kind}_s{k}", {})) == len(entries)]
        if len(s) > 1:
            result[f"moved_{kind}"] = {i: [round(r[i], 2) for r in s] for i in s[0] if len({r[i] for r in s}) > 1}
    return result


def report(out: Path) -> None:
    r = analyse(out)
    (out / "report.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print("| 회차 | 질문 | F1 | 질의 이름 | 인자 | 분 |\n| --- | --- | --- | --- | --- | --- |")
    for n, v in r["runs"].items():
        print(f"| {n} | {v['n']} | {v['f1']:.3f} | {v['tool_ok']:.2f} | {v['args_ok']:.2f} | {v['wall'] / 60:.1f} |")
    print("\n| 두 회차 | 질문 | 답 같음 | 인용 같음 | 상태 같음 | 점수 같음 | 처음 달라진 단계 |\n| --- | --- | --- | --- | --- | --- | --- |")
    for n, v in r["pairs"].items():
        stages = ", ".join(f"{STAGE_KO[s]} {c}" for s, c in v["stages"].items() if c)
        print(f"| {n} | {v['n']} | {v['answer']} | {v['cited']} | {v['status']} | {v['f1']} | {stages} |")
    if "effect" in r:
        e = r["effect"]
        for s, v in e["per_seed"].items():
            print(f"\n순서 {s}: 고친 뒤 - 고치기 전 {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]", end="")
        print(f"\n세 번 평균 {e['mean']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}] (질문 {e['n']}개)")
    for k in ("moved_after", "moved_before"):
        if k in r:
            print(k, r[k])


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report(OUT / "pilot" if "--pilot" in sys.argv else OUT)
    else:
        asyncio.run(main("--pilot" in sys.argv))

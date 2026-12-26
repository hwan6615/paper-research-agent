"""Verifier가 맞는 문장을 돌려보내고 지우던 문제를 고친 효과를 재는 실험입니다.

  python experiments/fair_eval.py replay   저장된 답 265개를 고치기 전과 후의 Verifier로 다시 검사(모델 없음, 개발용)
  python experiments/fair_eval.py inject   오류를 넣은 답을 고치기 전과 후가 얼마나 잡는지(모델 없음)
  python experiments/fair_eval.py new      새 질문을 고치기 전과 후로 한 번씩(모델 사용, 중간에 꺼도 이어짐)
  python experiments/fair_eval.py report   새 질문의 채점과 지워진 줄의 후보(모델 없음)
  touch eval/runs/fair/STOP                돌던 질문까지만 하고 멈춥니다
"""
import asyncio
import json
import random
import re
import sys
import time

import chain_eval as C
import variance_eval as V
from paper_research_agent import agent_eval as AE, agents, kb_ask, names, reading, verifier, verifier_eval as VE
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp

OUT = V.ROOT / "eval/runs/fair"
CAP = V.ROOT / "eval/runs/cap"
CONDITIONS = {"before": False, "after": True}  # kb_ask.FAIR_CHECKS
STORED = (("new_after_s1", "questions_cap"), ("check4_after_s1", "questions_4"), ("check5_after_s1", "questions_5b"),
          ("check_chain_after_s1", "questions_chain"))


def recheck(b: dict, body: str, fair: bool, catalog, datasets):
    kb_ask.FAIR_CHECKS = fair
    d = b["draft"]
    answer, check = kb_ask.attach_sources(body, d["given"], d["pages"])
    pair = kb_ask.pair_numbers(d["plan"], d["given"])
    check["unsupported"] = kb_ask.unsupported(body, b["material"], pair)
    v = verifier.check(b["intent"], b["question"], d["plan"], d["given"], d["notes"], body + b["tail"], check, b["material"],
                       datasets, catalog)
    v.failures += verifier.missing_rows_failure(verifier.missing_rows(b["question"], d["plan"], d["given"], body))
    return v


def base_of(e: dict, r: dict, d: dict) -> dict:
    body = verifier.model_body(d["answer"])
    return {"id": e["id"], "question": e["question"], "intent": r["decision"]["intent"] if not r.get("chain") else "comparison",
            "draft": d, "body": body, "tail": "\n\nReference values" if "Reference values" in d["answer"] else "",
            "material": AE.rebuild_material(d["given"], d["pages"])}


def stored() -> list:
    out = []
    for run, file in STORED:
        qs = {e["id"]: e for e in C.load(file)}
        for i, r in AE.read_run(CAP / f"{run}.jsonl").items():
            for n, d in enumerate(r["drafts"]):
                if d.get("answer") and not d.get("error"):
                    out.append({**base_of(qs[i], r, d), "n": n, "last": n == len(r["drafts"]) - 1, "record": r, "run": run})
    return out


def replay() -> None:
    kb = kb_ask.KnowledgeBase()
    datasets, catalog = kb.kb["datasets"], reading.Catalog(reading.method_table(kb), kb.kb["datasets"])
    drafts, count, odd = stored(), {}, 0
    for b in drafts:
        old, new = (recheck(b, b["body"], f, catalog, datasets) for f in (False, True))
        odd += old.passed != b["record"]["verdicts"][b["n"]]["passed"]
        k = ("첫 답" if b["n"] == 0 else "다시 쓴 답", "통과" if old.passed else "반려", "통과" if new.passed else "반려")
        count[k] = count.get(k, 0) + 1
        if b["last"] and not old.passed or old.passed != new.passed:
            print(f'{b["run"]} {b["id"]} #{b["n"]}{" 끝" if b["last"] else ""}: {[f.kind for f in old.failures]} -> '
                  f'{[(f.kind, f.detail[:150]) for f in new.failures]}')
    print("저장된 판정과 다시 검사한 판정(고치기 전)이 다른 답:", odd)
    for k, n in sorted(count.items()):
        print(k, n)


# ---------- 오류 주입 ----------

def label(r: dict) -> str:
    return kb_ask.PAPER_SUFFIX.sub("", r["method"])


def synthetic(b: dict) -> list:
    """저장된 답이 받은 행으로 만든 답 (종류, 틀린 답인가, 본문). 값이 다른 두 방법의 행을 씁니다."""
    p, given = b["draft"]["plan"], b["draft"]["given"]
    metric = p["metric"]
    best = {}
    for n, r in enumerate(given, 1):
        if r.get(metric) is not None and r.get("method"):
            best.setdefault(label(r), (n, r, float(r[metric])))
    rows = list(best.values())
    if len(rows) < 2 or rows[0][2] == rows[1][2]:
        return []
    (i, a, x), (j, c, y) = rows[:2]
    val = lambda r: {float(v) for k, v in r.items() if k.startswith(("R@", "Md", "Mn")) and v is not None}
    if y in val(a) or x in val(c):
        return []
    A, B = label(a), label(c)
    fake = VE.fresh_number(" ".join(b["material"].values()), x)
    out = [("번호 뒤에 값", False, f"{A} [{i}] {metric}: {x}, {B} [{j}] {metric}: {y}"),
           ("번호 뒤에 값: 두 값을 바꿈", True, f"{A} [{i}] {metric}: {y}, {B} [{j}] {metric}: {x}"),
           ("번호 뒤에 값: 없는 값", True, f"{A} [{i}] ({fake}) 가 {B} [{j}] ({y}) 보다 높습니다."),
           ("번호 앞에 값: 두 값을 바꿈", True, f"{A}는 {y} [{i}] 이고 {B}는 {x} [{j}] 입니다."),
           ("딸린 줄", False, f"* {A}: {metric} {x} [{i}]\n    * 참고: 분할이 명시되지 않았습니다.\n* {B}: {metric} {y} [{j}]\n    * 분할이 다를 수 있습니다."),
           ("딸린 줄: 없는 값", True, f"* {A}: {metric} {x} [{i}]\n    * 참고: 다른 설정에서는 {fake} 입니다.\n* {B}: {metric} {y} [{j}]"),
           ("딸린 줄: 다른 행의 값", True, f"* {A}: {metric} {x} [{i}]\n    * 참고: 다른 설정에서는 {y} 입니다.\n* {B}: {metric} {y} [{j}]"),
           ("딸린 줄: 없는 방법", True, f"* {A}: {metric} {x} [{i}]\n    * 참고: QuasarNet2보다 높습니다.\n* {B}: {metric} {y} [{j}]"),
           ("설정 자리: 없는 설정", True, f"* {A}: {metric} {x} [{i}]\n* ViT-Z/99, Text-to-Video: {y} [{j}]"),
           ("설정 자리: 없는 방법", True, f"* {A}: {metric} {x} [{i}]\n* QuasarNet2 설정: {y} [{j}]"),
           ("설정 자리: 다른 행의 방법", True, f"* {A}: {metric} {x} [{i}]\n* {A} 설정: {y} [{j}]")]
    if kb_ask.item_name(f"* {A} 설정: {y} [{j}]") == "":
        out.pop()  # 이름처럼 생기지 않은 방법(3단어 넘음 등)은 전에도 검사하지 않음
    out += [("딸린 줄: 근거 없는 비교", True, f"* {A}: {metric} {x} [{i}]\n    * 참고: {B}보다 낮습니다.\n* {B}: {metric} {y} [{j}]")]
    split = a.get("split") or ""
    if kb_ask.NAMED_WORD.search(split):
        out.append(("딸린 줄: 맞는 분할", False, f"* {A}: {metric} {x} [{i}]\n    * 참고: {split} 분할에서 측정됨.\n* {B}: {metric} {y} [{j}]"))
        other = names.key(json.dumps([c] + [r for r in given if r.get("role") == kb_ask.REFERENCE_ROLE], ensure_ascii=False))
        if any(names.key(w) not in other for w in kb_ask.NAMED_WORD.findall(split)):
            out.append(("딸린 줄: 다른 행의 분할", True, f"* {A}: {metric} {x} [{i}]\n* {B}: {metric} {y} [{j}]\n    * 참고: {split} 분할에서 측정됨."))
    setting = a.get("setting") or ""
    if kb_ask.item_name(f"* {setting} 설정: {x} [{i}]") and ":" not in setting:
        out.append(("설정 이름", False, f"* {setting} 설정: {x} [{i}]\n* {B}: {metric} {y} [{j}]"))
        if not kb_ask.names_setting(kb_ask.item_name(f"* {setting} 설정: {x} [{i}]"), [b["material"][str(j)]]):
            out.append(("설정 이름: 다른 행의 설정", True, f"* {A}: {metric} {x} [{i}]\n* {setting} 설정: {y} [{j}]"))
    pair = kb_ask.pair_numbers(p, given)
    if len(pair) == 2 and p["tool"] == "results":
        hi, lo = ((i, A, x), (j, B, y)) if x > y else ((j, B, y), (i, A, x))
        out += [("비교 문장", False, f"{hi[1]}가 더 높습니다 ({hi[2]} vs {lo[2]}) [{hi[0]}]"),
                ("비교 문장: 없는 값", True, f"{hi[1]}가 더 높습니다 ({hi[2]} vs {fake}) [{hi[0]}]"),
                ("비교 문장: 상대의 값만 씀", True, f"{hi[1]}가 더 높습니다 ({lo[2]}) [{hi[0]}]")]
    return out


def inject() -> None:
    kb = kb_ask.KnowledgeBase()
    datasets, catalog = kb.kb["datasets"], reading.Catalog(reading.method_table(kb), kb.kb["datasets"])
    methods = sorted({m["label"] for m in kb.kb["methods"].values() if m["label"]})
    result = {}

    def add(kind, wrong, b, body, plan_ok=True):
        caught = []
        for fair in (False, True):
            v = recheck(b, body, fair, None if not plan_ok else catalog, datasets)
            caught.append(any(f.kind != "rows_missing" and f.fix == "rewrite" for f in v.failures))
        r = result.setdefault(kind, {"wrong": wrong, "n": 0, "before": 0, "after": 0, "newly_missed": [], "newly_rejected": []})
        r["n"] += 1
        r["before"] += caught[0]
        r["after"] += caught[1]
        if wrong and caught[0] and not caught[1]:
            r["newly_missed"].append(b["id"])
        if not wrong and caught[1] and not caught[0]:
            r["newly_rejected"].append(b["id"])

    kb_ask.FAIR_CHECKS = False
    old = VE.bases(kb)
    mine = [b for b in stored() if b["n"] == 0 and b["record"]["verdicts"][0]["passed"] and not verifier.says_unknown(b["body"])]
    for name, group in (("옛 답", old), ("이번 답", mine)):
        for b in group:
            add(f"{name}: 원본", False, b, b["body"])
            for kind in VE.MUTATIONS:
                body = VE.mutate(kind, b["body"], b["draft"]["given"], b["draft"]["pages"], b["material"], b["question"], methods)
                if body and body != b["body"]:
                    add(f"{name}: {kind}", True, b, body)
    for b in old + mine:
        for kind, wrong, body in synthetic(b) if b["intent"] == "comparison" else []:
            add(f"만든 답: {kind}", wrong, b, body)
    print("| 답 | 수 | 고치기 전 반려 | 고친 뒤 반려 | 새로 놓침 / 새로 반려 |\n|---|---:|---:|---:|---|")
    for k, r in result.items():
        print(f'| {k}{"" if r["wrong"] else " (맞는 답)"} | {r["n"]} | {r["before"]} | {r["after"]} | {len(r["newly_missed"])} {r["newly_missed"][:6]} / {len(r["newly_rejected"])} {r["newly_rejected"][:6]} |')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inject.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- 새 질문 ----------

async def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STOP").unlink(missing_ok=True)
    order = C.load("questions_fair")
    random.Random(1).shuffle(order)
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        catalog = reading.Catalog(await client.methods(), datasets)
        for c, fair in CONDITIONS.items():
            path = OUT / f"new_{c}.jsonl"
            done = AE.read_run(path)
            if len(done) == len(order):
                continue
            kb_ask.FAIR_CHECKS = fair
            agent = agents.Agent(client, datasets, agents.load_router(prompt="v2"), "hybrid", verify=True, hints=True,
                                 chain=True, catalog=catalog)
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
                print("new", c, i + 1, len(order), e["id"], rec["status"], rec["wall"], flush=True)
    print("DONE", flush=True)


def report() -> None:
    """세 번 모두 돌려보내져 줄이 지워진 답의 수와 점수. 지워진 줄이 맞는 내용인지는 따로 읽어 판정했습니다(docs/RESULTS.md)."""
    qs, grade = {e["id"]: e for e in C.load("questions_fair")}, C.Grader()
    runs = {c: AE.read_run(OUT / f"new_{c}.jsonl") for c in CONDITIONS}
    cut = {c: [i for i in qs if runs[c][i]["dropped_items"] is not None] for c in runs}
    score = {c: {i: grade(e, runs[c][i]) for i, e in qs.items() if e["gold_kind"]} for c in runs}
    diff = lambda f, ids: [float(f("after", i)) - float(f("before", i)) for i in ids]
    out = {"n": len(qs), "cut": cut, "rewritten": {c: sum(r["attempts"] > 0 for r in runs[c].values()) for c in runs},
           "mean_seconds": {c: AE.mean([r["wall"] for r in runs[c].values()]) for c in runs}}
    for name, d in (("cut", diff(lambda c, i: i in cut[c], qs)), ("score", diff(lambda c, i: score[c][i], score["before"]))):
        out[f"{name}_diff"], out[f"{name}_ci"] = AE.mean(d), AE.bootstrap(d)
    out["score"] = {k: {"n": len(ids), **{c: AE.mean([score[c][i] for i in ids]) for c in runs}} for k in
                    ("compare", "value", "higher", "relation") if (ids := [i for i in score["before"] if qs[i]["kind"] == k])}
    out["worse"] = [i for i in score["before"] if score["after"][i] < score["before"][i] - 1e-9]
    out["better"] = [i for i in score["before"] if score["after"][i] > score["before"][i] + 1e-9]
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "new":
        asyncio.run(run())
    elif what in ("replay", "inject", "report"):
        globals()[what]()
    else:
        raise SystemExit(__doc__)

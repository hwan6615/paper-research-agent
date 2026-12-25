"""저장된 4단계와 5단계 기록을 새 채점(answer_score: 답의 결론과 수치)으로 다시 채점해 옛 점수(인용의 F1)와 견줍니다.
모델을 쓰지 않습니다. 옛 측정은 그때의 그래프로 채점합니다(git archive 12829d4 | tar -x -C eval/runs/memory_cause/old).

  python experiments/rescore_eval.py       결과를 화면과 eval/runs/rescore.json에 냅니다
"""
import json
from pathlib import Path

from paper_research_agent import agent_eval as AE, answer_score, kb_ask

ROOT = Path(__file__).resolve().parents[1]
RUNS, FIX = ROOT / "eval/runs", ROOT / "eval/runs/after_fix"
# 이름: (질문, 옛 그래프인가, 앞 조건의 기록들, 뒤 조건의 기록들)
SETS = {
    "4단계 옛 측정": ("4", True, [RUNS / "agent_eval4_base.jsonl"], [RUNS / "agent_eval4_memory.jsonl"]),
    "4단계 새 측정": ("4", False, *[[FIX / f"4_{c}_s{s}.jsonl" for s in (1, 2)] for c in ("base", "memory")]),
    "5단계 옛 측정": ("5b", True, *[[RUNS / f"variance/{c}_s{s}.jsonl" for s in (1, 2, 3)] for c in ("before", "after")]),
    "5단계 새 측정": ("5b", False, *[[FIX / f"5b_{c}_s{s}.jsonl" for s in (1, 2, 3)] for c in ("before", "after")])}


def old_kb() -> kb_ask.KnowledgeBase:
    here = kb_ask.KB
    kb_ask.KB = RUNS / "memory_cause/old/kb"
    try:
        return kb_ask.KnowledgeBase()
    finally:
        kb_ask.KB = here


def f1_of(kb, entry: dict, rec: dict) -> float:
    d = rec["drafts"][-1] if rec["drafts"] else None
    keys = AE.cited_keys(rec["answer"], d["given"], d["pages"]) if d else set()
    return AE.score(keys, AE.gold(kb, entry)["keys"])["f1"]


def stat(a: dict, b: dict, ids: list) -> dict:
    diff = [b[i] - a[i] for i in ids]
    return {"n": len(ids), "first": AE.mean([a[i] for i in ids]), "second": AE.mean([b[i] for i in ids]),
            "diff": AE.mean(diff), "ci": AE.bootstrap(diff)}


def main() -> None:
    kbs = {True: old_kb(), False: kb_ask.KnowledgeBase()}
    scorers, result = {k: answer_score.Scorer(v) for k, v in kbs.items()}, {}
    for name, (suite, old, *sides) in SETS.items():
        entries = AE.load_questions(ROOT / f"data/agent/questions_{suite}.json")
        kinds = {e["id"]: (answer_score.question_of(e) or (None,))[0] for e in entries}
        f1, new, strict, flips = [], [], [], []
        for paths in sides:
            runs = [AE.read_run(p) for p in paths]
            assert all(set(r) == set(kinds) for r in runs), name
            a, b, c, flip = {}, {}, {}, {"만점인데 틀림": 0, "깎였는데 맞음": 0, "0점인데 맞음": 0}
            for e in entries:
                i, x, y, z = e["id"], [], [], []
                for r in runs:
                    x.append(f1_of(kbs[old], e, r[i]))
                    s = scorers[old].score(e, r[i]["answer"]) if kinds[i] else None
                    y.append(float(s["ok"]) if s else x[-1])
                    z.append(float(s["ok"] and s.get("best_given", True)) if s else x[-1])
                    if s:
                        flip["만점인데 틀림"] += (x[-1] == 1 and not s["ok"]) / len(runs)
                        flip["깎였는데 맞음"] += (0 < x[-1] < 1 and s["ok"]) / len(runs)
                        flip["0점인데 맞음"] += (x[-1] == 0 and s["ok"]) / len(runs)
                a[i], b[i], c[i] = AE.mean(x), AE.mean(y), AE.mean(z)
            f1.append(a), new.append(b), strict.append(c), flips.append(flip)
        groups = {"전체": list(kinds), "새 채점 대상": [i for i in kinds if kinds[i]],
                  **{k: [i for i in kinds if kinds[i] == k] for k in answer_score.KINDS}}
        result[name] = {"flips": flips, **{g: {"old": stat(*f1, ids), "new": stat(*new, ids), "strict": stat(*strict, ids)}
                                           for g, ids in groups.items()}}
        print(f"\n{name}  바뀐 답(순서 평균): {flips}")
        for g in groups:
            t = lambda s: f'{s["first"]:.3f} -> {s["second"]:.3f} ({s["diff"]:+.3f} [{s["ci"][0]:+.3f}, {s["ci"][1]:+.3f}])'
            x = result[name][g]
            print(f'  {g} {x["old"]["n"]}개 | 옛 {t(x["old"])} | 새 {t(x["new"])} | 엄격 {t(x["strict"])}')
    (RUNS / "rescore.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

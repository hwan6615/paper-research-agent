"""질의 고르기 채점. 조건마다 모델 출력 그대로와 코드 보정을 거친 것을 함께 잽니다. 프로젝트 환경에서 돌립니다.

    uv run python finetune/score.py dev --outputs base=dev_base.jsonl [lora=dev_lora.jsonl] --out eval/runs/x.json

- 질의 정확: 그 의도에서 쓰는 칸이 모두 맞음. 이름은 문자열이 아니라 이은 대상(방법, 데이터셋)으로 견줍니다.
- 같은 행: 그 질의로 그래프를 조회한 결과(행과 논문)가 정답 질의와 같음.
- 코드 보정 없는 조건은 지금 코드의 이름 잇기를, 보정 조건은 한글 별칭표를 씁니다(finetune/linking.py).
"""
import argparse
import json
import re
from pathlib import Path

import evalset
import linking
from paper_research_agent import kb_ask
from paper_research_agent.agent_eval import bootstrap, mean

FIELDS = {"comparison": ("tool", "method", "other_method", "dataset", "metric", "direction"),
          "relation": ("tool", "method", "other_method"),
          "explanation": ("method", "other_method")}


def parse(text: str):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def linked(linker, plan: dict) -> dict:
    return {"method": linker.method(plan.get("method")), "other_method": linker.method(plan.get("other_method")),
            "dataset": linker.dataset(plan.get("dataset"))}


def grade(row: dict, plan: dict, linker) -> dict:
    """{칸: 맞음}. plan이 None(JSON 오류)이면 모두 틀림."""
    gold, want = row["gold"], row["entity"]
    fields = FIELDS[row["intent"]]
    if plan is None:
        return {f: False for f in fields}
    got = linked(linker, plan)
    out = {}
    for f in fields:
        if f in ("tool", "metric", "direction"):
            out[f] = plan.get(f) == gold[f]
        else:
            out[f] = got[f] == want[f]
    if gold["tool"] == "best" == plan.get("tool"):
        out["method"] = True  # best는 method를 쓰지 않습니다.
    if want.get("other_method"):  # 두 방법 비교는 순서가 상관없습니다.
        same = {got["method"], got["other_method"]} == {want["method"], want["other_method"]}
        out["method"] = out["other_method"] = same
    return out


class Executor:
    """질의를 실제로 조회해 행과 논문을 견줍니다."""

    def __init__(self, kb):
        self.kb, self.cache = kb, {}

    def rows(self, plan: dict, ids: dict) -> str:
        label = lambda mid: self.kb.kb["methods"][mid]["label"]
        query = {"tool": plan["tool"],
                 "method": label(ids["method"]) if ids["method"] else plan.get("method"),
                 "other_method": label(ids["other_method"]) if ids["other_method"] else None,
                 "dataset": self.kb.kb["datasets"][ids["dataset"]][0] if ids["dataset"] else None,
                 "metric": plan.get("metric", "R@1"), "direction": plan.get("direction", "text-to-video")}
        key = json.dumps(query, ensure_ascii=False, sort_keys=True)
        if key not in self.cache:
            rows, papers, _ = kb_ask.run(self.kb, query)
            strip = lambda r: {k: v for k, v in r.items() if k != "role"}
            self.cache[key] = json.dumps([sorted(json.dumps(strip(r), sort_keys=True) for r in rows), sorted(papers)])
        return self.cache[key]


def korean(row: dict, plan) -> list:
    """한글로 적힌 정답 이름마다, 모델이 적힌 그대로 옮겼는지."""
    out = []
    for f in ("method", "other_method", "dataset"):
        written = row["gold"][f]
        if written and linking.HANGUL.search(written):
            slots = ("dataset",) if f == "dataset" else ("method", "other_method")
            out.append(any(linking.ko_key((plan or {}).get(s)) == linking.ko_key(written) for s in slots))
    return out


def score(rows: list, outputs: dict, linker, executor, correction: bool) -> list:
    graded = []
    for row in rows:
        raw = parse(outputs[row["id"]]["output"])
        plan = raw
        if raw is not None and raw.get("tool") not in evalset.agents.INTENT_TOOLS[row["intent"]]:
            plan = raw = None
        if raw is not None and correction:
            plan = linking.correct(linker, row["intent"], row["question"], raw)
        fields = grade(row, plan, linker)
        same = False
        if plan is not None:
            gold_plan = {**row["gold"]}
            same = executor.rows(plan, linked(linker, plan)) == executor.rows(gold_plan, row["entity"])
        graded.append({"id": row["id"], "intent": row["intent"], "category": row["category"], "fields": fields,
                       "ok": float(all(fields.values())), "same_rows": float(same), "json": float(raw is not None),
                       "korean": korean(row, raw), "seconds": outputs[row["id"]]["seconds"], "plan": plan})
    return graded


def summary(graded: list) -> dict:
    def share(key):
        values = [g[key] for g in graded]
        return {"value": mean(values), "ci": bootstrap(values)}
    fields = {}
    for name in FIELDS["comparison"]:
        values = [float(g["fields"][name]) for g in graded if name in g["fields"]]
        fields[name] = {"value": mean(values), "n": len(values)}
    groups = {}
    for g in graded:
        groups.setdefault(f"{g['intent']}/{g['category']}", []).append(g)
    preserved = [float(x) for g in graded for x in g["korean"]]
    return {"n": len(graded), "query_ok": share("ok"), "same_rows": share("same_rows"),
            "json_errors": sum(not g["json"] for g in graded), "fields": fields,
            "categories": {k: {"n": len(v), "query_ok": mean([g["ok"] for g in v]),
                               "same_rows": mean([g["same_rows"] for g in v])} for k, v in groups.items()},
            "korean_preserved": {"value": mean(preserved) if preserved else None, "n": len(preserved)},
            "seconds": mean([g["seconds"] for g in graded])}


def difference(a: list, b: list, key: str) -> dict:
    """b - a의 질문 단위 짝지은 차이와 95% 구간."""
    diffs = [y[key] - x[key] for x, y in zip(a, b)]
    return {"diff": mean(diffs), "ci": bootstrap(diffs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--outputs", nargs="+", required=True, help="이름=출력 파일")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    kb = kb_ask.KnowledgeBase()
    rows = evalset.load(args.set, kb)
    plain, korean_linker = linking.Linker(kb, korean=False), linking.Linker(kb, korean=True)
    executor = Executor(kb)
    graded = {}
    for item in args.outputs:
        name, path = item.split("=", 1)
        outputs = {o["id"]: o for o in map(json.loads, open(path, encoding="utf-8"))}
        graded[name] = score(rows, outputs, plain, executor, correction=False)
        graded[name + "+code"] = score(rows, outputs, korean_linker, executor, correction=True)
    names = list(graded)
    result = {"set": args.set, "n": len(rows), "conditions": {n: summary(g) for n, g in graded.items()},
              "differences": {f"{b} - {a}": {k: difference(graded[a], graded[b], k) for k in ("ok", "same_rows")}
                              for i, a in enumerate(names) for b in names[i + 1:]},
              "graded": graded}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    for n in names:
        s = result["conditions"][n]
        print(f"{n:12} query_ok {s['query_ok']['value']:.3f} [{s['query_ok']['ci'][0]:.2f}, {s['query_ok']['ci'][1]:.2f}]"
              f"  same_rows {s['same_rows']['value']:.3f}  json_err {s['json_errors']}  "
              f"ko {s['korean_preserved']['value']}  {s['seconds']:.2f}s")
        print("             ", {k: round(v["value"], 2) for k, v in s["fields"].items()})
        print("             ", {k: f"{v['query_ok']:.2f}/{v['n']}" for k, v in s["categories"].items()})


if __name__ == "__main__":
    main()

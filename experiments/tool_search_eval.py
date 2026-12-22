"""도구 수를 늘렸을 때의 도구 선택 정확도와, 하이브리드 도구 검색의 효과(6단계 A).

    uv run python experiments/tool_search_eval.py recall          # dev 80문제로 후보 개수 k를 정함(LLM 호출 없음)
    uv run python experiments/tool_search_eval.py run --k <k>     # sealed + sealed2 256문제, 18개 조건
    uv run python experiments/tool_search_eval.py report

- 우리 질의 도구 8개(kb_ask.TOOLS)에 xLAM 도구를 방해용으로 섞어 8개, 50개, 200개로 만듭니다. 방해 도구는
  refs/RAG-Agent-Demo/selected_tools.json(원본 레포의 xLAM 표본)에서 무작위(random) 또는 우리 도구와 설명이
  비슷한 순서(similar)로 고릅니다. 50개의 방해 도구는 200개에 포함됩니다.
- 질의 프롬프트는 에이전트의 plan_prompt 그대로이고, 읽는 법 안내, 코드 보정, Router는 쓰지 않습니다. 도구 이름만 채점합니다.
- 도구가 늘어선 순서는 조건마다 같은 섞은 순서입니다(8개는 원래 순서). 검색 조건은 그 순서에서 후보만 남깁니다.
- shuffled-8은 도구 8개를 섞은 순서로 넣는 대조 조건입니다. 도구 수의 영향과 순서의 영향을 나눠 봅니다. 첫 결과를 본 뒤
  더했습니다.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "finetune"))

import evalset  # noqa: E402
from paper_research_agent import agent_eval, kb_ask, llm, tool_search  # noqa: E402

XLAM = ROOT / "refs" / "RAG-Agent-Demo" / "selected_tools.json"
RUNS = ROOT / "eval" / "runs"
OUTPUTS = RUNS / "tool_search_outputs.jsonl"
REPORT = RUNS / "tool_search_report.json"
SIZES = (50, 200)
KINDS = ("random", "similar")
MODES = ("all", "vector", "hybrid", "vector2")  # vector2: 아래 INDEX_TEXT를 색인에 쓴 벡터 검색
# 색인에만 쓰는 설명(모델에게 보이는 설명은 그대로). 원래 설명에 분야 낱말이 없어 dev에서 results가 검색되지 않아
# 더했습니다. 봉인 문제를 돌리기 전에 dev의 재현율만 보고 썼습니다.
INDEX_TEXT = {
    "results": "Reported video retrieval results (R@1, R@5, R@10) of a named method on a benchmark dataset such as "
               "MSR-VTT, MSVD, DiDeMo, LSMDC, ActivityNet or VATEX; also compares two named methods.",
    "higher_than": "Video retrieval methods whose reported R@K on a benchmark dataset is higher than a named method's.",
    "best": "Ranking of video retrieval methods by R@K on a benchmark dataset: which method is the best.",
    "methods_built_on_method": "Video retrieval research papers: which methods build on method X.",
    "bases_of_method": "Video retrieval research papers: what method X builds on or is based on.",
    "papers_using_method_as_baseline": "Video retrieval research papers that compare against method X as a baseline.",
    "baselines_of_method": "Video retrieval research papers: which baselines method X's own paper compares against.",
    "describe": "How a video retrieval method works, or what a research paper proposes.",
}
K_CHOICES = (3, 5, 8, 10, 15, 20)
ORDER_SEED, SAMPLE_SEED = 0, 0


def xlam_tools() -> dict:
    """이름 -> 한 줄 설명. 우리 도구와 이름이 같거나 설명이 없는 것은 제외합니다."""
    out = {}
    for t in json.loads(XLAM.read_text(encoding="utf-8")):
        text = " ".join(str(t.get("description", "")).split())
        if t["name"] not in kb_ask.TOOLS and text:
            out.setdefault(t["name"], text)
    return out


def pools(distractors: dict, vectors: dict, ours: dict) -> dict:
    """(종류, 크기) -> 도구 이름 목록(우리 8개 포함, 섞은 순서). vectors: 도구 이름 -> 설명 벡터."""
    names = sorted(distractors)
    ranked = {"random": random.Random(SAMPLE_SEED).sample(names, len(names)),
              "similar": sorted(names, key=lambda n: (-max(tool_search.dot(vectors[n], vectors[o]) for o in ours), n))}
    out = {}
    for kind, order in ranked.items():
        biggest = list(ours) + order[:max(SIZES) - len(ours)]
        shuffled = random.Random(ORDER_SEED).sample(biggest, len(biggest))
        for size in SIZES:
            keep = set(ours) | set(order[:size - len(ours)])
            out[(kind, size)] = [n for n in shuffled if n in keep]
    return out


def conditions() -> list:
    return ["base-8", "shuffled-8"] + [f"{kind}-{size}-{mode}" for size in SIZES for kind in KINDS for mode in MODES]


class Bench:
    """도구 설명과 벡터, 도구 묶음, 질문 벡터."""

    def __init__(self, questions: list):
        ours, distractors = dict(kb_ask.TOOLS), xlam_tools()
        self.text = {**distractors, **ours}
        names = list(self.text)
        self.vectors = dict(zip(names, llm.embed([self.text[n] for n in names])))
        self.ours = list(ours)
        self.pools = pools(distractors, self.vectors, ours)
        self.retrievers = {key: tool_search.Retriever(p, [self.text[n] for n in p], [self.vectors[n] for n in p])
                           for key, p in self.pools.items()}
        rewritten = dict(zip(INDEX_TEXT, llm.embed(list(INDEX_TEXT.values()))))
        self.rewritten = {key: tool_search.Retriever(p, [INDEX_TEXT.get(n, self.text[n]) for n in p],
                                                     [rewritten.get(n, self.vectors[n]) for n in p])
                          for key, p in self.pools.items()}
        start = time.perf_counter()
        self.query = dict(zip(questions, llm.embed(questions)))
        llm.embed(questions[:1])  # 모델이 올라온 뒤의 시간을 재기 위해 한 번 더
        t0 = time.perf_counter()
        for q in questions[:20]:
            llm.embed([q])
        self.embed_seconds = (time.perf_counter() - t0) / 20
        self.total_embed_seconds = t0 - start

    def candidates(self, condition: str, question: str, k: int) -> list:
        if condition == "base-8":
            return self.ours
        if condition == "shuffled-8":  # 50개, 200개 조건에서 우리 도구끼리의 순서와 같음
            return [n for n in self.pools[("random", max(SIZES))] if n in self.ours]
        kind, size, mode = condition.split("-")
        key = (kind, int(size))
        if mode == "all":
            return self.pools[key]
        retrievers = self.rewritten if mode.endswith("2") else self.retrievers
        found = set(retrievers[key].search(question, self.query[question], k, mode.rstrip("2")))
        return [n for n in self.pools[key] if n in found]


def load_rows(kb, sets: tuple) -> list:
    return [{**r, "id": f"{s}:{r['id']}"} for s in sets for r in evalset.load(s, kb)]


def recall() -> None:
    kb = kb_ask.KnowledgeBase()
    rows = load_rows(kb, ("dev",))
    bench = Bench([r["question"] for r in rows])
    out = {}
    for size in SIZES:
        for kind in KINDS:
            for mode in ("vector", "hybrid", "vector2", "hybrid2"):
                name = f"{kind}-{size}-{mode}"
                out[name] = {k: agent_eval.mean([float(r["gold"]["tool"] in bench.candidates(name, r["question"], k))
                                                 for r in rows]) for k in K_CHOICES}
                print(name, " ".join(f"k={k}:{v:.3f}" for k, v in out[name].items()))
    (RUNS / "tool_search_dev_recall.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


def run(k: int) -> None:
    kb = kb_ask.KnowledgeBase()
    rows = load_rows(kb, ("sealed", "sealed2"))
    bench = Bench([r["question"] for r in rows])
    done = set()
    if OUTPUTS.exists():
        done = {(x["condition"], x["id"]) for x in map(json.loads, OUTPUTS.read_text(encoding="utf-8").splitlines())}
    (RUNS / "tool_search_pools.json").write_text(json.dumps(
        {f"{kind}-{size}": p for (kind, size), p in bench.pools.items()}, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n")
    for condition in conditions():
        todo = [r for r in rows if (condition, r["id"]) not in done]
        print(condition, len(todo), flush=True)
        for r in todo:
            names = bench.candidates(condition, r["question"], k)
            tools = {n: bench.text[n] for n in names}
            system, user, schema = kb_ask.plan_prompt(kb, r["question"], tools=tools)
            searched = not condition.endswith(("-8", "-all"))
            rec = {"condition": condition, "id": r["id"], "gold": r["gold"]["tool"], "offered": len(names),
                   "gold_offered": r["gold"]["tool"] in names, "search_seconds": bench.embed_seconds if searched else 0.0}
            try:
                out = llm.chat(system, user, schema=schema)
                rec.update(tool=json.loads(out["text"])["tool"], prompt_tokens=out["prompt_tokens"],
                           seconds=out["total_seconds"])
            except (llm.Truncated, json.JSONDecodeError, KeyError) as error:
                rec.update(tool=None, error=str(error)[:200], prompt_tokens=None, seconds=None)
            with OUTPUTS.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summarize(records: list, ours: set) -> dict:
    """조건 -> 지표. records: 실행 기록."""
    by = {}
    for x in records:
        by.setdefault(x["condition"], {})[x["id"]] = x
    correct = {c: {i: float(x["tool"] == x["gold"]) for i, x in rows.items()} for c, rows in by.items()}

    def paired(a: str, b: str) -> dict:
        diffs = [correct[b][i] - correct[a][i] for i in correct[a]]
        return {"diff": agent_eval.mean(diffs), "ci": agent_eval.bootstrap(diffs)}

    out = {}
    for c in conditions():
        if c not in by:
            continue
        rows = list(by[c].values())
        seen = [x for x in rows if x["prompt_tokens"] is not None]
        acc = list(correct[c].values())
        s = {"n": len(rows), "accuracy": agent_eval.mean(acc), "ci": agent_eval.bootstrap(acc),
             "gold_offered": agent_eval.mean([float(x["gold_offered"]) for x in rows]),
             "wrong": sum(x["tool"] != x["gold"] for x in rows),
             "wrong_distractor": sum(x["tool"] != x["gold"] and x["tool"] not in ours for x in rows),
             "prompt_tokens": agent_eval.mean([x["prompt_tokens"] for x in seen]),
             "seconds": agent_eval.mean([x["seconds"] + x["search_seconds"] for x in seen]),
             "errors": len(rows) - len(seen)}
        if c != "base-8" and "base-8" in by:
            s["vs_base"] = paired("base-8", c)
            if c != "shuffled-8" and "shuffled-8" in by:
                s["vs_shuffled"] = paired("shuffled-8", c)
            unsearched = c.rsplit("-", 1)[0] + "-all"
            if c != unsearched and unsearched in by:
                s["vs_all"] = paired(unsearched, c)
        out[c] = s
    return out


def report() -> None:
    records = [json.loads(x) for x in OUTPUTS.read_text(encoding="utf-8").splitlines()]
    result = summarize(records, set(kb_ask.TOOLS))
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    diff = lambda d: f'{d["diff"]:+.3f} [{d["ci"][0]:+.3f}, {d["ci"][1]:+.3f}]' if d else ""
    print("| 조건 | 정확도 [95% 구간] | 정답이 후보에 | 틀림(방해 도구) | 8개 대비 | 섞은 8개 대비 | 검색 없음 대비 | 토큰 | 초 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for c, s in result.items():
        print(f'| {c} | {s["accuracy"]:.3f} [{s["ci"][0]:.3f}, {s["ci"][1]:.3f}] | {s["gold_offered"]:.3f} | '
              f'{s["wrong"]}({s["wrong_distractor"]}) | {diff(s.get("vs_base"))} | {diff(s.get("vs_shuffled"))} | '
              f'{diff(s.get("vs_all"))} | '
              f'{s["prompt_tokens"]:.0f} | {s["seconds"]:.2f} |')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("recall", "run", "report"))
    ap.add_argument("--k", type=int)
    args = ap.parse_args()
    if args.command == "run":
        assert args.k, "--k가 필요합니다(recall로 정한 값)"
        run(args.k)
    else:
        {"recall": recall, "report": report}[args.command]()


if __name__ == "__main__":
    main()

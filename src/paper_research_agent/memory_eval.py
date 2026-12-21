"""4단계 3번: 피드백 메모리의 검색 점검(개발용). 생성 모델은 부르지 않고 질문 임베딩(bge-m3)만 씁니다.

질문 세트 하나를 빼고 나머지 세트의 실행 기록으로 저장소를 만든 뒤(leave-one-set-out), 빠진 세트의 비교 질문마다
질의 선택용 교훈이 어떻게 꺼내지는지 봅니다. 질의 선택 실패(방향, 데이터셋)는 비교 의도에서만 나오므로 비교 질문만 봅니다.

보는 것:
- 방향: 질문이 비디오-텍스트(video-to-text)를 묻는지는 Verifier의 asked_direction으로 압니다. 그런 질문에 방향 교훈이 꺼내지면 맞고
  (coverage), 그렇지 않은 질문에 방향 교훈이 꺼내지면 잡음입니다(fp). 빠진 세트에서 실제로 방향 실패가 난 질문의 재현율도 봅니다.
- 데이터셋: 빠진 세트에서 실제로 데이터셋 실패가 난 질문의 재현율, 그리고 꺼낸 데이터셋 교훈이 같은 데이터셋을 말하는 질문의 것인지(on-topic).

임계값(min_sim)을 고르는 규칙은 결과를 보기 전에 정했습니다: 방향 교훈의 fp가 5% 이하인 값 중 가장 낮은 것.
그런 값이 없거나 그 값에서 방향 coverage가 0.5 미만이면 임베딩 유사도만으로는 방향이 갈리지 않는다고 보고 보고합니다.
이 질문 세트들은 모두 이미 쓴 것이라 봉인한 테스트가 아니고, 임계값은 여기서만 정합니다.

두 방식을 같은 표로 비교합니다. embedding: 임베딩 유사도만. facts: 질문의 사실(묻는 방향, 지표, 이름이 나온 데이터셋)이 사례와 같은
것만 남기고 유사도 순(memory.applies). embedding을 먼저 재서 방향이 갈리지 않는 것을 보고 facts를 더했으므로, facts의 fp와
on-topic은 거의 설계상 그렇게 나옵니다. 그 표에서 볼 것은 coverage와 재현율이 유지되는지입니다.
"""
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from . import memory, verifier
from .kbdefs import RUNS
from .memory import Lessons, Memory

THRESHOLDS = (0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)
KINDS = ("direction_mismatch", "dataset_mismatch")
MAX_FP = 0.05
MIN_COVERAGE = 0.5
OUT = RUNS / "memory_retrieval.json"


def comparison_questions(entries: list) -> list:
    return [e for e in entries if "comparison" in (e.get("intents") or [e.get("intent")])]


def cached(embed: Callable) -> Callable:
    """같은 글은 한 번만 임베딩합니다(접힘마다 같은 질문을 다시 묻지 않도록)."""
    seen = {}

    def run(texts: list) -> list:
        missing = [t for t in dict.fromkeys(texts) if t not in seen]
        if missing:
            for t, v in zip(missing, embed(missing)):
                seen[t] = v
        return [seen[t] for t in texts]
    return run


def fold_rows(q_file: str, embed: Callable, tools: list, datasets: dict, runs_dir: Path = RUNS, data_dir: Path = memory.DATA,
              sources: Optional[dict] = None, thresholds=THRESHOLDS, k_plan: int = 2, match_facts: bool = True) -> list:
    """질문 세트 q_file을 뺀 저장소로 q_file의 비교 질문마다 임계값별 결과를 냅니다."""
    sources = memory.SEED_SOURCES if sources is None else sources
    with Memory(":memory:") as other, Memory(":memory:") as mine:
        memory.seed_from_runs(other, runs_dir, data_dir, {r: q for r, q in sources.items() if q != q_file})
        memory.seed_from_runs(mine, runs_dir, data_dir, {r: q for r, q in sources.items() if q == q_file})
        truth = {}
        for r in mine.rows():
            if r["kind"] in KINDS:
                truth.setdefault(r["question"], set()).add(r["kind"])
        entries = comparison_questions(json.loads((data_dir / q_file).read_text(encoding="utf-8")))
        out = []
        for t in thresholds:
            les = Lessons(other, "retrieve", embed, k_plan=k_plan, min_sim=t, exclude_same=True, match_facts=match_facts)
            for e in entries:
                text, used = les.for_plan(e["question"], tools, datasets)
                rows = [other.db.execute("SELECT * FROM failures WHERE id=?", (int(u.split(":")[1]),)).fetchone() for u in used]
                asked = verifier.datasets_in(e["question"], datasets)
                shown = {r["kind"] for r in rows}
                on_topic = [bool(asked & verifier.datasets_in(r["question"], datasets)) for r in rows if r["kind"] == "dataset_mismatch"]
                out.append({"set": q_file, "id": e["id"], "t": t, "v2t": verifier.asked_direction(e["question"]) == "video-to-text",
                            "truth": sorted(truth.get(e["question"], ())), "shown": sorted(shown), "n_lessons": len(rows),
                            "dataset_on_topic": on_topic})
        return out


def summarize(rows: list, thresholds=THRESHOLDS) -> list:
    """임계값마다 합칩니다. 분모가 0이면 None."""
    def ratio(a, b):
        return None if b == 0 else round(a / b, 3)

    table = []
    for t in thresholds:
        r = [x for x in rows if x["t"] == t]
        v2t, other = [x for x in r if x["v2t"]], [x for x in r if not x["v2t"]]
        dir_fail = [x for x in r if "direction_mismatch" in x["truth"]]
        ds_fail = [x for x in r if "dataset_mismatch" in x["truth"]]
        ds_shown = [x for x in r if "dataset_mismatch" in x["shown"]]
        topic = [flag for x in ds_shown for flag in x["dataset_on_topic"]]
        table.append({
            "t": t, "questions": len(r), "v2t_questions": len(v2t),
            "direction_coverage": ratio(sum("direction_mismatch" in x["shown"] for x in v2t), len(v2t)),
            "direction_fp": ratio(sum("direction_mismatch" in x["shown"] for x in other), len(other)),
            "direction_recall": ratio(sum("direction_mismatch" in x["shown"] for x in dir_fail), len(dir_fail)),
            "n_direction_failed": len(dir_fail),
            "dataset_recall": ratio(sum("dataset_mismatch" in x["shown"] for x in ds_fail), len(ds_fail)),
            "n_dataset_failed": len(ds_fail),
            "dataset_shown": ratio(len(ds_shown), len(r)), "dataset_on_topic": ratio(sum(topic), len(topic)),
            "lessons_per_question": round(sum(x["n_lessons"] for x in r) / len(r), 2) if r else None})
    return table


def choose_threshold(table: list) -> dict:
    """미리 정한 규칙: 방향 fp가 MAX_FP 이하인 값 중 가장 낮은 것. 그 값의 방향 coverage가 MIN_COVERAGE 미만이면 선택하지 않음."""
    ok = [x for x in table if x["direction_fp"] is not None and x["direction_fp"] <= MAX_FP]
    if not ok:
        return {"chosen": None, "why": f"방향 fp가 {MAX_FP} 이하인 임계값이 없습니다"}
    best = min(ok, key=lambda x: x["t"])
    if best["direction_coverage"] is None or best["direction_coverage"] < MIN_COVERAGE:
        return {"chosen": None, "t_candidate": best["t"], "why": f"그 값({best['t']})에서 방향 coverage가 {MIN_COVERAGE} 미만입니다"}
    return {"chosen": best["t"], "why": "방향 fp 기준을 만족하는 가장 낮은 값"}


def evaluate(embed: Optional[Callable] = None, runs_dir: Path = RUNS, data_dir: Path = memory.DATA,
             thresholds=THRESHOLDS) -> dict:
    from . import agents, kb_ask, llm
    embed = cached(embed or llm.embed)
    tools = list(agents.INTENT_TOOLS["comparison"])
    datasets = kb_ask.KnowledgeBase().kb["datasets"]
    out = {"folds": list(dict.fromkeys(memory.SEED_SOURCES.values())), "tools": tools}
    for name, match in (("embedding", False), ("facts", True)):
        rows = []
        for q_file in out["folds"]:
            rows += fold_rows(q_file, embed, tools, datasets, runs_dir, data_dir, thresholds=thresholds, match_facts=match)
        table = summarize(rows, thresholds)
        out[name] = {"table": table, "choice": choose_threshold(table), "rows": rows}
    return out


def report(result: dict) -> str:
    return "\n\n".join(f"### {name}\n\n{report_one(result[name])}" for name in ("embedding", "facts"))


def report_one(result: dict) -> str:
    f = lambda x: "-" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))  # noqa: E731
    head = ("| 임계값 | 방향 coverage | 방향 fp | 방향 재현율 (실패 n) | 데이터셋 재현율 (실패 n) | 데이터셋 교훈을 받은 질문 | "
            "그중 같은 데이터셋 | 질문당 교훈 |")
    lines = [f"비교 질문 {result['table'][0]['questions']}개(비디오-텍스트를 묻는 것 {result['table'][0]['v2t_questions']}개), "
             f"저장소는 질문 세트 하나를 뺀 나머지로 만듦", "", head, "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for x in result["table"]:
        lines.append(f"| {x['t']} | {f(x['direction_coverage'])} | {f(x['direction_fp'])} | {f(x['direction_recall'])} ({x['n_direction_failed']})"
                     f" | {f(x['dataset_recall'])} ({x['n_dataset_failed']}) | {f(x['dataset_shown'])} | {f(x['dataset_on_topic'])}"
                     f" | {f(x['lessons_per_question'])} |")
    c = result["choice"]
    lines += ["", f"고른 임계값: {c['chosen']} ({c['why']})"]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    result = evaluate()
    slim = {k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v) for k, v in result.items()}
    OUT.write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")  # 질문별 행은 저장하지 않음(크기)
    print(report(result))


if __name__ == "__main__":
    main()

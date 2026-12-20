"""0단계 재현: 기존 판정 질문 19개의 kb 답(ontology-llm-wiki)과 옮긴 코드의 답을 비교합니다.

비교 기준은 문장이 아니라 아래 세 가지입니다(GPU 비결정성 때문에 문장은 조금 달라질 수 있습니다).
  ids      답 본문에 붙은 근거 번호 집합
  numbers  답 본문의 소수 수치 집합
  sources  각 근거 번호가 가리키는 근거 내용(코드가 행과 위키 페이지에서 붙인 줄)
세 가지가 모두 같으면 일치입니다. 계획(plan)과 메모(notes)는 원인을 가리는 보조 정보로만 보여 줍니다.

사용:
  uv run python -m paper_research_agent.repro run --out eval/runs/repro_run1.jsonl   Ollama 필요
  uv run python -m paper_research_agent.repro compare eval/runs/repro_run1.jsonl
  uv run python -m paper_research_agent.repro rows                                   Ollama 불필요
"""
import argparse
import json
import sys
import time

from . import kb_ask
from .kbdefs import ROOT

HUMAN = ROOT / "eval" / "human"
SETS = ("main", "round2")  # 판정 질문: main subset 10개 + round2 subset 9개 = 19개
CONDITION = "kb"


def read_jsonl(path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def questions() -> list:
    """판정 질문 19개: [{'id', 'set', 'type', 'question'}]. 번호 순서가 아니라 main, round2 순서."""
    found = []
    for name in SETS:
        folder = HUMAN / name
        ids = json.loads((folder / "subset.json").read_text(encoding="utf-8"))["questions"]
        by_id = {q["id"]: q for q in read_jsonl(folder / "questions.jsonl")}
        found += [{**by_id[i], "set": name} for i in ids]
    return found


def baseline() -> dict:
    """질문 id -> 기존 kb 답 기록."""
    out = {}
    for q in questions():
        rows = [r for r in read_jsonl(HUMAN / q["set"] / "answers.jsonl")
                if r["id"] == q["id"] and r["condition"] == CONDITION]
        if len(rows) != 1:
            raise ValueError(f'{q["set"]}/{q["id"]}: kb 답이 {len(rows)}개입니다')
        out[q["id"]] = rows[0]
    return out


def _id_order(i: str):
    return (i.startswith("W"), int(i.lstrip("W")) if i.lstrip("W").isdigit() else 0, i)


def signature(record: dict) -> dict:
    """답 기록에서 비교할 것만 뽑습니다. 답이 없으면(오류) 빈 서명."""
    answer = record.get("answer") or ""
    body = answer.split("\n\nSources\n")[0]
    check = record.get("citations") or {}
    return {"ids": sorted(kb_ask.cited_ids(body), key=_id_order),
            "numbers": sorted(kb_ask.numbers_in(body)),
            "sources": dict(sorted((check.get("sources") or {}).items(), key=lambda kv: _id_order(kv[0])))}


def diff(old: dict, new: dict) -> dict:
    """서명 두 개의 차이. 비어 있으면 일치."""
    out = {}
    for key in ("ids", "numbers"):
        a, b = set(old[key]), set(new[key])
        if a != b:
            out[key] = {"only_old": sorted(a - b), "only_new": sorted(b - a)}
    changed = {i: {"old": old["sources"].get(i), "new": new["sources"].get(i)}
               for i in sorted(set(old["sources"]) | set(new["sources"]), key=_id_order)
               if old["sources"].get(i) != new["sources"].get(i)}
    if changed:
        out["sources"] = changed
    return out


def same_plan(old: dict, new: dict) -> bool:
    """계획이 같은가. 2026-12-04에 plan에 other_method가 생겨, 옛 plan에 없는 키는 null과 같게 봅니다."""
    fill = lambda p: {"other_method": None, **(p or {})}
    return fill(old) == fill(new)


def compare(new_records: list) -> list:
    """질문 19개마다 [{'id', 'question', 'match', 'diff', 'plan_same', 'error'}]."""
    old, new = baseline(), {r["id"]: r for r in new_records}
    results = []
    for q in questions():
        record = new.get(q["id"])
        item = {"id": q["id"], "set": q["set"], "type": q["type"], "question": q["question"]}
        if record is None or not record.get("answer"):
            item.update(match=False, diff={"error": (record or {}).get("error", "답 없음")}, plan_same=None)
        else:
            d = diff(signature(old[q["id"]]), signature(record))
            item.update(match=not d, diff=d, plan_same=same_plan(old[q["id"]].get("plan"), record.get("plan")))
        results.append(item)
    return results


# ---------- 결정적 검사: 기존 plan으로 run()을 다시 돌려 근거 행을 대조합니다(LLM 호출 없음) ----------

def rows_check(kb=None) -> list:
    """기존 답의 plan을 그대로 kb_ask.run에 넣어, 기존 답이 인용한 근거 줄과 메모가 같은지 봅니다.
    모델 호출이 없어 GPU와 무관하게 항상 같아야 합니다. 이식이 질의 코드를 바꿨는지를 따로 확인합니다."""
    kb = kb or kb_ask.KnowledgeBase()
    results, olds = [], baseline()
    for q in questions():
        old = olds[q["id"]]
        plan = old["plan"]
        rows, papers, notes = kb_ask.run(kb, plan)
        given = rows[:kb_ask.MAX_ROWS]
        if len(rows) > kb_ask.MAX_ROWS:
            notes.append(f"only the first {kb_ask.MAX_ROWS} of {len(rows)} rows are shown")
        wiki_papers = [a for a in papers if (kb_ask.WIKI / "papers" / f"{a}.md").exists()]
        pages = {f"W{n}": a for n, a in enumerate(wiki_papers, 1)}
        bad = {}
        for i, text in ((old.get("citations") or {}).get("sources") or {}).items():
            if i.startswith("W"):
                now = f"wiki page of {pages[i]}" if i in pages else None
            else:
                now = kb_ask.source_of(given[int(i) - 1]) if i.isdigit() and 1 <= int(i) <= len(given) else None
            if now != text:
                bad[i] = {"old": text, "new": now}
        results.append({"id": q["id"], "question": q["question"], "match": not bad and notes == old.get("notes"),
                        "sources_diff": bad, "notes_same": notes == old.get("notes"),
                        "old_notes": old.get("notes"), "new_notes": notes, "rows": len(rows)})
    return results


# ---------- 실행 ----------

def run(out_path, only: list = None) -> None:
    """질문 19개에 kb_ask.ask로 답하고 기존 answers.jsonl과 같은 형식으로 저장합니다(이어서 실행 가능)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out_path) if r.get("answer")} if out_path.exists() else set()
    kept = [r for r in read_jsonl(out_path) if r["id"] in done] if out_path.exists() else []
    kb = kb_ask.KnowledgeBase()
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for q in questions():
            if q["id"] in done or (only and q["id"] not in only):
                continue
            began = time.time()
            try:
                result = kb_ask.ask(kb, q["question"])
                body = {"answer": result["answer"], "citations": result["citations"],
                        "plan": result["plan"], "notes": result["notes"]}
            except (RuntimeError, ValueError, KeyError) as error:
                body = {"answer": None, "error": str(error)[:300]}
            row = {"id": q["id"], "condition": CONDITION, "question": q["question"], **body,
                   "seconds": round(time.time() - began, 1)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f'{q["id"]} {row["seconds"]}s {str(row["answer"])[:100]!r}', flush=True)


def report(results: list) -> str:
    lines = ["| 질문 | 유형 | 일치 | 계획 같음 | 차이 |", "| --- | --- | --- | --- | --- |"]
    for r in results:
        what = ", ".join(r["diff"]) if r["diff"] else ""
        lines.append(f'| {r["set"]}/{r["id"]} | {r["type"]} | {"O" if r["match"] else "X"} | '
                     f'{ {True: "O", False: "X", None: "-"}[r["plan_same"]] } | {what} |')
    matched = sum(r["match"] for r in results)
    lines.append(f"\n일치 {matched}/{len(results)}")
    for r in results:
        if not r["match"]:
            lines.append(f'\n[{r["set"]}/{r["id"]}] {r["question"]}')
            lines.append(json.dumps(r["diff"], ensure_ascii=False, indent=1))
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="*")
    p = sub.add_parser("compare")
    p.add_argument("path")
    sub.add_parser("rows")
    args = parser.parse_args()
    if args.cmd == "run":
        from pathlib import Path
        run(Path(args.out), args.only)
    elif args.cmd == "compare":
        from pathlib import Path
        print(report(compare(read_jsonl(Path(args.path)))))
    else:
        results = rows_check()
        for r in results:
            print(r["id"], "O" if r["match"] else "X", f'rows={r["rows"]}', "" if r["match"] else json.dumps(r, ensure_ascii=False)[:600])
        print(f'일치 {sum(r["match"] for r in results)}/{len(results)}')


if __name__ == "__main__":
    main()

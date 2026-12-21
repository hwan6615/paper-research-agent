"""피드백 메모리(4단계). Verifier가 잡은 실패를 SQLite에 저장하고, 비슷한 질문에서 다시 쓰도록 꺼내 줍니다.

이 파일은 저장소와 시드 만들기, 집계까지입니다(모델을 부르지 않음). 꺼내서 프롬프트에 넣는 부분은 따로 둡니다.

저장하는 것은 실패 한 건입니다(질문, 의도, 질의, 실패 종류, Verifier가 만든 설명, 재시도로 고쳐졌는지, 고친 뒤의 질의).
같은 질문의 같은 실패는 한 줄로 합칩니다(조건마다 같은 질문이 들어 있으므로). 고쳐지지 않은 실패(같은 실패가
재시도에서 반복되거나 예산이 다 떨어진 것)는 교훈이 아니라서 따로 표시해 둡니다.

시드는 지금까지 쓴 질문 세트의 실행 기록(eval/runs)에서 만듭니다. 판단 모델의 실패(judge_*)와, 일부러 예전 동작으로 돌린
조건(chain_old)은 제외합니다. 평가 중에는 저장소를 읽기 전용으로 쓰도록 add는 호출하는 쪽이 정합니다.
"""
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

from .kbdefs import ROOT, RUNS

DEFAULT_DB = ROOT / "eval" / "memory" / "feedback.db"
DATA = ROOT / "data" / "agent"
SKIP_PREFIX = ("judge_",)  # 판단 모델이 낸 실패는 코드 Verifier의 실패가 아니라 제외

# 실행 기록 파일 -> 질문 파일. 기록에는 질문 글이 없어 id로 질문 파일에서 찾습니다.
# agent_eval33b_agent_new.jsonl(미완성)과 agent_eval34b_chain_old.jsonl(고치기 전 동작)은 일부러 넣지 않았습니다.
SEED_SOURCES = {
    "agent_eval_agent_verify.jsonl": "questions.json",
    "agent_eval_oracle_verify.jsonl": "questions.json",
    "agent_eval33_agent_verify.jsonl": "questions_33.json",
    "agent_eval33_agent_judge.jsonl": "questions_33.json",
    "agent_eval33_agent_new.jsonl": "questions_33.json",
    "agent_eval33b_agent_verify.jsonl": "questions_33b.json",
    "agent_eval33b_agent_judge.jsonl": "questions_33b.json",
    "agent_eval33c_agent_old.jsonl": "questions_33c.json",
    "agent_eval33c_agent_new.jsonl": "questions_33c.json",
    "agent_eval34_agent_single.jsonl": "questions_34.json",
    "agent_eval34_agent_chain.jsonl": "questions_34.json",
    "agent_eval34b_agent_single.jsonl": "questions_34b.json",
    "agent_eval34b_agent_chain.jsonl": "questions_34b.json",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS failures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    qid TEXT,
    intent TEXT,
    tool TEXT,
    kind TEXT NOT NULL,
    fix TEXT NOT NULL,
    detail TEXT NOT NULL,
    fixed INTEGER NOT NULL,
    plan_before TEXT,
    plan_after TEXT,
    seen INTEGER NOT NULL DEFAULT 1,
    sources TEXT NOT NULL DEFAULT '',
    UNIQUE (question, kind, fix)
)
"""


def failures_of(record: dict, question: str, source: str = "") -> list:
    """실행 기록 한 줄(질문 하나)에서 실패 항목들을 뽑습니다. i번째 검사 결과는 i번째 답에 대한 것입니다.

    fixed: 다음 검사에서 같은 종류의 실패가 사라졌으면 1. 마지막 검사의 실패(예산 소진)와 반복되는 실패는 0.
    plan_after: 다음 답이 쓴 질의(고친 뒤의 질의).
    """
    verdicts, drafts = record.get("verdicts") or [], record.get("drafts") or []
    intent = (record.get("decision") or {}).get("intent") or ""
    out = []
    for i, verdict in enumerate(verdicts):
        if not isinstance(verdict, dict):
            continue
        later = verdicts[i + 1] if i + 1 < len(verdicts) else None
        again = {(f["kind"], f["fix"]) for f in (later or {}).get("failures", [])}
        plan_before = drafts[i].get("plan") if i < len(drafts) else None
        plan_after = drafts[i + 1].get("plan") if i + 1 < len(drafts) else None
        for f in verdict.get("failures", []):
            if f["kind"].startswith(SKIP_PREFIX):
                continue
            out.append({"question": question, "qid": record.get("id"), "intent": intent,
                        "tool": (plan_before or {}).get("tool") or "", "kind": f["kind"], "fix": f["fix"],
                        "detail": f["detail"], "fixed": int(later is not None and (f["kind"], f["fix"]) not in again),
                        "plan_before": plan_before, "plan_after": plan_after, "source": source})
    return out


class Memory:
    def __init__(self, path=DEFAULT_DB):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def add(self, entry: dict) -> bool:
        """한 건을 저장합니다. 같은 질문의 같은 실패는 합칩니다(고쳐진 쪽을 남기고, 본 횟수를 늘림). 새 줄이면 True."""
        row = self.db.execute("SELECT id, fixed, sources FROM failures WHERE question=? AND kind=? AND fix=?",
                              (entry["question"], entry["kind"], entry["fix"])).fetchone()
        dump = lambda x: None if x is None else json.dumps(x, ensure_ascii=False)  # noqa: E731
        if row is None:
            self.db.execute(
                "INSERT INTO failures (question, qid, intent, tool, kind, fix, detail, fixed, plan_before, plan_after, sources)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (entry["question"], entry.get("qid"), entry.get("intent", ""), entry.get("tool", ""), entry["kind"],
                 entry["fix"], entry["detail"], entry["fixed"], dump(entry.get("plan_before")),
                 dump(entry.get("plan_after")), entry.get("source", "")))
            self.db.commit()
            return True
        sources = [s for s in row["sources"].split(",") if s]
        if entry.get("source") and entry["source"] not in sources:
            sources.append(entry["source"])
        if entry["fixed"] and not row["fixed"]:  # 고쳐진 기록이 있으면 그쪽을 남깁니다
            self.db.execute("UPDATE failures SET fixed=1, detail=?, tool=?, plan_before=?, plan_after=? WHERE id=?",
                            (entry["detail"], entry.get("tool", ""), dump(entry.get("plan_before")),
                             dump(entry.get("plan_after")), row["id"]))
        self.db.execute("UPDATE failures SET seen=seen+1, sources=? WHERE id=?", (",".join(sources), row["id"]))
        self.db.commit()
        return False

    def add_record(self, record: dict, question: str, source: str = "") -> int:
        """실행 기록 한 줄의 실패를 모두 저장하고, 새로 생긴 줄 수를 돌려줍니다."""
        return sum(self.add(e) for e in failures_of(record, question, source))

    def rows(self, kind: Optional[str] = None, intent: Optional[str] = None, fixed: Optional[bool] = None,
             fix: Optional[str] = None) -> list:
        where, args = [], []
        for col, val in (("kind", kind), ("intent", intent), ("fix", fix)):
            if val is not None:
                where.append(f"{col}=?")
                args.append(val)
        if fixed is not None:
            where.append("fixed=?")
            args.append(int(fixed))
        sql = "SELECT * FROM failures" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id"
        return [dict(r) for r in self.db.execute(sql, args)]

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM failures").fetchone()[0]

    def clear(self) -> None:
        self.db.execute("DELETE FROM failures")
        self.db.commit()


def read_run(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def seed_from_runs(mem: Memory, runs_dir: Path = RUNS, data_dir: Path = DATA,
                   sources: Optional[dict] = None) -> dict:
    """실행 기록들에서 저장소를 채웁니다. 없는 파일은 건너뛰고 요약에 적습니다."""
    sources = SEED_SOURCES if sources is None else sources
    summary = {"files": {}, "missing": [], "records": 0, "failure_events": 0, "new_rows": 0}
    for run_name, q_name in sources.items():
        path = runs_dir / run_name
        if not path.exists():
            summary["missing"].append(run_name)
            continue
        by_id = {q["id"]: q["question"] for q in json.loads((data_dir / q_name).read_text(encoding="utf-8"))}
        n_events = n_new = 0
        records = read_run(path)
        for rec in records:
            q = by_id.get(rec["id"])
            if q is None:
                continue
            events = failures_of(rec, q, run_name.removesuffix(".jsonl"))
            n_events += len(events)
            n_new += sum(mem.add(e) for e in events)
        summary["files"][run_name] = {"records": len(records), "events": n_events, "new": n_new}
        summary["records"] += len(records)
        summary["failure_events"] += n_events
        summary["new_rows"] += n_new
    return summary


def stats(mem: Memory) -> dict:
    """종류별, (의도, 질의)별 집계. 고쳐진 것과 반복된 것을 나눠 셉니다."""
    rows = mem.rows()
    by_kind = Counter((r["kind"], r["fix"]) for r in rows)
    fixed_kind = Counter((r["kind"], r["fix"]) for r in rows if r["fixed"])
    by_slot = Counter((r["intent"], r["tool"], r["kind"]) for r in rows)
    return {"rows": len(rows), "fixed": sum(r["fixed"] for r in rows),
            "by_kind": {f"{k}/{f}": {"all": n, "fixed": fixed_kind.get((k, f), 0)} for (k, f), n in by_kind.most_common()},
            "by_slot": [{"intent": i, "tool": t, "kind": k, "n": n} for (i, t, k), n in by_slot.most_common()]}


def report(summary: dict, st: dict) -> str:
    lines = [f"실행 기록 {len(summary['files'])}개, 질문 기록 {summary['records']}개에서 실패 {summary['failure_events']}건 -> "
             f"질문/종류가 다른 {st['rows']}줄(고쳐진 것 {st['fixed']}줄)"]
    if summary["missing"]:
        lines.append("없는 파일: " + ", ".join(summary["missing"]))
    lines += ["", "| 종류/고치는 곳 | 줄 수 | 재시도로 고쳐짐 |", "| --- | --- | --- |"]
    lines += [f"| {k} | {v['all']} | {v['fixed']} |" for k, v in st["by_kind"].items()]
    return "\n".join(lines)


def main(argv: Optional[Iterable[str]] = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    argv = list(sys.argv[1:] if argv is None else argv)
    db = Path(argv[1]) if len(argv) > 1 else DEFAULT_DB
    with Memory(db) as mem:
        if argv and argv[0] == "seed":
            mem.clear()
            summary = seed_from_runs(mem)
        else:
            summary = {"files": {}, "missing": [], "records": 0, "failure_events": 0, "new_rows": 0}
        print(report(summary, stats(mem)))


if __name__ == "__main__":
    main()

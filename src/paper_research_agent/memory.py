"""피드백 메모리(4단계). Verifier가 잡은 실패를 SQLite에 저장하고, 비슷한 질문에서 다시 쓰도록 꺼내 줍니다.

저장소, 시드 만들기, 집계는 모델을 부르지 않습니다. 꺼내서 프롬프트에 넣는 부분(Lessons)만 질문 임베딩(bge-m3)을 씁니다.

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

from . import verifier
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

PLAN_FIELDS = ("tool", "method", "other_method", "dataset", "metric", "direction")
# 질의 선택이 틀려서 생긴 실패(고치는 곳이 replan)는 비슷한 질문의 사례를 꺼내 줍니다.
# 답 쓰기가 틀려서 생긴 실패(rewrite)는 질문과 상관없이 반복되므로, 질의별로 자주 있던 종류의 규칙을 줍니다.
# 아래 규칙 글은 시드의 실패 종류(Verifier 설명)를 보고 제가 일반화해 쓴 것입니다. 정적 규칙 조건은 이것을 항상 모두 넣습니다.
PLAN_RULES = {
    "direction_mismatch": ("Use direction=video-to-text only if the question asks video-to-text (비디오-텍스트) retrieval; "
                           "otherwise text-to-video."),
    "dataset_mismatch": ("Write the dataset exactly as the question names it. Never join two datasets with '->', and do not "
                         "put a dataset name in the method field."),
    "metric_mismatch": "Use the metric the question asks (R@1, R@5 or R@10); R@1 only if it names none.",
    "method_missing": "Give the method name as written in the question when the question is about a named method.",
}
# 고친 내용으로 보여 주는 칸. 재시도 질의는 다른 칸이 여전히 틀렸을 수 있어(시드에서 방향은 고쳤지만 데이터셋이 틀린 사례가 있었음)
# 그 실패 종류와 관계있는 칸의 변경만 보여 줍니다.
KIND_FIELDS = {"direction_mismatch": ("direction",), "dataset_mismatch": ("dataset", "method"),
               "metric_mismatch": ("metric",), "method_missing": ("method",),
               "method_not_in_question": ("method", "other_method")}
WRITE_RULES = {
    "no_citation": "Put the id of the supporting row or page right after each fact.",
    "uncited_items": "End every list item with the id of its row or page.",
    "unsupported": "State only numbers and method names that appear in the given rows or pages. Copy numbers exactly.",
    "number_not_in_material": "State only numbers that appear in the given rows or pages. Copy numbers exactly.",
    "unknown_id": "Cite only the ids that were given.",
    "answered_without_material": "If no rows or pages were given, say that you do not know.",
    "wiki_not_cited": "Put the wiki page id (W1) after each fact taken from a page.",
    "name_not_in_rows": "Mention only method names that appear in the given rows.",
    "name_not_in_wiki": "Mention only names that appear in the given wiki pages.",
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
# 임베딩은 만든 방법(tag)별로 따로 둡니다. 다른 임베딩(시험용 가짜 등)이 같은 저장소에 쓰여 실제 벡터와 섞이는 일을 막습니다.
VECTORS = ("CREATE TABLE IF NOT EXISTS embeddings (question TEXT NOT NULL, tag TEXT NOT NULL, vec TEXT NOT NULL, "
           "PRIMARY KEY (question, tag))")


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
        self.db = sqlite3.connect(self.path, check_same_thread=False)  # 그래프 노드가 다른 스레드에서 읽을 수 있음
        self.db.row_factory = sqlite3.Row
        self.db.execute(SCHEMA)
        self.db.execute("DROP TABLE IF EXISTS vectors")  # 방법을 구분하지 않던 예전 캐시(가짜 임베딩이 섞였을 수 있어 버림)
        self.db.execute(VECTORS)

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

    def vectors(self, questions: list, embed, tag: str = "default") -> dict:
        """질문마다의 임베딩. tag가 같은 것만 저장된 것을 쓰고, 없는 것은 한 번에 계산해 저장합니다."""
        found = {}
        for q in set(questions):
            row = self.db.execute("SELECT vec FROM embeddings WHERE question=? AND tag=?", (q, tag)).fetchone()
            if row:
                found[q] = json.loads(row["vec"])
        missing = [q for q in dict.fromkeys(questions) if q not in found]
        if missing:
            for q, vec in zip(missing, embed(missing)):
                found[q] = vec
                self.db.execute("INSERT OR REPLACE INTO embeddings (question, tag, vec) VALUES (?,?,?)", (q, tag, json.dumps(vec)))
            self.db.commit()
        return found

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM failures").fetchone()[0]

    def clear(self) -> None:
        self.db.execute("DELETE FROM failures")
        self.db.commit()


def plan_change(before: Optional[dict], after: Optional[dict], fields=PLAN_FIELDS) -> dict:
    """고치기 전과 후의 질의에서 달라진 칸. {칸: (전, 후)}"""
    before, after = before or {}, after or {}
    return {k: (before.get(k), after.get(k)) for k in fields if before.get(k) != after.get(k)}


def describe_change(change: dict) -> str:
    return "; ".join(f"{k}: {'null' if a is None else a} -> {'null' if b is None else b}" for k, (a, b) in change.items())


def describe_fix(change: dict) -> str:
    """고친 뒤의 값만. 틀린 값은 보여 주지 않습니다(개발용 실행에서 9B 모델이 교훈 글 속 틀린 데이터셋 이름 MSRVTT->X를 그대로
    따라 써서 맞게 고르던 질문이 틀렸습니다)."""
    return "; ".join(f"{k} = {'null' if b is None else b}" for k, (a, b) in change.items())


def dot(a: list, b: list) -> float:
    return sum(x * y for x, y in zip(a, b))


def applies(row: dict, question: str, datasets: Optional[dict] = None) -> bool:
    """사례(row)가 이 질문에 해당하는가. 질문에서 Verifier가 이미 뽑는 사실이 사례의 질문과 같을 때만 해당합니다.
    임베딩 유사도만으로는 텍스트-비디오와 비디오-텍스트 질문이 갈리지 않았기 때문입니다(memory_eval).
    direction_mismatch: 묻는 방향이 같음. dataset_mismatch: 이름이 나온 데이터셋이 겹침(datasets를 모르면 가리지 않음).
    metric_mismatch: 묻는 지표가 같음. 그 밖의 종류는 가리지 않습니다."""
    if row["kind"] == "direction_mismatch":
        return verifier.asked_direction(question) == verifier.asked_direction(row["question"])
    if row["kind"] == "metric_mismatch":
        return verifier.asked_metric(question) == verifier.asked_metric(row["question"])
    if row["kind"] == "dataset_mismatch" and datasets is not None:
        return bool(verifier.datasets_in(question, datasets) & verifier.datasets_in(row["question"], datasets))
    return True


class Lessons:
    """저장소에서 프롬프트에 넣을 교훈 글을 만듭니다.

    mode retrieve: 질의 선택은 비슷한 질문에서 고쳐진 실패 사례(질문의 사실이 사례와 같은 것만(match_facts), 임베딩 유사도 순,
                   종류와 고친 내용이 같은 것은 하나만),
                   답 쓰기는 이 질의에서 고쳐진 적이 자주 있던 종류의 규칙(질문 수 min_count 이상, 많은 순 k_write개).
    mode static:   같은 규칙 글을 질문과 상관없이 항상 모두. 검색이 도움이 되는지 규칙을 더해서 도움이 되는지 가르는 비교 조건.
    exclude_same: 같은 질문 글의 기억은 쓰지 않음(저장소가 평가 질문을 이미 담고 있을 때 정답이 새지 않게).
    for_plan/for_write는 (프롬프트에 넣을 글, 쓴 항목 이름 목록)을 돌려줍니다. 글이 없으면 빈 문자열입니다.
    """

    def __init__(self, mem: Memory, mode: str = "retrieve", embed=None, k_plan: int = 2, min_sim: float = 0.0,
                 k_write: int = 3, min_count: int = 2, exclude_same: bool = False, match_facts: bool = True):
        if mode not in ("retrieve", "static"):
            raise ValueError(f"mode는 retrieve나 static입니다: {mode}")
        self.mem, self.mode, self._embed = mem, mode, embed
        # 기본(llm.embed)은 모델 이름, 직접 준 함수는 그 함수의 이름으로 캐시를 구분합니다
        if embed is None:
            from . import llm
            self.tag = llm.EMBED_MODEL
        else:
            self.tag = getattr(embed, "__qualname__", "custom")
        self.k_plan, self.min_sim, self.k_write, self.min_count = k_plan, min_sim, k_write, min_count
        self.exclude_same, self.match_facts = exclude_same, match_facts
        self._asked = {}

    def embed(self, texts: list) -> list:
        if self._embed is None:
            from . import llm
            self._embed = llm.embed
        return self._embed(texts)

    def for_plan(self, question: str, tools, datasets: Optional[dict] = None) -> tuple:
        """tools: 지금 고를 수 있는 질의 이름들. 그 질의에서 난 실패만 꺼냅니다. datasets: 데이터셋 이름 사전(kb.json)."""
        if self.mode == "static":
            return "\n".join(f"- {t}" for t in PLAN_RULES.values()), [f"rule:{k}" for k in PLAN_RULES]
        rows = [r for r in self.mem.rows(fix="replan", fixed=True) if r["tool"] in set(tools)
                and not (self.exclude_same and r["question"] == question)
                and (not self.match_facts or applies(r, question, datasets))]
        if not rows:
            return "", []
        if question not in self._asked:
            self._asked[question] = self.embed([question])[0]
        vecs = self.mem.vectors([r["question"] for r in rows], self.embed, self.tag)
        scored = sorted(((dot(self._asked[question], vecs[r["question"]]), r) for r in rows), key=lambda x: -x[0])
        lines, used, seen = [], [], set()
        for sim, r in scored:
            if sim < self.min_sim or len(used) >= self.k_plan:
                break
            changed = plan_change(json.loads(r["plan_before"] or "null"), json.loads(r["plan_after"] or "null"),
                                  KIND_FIELDS.get(r["kind"], PLAN_FIELDS))
            key = (r["kind"], describe_change(changed))
            if not changed or key in seen:  # 고친 값을 알 수 없는 사례는 가르칠 것이 없음
                continue
            seen.add(key)
            lines.append(f'- Similar question: "{r["question"]}"\n  Correct query fields for it: {describe_fix(changed)}')
            used.append(f"row:{r['id']}")
        return "\n".join(lines), used

    def for_write(self, tool: str) -> tuple:
        if self.mode == "static":
            return "\n".join(f"- {t}" for t in WRITE_RULES.values()), [f"rule:{k}" for k in WRITE_RULES]
        count = Counter(r["kind"] for r in self.mem.rows(fix="rewrite", fixed=True) if r["tool"] == tool and r["kind"] in WRITE_RULES)
        kinds = [k for k, n in count.most_common() if n >= self.min_count][:self.k_write]
        return "\n".join(f"- {WRITE_RULES[k]}" for k in kinds), [f"rule:{k}" for k in kinds]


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

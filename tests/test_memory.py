"""피드백 메모리 저장소(4단계)와 실행 기록에서 시드 만들기. 모델을 부르지 않습니다."""
import json

import pytest

from paper_research_agent import memory
from paper_research_agent.memory import Memory, failures_of, seed_from_runs, stats

P1 = {"tool": "best", "dataset": "MSRVTT->DiDeMo", "metric": "R@1", "direction": "text-to-video"}
P2 = {"tool": "best", "dataset": "didemo", "metric": "R@1", "direction": "text-to-video"}


def fail(kind, fix="rewrite", detail="d"):
    return {"kind": kind, "detail": detail, "fix": fix}


def record(verdicts, plans, qid="q1", intent="comparison"):
    return {"id": qid, "decision": {"intent": intent},
            "verdicts": [{"passed": not v, "failures": v, "judge": None} for v in verdicts],
            "drafts": [{"plan": p} for p in plans]}


def test_failure_fixed_when_next_verdict_drops_it_and_plan_after_is_kept():
    rec = record([[fail("dataset_mismatch", "replan"), fail("no_citation")], []], [P1, P2])
    got = failures_of(rec, "질문", "src")
    assert [(g["kind"], g["fixed"]) for g in got] == [("dataset_mismatch", 1), ("no_citation", 1)]
    assert got[0]["plan_before"] == P1 and got[0]["plan_after"] == P2 and got[0]["tool"] == "best"
    assert got[0]["intent"] == "comparison" and got[0]["source"] == "src"


def test_repeated_and_last_failures_are_not_fixed():
    rec = record([[fail("dataset_mismatch", "replan")], [fail("dataset_mismatch", "replan")],
                  [fail("dataset_mismatch", "replan")]], [P1, P1, P1])
    assert [g["fixed"] for g in failures_of(rec, "q")] == [0, 0, 0]  # 같은 실패가 반복됨, 마지막은 예산 소진
    one = record([[fail("unsupported")]], [P1])  # 재시도가 없었던 실패
    assert failures_of(one, "q")[0]["fixed"] == 0 and failures_of(one, "q")[0]["plan_after"] is None


def test_other_kind_in_next_verdict_does_not_block_fixed():
    rec = record([[fail("unsupported")], [fail("no_citation")], []], [P1, P1, P1])
    assert [g["fixed"] for g in failures_of(rec, "q")] == [1, 1]


def test_judge_failures_are_not_stored():
    rec = record([[fail("judge_query_mismatch", "replan"), fail("unsupported")], []], [P1, P2])
    assert [g["kind"] for g in failures_of(rec, "q")] == ["unsupported"]


def test_records_without_verdicts_give_nothing():
    assert failures_of({"id": "q", "answer": "a"}, "q") == []  # kb_ask 기록
    assert failures_of(record([[]], [P1]), "q") == []


def test_same_question_and_failure_merge_across_runs_and_keep_the_fixed_one():
    with Memory(":memory:") as mem:
        first = failures_of(record([[fail("unsupported")]], [P1]), "같은 질문", "run_a")[0]  # 고쳐지지 않음
        second = failures_of(record([[fail("unsupported", detail="좋은 설명")], []], [P1, P2]), "같은 질문", "run_b")[0]
        assert mem.add(first) is True and mem.add(second) is False
        rows = mem.rows()
        assert len(rows) == 1 and rows[0]["seen"] == 2 and rows[0]["fixed"] == 1
        assert rows[0]["detail"] == "좋은 설명" and rows[0]["sources"] == "run_a,run_b"
        assert json.loads(rows[0]["plan_after"]) == P2
        mem.add(first)  # 고쳐진 줄을 고쳐지지 않은 기록이 덮어쓰지 않음
        assert mem.rows()[0]["fixed"] == 1 and mem.rows()[0]["seen"] == 3


def test_different_question_or_kind_makes_a_new_row_and_filters_work():
    with Memory(":memory:") as mem:
        mem.add_record(record([[fail("unsupported"), fail("dataset_mismatch", "replan")], []], [P1, P2]), "질문 A")
        mem.add_record(record([[fail("unsupported")]], [P1], intent="relation"), "질문 B")
        assert mem.count() == 3
        assert len(mem.rows(kind="unsupported")) == 2 and len(mem.rows(intent="relation")) == 1
        assert [r["kind"] for r in mem.rows(fixed=True)] == ["unsupported", "dataset_mismatch"]
        assert [r["kind"] for r in mem.rows(fix="replan")] == ["dataset_mismatch"]
        st = stats(mem)
        assert st["rows"] == 3 and st["fixed"] == 2
        assert st["by_kind"]["unsupported/rewrite"] == {"all": 2, "fixed": 1}


def test_memory_persists_on_disk(tmp_path):
    path = tmp_path / "m" / "f.db"  # 폴더가 없어도 만듦
    with Memory(path) as mem:
        mem.add_record(record([[fail("unsupported")], []], [P1, P1]), "질문")
    with Memory(path) as mem:
        assert mem.count() == 1


def test_seed_from_runs_reads_questions_by_id_and_skips_missing_files(tmp_path):
    runs, data = tmp_path / "runs", tmp_path / "data"
    runs.mkdir()
    data.mkdir()
    (data / "qs.json").write_text(json.dumps([{"id": "q1", "question": "첫 질문"}, {"id": "q2", "question": "둘째"}],
                                             ensure_ascii=False), encoding="utf-8")
    lines = [record([[fail("unsupported")], []], [P1, P1], qid="q1"), record([[]], [P1], qid="q2"),
             record([[fail("unsupported")]], [P1], qid="q9")]  # 질문 파일에 없는 id는 건너뜀
    (runs / "a.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in lines) + "\n", encoding="utf-8")
    with Memory(":memory:") as mem:
        summary = seed_from_runs(mem, runs, data, {"a.jsonl": "qs.json", "gone.jsonl": "qs.json"})
        assert summary["missing"] == ["gone.jsonl"] and summary["records"] == 3
        assert summary["failure_events"] == 1 and summary["new_rows"] == 1
        assert mem.rows()[0]["question"] == "첫 질문" and mem.rows()[0]["sources"] == "a"


def test_seed_sources_exclude_incomplete_and_legacy_runs():
    assert "agent_eval33b_agent_new.jsonl" not in memory.SEED_SOURCES
    assert "agent_eval34b_chain_old.jsonl" not in memory.SEED_SOURCES
    assert all((memory.DATA / q).exists() for q in set(memory.SEED_SOURCES.values()))


def test_seed_from_the_saved_runs_gives_the_known_failure_kinds():
    present = [n for n in memory.SEED_SOURCES if (memory.RUNS / n).exists()]
    if len(present) != len(memory.SEED_SOURCES):
        pytest.skip("실행 기록이 일부 없습니다")
    with Memory(":memory:") as mem:
        summary = seed_from_runs(mem)
        assert summary["missing"] == [] and summary["failure_events"] > summary["new_rows"] > 0  # 중복이 합쳐짐
        kinds = {r["kind"] for r in mem.rows()}
        assert {"unsupported", "no_citation", "direction_mismatch", "dataset_mismatch"} <= kinds
        assert not any(k.startswith("judge_") for k in kinds)
        assert 0 < stats(mem)["fixed"] < mem.count()

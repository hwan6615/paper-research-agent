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


# ---------- 교훈 꺼내기(Lessons) ----------

KEYS = ("비디오-텍스트", "didemo", "비교")


def fake_embed(texts):
    """키워드가 있으면 1인 벡터를 길이 1로 정규화(가짜 임베딩). 호출 횟수를 셉니다."""
    fake_embed.calls += len(texts)
    out = []
    for t in texts:
        v = [1.0 if k in t.lower() else 0.0 for k in KEYS] + [0.1]
        n = sum(x * x for x in v) ** 0.5
        out.append([x / n for x in v])
    return out


fake_embed.calls = 0
PV = {"tool": "best", "dataset": "DiDeMo", "metric": "R@1", "direction": "text-to-video", "method": None, "other_method": None}


def seeded():
    mem = Memory(":memory:")
    d = lambda **kw: {**PV, **kw}  # noqa: E731
    dir_fail = fail("direction_mismatch", "replan", "The question asks video-to-text but the query uses text-to-video.")
    ds_fail = fail("dataset_mismatch", "replan", "The question names didemo but the query uses MSRVTT->DiDeMo.")
    mem.add_record(record([[dir_fail], []], [d(), d(direction="video-to-text")]), "DiDeMo 비디오-텍스트 R@1 1위는?")
    mem.add_record(record([[dir_fail], []], [d(), d(direction="video-to-text")]), "MSVD 비디오-텍스트 R@5 1위는?")
    mem.add_record(record([[ds_fail], []], [d(dataset="MSRVTT->DiDeMo"), d()]), "DiDeMo에서 가장 높은 방법은?")
    mem.add_record(record([[ds_fail], [ds_fail]], [d(dataset="MSRVTT->DiDeMo")] * 2), "고쳐지지 않은 질문 didemo")
    mem.add_record(record([[fail("no_citation")], []], [d(), d()]), "답 쓰기 질문 1")
    mem.add_record(record([[fail("no_citation")], []], [d(), d()]), "답 쓰기 질문 2")
    mem.add_record(record([[fail("unsupported")], []], [d(), d()]), "답 쓰기 질문 3")
    return mem


def test_plan_lessons_are_the_most_similar_fixed_cases_with_the_fix_shown():
    with seeded() as mem:
        text, used = memory.Lessons(mem, "retrieve", fake_embed, k_plan=1).for_plan("LSMDC 비디오-텍스트 R@1 최고 방법은?", ["best"])
        assert len(used) == 1 and used[0].startswith("row:")
        assert 'Similar question: "DiDeMo 비디오-텍스트 R@1 1위는?"' in text or '"MSVD 비디오-텍스트' in text
        assert "Correct query fields for it: direction = video-to-text" in text
        assert "text-to-video" not in text and "Problem found" not in text  # 틀린 값은 보여 주지 않음


def test_plan_lessons_skip_unfixed_other_tools_and_same_question_and_duplicates():
    with seeded() as mem:
        les = memory.Lessons(mem, "retrieve", fake_embed, k_plan=5)
        text, used = les.for_plan("DiDeMo 비디오-텍스트 비교", ["best"])
        assert "고쳐지지 않은" not in text  # 고쳐지지 않은 실패는 교훈이 아님
        assert text.count("Correct query fields") == 2  # direction 사례 둘은 같은 종류/같은 고침이라 하나로, dataset 하나
        assert les.for_plan("무엇이든", ["higher_than"]) == ("", [])  # 그 질의에서 난 실패가 없음
        same = memory.Lessons(mem, "retrieve", fake_embed, k_plan=5, exclude_same=True)
        out = same.for_plan("DiDeMo 비디오-텍스트 R@1 1위는?", ["best"])[0]
        assert 'Similar question: "DiDeMo 비디오-텍스트 R@1 1위는?"' not in out and "MSVD 비디오-텍스트 R@5" in out


def test_plan_lessons_respect_the_similarity_threshold():
    with seeded() as mem:
        assert memory.Lessons(mem, "retrieve", fake_embed, min_sim=0.99).for_plan("전혀 다른 질문", ["best"]) == ("", [])


def test_candidate_vectors_are_cached_in_the_store():
    with seeded() as mem:
        les = memory.Lessons(mem, "retrieve", fake_embed, k_plan=2)
        fake_embed.calls = 0
        les.for_plan("DiDeMo 비디오-텍스트", ["best"])
        first = fake_embed.calls
        assert first > 1
        memory.Lessons(mem, "retrieve", fake_embed).for_plan("DiDeMo 비디오-텍스트", ["best"])
        assert fake_embed.calls == first + 1  # 질문 하나만 새로 계산


def test_write_lessons_pick_the_kinds_that_were_fixed_often_for_this_tool():
    with seeded() as mem:
        les = memory.Lessons(mem, "retrieve", fake_embed, min_count=2)
        text, used = les.for_write("best")
        assert used == ["rule:no_citation"] and memory.WRITE_RULES["no_citation"] in text  # unsupported는 한 번뿐이라 제외
        assert les.for_write("results") == ("", [])
        assert memory.Lessons(mem, "retrieve", fake_embed, min_count=1, k_write=2).for_write("best")[1] == \
            ["rule:no_citation", "rule:unsupported"]


def test_static_mode_always_gives_every_rule_and_never_embeds():
    with seeded() as mem:
        fake_embed.calls = 0
        les = memory.Lessons(mem, "static", fake_embed)
        pt, pu = les.for_plan("아무 질문", ["best"])
        wt, wu = les.for_write("anything")
        assert set(pu) == {f"rule:{k}" for k in memory.PLAN_RULES} and set(wu) == {f"rule:{k}" for k in memory.WRITE_RULES}
        assert all(r in pt for r in memory.PLAN_RULES.values()) and all(r in wt for r in memory.WRITE_RULES.values())
        assert fake_embed.calls == 0


def test_unknown_mode_is_rejected():
    with Memory(":memory:") as mem, pytest.raises(ValueError):
        memory.Lessons(mem, "magic")


def test_plan_change_and_description():
    ch = memory.plan_change({"dataset": "A", "metric": "R@1"}, {"dataset": None, "metric": "R@1"})
    assert ch == {"dataset": ("A", None)} and memory.describe_change(ch) == "dataset: A -> null"
    assert memory.plan_change(None, None) == {}


def test_fixed_by_shows_only_the_fields_of_the_failure_kind():
    """방향은 고쳤지만 데이터셋을 틀리게 바꾼 재시도 질의가 교훈으로 새지 않습니다."""
    with Memory(":memory:") as mem:
        mem.add_record(record([[fail("direction_mismatch", "replan", "asks video-to-text")], []],
                              [PV, {**PV, "direction": "video-to-text", "dataset": "MSRVTT->DiDeMo"}]), "DiDeMo 비디오-텍스트")
        text, _ = memory.Lessons(mem, "retrieve", fake_embed).for_plan("DiDeMo 비디오-텍스트", ["best"])
        assert "direction = video-to-text" in text and "MSRVTT->DiDeMo" not in text


def test_facts_filter_keeps_direction_and_dataset_lessons_to_matching_questions():
    datasets = {"didemo": ["DiDeMo"], "lsmdc": ["LSMDC"]}
    with seeded() as mem:
        les = memory.Lessons(mem, "retrieve", fake_embed, k_plan=5)
        plain = les.for_plan("DiDeMo에서 텍스트-비디오 R@1이 가장 높은 방법은?", ["best"], datasets)[0]
        assert "video-to-text" not in plain and "dataset = DiDeMo" in plain  # 방향 교훈은 빠지고 같은 데이터셋 교훈은 남음
        asked = les.for_plan("LSMDC 비디오-텍스트 R@1이 가장 높은 방법은?", ["best"], datasets)[0]
        assert "video-to-text" in asked and "dataset = DiDeMo" not in asked  # 다른 데이터셋의 교훈은 빠짐
        loose = memory.Lessons(mem, "retrieve", fake_embed, k_plan=5, match_facts=False)
        assert "video-to-text" in loose.for_plan("DiDeMo에서 텍스트-비디오 R@1이 가장 높은 방법은?", ["best"], datasets)[0]
        assert "dataset = DiDeMo" in les.for_plan("LSMDC 비디오-텍스트", ["best"])[0]  # datasets를 모르면 데이터셋은 가리지 않음


def test_vector_cache_is_kept_apart_per_embedding_method(tmp_path):
    """다른 임베딩(시험용 가짜 등)이 같은 저장소에 쓰여도 실제 임베딩의 캐시와 섞이지 않습니다."""
    path = tmp_path / "f.db"
    wrong = lambda texts: [[1.0, 0.0] for _ in texts]  # noqa: E731
    right = lambda texts: [[0.0, 1.0, 0.5] for _ in texts]  # noqa: E731
    with Memory(path) as mem:
        assert mem.vectors(["질문"], wrong, "fake") == {"질문": [1.0, 0.0]}
        assert mem.vectors(["질문"], right, "real") == {"질문": [0.0, 1.0, 0.5]}  # fake가 있어도 새로 계산
        assert mem.vectors(["질문"], wrong, "fake") == {"질문": [1.0, 0.0]}  # 같은 tag는 저장된 것을 씀
    with Memory(path) as mem:
        assert mem.vectors(["질문"], lambda t: 1 / 0, "real") == {"질문": [0.0, 1.0, 0.5]}  # 다시 열어도 유지


def test_old_untagged_vector_cache_is_dropped(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE vectors (question TEXT PRIMARY KEY, vec TEXT NOT NULL)")
    db.execute("INSERT INTO vectors VALUES ('q', '[1.0, 0.0]')")
    db.commit()
    db.close()
    with Memory(path) as mem:
        assert mem.db.execute("SELECT name FROM sqlite_master WHERE name='vectors'").fetchone() is None


def test_lessons_with_different_embed_functions_do_not_share_a_cache():
    def real(texts):
        return [[0.0, 1.0] for _ in texts]
    with seeded() as mem:
        memory.Lessons(mem, "retrieve", fake_embed).for_plan("DiDeMo 비디오-텍스트", ["best"])
        cached_fake = mem.db.execute("SELECT COUNT(*) FROM embeddings WHERE tag=?", (fake_embed.__qualname__,)).fetchone()[0]
        assert cached_fake > 0
        memory.Lessons(mem, "retrieve", real).for_plan("DiDeMo 비디오-텍스트", ["best"])
        assert mem.db.execute("SELECT COUNT(*) FROM embeddings WHERE tag=?", (real.__qualname__,)).fetchone()[0] == cached_fake


def test_a_case_without_a_known_fixed_value_is_not_shown():
    """고친 뒤의 질의가 없거나 그 칸이 바뀌지 않은 사례는 가르칠 것이 없어 꺼내지 않습니다."""
    with Memory(":memory:") as mem:
        mem.add_record(record([[fail("dataset_mismatch", "replan", "d")], []], [PV, PV]), "DiDeMo 사례")
        assert memory.Lessons(mem, "retrieve", fake_embed).for_plan("DiDeMo 질문", ["best"]) == ("", [])

"""4단계 3번: 피드백 메모리 검색 점검의 집계와 임계값 선택 규칙(모델 없음, 가짜 임베딩)."""
import json

from paper_research_agent import memory_eval as me

DATASETS = {"didemo": ["DiDeMo"], "lsmdc": ["LSMDC"]}
PV = {"tool": "best", "dataset": "DiDeMo", "metric": "R@1", "direction": "text-to-video", "method": None, "other_method": None}


def fake_embed(texts):
    out = []
    for t in texts:
        v = [1.0 if "비디오-텍스트" in t else 0.0, 1.0 if "lsmdc" in t.lower() else 0.0, 0.2]
        n = sum(x * x for x in v) ** 0.5
        out.append([x / n for x in v])
    return out


def run_line(qid, kind, detail, before, after):
    ok = {"passed": True, "failures": []}
    return {"id": qid, "decision": {"intent": "comparison"},
            "verdicts": [{"passed": False, "failures": [{"kind": kind, "detail": detail, "fix": "replan"}]}, ok],
            "drafts": [{"plan": before}, {"plan": after}]}


def write(tmp_path):
    runs, data = tmp_path / "runs", tmp_path / "data"
    runs.mkdir()
    data.mkdir()
    qs_a = [{"id": "a1", "question": "DiDeMo 비디오-텍스트 R@1 1위는?", "intent": "comparison"},
            {"id": "a2", "question": "LSMDC 텍스트-비디오 R@1 1위는?", "intent": "comparison"}]
    qs_b = [{"id": "b1", "question": "LSMDC 비디오-텍스트 R@5 1위는?", "intent": "comparison"},
            {"id": "b2", "question": "DiDeMo 텍스트-비디오 R@1 1위는?", "intent": "comparison"},
            {"id": "b3", "question": "TeachText와 비교한 논문은?", "intent": "relation"}]
    for name, qs in (("qa.json", qs_a), ("qb.json", qs_b)):
        (data / name).write_text(json.dumps(qs, ensure_ascii=False), encoding="utf-8")
    d = {"video-to-text": {**PV, "direction": "video-to-text"}}
    ra = [run_line("a1", "direction_mismatch", "asks video-to-text", PV, d["video-to-text"]),
          run_line("a2", "dataset_mismatch", "names lsmdc but uses MSRVTT->LSMDC", {**PV, "dataset": "MSRVTT->LSMDC"}, {**PV, "dataset": "LSMDC"})]
    rb = [run_line("b1", "direction_mismatch", "asks video-to-text", PV, d["video-to-text"])]
    for name, recs in (("ra.jsonl", ra), ("rb.jsonl", rb)):
        (runs / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    return runs, data, {"ra.jsonl": "qa.json", "rb.jsonl": "qb.json"}


def test_fold_uses_only_the_other_sets_and_only_comparison_questions(tmp_path):
    runs, data, sources = write(tmp_path)
    rows = me.fold_rows("qb.json", fake_embed, ["best"], DATASETS, runs, data, sources, thresholds=(0.0,))
    assert [r["id"] for r in rows] == ["b1", "b2"]  # 관계 질문 b3 제외
    b1, b2 = rows
    assert b1["v2t"] and b1["truth"] == ["direction_mismatch"] and "direction_mismatch" in b1["shown"]
    assert not b2["v2t"] and b2["truth"] == []
    # 저장소에는 qa의 실패만 있음: qb 자신의 실패(b1)는 들어 있지 않아 같은 질문이 새지 않음
    assert all(r["set"] == "qb.json" for r in rows)


def test_summarize_counts_coverage_fp_and_recall(tmp_path):
    runs, data, sources = write(tmp_path)
    rows = me.fold_rows("qb.json", fake_embed, ["best"], DATASETS, runs, data, sources, thresholds=(0.0, 0.99))
    low, high = me.summarize(rows, (0.0, 0.99))
    assert low["questions"] == 2 and low["v2t_questions"] == 1
    assert low["direction_coverage"] == 1.0 and low["direction_recall"] == 1.0 and low["n_direction_failed"] == 1
    assert low["direction_fp"] == 0.0  # 사실(묻는 방향)이 같은 사례만이라 b2(텍스트-비디오)에는 방향 교훈이 없음
    assert high["lessons_per_question"] <= low["lessons_per_question"]
    emb = me.summarize(me.fold_rows("qb.json", fake_embed, ["best"], DATASETS, runs, data, sources, thresholds=(0.0,),
                                    match_facts=False), (0.0,))[0]
    assert emb["direction_fp"] == 1.0  # 임베딩만이면 b2에도 방향 교훈이 꺼내짐
    assert low["dataset_recall"] is None and low["n_dataset_failed"] == 0  # 분모가 0이면 None


def test_dataset_lessons_are_checked_for_the_same_dataset(tmp_path):
    runs, data, sources = write(tmp_path)
    rows = {r["id"]: r for r in me.fold_rows("qb.json", fake_embed, ["best"], DATASETS, runs, data, sources, thresholds=(0.0,),
                                             k_plan=5, match_facts=False)}
    assert rows["b1"]["dataset_on_topic"] == [True]   # LSMDC 질문 <- LSMDC 데이터셋 교훈
    assert rows["b2"]["dataset_on_topic"] == [False]  # DiDeMo 질문 <- LSMDC 데이터셋 교훈(임베딩만이면 꺼내짐)
    summary = me.summarize(list(rows.values()), (0.0,))[0]
    assert summary["dataset_shown"] == 1.0 and summary["dataset_on_topic"] == 0.5
    facts = {r["id"]: r for r in me.fold_rows("qb.json", fake_embed, ["best"], DATASETS, runs, data, sources, thresholds=(0.0,),
                                              k_plan=5)}
    assert facts["b1"]["dataset_on_topic"] == [True] and facts["b2"]["dataset_on_topic"] == []  # 사실이 다르면 꺼내지 않음


def row(t, fp, cov):
    return {"t": t, "direction_fp": fp, "direction_coverage": cov}


def test_choose_threshold_takes_the_lowest_value_under_the_fp_limit():
    table = [row(0.0, 0.9, 1.0), row(0.6, 0.2, 1.0), row(0.7, 0.04, 0.8), row(0.8, 0.0, 0.4)]
    assert me.choose_threshold(table)["chosen"] == 0.7


def test_choose_threshold_refuses_when_no_value_separates_the_direction():
    assert me.choose_threshold([row(0.0, 0.9, 1.0), row(0.8, 0.5, 1.0)])["chosen"] is None
    low_cov = me.choose_threshold([row(0.0, 0.9, 1.0), row(0.8, 0.0, 0.3)])
    assert low_cov["chosen"] is None and low_cov["t_candidate"] == 0.8
    assert me.choose_threshold([row(0.5, None, None)])["chosen"] is None


def test_cached_embed_embeds_each_text_once():
    calls = []

    def count(texts):
        calls.extend(texts)
        return [[1.0] for _ in texts]
    emb = me.cached(count)
    emb(["a", "b"])
    emb(["b", "c", "a"])
    assert calls == ["a", "b", "c"]

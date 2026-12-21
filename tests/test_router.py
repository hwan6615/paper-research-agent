"""2단계 Router: 데이터 점검과 판단 규칙, 평가 지표. 모델 호출 없음(임베딩과 LLM은 가짜로 대신함)."""
import json
import re
from collections import Counter

import pytest

from paper_research_agent import router, router_eval
from paper_research_agent.router import INTENTS, EmbeddingClassifier, Router, decide

# 평가용 30문제(기존 판정 질문)에 나오는 이름. 예시와 개발용 질문이 평가용과 겹치지 않게 피해야 합니다.
TEST_NAMES = ["CLIP4Clip", "X-Pool", "Cap4Video", "CLIP2Video", "CLIP2TV", "X-CLIP", "DiffusionRet", "CenterCLIP", "VindLU",
              "Querybank", "QB-Norm", "MDMMT", "Frozen in Time", "TeachText", "HERO", "JSFusion", "TACo", "DiDeMo", "MSVD",
              "ActivityNet", "Expectation-Maximization"]


def test_seed_has_30_exemplars_and_20_dev_per_intent():
    count = Counter((q["intent"], q["split"]) for q in router.load_questions())
    assert set(count) == {(i, s) for i in INTENTS for s in ("exemplar", "dev")}
    assert all(count[(i, "exemplar")] == 30 and count[(i, "dev")] == 20 for i in INTENTS), count


def test_no_duplicate_questions():
    qs = [q["question"] for q in router.load_questions()]
    assert len(qs) == len(set(qs))


def test_seed_avoids_names_in_the_test_questions():
    hits = [(q["question"], n) for q in router.load_questions() for n in TEST_NAMES
            if re.search(re.escape(n), q["question"], re.I)]
    assert not hits, hits


def test_test_set_has_all_intents_and_no_overlap_with_seed():
    test = router.load_questions(router.TEST)
    assert Counter(q["intent"] for q in test) == {"relation": 12, "comparison": 10, "explanation": 8,
                                                  "out_of_scope": 10, "ambiguous": 10}
    assert {q["split"] for q in test} == {"test"}
    seen = {q["question"] for q in router.load_questions()}
    assert not [q["question"] for q in test if q["question"] in seen]
    assert len({q["question"] for q in test}) == len(test)


def test_loader_rejects_a_question_before_any_intent(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("질문\n", encoding="utf-8")
    with pytest.raises(ValueError):
        router.load_questions(p)


# ---------- 가짜 임베딩: 낱말 몇 개로 방향을 정함 ----------
AXES = {"비교": 0, "기반": 0, "수치": 1, "R@1": 1, "설명": 2, "어떻게": 2, "날씨": 3, "코드": 3, "그거": 4}


def fake_embed(texts):
    out = []
    for t in texts:
        v = [0.0] * 5
        for word, axis in AXES.items():
            if word in t:
                v[axis] += 1.0
        v = v or [0.2] * 5
        norm = sum(x * x for x in v) ** 0.5 or 1
        out.append([x / norm for x in v])
    return out


EXEMPLARS = [{"intent": "relation", "question": "A와 비교한 논문"}, {"intent": "comparison", "question": "R@1 수치"},
             {"intent": "explanation", "question": "어떻게 동작해"}, {"intent": "out_of_scope", "question": "날씨 코드"},
             {"intent": "ambiguous", "question": "그거 뭐야"}]


def test_embedding_classifier_picks_nearest_intent():
    clf = EmbeddingClassifier(EXEMPLARS, embed=fake_embed)
    assert clf.classify("B와 비교한 논문은")["intent"] == "relation"
    r = clf.classify("R@1 수치가 높은 방법")
    assert r["intent"] == "comparison" and r["score"] == pytest.approx(1.0) and r["margin"] > 0.5


def emb(intent, score, margin):
    return {"intent": intent, "score": score, "margin": margin, "scores": {}}


def test_confident_embedding_is_used_without_llm():
    d = decide("hybrid", emb("relation", 0.9, 0.2), None, 0.8, 0.1)
    assert (d.intent, d.action, d.source, d.llm_calls) == ("relation", "route", "embedding", 0)


def test_unsure_embedding_falls_back_to_llm_and_low_confidence_asks_back():
    low = emb("relation", 0.5, 0.01)
    assert router.needs_llm("hybrid", low, 0.8, 0.1)
    d = decide("hybrid", low, {"intent": "comparison", "confidence": "high"}, 0.8, 0.1)
    assert (d.intent, d.action, d.source, d.llm_calls) == ("comparison", "route", "llm", 1)
    d = decide("hybrid", low, {"intent": "comparison", "confidence": "low"}, 0.8, 0.1)
    assert (d.intent, d.action, d.guess) == ("ambiguous", "ask_back", "comparison") and d.message


def test_embedding_only_asks_back_when_unsure():
    d = decide("embedding", emb("relation", 0.5, 0.01), None, 0.8, 0.1)
    assert (d.action, d.intent, d.guess, d.llm_calls) == ("ask_back", "ambiguous", "relation", 0)
    assert not router.needs_llm("embedding", emb("relation", 0.5, 0.01), 0.8, 0.1)


def test_out_of_scope_is_rejected_and_ambiguous_is_asked_back():
    assert decide("hybrid", emb("out_of_scope", 0.9, 0.5), None, 0.5, 0.1).action == "reject"
    d = decide("hybrid", emb("ambiguous", 0.9, 0.5), None, 0.5, 0.1)
    assert d.action == "ask_back" and d.intent == "ambiguous" and "1)" in d.message


def test_llm_mode_always_calls_llm():
    d = decide("llm", None, {"intent": "explanation", "confidence": "high"}, 0.0, 0.0)
    assert (d.intent, d.source, d.llm_calls) == ("explanation", "llm", 1)


def test_router_end_to_end_with_fakes():
    r = Router(EmbeddingClassifier(EXEMPLARS, embed=fake_embed), 0.5, 0.1,
               chat=lambda *a, **k: {"text": json.dumps({"intent": "explanation", "confidence": "high"})})
    assert r.route("B와 비교한 논문", "hybrid").intent == "relation"
    assert r.route("모르겠는 말 zzz", "hybrid").source == "llm"


# ---------- 평가 지표 ----------

def pre(true, intent, score, margin, llm_intent=None, conf="high"):
    return {"question": "q", "intent": true, "emb": emb(intent, score, margin), "emb_seconds": 0.1, "llm_seconds": 1.0,
            "llm": {"intent": llm_intent or intent, "confidence": conf}}


def test_evaluate_counts_accuracy_ask_backs_and_unneeded_ask_backs():
    items = [pre("relation", "relation", 0.9, 0.3),                    # 바로 맞음
             pre("comparison", "relation", 0.4, 0.0, "comparison"),    # LLM이 고쳐 맞음
             pre("explanation", "relation", 0.4, 0.0, "explanation", "low"),  # 맞는 의도를 골랐지만 되물음: 불필요
             pre("ambiguous", "relation", 0.4, 0.0, "relation", "low")]       # 되물어야 했던 것: 맞음
    r = router_eval.evaluate(items, "hybrid", 0.8, 0.1, ci=False)
    assert r["accuracy"] == 0.75
    assert r["ask_back_rate"] == 0.5 and r["unneeded_ask_back_count"] == 1 and r["unneeded_ask_back_of_asked"] == 0.5
    assert r["misroute_rate_of_routed"] == 0.0
    assert r["llm_calls_per_question"] == 0.75
    assert r["mean_seconds"] == pytest.approx((0.1 + 1.1 * 3) / 4)
    assert r["confusion"]["explanation"]["ambiguous"] == 1


def test_bootstrap_ci_is_tight_when_all_correct_and_contains_the_mean():
    assert router_eval.bootstrap_ci([1] * 20) == (1.0, 1.0)
    lo, hi = router_eval.bootstrap_ci([1] * 15 + [0] * 5)
    assert lo < 0.75 < hi


def test_tune_prefers_fewer_llm_calls_within_one_point():
    items = [pre("relation", "relation", 0.9, 0.3) for _ in range(10)] + [pre("comparison", "relation", 0.6, 0.0, "comparison")]
    s, m = router_eval.tune(items, "hybrid")
    r = router_eval.evaluate(items, "hybrid", s, m, ci=False)
    assert r["accuracy"] == 1.0 and r["llm_calls_per_question"] == pytest.approx(1 / 11)


def test_dev_run_files_if_present_are_consistent():
    path = router_eval.RUNS / "router_dev.json"
    if not path.exists():
        pytest.skip("router_dev.json 없음: uv run python -m paper_research_agent.router_eval dev")
    saved = json.loads(path.read_text(encoding="utf-8"))
    pre_path = router_eval.RUNS / "router_dev_precomputed.json"
    precomputed = json.loads(pre_path.read_text(encoding="utf-8"))
    for mode, cfg in saved["settings"].items():
        again = router_eval.evaluate(precomputed, mode, cfg["min_score"], cfg["min_margin"], ci=False)
        assert again["accuracy"] == pytest.approx(saved["dev"][mode]["accuracy"])


# ---------- 3-4: 조회 순서(섞인 질문) ----------

def steps_router(steps):
    """분류는 임베딩이 하고(relation), 단계 판정 호출은 steps를 돌려주는 가짜 모델."""
    def chat(system, user, schema=None, **k):
        return {"text": json.dumps({"steps": steps})}
    return Router(EmbeddingClassifier(EXEMPLARS, embed=fake_embed), 0.5, 0.1, chat=chat)


def test_chain_of_reads_only_two_different_intents_as_mixed():
    assert router.chain_of(["relation", "comparison"]) == ["relation", "comparison"]
    assert router.chain_of(["relation", "relation"]) is None and router.chain_of(["comparison"]) is None


def test_route_without_split_does_not_call_the_steps_model():
    calls = []
    r = Router(EmbeddingClassifier(EXEMPLARS, embed=fake_embed), 0.5, 0.1, chat=lambda *a, **k: calls.append(1))
    d = r.route("B와 비교한 논문", "hybrid")
    assert d.steps == [] and d.steps_calls == 0 and not calls


def test_split_reads_a_chain_and_makes_its_first_step_the_intent():
    d = steps_router(["comparison", "relation"]).route("B와 비교한 논문", "hybrid", split=True)
    assert d.action == "route" and d.steps == ["comparison", "relation"] and d.intent == "comparison"
    assert d.guess == "relation" and d.steps_calls == 1 and d.steps_raw == ["comparison", "relation"]


def test_split_keeps_the_classifier_intent_for_a_single_lookup():
    # 단계 판정이 한 단계를 다른 의도로 말해도(explanation) 분류기의 의도를 바꾸지 않습니다. 같은 의도 둘도 한 단계입니다.
    for raw in (["explanation"], ["relation", "relation"]):
        d = steps_router(raw).route("B와 비교한 논문", "hybrid", split=True)
        assert d.steps == ["relation"] and d.intent == "relation" and d.steps_raw == raw


def test_split_is_skipped_when_the_router_does_not_route():
    d = steps_router(["relation", "comparison"]).route("날씨 코드", "hybrid", split=True)
    assert d.action == "reject" and d.steps == [] and d.steps_calls == 0


def test_steps_files_and_shots_are_new_and_shaped():
    dev = json.loads(router_eval.STEPS_DEV.read_text(encoding="utf-8"))
    test = json.loads(router_eval.STEPS_TEST3.read_text(encoding="utf-8"))
    assert len(dev) == 10 and len(test) == 48
    assert Counter(q["kind"] for q in test) == {"rc": 10, "cr": 8, "single": 26, "intersect": 4}
    assert all(q["steps"] in (["relation", "comparison"], ["comparison", "relation"]) for q in dev + test if q["kind"] in ("rc", "cr"))
    assert all(len(q["steps"]) == 1 for q in test if q["kind"] in ("single", "intersect"))
    assert Counter(q["steps"][0] for q in test if q["kind"] == "single") == {"relation": 8, "comparison": 10, "explanation": 8}
    seen = {q["question"] for q in router.load_questions()} | {q["question"] for q in router.load_questions(router.TEST)}
    seen |= {q["question"] for q in router.load_questions(router.TEST2)}
    mine = [q["question"] for q in dev + test]
    assert len(set(mine)) == len(mine) and not set(mine) & seen
    assert not {q for q, _ in router.STEPS_SHOTS} & (seen | set(mine))


def test_steps_metrics_counts_mixed_order_and_false_mixed():
    rc, cr = ["relation", "comparison"], ["comparison", "relation"]
    rows = [{"kind": "rc", "want": rc, "got": rc, "seconds": 1.0, "steps_calls": 1},
            {"kind": "rc", "want": rc, "got": cr, "seconds": 1.0, "steps_calls": 1},        # 섞인 줄은 알았지만 순서가 반대
            {"kind": "cr", "want": cr, "got": ["comparison"], "seconds": 1.0, "steps_calls": 1},  # 놓침
            {"kind": "single", "want": ["relation"], "got": ["relation"], "seconds": 1.0, "steps_calls": 1},
            {"kind": "single", "want": ["relation"], "got": rc, "seconds": 1.0, "steps_calls": 1}]  # 잘못 섞임
    m = router_eval.steps_metrics(rows)
    assert m["accuracy"] == pytest.approx(2 / 5) and m["mixed_exact"] == pytest.approx(1 / 3)
    assert m["mixed_detected"] == pytest.approx(2 / 3) and m["order_correct_of_detected"] == pytest.approx(1 / 2)
    assert m["single_exact"] == pytest.approx(1 / 2) and m["false_mixed"] == pytest.approx(1 / 2)

"""3-2: 평가 코드(질문 파일, 정답 계산, 채점, 집계). 모델은 가짜로 바꿉니다."""
import json
import re
from collections import Counter

import pytest

from paper_research_agent import agent_eval as ev, kb_ask, llm, multistep, router as router_mod

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


@pytest.fixture(scope="module")
def entries():
    return ev.load_questions()


# ---------- 질문 파일 ----------

def test_questions_file_shape(entries):
    assert [e["id"] for e in entries] == [f"m{n:02d}" for n in range(1, 31)]
    assert Counter(e["intent"] for e in entries) == {"relation": 12, "comparison": 10, "explanation": 8}
    assert sum(e["judged"] for e in entries) == 19
    assert all(re.search(r"[가-힣]", e["question"]) for e in entries)
    assert {e["gold_kind"] for e in entries if e["intent"] == "explanation"} == {None}


def test_questions_match_the_router_test_translations(entries):
    """Router 평가용 번역(data/router/test.txt)과 같은 질문입니다. 따로 고치면 어긋나지 않게 확인합니다."""
    lines = router_mod.TEST.read_text(encoding="utf-8").split("\n")
    ko = {l[2:]: lines[i + 1].strip() for i, l in enumerate(lines) if re.fullmatch(r"# m\d\d", l)}
    assert {e["id"]: e["question"] for e in entries} == ko


def test_gold_sets(kb, entries):
    golds = {e["id"]: ev.gold(kb, e) for e in entries}
    assert all(golds[e["id"]]["keys"] for e in entries if e["gold_kind"])
    assert all(golds[e["id"]] is None for e in entries if not e["gold_kind"])
    assert golds["m16"]["keys"] == {"clipvip220906430"}
    assert golds["m19"]["keys"] == {"clip2tv211105610"}  # 같은 분할(1k-A)에서 52.9 대 46.9
    assert len(golds["m20"]["keys"]) == 2 and len(golds["m01"]["keys"]) == 9
    # 기준 행(질문의 방법)은 정답에 들어가지 않는다
    assert "clip4clip210408860" not in golds["m13"]["keys"]


# ---------- 채점 ----------

def test_score_cases():
    assert ev.score({"a", "b"}, {"a", "b"}) == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact": True}
    s = ev.score({"a", "x"}, {"a", "b"})
    assert (s["precision"], s["recall"], s["f1"], s["exact"]) == (0.5, 0.5, 0.5, False)
    assert ev.score(set(), {"a"})["f1"] == 0.0 and ev.score(set(), {"a"})["precision"] == 0.0
    assert ev.score(set(), set())["exact"] and not ev.score({"a"}, set())["exact"]


def test_cited_keys_reads_row_and_wiki_ids_and_skips_reference_rows():
    given = [{"method": "A (1111.11111)", "paper": "1111.11111", "role": ev.REFERENCE},
             {"method": "B (2222.22222)", "paper": "2222.22222"}, {"method": "C (3333.33333)", "paper": "3333.33333"}]
    pages = {"W1": "3333.33333"}
    assert ev.cited_keys("- B [2]\n- A [1]\n- 근거 [W1] [9]\n\nSources\n[2] x", given, pages) == {"b222222222", "c333333333"}


def test_plan_ok(kb):
    want = {"tool": "higher_than", "method": "CLIP4Clip", "other_method": None, "dataset": "DiDeMo", "metric": "R@1",
            "direction": "text-to-video"}
    same = {**want, "method": "clip4clip", "dataset": "DIDEMO"}
    assert ev.plan_ok(kb, same, want) == {"tool_ok": True, "args_ok": True}
    assert ev.plan_ok(kb, {**same, "metric": "R@5"}, want) == {"tool_ok": True, "args_ok": False}
    assert ev.plan_ok(kb, {**same, "tool": "best"}, want) == {"tool_ok": False, "args_ok": False}
    assert ev.plan_ok(kb, {**same, "dataset": "MSVD"}, want)["args_ok"] is False
    assert ev.plan_ok(kb, None, want) == {"tool_ok": False, "args_ok": False}


def test_audit_flags():
    material = {"1": json.dumps({"method": "A", "R@1": 44.5})}
    ok = ev.audit("질문", "A의 R@1은 44.5입니다 [1].", material, [])
    assert not ok["flagged"]
    assert ev.audit("질문", "A의 R@1은 45.7입니다 [1].", material, [])["number_outside"]
    assert ev.audit("질문", "A는 検索 성능이 44.5입니다 [1].", material, [])["hanja"]
    assert ev.audit("질문", "- A 44.5 [1]\n- B", material, [])["uncited"]
    assert ev.audit("질문", "A [7]", material, [])["unknown_id"]
    assert ev.audit("질문", "- ZetaNet: 44.5 [1]", material, [])["unsupported"]  # ZetaNet이 근거에 없음
    assert not ev.audit("질문", "- B\n\n모릅니다.", material, [])["uncited"]


def test_rebuild_material_equals_what_the_answer_prompt_used(kb):
    """저장한 기록에서 점검 자료를 다시 만들 수 있어야 합니다(위키 본문은 저장하지 않으므로)."""
    p = {"tool": "describe", "method": "Cap4Video", "other_method": None, "dataset": None, "metric": "R@1",
         "direction": "text-to-video"}
    rows, papers, notes = kb_ask.run(kb, p)
    wiki = {a: ev.page_body((ev.WIKI / "papers" / f"{a}.md").read_text(encoding="utf-8"))[:kb_ask.WIKI_CHARS] for a in papers}
    a = kb_ask.answer_request("q", p, rows, papers, list(notes), wiki)
    assert ev.rebuild_material(a["given"], a["pages"]) == a["material"]
    p2 = {**p, "tool": "papers_using_method_as_baseline", "method": "TeachText"}
    rows, papers, notes = kb_ask.run(kb, p2)
    a = kb_ask.answer_request("q", p2, rows, papers, list(notes), {})
    assert ev.rebuild_material(a["given"], a["pages"]) == a["material"]


# ---------- 집계 ----------

def row(f1, exact=None, flagged=False, attempts=0, status="answered"):
    return {"id": "x", "status": status, "answered": status in ev.ANSWERED, "tool_ok": True, "args_ok": True,
            "score": None if f1 is None else {"precision": f1, "recall": f1, "f1": f1, "exact": f1 == 1.0 if exact is None else exact},
            "audit": {"flagged": flagged, "hanja": flagged, "garbled": False, "unknown_id": False, "uncited": False,
                      "unsupported": False, "number_outside": False},
            "seconds": 2.0, "llm_calls": 2, "tokens": 100, "attempts": attempts}


def test_summarize_and_paired_difference():
    a = [row(0.5), row(1.0), row(None)]
    b = [row(1.0), row(1.0), row(None)]
    s = ev.summarize(a)
    assert s["n"] == 3 and s["n_gold"] == 2 and s["f1"] == 0.75 and s["exact"] == 0.5 and s["seconds"] == 2.0
    d = ev.paired(a, b, lambda r: r["score"]["f1"])
    assert d["n"] == 2 and d["diff"] == pytest.approx(0.25) and d["ci"][0] <= 0.25 <= d["ci"][1]


def test_bootstrap_ci_is_a_point_when_values_are_equal():
    assert ev.bootstrap([1.0] * 10) == (1.0, 1.0)


def test_verifier_effect_counts():
    first = [row(1.0), row(0.5, flagged=True), row(0.5), row(None)]
    final = [row(1.0, attempts=1), row(1.0, attempts=1), row(0.0, attempts=2, status="partial"), row(None)]
    v = ev.verifier_effect(first, final)
    assert v["retried"] == 3 and v["false_rejection"] == 1  # 첫 답이 정확했는데 재시도한 질문 1개
    assert (v["fixed"], v["worse"], v["unchanged"]) == (1, 1, 1)
    assert v["flagged_first"] == 1 and v["flagged_final"] == 0 and v["statuses"]["partial"] == 1


def test_first_draft_cost_stops_at_the_first_verify():
    t = lambda n, s: {"node": n, "seconds": s, "llm_calls": 1, "prompt_tokens": 10, "output_tokens": 5}
    c = ev.first_draft_cost([t("route", 1), t("plan", 2), t("write", 3), t("verify", 0.1), t("write", 3)])
    assert c == {"seconds": 6, "llm_calls": 3, "tokens": 45, "attempts": 0}


# ---------- 실행(가짜 모델) ----------

def test_run_kb_ask_and_judge_with_a_fake_model(kb, entries, monkeypatch):
    e = next(x for x in entries if x["id"] == "m01")
    rows, _, _ = kb_ask.run(kb, e["gold_plan"])
    reply = "\n".join(f"- {r['method']} [{n}]" for n, r in enumerate(rows, 1))

    def fake(system, user, *, schema=None, num_predict=1024, num_ctx=0, think=False):
        text = json.dumps(e["gold_plan"]) if schema and "tool" in schema["properties"] else json.dumps({"answer": reply})
        return {"text": text, "prompt_tokens": 1, "output_tokens": 1}

    monkeypatch.setattr(llm, "chat", fake)
    rec = ev.run_kb_ask(kb, e)
    assert rec["status"] == "answered" and "material" not in rec["drafts"][0] and rec["llm_calls"] == 0  # 가짜는 USAGE를 안 올림
    j = ev.judge(kb, e, ev.gold(kb, e), rec["drafts"][0], rec["answer"], "answered")
    assert j["score"]["exact"] and j["tool_ok"] and j["args_ok"] and not j["audit"]["flagged"]
    nothing = ev.judge(kb, e, ev.gold(kb, e), None, "안내", "ask_back")
    assert nothing["score"]["f1"] == 0.0 and not nothing["answered"] and nothing["audit"] is None


def test_a_failed_generation_is_recorded_as_an_error_and_scored_as_no_answer(kb, entries, monkeypatch):
    e = next(x for x in entries if x["id"] == "m01")

    def boom(system, user, *, schema=None, num_predict=1024, num_ctx=0, think=False):
        if schema and "tool" in schema["properties"]:
            return {"text": json.dumps(e["gold_plan"])}
        raise RuntimeError("Ollama 500: token repeat limit reached")

    monkeypatch.setattr(llm, "chat", boom)
    rec = ev.run_kb_ask(kb, e)
    assert rec["status"] == "error" and rec["drafts"] == [] and "token repeat" in rec["error"]
    j = ev.judge(kb, e, ev.gold(kb, e), None, rec["answer"], rec["status"])
    assert not j["answered"] and j["score"]["f1"] == 0.0


# ---------- 3-3 질문 세트 ----------

def test_33_questions_shape_and_independence_from_the_32_set_and_router_data():
    qs = ev.load_questions(ev.SUITES["3-3"]["questions"])
    assert Counter(e["intent"] for e in qs) == {"relation": 12, "comparison": 16, "explanation": 8}
    assert len({e["id"] for e in qs}) == len(qs) == 36 and all(re.search(r"[가-힣]", e["question"]) for e in qs)
    seen = {e["question"] for e in ev.load_questions()}
    seen |= {q["question"] for q in router_mod.load_questions()} | {q["question"] for q in router_mod.load_questions(router_mod.TEST)}
    assert not [e["question"] for e in qs if e["question"] in seen]  # 3-2 질문, Router 예시/dev/test와 겹치지 않음
    assert not any(e["judged"] for e in qs)


def test_33_gold(kb):
    qs = ev.load_questions(ev.SUITES["3-3"]["questions"])
    golds = {e["id"]: ev.gold(kb, e) for e in qs}
    empty = [e["id"] for e in qs if e["gold_kind"] and not golds[e["id"]]["keys"]]
    assert empty == ["t11"]  # 정답이 비는 것은 COTS를 기반으로 한 방법 하나(모른다고 답해야 함)
    assert all(golds[e["id"]] is None for e in qs if not e["gold_kind"])
    assert golds["t23"]["keys"] == {"camoe210904290"} and len(golds["t25"]["keys"]) == 2


def test_suites_are_consistent():
    for name, cfg in ev.SUITES.items():
        assert set(cfg["first"].values()) <= set(cfg["runs"]) and set(cfg["first"]) <= set(cfg["conditions"])
        assert all(a in cfg["conditions"] and b in cfg["conditions"] for a, b in cfg["pairs"] + cfg["effects"])
        assert set(cfg["runs"]) | set(cfg["first"]) == set(cfg["conditions"])


def test_33b_questions_are_new_and_gold_is_computed(kb):
    qs = ev.load_questions(ev.SUITES["3-3b"]["questions"])
    assert Counter(e["intent"] for e in qs) == {"relation": 12, "comparison": 16, "explanation": 8}
    assert len({e["id"] for e in qs}) == len(qs) == 36 and not any(e["judged"] for e in qs)
    seen = {e["question"] for e in ev.load_questions()} | {e["question"] for e in ev.load_questions(ev.SUITES["3-3"]["questions"])}
    seen |= {q["question"] for q in router_mod.load_questions()} | {q["question"] for q in router_mod.load_questions(router_mod.TEST)}
    assert not [e["question"] for e in qs if e["question"] in seen]
    golds = {e["id"]: ev.gold(kb, e) for e in qs}
    assert [e["id"] for e in qs if e["gold_kind"] and not golds[e["id"]]["keys"]] == ["v10"]  # 모른다고 답해야 하는 질문. v08(LAFF)은 2026-12-26에 정답이 생김
    assert all(golds[e["id"]] is None for e in qs if not e["gold_kind"])
    assert all(len(golds[e["id"]]["keys"]) == 1 for e in qs if e["gold_kind"] == "top")


def test_33c_questions_and_router_test2_are_new(kb):
    qs = ev.load_questions(ev.SUITES["3-3c"]["questions"])
    assert Counter(e["intent"] for e in qs) == {"relation": 12, "comparison": 16, "explanation": 8}
    assert len({e["id"] for e in qs}) == len(qs) == 36 and not any(e["judged"] for e in qs)
    old = {e["question"] for s in ("3-2", "3-3", "3-3b") for e in ev.load_questions(ev.SUITES[s]["questions"])}
    router_seen = {q["question"] for q in router_mod.load_questions()} | {q["question"] for q in router_mod.load_questions(router_mod.TEST)}
    assert not [e["question"] for e in qs if e["question"] in old | router_seen]
    t2 = [q for q in router_mod.load_questions(router_mod.TEST2)]
    assert Counter(q["intent"] for q in t2) == {"relation": 12, "comparison": 8, "explanation": 8, "out_of_scope": 8, "ambiguous": 8}
    assert all(q["split"] == "test" for q in t2)
    mine = {q["question"] for q in t2}
    assert not mine & (old | router_seen | {e["question"] for e in qs})
    golds = {e["id"]: ev.gold(kb, e) for e in qs}
    assert [e["id"] for e in qs if e["gold_kind"] and not golds[e["id"]]["keys"]] == ["w07", "w14"]
    assert all(len(golds[e["id"]]["keys"]) == 1 for e in qs if e["gold_kind"] == "top")


# ---------- 3-4 질문 세트(여러 단계) ----------

Q34 = ev.ROOT / "data" / "agent" / "questions_34.json"
Q34_DEV = ev.ROOT / "data" / "agent" / "questions_34_dev.json"


def _signature(e):
    return json.dumps(e.get("gold_steps") or e["gold_plan"], sort_keys=True, ensure_ascii=False)


def test_34_questions_shape_and_independence():
    dev, test = ev.load_questions(Q34_DEV), ev.load_questions(Q34)
    assert len(dev) == 12 and len(test) == 43
    assert Counter(e["kind"] for e in dev) == {"chain_top": 5, "chain_higher": 3, "chain_list": 2, "intersect": 2}
    assert Counter(e["kind"] for e in test) == {"chain_top": 13, "chain_higher": 8, "chain_list": 6, "intersect": 6, "control": 10}
    both = dev + test
    assert len({e["id"] for e in both}) == len(both) and not any(e["judged"] for e in both)
    assert all(re.search(r"[가-힣]", e["question"]) for e in both)
    mixed = [e for e in both if e["kind"] != "control"]
    assert all(len(e["intents"]) == (1 if e["kind"] == "intersect" else 2) and e["gold_steps"] and not e.get("gold_plan") for e in mixed)
    assert all(e["intent"] in ("relation", "comparison") and e["gold_plan"] for e in both if e["kind"] == "control")
    old = [e for s in ("3-2", "3-3", "3-3b", "3-3c") for e in ev.load_questions(ev.SUITES[s]["questions"])]
    seen = {e["question"] for e in old} | {q["question"] for q in router_mod.load_questions()}
    seen |= {q["question"] for q in router_mod.load_questions(router_mod.TEST)}
    seen |= {q["question"] for q in router_mod.load_questions(router_mod.TEST2)}
    assert not [e["id"] for e in both if e["question"] in seen]
    old_plans = {_signature(e) for e in old if e.get("gold_plan")}
    assert not [e["id"] for e in both if e["kind"] == "control" and _signature(e) in old_plans]
    assert not {e["question"] for e in dev} & {e["question"] for e in test}
    assert not {_signature(e) for e in dev} & {_signature(e) for e in test}


def test_34_gold_is_computed_and_never_empty(kb):
    for path in (Q34_DEV, Q34):
        qs = ev.load_questions(path)
        golds = {e["id"]: ev.gold(kb, e) for e in qs}
        # y34(CoCa의 기반): 관계 3개가 모두 방법 이름이 아니어서 그래프에서 제외됨(2026-12-26, kb/corrections.json)
        assert {e["id"] for e in qs if not golds[e["id"]]["keys"]} == ({"y34"} if path == Q34 else set())
        assert all(len(golds[e["id"]]["keys"]) == 1 for e in qs if e["kind"] == "chain_top")


def test_multistep_gold_uses_the_relation_set_not_the_whole_dataset(kb):
    # 같은 데이터셋에서 가장 높은 방법과 달라야 연결이 필요한 질문입니다(DiDeMo: CLIP 기반 방법 중 1위는 VLAB).
    qs = {e["id"]: e for e in ev.load_questions(Q34_DEV)}
    g = multistep.gold(kb, qs["x01"]["gold_steps"])
    assert g["keys"] == {"vlab230513167"} and g["keys"] <= g["pool"] and len(g["pool"]) == 24
    best, _, _ = kb_ask.run(kb, {"tool": "best", "method": None, "other_method": None, "dataset": "didemo",
                                 "metric": "R@1", "direction": "text-to-video"})
    assert ev.method_key(best[0]) not in g["keys"]
    higher = multistep.gold(kb, qs["x06"]["gold_steps"])  # 기준 방법 자신의 행은 정답에서 제외
    assert len(higher["keys"]) == 2 and "clip4clip210408860" not in higher["keys"]
    both = multistep.gold(kb, qs["x11"]["gold_steps"])  # 두 관계 집합의 교집합
    assert len(both["keys"]) == 4


# ---------- 3-4: 측정 설정과 여러 단계 질의 채점 ----------

def test_34_suite_is_wired():
    cfg = ev.SUITES["3-4"]
    assert cfg["questions"] == Q34 and set(cfg["runs"]) == {"kb_ask", "agent_single", "agent_chain"}
    assert cfg["first"] == {"single_first": "agent_single", "chain_first": "agent_chain"}
    assert {g for g in cfg["groups"]} == {"mixed", "control"}
    qs = ev.load_questions(Q34)
    assert sum(cfg["groups"]["mixed"](e) for e in qs) == 33 and sum(cfg["groups"]["control"](e) for e in qs) == 10


def test_steps_plan_ok_needs_both_queries_for_a_chain(kb):
    steps = [{"tool": "papers_using_method_as_baseline", "method": "CLIP4Clip"},
             {"op": "top", "dataset": "msvd", "metric": "R@5", "direction": "text-to-video"}]
    first = {"tool": "papers_using_method_as_baseline", "method": "CLIP4Clip"}
    final = {"tool": "best", "method": None, "other_method": None, "dataset": "MSVD", "metric": "R@5", "direction": "text-to-video"}
    assert ev.steps_plan_ok(kb, steps, final, {"plan": first}) == {"tool_ok": True, "args_ok": True}
    assert ev.steps_plan_ok(kb, steps, final, None) == {"tool_ok": False, "args_ok": False}  # 한 질의만 낸 조건
    wrong_method = {"tool": "papers_using_method_as_baseline", "method": "DiDeMo"}
    assert ev.steps_plan_ok(kb, steps, final, {"plan": wrong_method}) == {"tool_ok": True, "args_ok": False}
    assert ev.steps_plan_ok(kb, steps, {**final, "metric": "R@1"}, {"plan": first})["args_ok"] is False
    assert ev.steps_plan_ok(kb, steps, {**final, "tool": "higher_than"}, {"plan": first})["tool_ok"] is False
    assert ev.steps_plan_ok(kb, steps, None, {"plan": first}) == {"tool_ok": False, "args_ok": False}


def test_steps_plan_ok_for_higher_than_checks_the_reference_method_and_for_intersect_ignores_order(kb):
    higher = [{"tool": "methods_built_on_method", "method": "CLIP4Clip"},
              {"op": "higher_than", "method": "CLIP4Clip", "dataset": "didemo", "metric": "R@1", "direction": "text-to-video"}]
    plan = {"tool": "higher_than", "method": "CLIP4Clip", "other_method": None, "dataset": "DiDeMo", "metric": "R@1",
            "direction": "text-to-video"}
    chain = {"plan": {"tool": "methods_built_on_method", "method": "CLIP4Clip"}}
    assert ev.steps_plan_ok(kb, higher, plan, chain)["args_ok"] is True
    assert ev.steps_plan_ok(kb, higher, {**plan, "method": "X-CLIP"}, chain)["args_ok"] is False
    both = [{"tool": "papers_using_method_as_baseline", "method": "CLIP4Clip"},
            {"tool": "papers_using_method_as_baseline", "method": "X-CLIP"}]
    swapped = {"tool": "papers_using_method_as_baseline", "method": "X-CLIP", "other_method": "CLIP4Clip"}
    assert ev.steps_plan_ok(kb, both, swapped, None)["args_ok"] is True
    assert ev.steps_plan_ok(kb, both, {**swapped, "other_method": None}, None)["args_ok"] is False


def test_routing_reads_intents_and_the_step_order():
    entries = [{"id": "a", "intents": ["relation", "comparison"]}, {"id": "b", "intent": "relation"},
               {"id": "c", "intents": ["relation"]}]
    run = {"a": {"decision": {"intent": "relation", "action": "route", "steps": ["relation", "comparison"]}},
           "b": {"decision": {"intent": "comparison", "action": "route", "steps": ["comparison"]}},
           "c": {"decision": {"intent": "relation", "action": "route", "steps": ["relation", "comparison"]}}}
    r = ev.routing(entries, run)
    assert r["correct"] == 2 and r["steps_correct"] == 1 and [w["id"] for w in r["steps_wrong"]] == ["b", "c"]


def test_verifier_effect_counts_wrong_first_answers_that_were_retried():
    def row(exact, attempts, status="answered"):
        return {"score": {"f1": float(exact), "exact": exact}, "attempts": attempts, "status": status, "audit": None}
    first = [row(False, 0), row(False, 0), row(True, 0)]
    final = [row(False, 2), row(True, 1), row(True, 1)]
    v = ev.verifier_effect(first, final)
    assert v["wrong_first"] == 2 and v["wrong_first_retried"] == 2 and v["false_rejection"] == 1 and v["fixed"] == 1


Q34B = ev.ROOT / "data" / "agent" / "questions_34b.json"


def test_34b_suite_is_wired_and_questions_are_new():
    cfg = ev.SUITES["3-4b"]
    assert cfg["questions"] == Q34B and set(cfg["runs"]) == {"kb_ask", "agent_single", "agent_chain", "chain_old"}
    assert "chain_old" in cfg["conditions"] and ("chain_old", "agent_chain") in cfg["pairs"]
    qs = ev.load_questions(Q34B)
    assert sum(cfg["groups"]["mixed"](e) for e in qs) == 12 and sum(cfg["groups"]["control"](e) for e in qs) == 26
    old = {q["question"] for f in ev.ROOT.glob("data/agent/questions*.json") if f != Q34B for q in ev.load_questions(f)}
    assert not old & {q["question"] for q in qs} and len({q["id"] for q in qs}) == len(qs)


# ---------- 4단계: 피드백 메모리 평가 ----------

Q4_DEV = ev.ROOT / "data" / "agent" / "questions_4_dev.json"


def test_4_suites_are_wired():
    for name in ("4-dev", "4"):
        cfg = ev.SUITES[name]
        assert set(cfg["runs"]) == {"base", "memory", "static"} and cfg["memory"] == {"base": "base", "others": ("memory", "static")}
        assert cfg["first"] == {"base_first": "base", "memory_first": "memory", "static_first": "static"}
        assert set(cfg["groups"]) == {"video_to_text", "other"}
    assert ev.SUITES["4-dev"]["questions"] == Q4_DEV and ev.SUITES["4"]["questions"].name == "questions_4.json"


def test_4_dev_questions_are_new_and_include_video_to_text():
    qs = ev.load_questions(Q4_DEV)
    cfg = ev.SUITES["4-dev"]
    assert len(qs) == 14 and len({q["id"] for q in qs}) == 14
    assert sum(cfg["groups"]["video_to_text"](q) for q in qs) == 11
    old = {q["question"] for f in ev.ROOT.glob("data/agent/questions*.json") if f != Q4_DEV for q in ev.load_questions(f)}
    assert not old & {q["question"] for q in qs}


Q4 = ev.ROOT / "data" / "agent" / "questions_4.json"


def _norm_signature(q):
    if q.get("gold_steps"):
        text = json.dumps(q["gold_steps"], sort_keys=True, ensure_ascii=False)
    else:
        p = q["gold_plan"]
        text = json.dumps([p["tool"], p["method"], p["other_method"], p["dataset"], p["metric"], p["direction"]], ensure_ascii=False)
    return text.lower().replace("-", "").replace(" ", "")  # 데이터셋 표기(DiDeMo/didemo, MSR-VTT/msrvtt)가 달라도 같은 질의로 봄


def test_4_sealed_questions_are_new_and_include_video_to_text():
    qs = ev.load_questions(Q4)
    cfg = ev.SUITES["4"]
    assert len(qs) == 71 and len({q["id"] for q in qs}) == 71
    assert sum(cfg["groups"]["video_to_text"](q) for q in qs) == 16
    assert len({_norm_signature(q) for q in qs}) == 71 and len({q["question"] for q in qs}) == 71
    # 4단계 뒤에 만든 질문(5단계, 두 단계 질문)은 비교하지 않습니다. 겹치면 안 되는 것은 4단계 당시에 본 질문입니다.
    others = [q for f in ev.ROOT.glob("data/agent/questions*.json") if f != Q4 and not f.name.startswith(("questions_5", "questions_chain", "questions_cap", "questions_fair", "questions_names", "questions_absent", "questions_winner"))
              for q in ev.load_questions(f)]
    assert not {q["question"] for q in others} & {q["question"] for q in qs}
    assert not {_norm_signature(q) for q in others} & {_norm_signature(q) for q in qs}


def rec(failures_by_attempt, memory_plan=None, memory_write=None):
    verdicts = [{"passed": not f, "failures": [{"kind": k, "detail": "d", "fix": fix} for k, fix in f], "judge": None}
                for f in failures_by_attempt]
    trace = [{"node": "plan", **({"memory": memory_plan} if memory_plan is not None else {})},
             {"node": "write", **({"memory": memory_write} if memory_write is not None else {})}]
    return {"verdicts": verdicts, "trace": trace}


def test_memory_effect_counts_first_draft_failures_and_pairs_with_base():
    entries = [{"id": f"q{i}", "question": ("비디오-텍스트 R@1" if i < 2 else "텍스트-비디오 R@1")} for i in range(4)]
    base = {"q0": rec([[("direction_mismatch", "replan")], []]), "q1": rec([[("no_citation", "rewrite")], []]),
            "q2": rec([[]]), "q3": rec([[]]), "q4": rec([[]])}
    mem = {"q0": rec([[]], ["row:1"], ["rule:no_citation"]), "q1": rec([[("no_citation", "rewrite")], []], ["row:2"], []),
           "q2": rec([[("unsupported", "rewrite")], []], [], ["rule:unsupported"]), "q3": rec([[]], [], [])}
    spec = {"base": "base", "others": ("memory",)}
    groups = ev.SUITES["4-dev"]["groups"]
    out = ev.memory_effect(entries, {"base": base, "memory": mem}, spec, groups)
    b, m = out["conditions"]["base"]["all"], out["conditions"]["memory"]["all"]
    assert (b["n"], b["failed"], b["plan_failed"], b["write_failed"]) == (4, 2, 1, 1)
    assert (m["failed"], m["plan_failed"], m["write_failed"]) == (2, 0, 2) and m["kinds"] == {"no_citation": 1, "unsupported": 1}
    assert (m["lessons_plan"], m["lessons_write"]) == (2, 2)
    p = out["paired"]["memory"]["all"]
    assert p["diff_failed"] == 0.0 and p["helped"] == 1 and p["hurt"] == 1  # q0는 사라지고 q2는 새로 생김
    assert p["diff_plan_failed"] == -0.25
    v2t = out["paired"]["memory"]["video_to_text"]
    assert v2t["n"] == 2 and v2t["helped"] == 1 and v2t["hurt"] == 0


def test_memory_effect_skips_questions_that_never_reached_the_verifier():
    entries = [{"id": "q0", "question": "a"}, {"id": "q1", "question": "b"}]
    base = {"q0": {"verdicts": [], "trace": []}, "q1": rec([[]])}  # q0는 되묻기
    mem = {"q0": {"verdicts": [], "trace": []}, "q1": rec([[]])}
    out = ev.memory_effect(entries, {"base": base, "memory": mem}, {"base": "base", "others": ("memory",)}, {})
    assert out["conditions"]["base"]["all"]["n"] == 1


def test_memory_report_mentions_every_condition():
    entries = [{"id": "q0", "question": "텍스트-비디오"}]
    runs = {"base": {"q0": rec([[("unsupported", "rewrite")], []])}, "memory": {"q0": rec([[]], ["row:1"], [])},
            "static": {"q0": rec([[]], ["rule:x"], ["rule:y"])}}
    m = ev.memory_effect(entries, runs, {"base": "base", "others": ("memory", "static")}, ev.SUITES["4-dev"]["groups"])
    text = ev.memory_report(m, 76)
    assert "저장소 76줄" in text and "교훈 없음 + 코드 Verifier" in text and "정적 규칙 + 코드 Verifier" in text

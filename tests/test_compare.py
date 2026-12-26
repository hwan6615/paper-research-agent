"""두 방법 비교의 결론을 코드가 계산하고 답과 대조하는지(모델 없음)."""
import pytest

from paper_research_agent import agents, answer_score, compare, kb_ask, reading


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


@pytest.fixture(scope="module")
def catalog(kb):
    return reading.Catalog(reading.method_table(kb), kb.kb["datasets"])


def look(kb, catalog, a, b, dataset, metric="R@1", absent=()):
    p = {"tool": "results", "method": a, "other_method": b, "dataset": dataset, "metric": metric, "direction": "text-to-video"}
    rows = kb_ask.run(kb, p)[0]
    return compare.outcome(p, rows, absent, catalog), rows


def test_wrong_winner_is_caught_and_right_one_is_not(kb, catalog):
    o, rows = look(kb, catalog, "CLIP2Video", "QB-Norm", "VATEX")
    assert (o["kind"], o["winner"]) == ("winner", "QB-Norm")
    bad = lambda text: bool(compare.problem(catalog, o, text))
    assert bad("CLIP2Video 가 더 높습니다. CLIP2Video 는 57.3 [1] 이고 QB-Norm 은 54.8 [2] 입니다.")
    assert not bad("QB-Norm(58.8) [3] 이 CLIP2Video(57.3) [1] 보다 높습니다.") and not bad("CLIP2Video 57.3 [1], QB-Norm 58.8 [3]")
    text = compare.written(o, rows, {})[0]
    assert "QB-Norm 쪽이 더 높습니다" in text and "58.8" in text and "57.3" in text and "Sources" in text


def test_no_winner_when_one_value_is_missing(kb, catalog):
    o, rows = look(kb, catalog, "X-CLIP", None, "DiDeMo", absent=["VideoPoet"])
    assert o["lack"] == ["VideoPoet"]
    bad = lambda text: bool(compare.problem(catalog, o, text))
    assert bad("X-CLIP 의 R@1 이 더 높습니다. ViT-B/16 설정에서 47.8 입니다 [2]. VideoPoet 에 대한 정보는 없습니다.")
    assert bad("VideoPoet 의 값이 없으므로 X-CLIP 이 더 높습니다.")
    assert bad("X-CLIP 이 VideoPoet 보다 더 높은 성능을 보입니다 [2].")
    for text in ("X-CLIP 의 더 높은 성능은 47.8 입니다 [2].", "X-CLIP 은 47.8 입니다 [2]. VideoPoet 의 값이 없어 어느 쪽이 더 높은지 알 수 없습니다.",
                 "X-CLIP 의 더 높은 값은 47.8 입니다 [2].", "X-CLIP 은 ViT-B/16 설정이 ViT-B/32 보다 더 높습니다."):
        assert not bad(text), text
    assert "비교할 수 없습니다" in compare.written(o, rows, {})[0]
    assert look(kb, catalog, "CLIP2Video", "CLIP2TV", "MSVD")[0]["lack"] == ["CLIP2TV"]


def test_rank_metrics_are_better_when_lower(kb, catalog):
    o, rows = look(kb, catalog, "CLIP4Clip", "X-CLIP", "LSMDC", "MnR")
    assert o["winner"] == "X-CLIP"
    assert compare.problem(catalog, o, "CLIP4Clip 이 X-CLIP 보다 MnR 이 낮습니다 [1].")
    assert not compare.problem(catalog, o, "X-CLIP 이 CLIP4Clip 보다 MnR 이 낮아 더 좋습니다 [1].")
    assert "낮을수록 좋음" in compare.written(o, rows, {})[0]


def test_ties_and_different_splits(kb, catalog):
    tie = look(kb, catalog, "CAMoE", "EMCL", "LSMDC")[0]
    assert tie["kind"] == "tie" and compare.problem(catalog, tie, "CAMoE 가 더 높습니다.") and not compare.problem(catalog, tie, "두 방법은 25.9 로 같습니다.")
    split = look(kb, catalog, "CLIP-ViP", "VLAB", "MSRVTT")[0]
    assert split["kind"] == "split" and compare.problem(catalog, split, "VLAB 이 CLIP-ViP 보다 높습니다.")  # 57.7 대 55.1
    assert not compare.problem(catalog, split, "CLIP-ViP 가 VLAB 보다 높습니다.") and compare.split_note(catalog, split, "CLIP-ViP 가 앞섭니다.")


def test_long_rows_of_one_method_do_not_push_out_the_other(kb, catalog, monkeypatch):
    assert look(kb, catalog, "QB-Norm", "CLIP2TV", "MSRVTT")[0]["winner"] == "CLIP2TV"
    monkeypatch.setattr(kb_ask, "PAIR_ROWS", False)
    assert look(kb, catalog, "QB-Norm", "CLIP2TV", "MSRVTT")[0]["lack"] == ["CLIP2TV"]


def test_questions_that_are_not_a_comparison_are_left_alone(catalog):
    base = {"dataset": "MSRVTT", "metric": "R@1", "direction": "text-to-video"}
    for p in ({"tool": "results", "method": "CLIP4Clip", "other_method": None}, {"tool": "higher_than", "method": "CLIP4Clip", "other_method": "X-CLIP"},
              {"tool": "results", "method": "RoME", "other_method": "MSR-VTT"}):
        assert compare.outcome({**base, **p}, [], (), catalog) is None


def test_agent_replaces_a_conclusion_the_model_keeps_wrong(kb, catalog):
    import asyncio
    o, rows = look(kb, catalog, "CLIP2Video", "QB-Norm", "VATEX")
    agent = agents.Agent(None, kb.kb["datasets"], None, chain=True, catalog=catalog)
    s = {"question": "VATEX에서 CLIP2Video랑 QB-Norm 중 R@1이 높은 건?", "intent": "comparison", "rows": rows, "given": rows, "notes": [], "pages": {},
         "material": {str(n): str(r) for n, r in enumerate(rows, 1)}, "answer": "CLIP2Video 가 QB-Norm 보다 높습니다 [1].", "decision": {"action": "route", "intent": "comparison"},
         "plan": {"tool": "results", "method": "CLIP2Video", "other_method": "QB-Norm", "dataset": "VATEX", "metric": "R@1", "direction": "text-to-video"},
         "citations": {"rows_given": 5, "cited": 1}, "attempts": 2}
    s["verdicts"] = asyncio.run(agent.verify_node(s))["verdicts"]
    assert "wrong_conclusion" in [f["kind"] for f in s["verdicts"][-1]["failures"]]
    final = asyncio.run(agent.give_up(s))["final"]
    assert final["status"] == "answered" and "QB-Norm 쪽이 더 높습니다" in final["answer"]


def test_grader_rejects_a_winner_without_the_other_value(kb):
    e = {"gold_plan": {"tool": "results", "method": "CLIP2Video", "other_method": "CLIP2TV", "dataset": "MSVD", "metric": "R@1", "direction": "text-to-video"}}
    grade = lambda text: answer_score.Scorer(kb).score(e, text)["ok"]
    assert not grade("CLIP2Video 가 47.0 으로 더 높습니다. CLIP2TV 의 값은 없습니다.") and grade("CLIP2Video 는 47.0 입니다. CLIP2TV 의 값은 없습니다.")


def test_either_or_question_looks_up_both_methods(catalog):
    p = {"tool": "results", "method": "STAN", "other_method": None, "dataset": "DiDeMo", "metric": "MdR", "direction": "text-to-video"}
    fix = lambda q: reading.correct(catalog, "comparison", q, p)
    assert catalog.method(fix("DiDeMo MdR이 더 나은 쪽은 STAN이야, DiffusionRet이야?")["other_method"]) == catalog.method("DiffusionRet")
    assert fix("STAN의 DiDeMo MdR은?")["other_method"] is None


def test_comparison_that_never_passes_the_check_is_written_by_code(kb, catalog):
    import asyncio
    o, rows = look(kb, catalog, "QB-Norm", "CLIP2TV", "MSRVTT")
    agent = agents.Agent(None, kb.kb["datasets"], None, chain=True, catalog=catalog)
    s = {"question": "QB-Norm이랑 CLIP2TV 중 MSR-VTT R@1이 더 높은 건 뭐야?", "intent": "comparison", "rows": rows, "given": rows, "notes": [], "pages": {},
         "material": {}, "answer": "CLIP2TV 가 더 높습니다 [rows 14].", "decision": {"action": "route", "intent": "comparison"}, "attempts": 2,
         "plan": {"tool": "results", "method": "QB-Norm", "other_method": "CLIP2TV", "dataset": "MSRVTT", "metric": "R@1", "direction": "text-to-video"},
         "verdicts": [{"passed": False, "failures": [{"kind": "no_citation", "detail": "", "fix": "rewrite"}]}]}
    final = asyncio.run(agent.give_up(s))["final"]
    assert final["status"] == "answered" and "CLIP2TV 쪽이 더 높습니다" in final["answer"] and compare.WRITTEN_UNCHECKED in final["answer"]


@pytest.mark.parametrize("a,b,dataset,metric,kind,says", [
    ("CAMoE", "EMCL", "LSMDC", "R@1", "tie", "서로 같습니다"), ("CLIP-ViP", "VLAB", "MSRVTT", "R@1", "split", "직접 비교할 수 없습니다"),
    ("CLIP2Video", "CLIP2TV", "MSVD", "R@1", "lack", "비교할 수 없습니다"), ("CLIP2Video", "QB-Norm", "VATEX", "R@1", "winner", None)])
def test_code_writes_comparisons_that_have_no_winner(kb, catalog, monkeypatch, a, b, dataset, metric, kind, says):
    import asyncio

    class Client:
        async def wiki(self, papers):
            return {}

    async def lookup(client, p, entities, chain):
        rows, papers, notes = kb_ask.run(kb, p)
        return rows, papers, notes

    def model(*args, **kwargs):
        raise RuntimeError("모델을 부름")

    monkeypatch.setattr(agents, "run_lookup", lookup)
    monkeypatch.setattr(kb_ask, "compose", model)
    plan = {"tool": "results", "method": a, "other_method": b, "dataset": dataset, "metric": metric, "direction": "text-to-video"}
    q = f"{dataset}에서 {a}와 {b} 중 {metric}이 더 높은 건?"
    agent = agents.Agent(Client(), kb.kb["datasets"], None, chain=True, catalog=catalog)
    rows, papers, notes = kb_ask.run(kb, plan)
    s = {"question": q, "intent": "comparison", "plan": plan, "rows": rows, "papers": papers, "notes": notes, "wiki": {}, "trace": []}
    out = asyncio.run(agent.agents["comparison"].ainvoke(s))
    if says is None:
        assert "모델을 부름" in out["error"]
        return
    assert says in out["answer"] and out["trace"][-1]["by_code"] == kind and "Sources" in out["answer"]
    v = asyncio.run(agent.verify_node({**s, **out, "verdicts": [], "decision": {}}))["verdicts"][-1]
    assert v["passed"], v["failures"]


def test_model_keeps_questions_the_fixed_answer_cannot_cover(kb, catalog):
    o = look(kb, catalog, "CAMoE", "EMCL", "LSMDC")[0]
    assert compare.settled(catalog, o, "LSMDC에서 CAMoE와 EMCL 중 R@1이 높은 방법은?")
    for q in ("LSMDC R@1이 CAMoE와 EMCL 중 어디가 높고 이유는 뭐야?", "LSMDC에서 CAMoE와 EMCL의 R@1, R@5를 비교해 줘", "LSMDC에서 CAMoE, EMCL, X-Pool의 R@1을 비교해 줘",
              "LSMDC와 MSVD에서 CAMoE와 EMCL의 R@1을 비교해 줘"):
        assert not compare.settled(catalog, o, q), q
    s = {"question": "LSMDC에서 ViT-B/16으로 CAMoE와 EMCL 중 R@1이 높은 건?", "plan": {"among": None}}
    assert agents.pair_outcome(catalog, s, "comparison", []) is None


def test_split_that_changes_the_winner_says_so(kb):
    row = lambda role, g, v, m: {"role": compare.ROLES[role], "split_group": g, "R@1": v, "method": m, "direction": "text-to-video", "setting": ""}
    rows = [row(0, "1K-A", 50, "A"), row(1, "1K-A", 40, "B"), row(0, "Full", 20, "A"), row(1, "Full", 30, "B")]
    o = compare.outcome({"tool": "results", "method": "A", "other_method": "B", "dataset": "d", "metric": "R@1", "direction": "text-to-video"}, rows)
    assert o["kind"] == "split" and o["shared"]


def test_activitynet_is_not_read_as_a_vit_setting(kb, catalog):
    assert not compare.SETTING.search("ActivityNet") and compare.SETTING.search("ViT-B/16")
    o = look(kb, catalog, "CLIP2TV", "CenterCLIP", "ActivityNet")[0]
    assert o["lack"] == ["CLIP2TV"] and compare.problem(catalog, o, "ActivityNet 에서 CenterCLIP 이 더 높습니다.")

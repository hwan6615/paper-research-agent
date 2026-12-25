"""답의 결론과 수치를 보는 채점. 값은 지식 베이스에서 읽어, 그래프를 고쳐도 테스트가 어긋나지 않게 합니다."""
import pytest

from paper_research_agent import answer_score, kb_ask


@pytest.fixture(scope="module")
def scorer():
    return answer_score.Scorer(kb_ask.KnowledgeBase())


def entry(tool, method=None, other=None, dataset="msvd", metric="R@1", direction="text-to-video", question="질문"):
    return {"question": question, "gold_kind": "set", "gold_plan": {
        "tool": tool, "method": method, "other_method": other, "dataset": dataset, "metric": metric, "direction": direction}}


PAIR = entry("results", "MDMMT-2", "X-CLIP")


@pytest.fixture(scope="module")
def best(scorer):
    kb = scorer.kb
    return {n: max(scorer.values(kb.method(n), PAIR["gold_plan"])) for n in ("MDMMT-2", "X-CLIP")}


@pytest.mark.parametrize("text, ok", [
    ("MDMMT-2 가 더 높습니다. X-CLIP 은 {x} [2], MDMMT-2 는 {m} [1] 입니다.", True),
    ("X-CLIP 이 MDMMT-2 보다 높습니다 [1][2].", False),
    ("MDMMT-2 ({m}) [1] 보다 X-CLIP ({x}) [2] 이 높습니다.", False),
    ("MDMMT-2 ({m}) [1] 보다 X-CLIP ({x}) [2] 이 낮습니다.", True),
    ("X-CLIP 은 MDMMT-2 보다 낫지 않습니다 [1].", True),
    ("X-CLIP 이 MDMMT-2 보다 나은 것은 아닙니다 [1].", True),
    ("MDMMT-2 ({m}) > X-CLIP ({x}) [1][2]", True),
    ("X-CLIP ({x}) is higher than MDMMT-2 ({m}).", False),
    ("가장 낮은 X-CLIP 결과와 가장 높은 MDMMT-2 결과를 비교하면 MDMMT-2 가 우세합니다.", True),
    ("X-CLIP 은 MDMMT-2+DSL ({m}) 보다 낮습니다 [1].", True),
    ("X-CLIP 은 {x} [2], MDMMT-2 는 {m} [1] 입니다.", True),   # 결론이 없어도 두 최고값이 있음
    ("MDMMT-2 는 {m} [1] 입니다.", False),                     # 한쪽만
    ("MDMMT-2 가 더 높습니다. MDMMT-2 는 12.3 [1] 입니다.", False),  # 없는 수치
    ("모릅니다.", False), ("", False)])
def test_compare(scorer, best, text, ok):
    answer = text.format(m=best["MDMMT-2"], x=best["X-CLIP"])
    assert scorer.score(PAIR, answer)["ok"] is ok


def test_compare_when_one_method_has_no_value(scorer):
    """LSMDC R@10에서 X-CLIP의 값은 그래프에 없음. MSR-VTT의 84.8을 가져온 답이 F1로는 만점이었습니다."""
    e = entry("results", "X-CLIP", "CLIP-ViP", "lsmdc", "R@10")
    have = scorer.values(scorer.kb.method("CLIP-ViP"), e["gold_plan"])
    assert have and not scorer.values(scorer.kb.method("X-CLIP"), e["gold_plan"])
    assert scorer.score(e, f"X-CLIP 의 값은 없습니다. CLIP-ViP 는 {max(have)} 입니다 [1].")["ok"]
    assert not scorer.score(e, f"X-CLIP 은 84.8 [W1], CLIP-ViP 는 {max(have)} [1] 입니다. 따라서 X-CLIP 이 더 높습니다.")["ok"]
    assert not scorer.score(e, f"CLIP-ViP ({max(have)}) [2] 보다 X-CLIP 이 더 높습니다.")["ok"]


def test_value_uses_only_the_asked_direction(scorer):
    e = entry("results", "X-Pool", dataset="lsmdc", metric="R@10", direction="video-to-text")
    right = scorer.values(scorer.kb.method("X-Pool"), e["gold_plan"])
    wrong = scorer.values(scorer.kb.method("X-Pool"), {**e["gold_plan"], "direction": "text-to-video"}) - right
    assert right and wrong
    assert scorer.score(e, f"{max(right)} [1]")["ok"] and not scorer.score(e, f"{max(wrong)} [1]")["ok"]


def test_top(scorer):
    e = entry("best", question="MSVD R@1 1위 방법은?")
    rows = answer_score.ev.gold(scorer.kb, e)["rows"]
    name, value = kb_ask.PAPER_SUFFIX.sub("", rows[0]["method"]), rows[0]["R@1"]
    assert scorer.score(e, f"{name} [1]")["ok"]
    assert scorer.score(e, f"R@1이 가장 높은 방법은 {name} 이며 {value} 입니다 [1]. 다음은 X-CLIP 입니다 [5].")["ok"]
    assert not scorer.score(e, f"{name} [1], X-CLIP [5]")["ok"]          # 순위 없이 여러 방법
    assert not scorer.score(e, "X-CLIP [5]")["ok"]
    assert not scorer.score(e, f"R@1이 가장 높은 방법은 {name} 이며 12.3 입니다 [1].")["ok"]


def test_other_questions_are_left_to_f1():
    assert answer_score.question_of(entry("higher_than", "X-CLIP")) is None
    assert answer_score.question_of({"gold_steps": [{"tool": "bases_of_method"}, {"op": "list"}]}) is None
    assert answer_score.question_of({"gold_steps": [{"tool": "bases_of_method"}, {"op": "top"}]})[0] == "top"

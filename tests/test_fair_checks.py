"""Verifier가 맞는 문장을 돌려보내지 않고, 틀린 문장은 계속 잡는지(모델 없음)."""
import json

import pytest

from paper_research_agent import kb_ask, verifier

ROWS = [{"method": "VLAB (2305.13167)", "paper": "2305.13167", "dataset": "msvd", "split": "1k-A", "setting": "GT prop.",
         "direction": "text-to-video", "R@1": 57.5, "R@5": 83.6},
        {"method": "CAMoE (2109.04290)", "paper": "2109.04290", "dataset": "msvd", "split": "full", "setting": "ViT-B/32",
         "direction": "text-to-video", "R@1": 49.8, "R@5": 79.2}]
TEXTS = {str(n): json.dumps(r, ensure_ascii=False) for n, r in enumerate(ROWS, 1)}
PLAN = {"tool": "results", "method": "VLAB", "other_method": "CAMoE", "dataset": "MSVD", "metric": "R@1", "direction": "text-to-video"}
PAIR = kb_ask.pair_numbers(PLAN, ROWS)
bad = lambda body, pair=None: bool(kb_ask.unsupported(body, TEXTS, pair))
uncited = lambda body: kb_ask.attach_sources(body, ROWS, {})[1]["uncited_items"]


@pytest.mark.parametrize("body, wrong", [
    ("VLAB [1] R@1: 57.5, CAMoE [2] R@1: 49.8", False),
    ("VLAB [1] R@1: 49.8, CAMoE [2] R@1: 57.5", True),
    ("VLAB (2305.13167) [1] (57.5%) > CAMoE (2109.04290) [2] (49.8%)", False),
    ("VLAB [1] (R@1 57.5) 가 CAMoE [2] (R@1 49.8) 보다 높습니다.", False),
    ("VLAB [1] (R@1 57.5, R@5 83.6), CAMoE [2] (R@1 49.8)", False),
    ("VLAB는 57.5 [1] 이고 CAMoE는 49.8 [2] 입니다.", False),
    ("VLAB는 49.8 [1] 이고 CAMoE는 57.5 [2] 입니다.", True)])
def test_a_value_right_after_an_id_belongs_to_that_id(body, wrong):
    assert bad(body) == wrong


@pytest.mark.parametrize("body, wrong", [
    ("* GT Proposals 설정: 57.5 [1]", False), ("* ViT-B/32, Text-to-Video: 49.8 [2]", False),
    ("* CAMoE full 설정: 49.8 [2]", False), ("* ViT-B/16, Text-to-Video: 49.8 [2]", True),
    ("* ViT-B/32 설정: 57.5 [1]", True), ("* QuasarNet2 설정: 49.8 [2]", True), ("* CAMoE: 57.5 [1]", True)])
def test_a_setting_of_the_cited_row_is_not_a_method_name(body, wrong):
    assert bad(body) == wrong


def test_a_comparison_may_quote_the_other_method():
    assert not bad("VLAB가 더 높습니다 (57.5 vs 49.8) [1]", PAIR) and bad("VLAB가 더 높습니다 (57.5 vs 49.8) [1]")
    assert bad("VLAB가 더 높습니다 (57.5 vs 48.1) [1]", PAIR)
    assert bad("- VLAB: 49.8 [1]", PAIR)  # 상대의 값만 쓰면 틀림
    assert bad("VLAB가 더 높습니다 (57.5 vs 79.2) [1]", PAIR)  # 상대의 다른 지표
    assert kb_ask.pair_numbers({**PLAN, "tool": "higher_than"}, ROWS) == {}


@pytest.mark.parametrize("line, n", [
    ("    * 참고: 분할이 명시되지 않았습니다.", 0), ("* 주의: 분할이 명시되지 않았습니다.", 0), ("    * 1k-A 분할에서 측정됨.", 0),
    ("* 분할이 명시되지 않았습니다.", 1), ("    * 7k-Train 분할에서 측정됨.", 1), ("    * QuasarNet2의 설정입니다.", 1),
    ("    * R@5는 83.6입니다.", 1), ("    * CAMoE보다 높습니다.", 1), ("    * 1위입니다.", 1)])
def test_a_note_under_a_cited_item_needs_no_id(line, n):
    assert uncited(f"* VLAB: 57.5 [1]\n{line}") == n


def test_a_heading_with_items_below_needs_no_id():
    assert uncited("* **VLAB**:\n    * 1k-A: 57.5 [1]") == 0
    assert uncited("* **VLAB**:\n* CAMoE: 49.8 [2]") == 1 and uncited("* **QuasarNet2**:\n    * 49.8 [2]") == 1
    assert uncited("* 참고: 근거 없음\n* VLAB: 57.5 [1]") == 1


def test_salvage_keeps_notes_only_with_their_item():
    body = "* VLAB: 57.5 [1]\n    * 참고: 분할이 다릅니다.\n* CAMoE: 11.1 [2]\n    * 참고: 설정이 다릅니다."
    text, counts = verifier.salvage(body, "q", ROWS, [], "R@1", ROWS, {}, TEXTS)
    assert counts == (2, 2) and "분할이 다릅니다" in text and "11.1" not in text and "설정이 다릅니다" not in text


def test_the_switch_restores_the_old_checks(monkeypatch):
    monkeypatch.setattr(kb_ask, "FAIR_CHECKS", False)
    assert bad("VLAB [1] R@1: 57.5, CAMoE [2] R@1: 49.8") and bad("* GT Proposals 설정: 57.5 [1]")
    assert uncited("* VLAB: 57.5 [1]\n    * 참고: 분할이 명시되지 않았습니다.") == 1 and kb_ask.pair_numbers(PLAN, ROWS) == {}

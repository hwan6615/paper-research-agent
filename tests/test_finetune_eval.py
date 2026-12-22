"""5단계 평가 세트와 코드 보정. 모델 없이 돕니다."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))
import evalset  # noqa: E402
import linking  # noqa: E402
from paper_research_agent import kb_ask  # noqa: E402


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


def test_eval_sets_parse_and_do_not_overlap(kb):
    dev, sealed = evalset.load("dev", kb), evalset.load("sealed", kb)
    assert (len(dev), len(sealed)) == (80, 160)
    known = evalset.known_questions()
    assert not evalset.overlaps(dev, known)
    assert not evalset.overlaps(sealed, known + [r["question"] for r in dev])


@pytest.mark.parametrize("question, metric", [
    ("MSVD에서 R@5가 가장 높은 방법은?", "R@5"), ("상위 다섯 건을 기준으로 1등은?", "R@5"),
    ("열 번째 순위까지 봤을 때", "R@10"), ("단번에 맞히는 확률은?", "R@1"), ("가장 좋은 방법은?", None),
])
def test_stated_metric(question, metric):
    assert linking.stated_metric(question) == metric


@pytest.mark.parametrize("question, direction", [
    ("MSVD의 video-to-text R@1", "video-to-text"), ("비디오를 쿼리로 쓴 CLIP2TV의 R@10", "video-to-text"),
    ("설명문으로 비디오를 골라낼 때", "text-to-video"), ("MSVD에서 R@1이 가장 높은 방법", None),
])
def test_stated_direction(question, direction):
    assert linking.stated_direction(question) == direction


def test_korean_names_link_only_with_table(kb):
    plain, korean = linking.Linker(kb, False), linking.Linker(kb, True)
    assert plain.method("엑스풀") is None
    assert korean.method("엑스 풀") == kb.method("X-Pool")
    assert korean.methods_in("클립4클립이랑 엑스풀 비교") == [kb.method("CLIP4Clip"), kb.method("X-Pool")]


def test_correct_fills_only_what_the_question_states(kb):
    plan = {"tool": "results", "method": "X", "other_method": None, "dataset": None, "metric": "R@1",
            "direction": "text-to-video"}
    out = linking.correct(linking.Linker(kb, True), "comparison", "디디모에서 엑스풀의 video-to-text R@5는?", plan)
    assert out == {"tool": "results", "method": "X-Pool", "other_method": None, "dataset": kb.kb["datasets"]["didemo"][0],
                   "metric": "R@5", "direction": "video-to-text"}

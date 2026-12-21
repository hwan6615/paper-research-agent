"""3-4: Verifier에 일부러 넣은 오류를 잡는지 재는 코드(모델 없음)."""
import json

import pytest

from paper_research_agent import kb_ask, verifier, verifier_eval as ve
from paper_research_agent.kbdefs import RUNS

DATASETS = {"didemo": ["DiDeMo"], "msvd": ["MSVD"]}
ROWS = [{"method": "CLIP4Clip (2104.08860)", "paper": "2104.08860", "dataset": "didemo", "split": "", "setting": "",
         "direction": "text-to-video", "R@1": 43.4, "R@5": 70.2, "R@10": 80.6, "evidence": "2104.08860 Table 5"},
        {"method": "VLAB (2305.13167)", "paper": "2305.13167", "dataset": "didemo", "split": "", "setting": "",
         "direction": "text-to-video", "R@1": 56.8, "R@5": 81.6, "R@10": 88.7, "evidence": "2305.13167 Table 3"}]
PLAN = {"tool": "best", "method": None, "other_method": None, "dataset": "DiDeMo", "metric": "R@1", "direction": "text-to-video"}
MATERIAL = {str(n): json.dumps(r, ensure_ascii=False) for n, r in enumerate(ROWS, 1)}
BODY = "- VLAB: R@1 56.8 [2]\n- CLIP4Clip: R@1 43.4 [1]"
DRAFT = {"given": ROWS, "pages": {}, "plan": PLAN, "notes": []}
QUESTION = "DiDeMo에서 R@1이 높은 방법은?"
METHODS = ["VLAB", "CLIP4Clip", "Cap4Video", "S3MA"]


def mutated(kind):
    return ve.mutate(kind, BODY, ROWS, {}, MATERIAL, QUESTION, METHODS)


def verdict(body):
    return ve.recheck("comparison", QUESTION, DRAFT, body, MATERIAL, DATASETS)


def test_the_unmutated_answer_passes_the_same_path():
    assert verdict(BODY).passed


@pytest.mark.parametrize("kind", ve.MUTATIONS)
def test_every_mutation_changes_the_answer_and_is_caught_or_known_to_be_missed(kind):
    body = mutated(kind)
    assert body and body != BODY
    caught = not verdict(body).passed
    # 이름 바꾸기는 목록 항목의 이름이 인용한 행에 없는지 보는 규칙(unsupported)이 잡습니다. 나머지는 모두 잡아야 합니다.
    assert caught, kind


def test_number_mutations_use_values_that_are_or_are_not_in_the_material():
    texts = " ".join(MATERIAL.values())
    new = mutated("number")
    assert [n for n in kb_ask.numbers_in(new) if n not in kb_ask.numbers_in(texts)]  # 근거 어디에도 없는 값
    other = mutated("number_other")
    assert kb_ask.numbers_in(other) <= kb_ask.numbers_in(texts)  # 근거 안에는 있는 값


def test_mutations_return_none_where_there_is_nothing_to_change():
    assert ve.mutate("hanja", BODY, ROWS, {}, MATERIAL, "検索 R@1은?", METHODS) is None  # 질문에 한자가 있음
    assert ve.mutate("drop_citation", "근거 없는 문장", ROWS, {}, MATERIAL, QUESTION, METHODS) is None


def test_saved_mutation_report_if_present_is_consistent():
    path = RUNS / "verifier_mutation.json"
    if not path.exists():
        pytest.skip("verifier_mutation.json 없음")
    r = json.loads(path.read_text(encoding="utf-8"))
    assert r["original"]["passed"] == r["original"]["n"] == r["n_bases"]
    assert set(r["mutations"]) == set(ve.MUTATIONS)
    assert all(m["caught"] <= m["n"] <= r["n_bases"] for m in r["mutations"].values())

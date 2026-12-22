"""5단계의 질문 읽기: 풀어 쓴 지표와 방향, 한글 이름, 그에 맞춘 Verifier 검사와 코드 보정. 모델 없이 돕니다."""
import json

import pytest

from paper_research_agent import agents, kb_ask, llm, reading, router as router_mod
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp
from paper_research_agent.verifier import plan_failures


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


@pytest.fixture(scope="module")
def catalog(kb):
    return reading.Catalog(reading.method_table(kb), kb.kb["datasets"])


def plan(**kw):
    return {"tool": "results", "method": "X-Pool", "other_method": None, "dataset": "DiDeMo", "metric": "R@1",
            "direction": "text-to-video", **kw}


def kinds(catalog, question, p, intent="comparison"):
    return sorted(f.kind for f in plan_failures(intent, question, p, catalog.datasets, catalog))


@pytest.mark.parametrize("name, label", [("엑스풀", "X-Pool"), ("액스풀", "X-Pool"), ("카모에", "CAMoE"), ("우코피아", "UCoFiA"),
                                         ("액스클립", "X-CLIP"), ("클립 포 클립", "CLIP4Clip")])
def test_korean_spellings_are_found_in_the_question(catalog, name, label):
    assert catalog.methods_in(f"{name}의 MSR-VTT R@1은?") == [catalog.method(label)]


@pytest.mark.parametrize("question", [
    "비디오-텍스트 R@1이 가장 높은 방법은?", "LAFF를 베이스라인으로 쓴 논문을 알려줘.", "텍스트-비디오 검색은 어느 게 좋아?",
    "티치텍스트를 비교 대상으로 둔 논문은?",
])
def test_common_words_are_not_read_as_datasets(catalog, question):
    assert catalog.datasets_in(question) == []


def test_paraphrased_metric_and_direction_are_not_rejected(catalog):
    q = "DiDeMo에서 영상을 질의로 주면 엑스풀이 상위 5개 안에 맞히는 비율은?"
    good = plan(metric="R@5", direction="video-to-text")
    assert kinds(catalog, q, good) == []
    assert kinds(catalog, q, plan()) == ["direction_mismatch", "metric_mismatch"]
    # 질문이 방향과 지표를 말하지 않으면 기본값이어야 합니다.
    assert kinds(catalog, "DiDeMo에서 X-Pool 성능은?", plan(metric="R@5", direction="video-to-text")) == [
        "direction_mismatch", "metric_mismatch"]
    # 읽지 못하는 표현은 모델의 값을 둡니다.
    assert kinds(catalog, "DiDeMo에서 X-Pool의 글-영상 대응 순위 성적은?", plan(metric="R@5", direction="video-to-text")) == []


def test_translated_names_pass_and_other_names_do_not(catalog):
    q = "디디모에서 액스풀의 R@1은?"
    assert kinds(catalog, q, plan()) == []
    assert kinds(catalog, q, plan(method="CLIP4Clip")) == ["method_not_in_question"]
    assert kinds(catalog, q, plan(method="없는방법")) == ["method_not_in_question"]
    # 질문에 코드가 모르는 영어 이름이 있으면, 다른 방법으로 바꾼 것을 믿지 않습니다.
    assert kinds(catalog, "Zzz9Net과 비교한 논문은?", plan(tool="papers_using_method_as_baseline", dataset=None),
                 "relation") == ["method_not_in_question"]


def test_without_a_catalog_the_old_checks_stay(kb):
    q = "DiDeMo에서 상위 5개 안에 드는 비율은?"
    old = plan_failures("comparison", q, plan(tool="best", method=None, metric="R@5"), kb.kb["datasets"])
    assert [f.kind for f in old] == ["metric_mismatch"]


def test_correct_turns_korean_names_into_kb_names(kb, catalog):
    out = reading.correct(catalog, "comparison", "디데모에서 액스풀의 R@5는?", plan(method="액스풀", dataset="디데모"))
    assert (out["method"], out["metric"]) == ("X-Pool", "R@5") and kb.dataset(out["dataset"]) == "didemo"


def test_correct_keeps_a_right_translation_next_to_another_name(catalog):
    out = reading.correct(catalog, "comparison", "MSR-VTT R@1은 액스풀이랑 X-CLIP 중 어느 쪽이 높아?",
                          plan(method="X-Pool", other_method="X-CLIP", dataset="MSR-VTT"))
    assert (out["method"], out["other_method"]) == ("X-Pool", "X-CLIP")


def fixed(catalog, question, p, **kw):
    out = reading.correct(catalog, "comparison", question, p, **kw)
    return out["tool"], out["method"]


@pytest.mark.parametrize("question, name", [
    ("X-CLIP보다 LSMDC 텍스트-비디오 R@1이 좋은 방법은 뭐야?", "X-CLIP"),
    ("MSR-VTT에서 top-5 정확도가 CLIP2TV보다 높은 방법은?", "CLIP2TV"),
    ("MSVD R@1에서 빈들루를 넘는 방법이 있어?", "VindLU"),
])
def test_methods_above_a_named_method_use_higher_than(catalog, question, name):
    assert fixed(catalog, question, plan(method=None)) == ("higher_than", name)


@pytest.mark.parametrize("question", [
    "X-Pool의 MSR-VTT R@1은?", "X-Pool과 CLIP4Clip 중 MSVD R@1이 어느 게 더 높아?", "X-Pool은 평균 풀링보다 뭐가 나아?",
    "MSVD에서 X-Pool보다 R@1이 낮은 방법은?", "MSVD R@1이 X-Pool을 넘지 못한 방법은 뭐야?",
])
def test_other_comparison_questions_keep_the_tool(catalog, question):
    assert fixed(catalog, question, plan())[0] == "results"


def test_second_lookup_picks_best_or_higher_than_from_the_wording(catalog):
    listing = "CLIP2TV와 비교한 방법들의 ActivityNet 텍스트-비디오 R@1을 보여줘."
    above = "CenterCLIP과 비교한 논문 중 MSVD에서 CenterCLIP보다 R@1이 높은 방법은?"
    pronoun = "Frozen in Time과 비교한 논문 가운데 LSMDC에서 그보다 R@1이 높은 방법은?"
    kw = {"compare": False, "narrowed": True}
    assert fixed(catalog, listing, plan(tool="higher_than", method="CLIP2TV"), **kw) == ("best", None)
    assert fixed(catalog, above, plan(tool="best", method=None), **kw) == ("higher_than", "CenterCLIP")
    assert fixed(catalog, pronoun, plan(tool="higher_than", method="Frozen in Time"), **kw) == (
        "higher_than", "Frozen in Time")


@pytest.mark.anyio
async def test_agent_reads_the_question_when_it_has_a_catalog(monkeypatch, catalog):
    """프롬프트에 읽는 법과 방법 이름이 붙고, 모델이 놓친 지표와 방향을 코드가 채웁니다. catalog가 없으면 예전과 같습니다."""
    prompts = []

    def model(system, user, *, schema=None, **kw):
        if "tool" in schema["properties"]:
            prompts.append(user)
            return {"text": json.dumps(plan(method="엑스풀", dataset="디디모"))}
        return {"text": json.dumps({"answer": "모릅니다."})}

    class Router:
        def route(self, question, mode="hybrid", split=False):
            return router_mod.Decision(intent="comparison", action="route", source="embedding", guess="comparison",
                                       message=None, steps=[])

    monkeypatch.setattr(llm, "chat", model)
    q = "디디모에서 영상을 질의로 주면 엑스풀의 상위 5개 안 적중률은?"
    async with KBClient(mcp) as client:
        datasets = await client.datasets()
        remote = reading.Catalog(await client.methods(), datasets)
        new = await agents.Agent(client, datasets, Router(), verify=False, catalog=remote).ask(q)
        old = await agents.Agent(client, datasets, Router(), verify=False).ask(q)
    assert (new["plan"]["method"], new["plan"]["metric"], new["plan"]["direction"]) == ("X-Pool", "R@5", "video-to-text")
    assert "# How to read the question" in prompts[0] and "X-CLIP" in prompts[0]
    assert old["plan"]["method"] == "엑스풀" and "# How to read the question" not in prompts[1]

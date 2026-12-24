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


# ---------- 지식 베이스에 없는 지표 ----------

@pytest.mark.parametrize("question, known, missing", [
    ("DiDeMo에서 CLIP4Clip보다 R@2이 높은 방법은?", [], ["R@2"]),
    ("MSVD에서 X-Pool의 recall@50은?", [], ["R@50"]),
    ("VATEX R@100 1위는?", [], ["R@100"]),
    ("MSR-VTT에서 MdR 상위 5개 방법은?", ["MdR"], []),
    ("LSMDC에서 평균 순위가 가장 좋은 방법은?", ["MnR"], []),
    ("CAMoE의 MSVD 평균 랭크는?", ["MnR"], []),
    ("Flickr30K에서 Precision@5와 Hit@3 1위는?", [], ["Precision@5", "Hit@3"]),
    ("Rsum이랑 nDCG 1위는?", [], ["Rsum", "nDCG"]),
    ("MSVD에서 R@1과 MdR을 보여줘", ["R@1", "MdR"], []),
    ("X-CLIP의 R@1/5/50은?", ["R@1", "R@5"], ["R@50"]),
])
def test_metrics_missing_from_the_kb_are_found(question, known, missing):
    assert reading.metrics_in(question) == (known, missing)


@pytest.mark.parametrize("question", [
    "MSR-VTT에서 상위 3개 방법 보여줘.", "MV-test1k에서 R@10이 높은 방법은?", "Top-5 안에 드는 비율이 높은 방법은?",
    "CLIP2Video의 R@1은?", "feature map을 쓰는 방법 중 R@5 1위는?", "평균적으로 순위가 높은 방법은?", "MSVD 순위 20위까지 보여줘",
])
def test_ordinary_questions_have_no_missing_metric(question):
    assert reading.metrics_in(question)[1] == []


def test_missing_metric_text_offers_the_same_question_with_r1():
    text = reading.missing_metric_text("VATEX에서 R@2가 높은 방법은?", ["R@2"])
    assert "R@2 기준으로는 답할 수 없습니다" in text and '"VATEX에서 R@1이 높은 방법은?"' in text
    assert "MdR, MnR만 있어" in text
    # R@K가 아닌 지표는 이름만 바꾸면 말이 되지 않을 수 있어 정해 둔 예를 씁니다
    assert "MSR-VTT에서 R@1이 가장 높은" in reading.missing_metric_text("MSVD에서 Rsum 1위는?", ["Rsum"])


# 없는 지표를 일부러 묻는 data/agent/metric_questions.json은 넣지 않습니다.
def test_questions_used_so_far_are_not_stopped_by_the_metric_rule():
    seen = {q["question"] for f in ("seed", "test", "test2", "test_decision")
            for q in router_mod.load_questions(router_mod.ROOT / "data" / "router" / f"{f}.txt")}
    for path in (router_mod.ROOT / "data" / "agent").glob("questions*.json"):
        seen |= {e["question"] for e in json.loads(path.read_text(encoding="utf-8"))}
    assert len(seen) > 500
    assert [q for q in seen if reading.metrics_in(q)[1]] == ["COCO 객체 탐지에서 mAP가 가장 높은 모델은?"]  # 범위 밖 질문


# ---------- MdR, MnR ----------

@pytest.mark.parametrize("question, want", [
    ("MSVD에서 MnR이 가장 낮은 방법은?", ("MnR", True)), ("MSR-VTT에서 MdR 상위 5개 방법은?", ("MdR", True)),
    ("MSVD에서 R@1이 가장 높은 방법의 MdR은?", ("MdR", False)), ("MSVD에서 R@5가 높은 방법은?", (None, False)),
])
def test_the_first_named_metric_ranks(question, want):
    assert reading.asked_rank(question) == want


@pytest.mark.parametrize("question, tool, metric, ranks", [
    ("DiDeMo에서 X-CLIP보다 MnR이 낮은 방법은?", "higher_than", "MnR", False),
    ("DiDeMo에서 X-CLIP보다 MnR이 좋은 방법은?", "higher_than", "MnR", False),
    ("DiDeMo에서 X-CLIP보다 MnR이 높은 방법은?", "best", "MnR", False),   # 더 나쁜 방법: 도구를 바꾸지 않음
    ("DiDeMo에서 X-CLIP보다 R@1이 낮은 방법은?", "best", "R@1", False),
    ("DiDeMo에서 X-CLIP의 R@1과 MdR은?", "best", "R@1", True),
])
def test_rank_metrics_are_set_by_code(catalog, question, tool, metric, ranks):
    plan = {"tool": "best", "method": None, "other_method": None, "dataset": "DiDeMo", "metric": "R@1", "direction": "text-to-video"}
    p = reading.correct(catalog, "comparison", question, plan)
    assert (p["tool"], p["metric"], p.get("ranks", False)) == (tool, metric, ranks)
    assert reading.expected_metric(question) == metric

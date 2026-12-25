"""두 단계 질문의 규칙: 관계의 방향과 단계 읽기, 답에서 빠진 방법 검사, 코드가 쓰는 목록. 모델 없이 돕니다."""
import pytest

from paper_research_agent import kb_ask, reading, verifier
from paper_research_agent.mcp_client import KBClient
from paper_research_agent.mcp_server import mcp
from test_agents import FakeModel, chain_plan, run_agent

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def catalog():
    kb = kb_ask.KnowledgeBase()
    return reading.Catalog(reading.method_table(kb), kb.kb["datasets"])


USING, BUILT = "papers_using_method_as_baseline", "methods_built_on_method"
BASELINES, BASES = "baselines_of_method", "bases_of_method"


@pytest.mark.parametrize("question, tool, two", [
    ("X-CLIP과 비교한 논문 중 MSVD R@1이 가장 높은 방법은?", USING, True),
    ("CLIP4Clip을 기준선으로 쓴 연구들이 DiDeMo에서 낸 R@1은?", USING, True),
    ("CLIP4Clip을 바탕으로 만든 방법 중 ActivityNet에서 R@1이 가장 높은 방법을 알려줘.", BUILT, True),
    ("S3MA가 비교한 방법들 중 LSMDC R@1이 가장 높은 방법은?", BASELINES, True),
    ("DiffusionRet이 바탕으로 삼은 방법들의 LSMDC R@1을 보여줘.", BASES, True),
    ("X-CLIP과 비교한 논문은 어떤 게 있어?", USING, False),
])
def test_relation_and_steps_are_read_from_the_question(catalog, question, tool, two):
    assert reading.relation_read(catalog, question)[0] == tool
    assert reading.two_steps(catalog, question) is two


@pytest.mark.parametrize("question", [
    "X-CLIP과 비교했을 때 MSVD R@1이 더 높은 방법은?", "MSVD에서 X-CLIP과 비교할 만한 방법의 R@1은?",
    "MSVD에서 CLIP4Clip과 X-CLIP의 R@1을 비교해 줘.", "CLIP4Clip과 X-CLIP을 둘 다 비교한 논문은?",
    "X-Pool과 비교하지 않은 논문 중 MSVD R@1이 가장 높은 건?", "MSVD R@1 1위 방법은 무엇을 기반으로 했어?",
])
def test_other_questions_are_left_to_the_model(catalog, question):
    assert reading.relation_read(catalog, question) is None and not reading.two_steps(catalog, question)


ROWS = [{"method": "A", "R@1": 50.0}, {"method": "A", "R@1": 48.0}, {"method": "B", "R@1": 45.0},
        {"method": "C", "R@1": 40.0, "role": kb_ask.REFERENCE_ROLE}]
PLAN = {"tool": "best", "metric": "R@1", "among": ["A", "B"]}


def test_missing_methods_are_found_only_when_every_method_was_asked():
    assert [n for n, _ in verifier.missing_rows("X와 비교한 논문들의 R@1은?", PLAN, ROWS, "- A: 50 [1]")] == [3]
    assert verifier.missing_rows("X와 비교한 논문들의 R@1은?", PLAN, ROWS, "- A: 48 [2]\n- B: 45 [3]") == []
    assert verifier.missing_rows("X와 비교한 논문 중 R@1이 가장 높은 건?", PLAN, ROWS, "A [1]") == []
    assert verifier.missing_rows("R@1은?", {**PLAN, "among": None}, ROWS, "A [1]") == []


Q_LIST = "CLIP4Clip을 기반으로 한 방법들의 MSVD R@1을 알려줘."


async def ask(monkeypatch, model, question, intent="comparison", **kw):
    async with KBClient(mcp) as client:
        cat = reading.Catalog(await client.methods(), await client.datasets())
    return await run_agent(monkeypatch, model, intent, question, chain=True, catalog=cat, **kw)


async def test_code_sets_direction_and_steps_even_when_router_and_model_are_wrong(monkeypatch):
    model = FakeModel([chain_plan(BASES, "CLIP4Clip"), chain_plan("best", None, "MSVD")], ["모릅니다."])
    out = await ask(monkeypatch, model, Q_LIST, steps=["comparison"])
    assert out["chain"]["plan"]["tool"] == BUILT and out["plan"]["among"]
    assert "the methods built on CLIP4Clip" in model.of("answer")[0]


async def test_the_list_is_written_by_code_when_the_model_keeps_leaving_methods_out(monkeypatch):
    model = FakeModel([chain_plan(BUILT, "CLIP4Clip"), chain_plan("best", None, "MSVD")], ["CLIP4Clip은 자료에 없습니다."])
    out = await ask(monkeypatch, model, Q_LIST, steps=["relation", "comparison"])
    given = out["drafts"][-1]["given"]
    assert out["status"] == "answered" and verifier.LISTED_NOTICE in out["answer"]
    assert verifier.missing_rows(Q_LIST, out["plan"], given, out["answer"]) == []
    assert any("leaves out" in u for u in model.of("answer"))


async def test_rules_off_keeps_the_old_behaviour(monkeypatch):
    model = FakeModel([chain_plan("best", None, "MSVD")], ["모릅니다."])
    out = await ask(monkeypatch, model, Q_LIST, steps=["comparison"], chain_rules=False)
    assert out["chain"] is None and "the methods built on" not in model.of("answer")[0]


# ---------- 조회 상한: 기준 행은 분할마다 하나, 맞는 방법은 모두 ----------

def test_reference_rows_no_longer_push_out_the_higher_methods(monkeypatch):
    kb = kb_ask.KnowledgeBase()
    p = chain_plan("higher_than", "Querybank Normalisation", "MSRVTT")
    rows, _, notes = kb_ask.run(kb, p)
    refs = [r for r in rows if r.get("role") == kb_ask.REFERENCE_ROLE]
    assert len(refs) == len({r.get("split_group") for r in refs}) and max(r["R@1"] for r in refs) == 47.2
    assert len(rows) > len(refs) and any("more reference rows" in n for n in notes)
    monkeypatch.setattr(kb_ask, "FULL_LISTS", False)
    old, _, _ = kb_ask.run(kb, p)
    assert len(old) == 15 and all(r.get("role") == kb_ask.REFERENCE_ROLE for r in old)


def test_long_lists_are_not_cut_but_plain_rankings_stay_the_same(monkeypatch):
    kb = kb_ask.KnowledgeBase()
    rows, _, notes = kb_ask.run(kb, chain_plan("higher_than", "Frozen in Time", "MSRVTT"))
    assert len({r["method"] for r in rows if r.get("role") != kb_ask.REFERENCE_ROLE}) == 28
    assert not any("only the first" in n for n in notes)
    found = [r["method"] for r in kb_ask.run(kb, chain_plan("papers_using_method_as_baseline", "Frozen in Time"))[0]]
    listed = kb_ask.run(kb, {**chain_plan("best", None, "MSRVTT"), "among": found})[0]
    assert len({r["method"] for r in listed}) == 20
    ranking = kb_ask.run(kb, chain_plan("best", None, "MSRVTT"))
    monkeypatch.setattr(kb_ask, "FULL_LISTS", False)
    assert kb_ask.run(kb, chain_plan("best", None, "MSRVTT")) == ranking and len(ranking[0]) <= 15


def test_single_step_lists_are_checked_but_first_place_questions_are_not():
    single = {"tool": "higher_than", "metric": "R@1"}
    assert [n for n, _ in verifier.missing_rows("C보다 R@1이 높은 방법은?", single, ROWS, "A [1]")] == [3]
    assert verifier.missing_rows("C보다 R@1이 높은 방법 중 가장 높은 건?", single, ROWS, "A [1]") == []
    assert verifier.missing_rows("R@1 순위는?", {"tool": "best", "metric": "R@1"}, ROWS, "A [1]") == []


@pytest.mark.parametrize("on", [True, False])
async def test_list_check_can_be_switched_off(monkeypatch, on):
    model = FakeModel([chain_plan("higher_than", "X-CLIP", "LSMDC")], ["Hierarchical Cross-Modal Interaction [2]"])
    out = await ask(monkeypatch, model, "LSMDC에서 X-CLIP보다 R@1이 높은 방법은?", steps=["comparison"], list_check=on)
    assert (verifier.LISTED_NOTICE in out["answer"]) is on

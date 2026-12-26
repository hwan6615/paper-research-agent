"""되묻기 전에 조회할 것을 찾는 길과 주제 검색(모델 없음)."""
import asyncio
import json

import pytest

from paper_research_agent import agents, kb_ask, llm, reading, router, topic_search, verifier


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


@pytest.fixture(scope="module")
def catalog(kb):
    return reading.Catalog(reading.method_table(kb), kb.kb["datasets"])


class Fixed:
    """정한 판정을 내는 Router와, 정한 선택을 내는 모델."""
    def __init__(self, choice, action="ask_back", intent="ambiguous", steps=(), source="embedding"):
        self.asked, self.choice = [], choice
        self.d = router.Decision(intent=intent, action=action, source=source, steps=list(steps))
        self.chat = self._chat

    def route(self, *a, **k):
        return self.d

    def _chat(self, system, user, schema=None, **k):
        self.asked.append(schema["properties"]["choice"]["enum"])
        return {"text": json.dumps({"choice": self.choice})}


def go(kb, catalog, question, fixed, **kw):
    agent = agents.Agent(None, kb.kb["datasets"], fixed, chain=True, catalog=catalog, **kw)
    return asyncio.run(agent.route({"question": question}))["decision"]


def test_choices_follow_the_names_in_the_question(kb, catalog):
    for q, choice, allowed in (("LAFF 알려줘", "explanation", "explanation"), ("VATEX 순위 보여줘", "comparison", "comparison"),
                               ("캡션을 쓰는 방법은?", "topic", "topic")):
        f = Fixed(choice)
        d = go(kb, catalog, q, f)
        assert (d["action"], d["intent"], d["source"]) == ("route", choice, "resolve") and allowed in f.asked[0]
    assert "topic" not in router.resolve_choices(["x"], []) and "explanation" not in router.resolve_choices([], [])


def test_asks_back_only_for_what_is_missing(kb, catalog):
    assert go(kb, catalog, "제일 좋은 방법은?", Fixed("ranking"))["message"] == router.NO_DATASET_TEXT
    assert go(kb, catalog, "그 방법은 어때?", Fixed("earlier"))["message"] == router.EARLIER_TEXT
    assert go(kb, catalog, "점심 추천해줘", Fixed("out_of_scope"))["action"] == "reject"


def test_questions_with_a_method_or_two_steps_or_unknown_names_are_left_alone(kb, catalog):
    for q, f in (("CLIP4Clip의 MSVD R@1은?", Fixed("x", "route", "comparison", ["comparison"])),
                 ("MSVD 1위는 무엇을 기반으로 했어?", Fixed("x", "route", "comparison", ["comparison", "relation"])),
                 ("날씨 어때?", Fixed("x", "reject", "out_of_scope")), ("CapDec 설명해줘", Fixed("x", "route", "explanation", ["explanation"]))):
        go(kb, catalog, q, f)
        assert not f.asked, q
    f = Fixed("x")
    assert go(kb, catalog, "LAFF 알려줘", f, ask_less=False)["action"] == "ask_back" and not f.asked


def fake_embed(texts):
    out = []
    for t in texts:
        v = [float("caption" in t.lower() or "캡션" in t), float("hubness" in t.lower()), 0.01]
        n = sum(x * x for x in v) ** .5
        out.append([x / n for x in v])
    return out


def test_search_finds_papers_and_named_terms():
    index = topic_search.TopicIndex(embed=fake_embed)
    pages = [p for p, _ in index.search("캡션을 활용하는 방법은?")]
    assert 0 < len([p for p in pages if not p.startswith("term ")]) <= topic_search.MAX_PAPERS
    assert index.search("MdR이 무슨 뜻이야?")[0][0] == "term MdR"
    assert index.search("mean pooling은 어떻게 쓰여?")[0][0] == "term Mean-Pooling"


def test_topic_question_is_searched_written_and_checked(kb, catalog, monkeypatch):
    class Client:
        async def search(self, p):
            assert p["query"] == "캡션을 쓰는 방법은?"
            return {"2301.00184": "Cap4Video uses captions from a zero-shot captioner."}, ["found by a topic search"]

    def chat(system, user, schema=None, **k):
        if "choice" in schema["properties"]:
            return {"text": '{"choice": "topic"}'}
        assert "topic search" in user
        return {"text": json.dumps({"answer": "- Cap4Video 는 생성한 캡션을 씁니다 [W1]."}, ensure_ascii=False)}

    monkeypatch.setattr(llm, "chat", chat)
    f = Fixed("topic")
    out = asyncio.run(agents.Agent(Client(), kb.kb["datasets"], f, chain=True, catalog=catalog).ask("캡션을 쓰는 방법은?"))
    assert out["status"] == "answered" and out["answer"].startswith(reading.TOPIC_NOTE) and "2301.00184" in out["answer"]


def test_dataset_without_a_method_is_ranked(kb, catalog, monkeypatch):
    monkeypatch.setattr(kb_ask, "plan", lambda *a, **k: {"tool": "results", "method": "MSRVTT", "other_method": None, "dataset": "MSRVTT",
                                                         "metric": "R@1", "direction": "text-to-video"})

    async def lookup(client, p, entities, chain):
        raise RuntimeError(p["tool"], p["method"])
    monkeypatch.setattr(agents, "run_lookup", lookup)
    agent = agents.Agent(None, kb.kb["datasets"], None, chain=True, catalog=catalog)
    with pytest.raises(RuntimeError) as e:
        asyncio.run(agent.agents["comparison"].ainvoke({"question": "MSR-VTT 결과 좀 보여줘", "intent": "comparison", "trace": []}))
    assert e.value.args == ("best", None)

"""자료에 없는 이름, 비슷한 다른 이름, 오타, 최고 성능의 기준 시점(모델 없음)."""
import pytest

from paper_research_agent import agents, kb_ask, near, reading, verifier


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


@pytest.fixture(scope="module")
def catalog(kb):
    return reading.Catalog(reading.method_table(kb), kb.kb["datasets"])


def test_lookalikes_are_not_joined_but_typos_are(kb, monkeypatch):
    label = lambda n: kb.kb["methods"][kb.method(n)]["label"] if kb.method(n) else None
    assert [label(n) for n in ("BLIP-2", "InternVideo2", "MDMMT-3", "VideoCLIP-XL", "CLIP-ViT")] == [None] * 5
    assert [label(n) for n in ("CLIP4Clp", "Cap4Vid", "TeachText", "DiffusionRett")] == ["CLIP4Clip", "Cap4Video", "TT-CE+v", "DiffusionRet"]
    monkeypatch.setattr(near, "GUARD", False)
    assert label("BLIP-2") == "BLIP"


def test_reads_absent_names_in_the_question(catalog):
    gone = lambda q: [(w["word"], w["like"] and catalog.method_label(w["like"])) for w in catalog.odd_words(q) if not w["id"]]
    assert gone("CapDec 설명해줘") == [("CapDec", None)]
    assert gone("EVA-CLIP 설명해줘") == [("EVA-CLIP", "CLIP")]
    assert gone("CLIP-ViP2와 TS2-Net v2의 차이는?") == [("CLIP-ViP2", "CLIP-ViP"), ("TS2-Net v2", "TS2-Net")]
    assert gone("BLIP-2 설명해줘") == [("BLIP-2", "BLIP")] and catalog.methods_in("BLIP-2 설명해줘") == []
    for q in ("CLIP4Clip-meanP의 MSR-VTT R@1은?", "QB-Norm에서 CSLS가 뭐야?", "CLIP-B/32 모델은?", "VindLU-L의 DiDeMo MdR은?", "TT-CE+의 Text-to-Video R@10은?"):
        assert catalog.odd_words(q) == [], q
    assert reading.read_as(catalog, "CLIP4Clp의 R@1은?") == [("CLIP4Clp", "CLIP4Clip")]


def test_model_slots_with_datasets_or_phrases_are_not_absent_methods(catalog):
    assert catalog.absent("캡덱") and catalog.absent("CapDec")
    assert not any(catalog.absent(n) for n in ("MSVD", "DiDeMo", "MdR", "RSum", "null", None, "카모이랑 클립4클립", "CLIP4Clip"))


def test_absent_method_is_dropped_from_a_question_with_a_known_one(catalog):
    q, base = "BLIP-2와 CLIP4Clip 중 MSVD R@1이 높은 것은?", {"dataset": "msvd", "metric": "R@1", "direction": "text-to-video"}
    p = agents.drop_absent(catalog, q, {**base, "tool": "higher_than", "method": "BLIP", "other_method": "CLIP4Clip"})
    assert (p["tool"], p["method"], p["other_method"]) == ("results", "CLIP4Clip", None)
    same = {**base, "tool": "results", "method": "CLIP4Clip", "other_method": None}
    assert agents.drop_absent(catalog, "CLIP4Clip의 MSVD R@1은?", same) == same


def test_not_in_the_knowledge_base_counts_as_unknown_only_without_material():
    text = "CapDec 에 대한 정보는 제공된 지식 기반에 포함되어 있지 않습니다."
    kinds = lambda given: [f.kind for f in verifier.answer_failures("explanation", "CapDec 설명해줘", {"tool": "describe", "method": "CapDec"}, [], [],
                                                                    text, {"rows_given": given, "cited": 0}, {})]
    assert verifier.NO_MATERIAL.search(text) and not verifier.says_unknown(text)
    assert not verifier.NO_MATERIAL.search("The provided knowledge base does not contain it.")
    assert "answered_without_material" not in kinds(0) and "no_citation" in kinds(3)


def test_best_claims_need_a_date():
    assert reading.needs_as_of("Cap4Video는 네 벤치마크에서 최상위 성능을 달성합니다 [W1].")
    assert not reading.needs_as_of("논문 발표 당시 최고 성능을 냈습니다 [W1].") and not reading.needs_as_of("캡션을 씁니다 [W1].")


def test_the_graph_answers_without_the_model(catalog, kb):
    """자료에 없는 이름은 Router 뒤에 바로 안내로 갑니다. 질의 고르기와 답 쓰기를 부르지 않습니다."""
    import asyncio
    from types import SimpleNamespace

    class Decision:
        action, intent, source, steps, message = "route", "explanation", "llm", ["explanation"], None

        def as_dict(self):
            return {"action": self.action, "intent": self.intent, "steps": self.steps, "message": None}

    router = SimpleNamespace(route=lambda *a, **k: Decision())
    agent = agents.Agent(None, kb.kb["datasets"], router, chain=True, catalog=catalog)
    out = asyncio.run(agent.ask("CapDec 설명해줘"))
    assert out["status"] == "not_found" and "CapDec" in out["answer"] and out["drafts"] == []


def test_difference_with_one_known_method_is_answered_as_its_explanation(catalog):
    yes = lambda q: reading.explains_known(catalog, q)
    assert yes("UCoFiA랑 MetaCLIP은 뭐가 달라?") and yes("BLIP-2와 CLIP4Clip의 차이를 설명해줘")
    assert not any(yes(q) for q in ("UCoFiA랑 X-Pool은 뭐가 달라?", "MetaCLIP 설명해줘", "MSVD에서 MetaCLIP과 UCoFiA의 R@1 차이는?",
                                    "MetaCLIP과 UCoFiA를 모두 설명한 논문은?"))


def test_as_of_note_also_on_relation_answers_but_not_on_rankings(catalog, kb):
    agent = agents.Agent(None, kb.kb["datasets"], None, chain=True, catalog=catalog)
    note = lambda intent: reading.AS_OF_NOTE in agent.with_name_notes({"question": "VLAB은 어떤 방법이야?", "intent": intent}, "최첨단 성능입니다 [W1].\n\nSources\n[W1] x")
    assert note("explanation") and note("relation") and not note("comparison")

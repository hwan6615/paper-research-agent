"""이름이 같은 두 대상(LAFF, CLIP)을 바르게 찾는지(모델 없음)."""
import pytest

from paper_research_agent import kb_ask


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


def ask(kb, tool, method, other=None, dataset=None):
    return kb_ask.run(kb, {"tool": tool, "method": method, "other_method": other, "dataset": dataset, "metric": "R@1",
                           "direction": "text-to-video"})


def test_every_method_with_results_is_found_by_its_name(kb):
    lost = [m["label"] for i, m in kb.kb["methods"].items()
            if any(r["method"] == i for r in kb.kb["results"]) and kb.reported_by(kb.method(m["label"])) != i]
    assert lost == []


def test_laff_is_one_method(kb):
    assert kb.method("LAFF") == "paper:2112.01832" and len(ask(kb, "results", "LAFF")[0]) == 15
    assert [r["paper"] for r in ask(kb, "papers_using_method_as_baseline", "LAFF")[0]] == ["2203.07086"]


def test_mdmmt_is_compared_by_the_paper_that_cites_it_wrongly(kb):
    assert "2203.07111" in [r["paper"] for r in ask(kb, "papers_using_method_as_baseline", "MDMMT")[0]]


def test_clip_means_the_paper_only_where_its_own_facts_are_asked(kb):
    rows, papers, notes = ask(kb, "results", "CLIP")
    assert len(rows) == 8 and papers == ["2102.12443"] and "not the cited work" in notes[0]
    assert ask(kb, "describe", "CLIP")[1] == ["2102.12443"] and ask(kb, "baselines_of_method", "CLIP")[0]
    pair = ask(kb, "results", "X-Pool", "CLIP", "msvd")[0]
    assert {r["paper"] for r in pair} == {"2203.15086", "2102.12443"}
    for tool, n in (("methods_built_on_method", 24), ("papers_using_method_as_baseline", 10)):  # OpenAI의 CLIP
        rows, _, notes = ask(kb, tool, "CLIP")
        assert len(rows) == n and not any("same name" in x for x in notes)


def test_the_switch_restores_the_old_lookup(kb, monkeypatch):
    monkeypatch.setattr(kb_ask, "SAME_NAME", False)
    assert ask(kb, "results", "CLIP")[0] == []

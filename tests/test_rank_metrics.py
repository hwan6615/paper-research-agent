"""MdR, MnR: 원문 표에서 읽어 결과 행에 잇기, 낮을수록 좋은 순위, 물었을 때만 행에 붙이기."""
import json

import pytest

from paper_research_agent import kb_ask, kbtools, multistep, rank_metrics
from paper_research_agent.kbdefs import KB, PARSED


@pytest.fixture(scope="module")
def kb():
    return kb_ask.KnowledgeBase()


def plan(tool, dataset="MSVD", metric="MnR", **kw):
    return {"tool": tool, "method": None, "other_method": None, "dataset": dataset, "metric": metric, "direction": "text-to-video", **kw}


def test_columns_split_two_directions():
    groups = rank_metrics.columns(["Method", "R@1", "R@5", "R@10", "MdR", "MnR", "R@1", "R@5", "R@10", "MdR", "MnR"])
    assert groups == [([1, 2, 3], {"MdR": 4, "MnR": 5}), ([6, 7, 8], {"MdR": 9, "MnR": 10})]


def test_find_reads_the_matching_direction_and_rejects_a_different_row():
    table = {"rows": [["Method", "R@1", "R@5", "R@10", "MnR", "R@1", "R@5", "R@10", "MnR"],
                      ["ours", "47.4", "76.5", "85.2", "9.7", "62.7", "88.1", "92.8", "4.1"]]}
    assert rank_metrics.find(table, [47.4, 76.5, 85.2], 2) == {(None, 9.7)}
    assert rank_metrics.find(table, [62.7, 88.1, 92.8], 2) == {(None, 4.1)}
    assert rank_metrics.find(table, [47.4, 76.5, 80.0], 2) == set()


def test_every_stored_value_joins_a_row_of_the_graph(kb):
    keys = {rank_metrics.key_of(r) for r in kb.results()}
    assert kb.ranks and set(kb.ranks) <= keys


@pytest.mark.skipif(not PARSED.exists(), reason="원문(raw/parsed)이 없음")
def test_the_file_is_what_the_builder_makes():
    assert rank_metrics.build() == json.loads((KB / "rank_metrics.json").read_text(encoding="utf-8"))


def test_rows_have_rank_values_only_when_asked(kb):
    assert not any("MdR" in r or "MnR" in r for r in kb.results())
    row = next(r for r in kb.results(ranks=True) if "MnR" in r and "MdR" in r)
    keys = list(row)
    assert keys.index("R@10") + 1 == keys.index("MdR") and keys.index("MnR") + 1 == keys.index("evidence")


def test_best_lists_the_lowest_first_and_says_how_many_papers_report_it(kb):
    rows, _, notes = kb_ask.run(kb, plan("best"))
    values = [r["MnR"] for r in rows if r.get("split_group") == rows[0].get("split_group")]
    assert values == sorted(values) and len(values) > 3
    have, total = kb_ask.coverage_in(notes)
    assert 0 < have < total


def test_ties_at_the_best_value_are_not_cut(kb):
    rows, _, _ = kb_ask.run(kb, plan("best", "MSR-VTT", "MdR"))
    every = [r for r in kb.results(None, "msrvtt", "text-to-video", ranks=True) if r.get("MdR") is not None]
    for group in {r.get("split_group") for r in rows}:
        best = min(r["MdR"] for r in every if r.get("split_group") == group)
        shown = sum(r["MdR"] == best and r.get("split_group") == group for r in rows)
        assert shown == sum(r["MdR"] == best and r.get("split_group") == group for r in every) or len(rows) == 15


def test_better_than_a_method_means_lower(kb):
    rows, _, notes = kb_ask.run(kb, plan("higher_than", method="CLIP4Clip"))
    refs = [r["MnR"] for r in rows if r.get("role") == kb_ask.REFERENCE_ROLE]
    others = [r for r in rows if r.get("role") != kb_ask.REFERENCE_ROLE]
    assert refs and others and all(r["MnR"] < min(refs) for r in others)
    assert all(r["role"].startswith("better (lower)") for r in others)


def test_a_method_without_the_value_gives_no_rows(kb):
    known = {r["method"] for r in kb.results(ranks=True) if "MnR" in r}
    name = next(r["method"] for r in kb.results() if r["method"] not in known and kb.method(r["method"].split(" (")[0]))
    rows, _, notes = kb_ask.run(kb, plan("results", None, method=name.split(" (")[0]))
    assert rows == [] and any("no MnR result" in n for n in notes)


def test_tool_rows_keep_rank_values(kb):
    out = kbtools.rank_results(kb, "MSVD", "R@1", ranks=True)
    direct, _, _ = kb_ask.run(kb, plan("best", metric="R@1", ranks=True))
    assert [r.to_row() for r in out.rows] == direct and any("MnR" in r for r in direct)


def test_multistep_top_takes_the_lowest(kb):
    steps = [{"tool": "papers_using_method_as_baseline", "method": "CLIP4Clip"}, {"op": "top", "dataset": "MSVD", "metric": "MnR"}]
    top = multistep.gold(kb, steps)
    pool = [r for r in multistep.result_rows(kb, steps[1]) if multistep.key_of(r) in top["pool"]]
    assert {r["MnR"] for r in top["rows"]} == {min(r["MnR"] for r in pool)}

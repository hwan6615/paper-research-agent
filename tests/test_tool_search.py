"""6단계 A: 도구 검색과 실험의 도구 묶음. 모델 없이 돕니다."""
import sys
from pathlib import Path

from paper_research_agent import kb_ask, tool_search

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import tool_search_eval as ev  # noqa: E402


def test_tokens_split_korean_particles_from_names():
    assert tool_search.tokens("MSR-VTT에서 R@1") == ["msr", "vtt", "에서", "r", "1"]


def test_bm25_ranks_the_matching_description_first():
    bm25 = tool_search.BM25(["stock price of a company", "papers that compare against a method", "weather in a city"])
    scores = bm25.scores("which papers compare against X-Pool")
    assert scores.index(max(scores)) == 1 and scores[0] == 0


def test_hybrid_lets_shared_words_break_a_vector_tie():
    r = tool_search.Retriever(["a", "b", "c"], ["weather city", "MSVD results", "stock price"],
                              [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert r.search("MSVD에서", [1.0, 0.0], 2, "vector") == ["a", "b"]
    assert r.search("MSVD에서", [1.0, 0.0], 2, "hybrid") == ["b", "a"]


def test_pools_contain_our_tools_and_the_smaller_pool_nests_in_the_larger():
    ours = dict(kb_ask.TOOLS)
    distractors = {f"tool_{i:03d}": f"distractor {i}" for i in range(300)}
    vectors = {**{n: [1.0, 0.0] for n in ours}, **{n: [i / 300, 0.0] for i, n in enumerate(sorted(distractors))}}
    pools = ev.pools(distractors, vectors, ours)
    for kind in ev.KINDS:
        small, big = pools[(kind, 50)], pools[(kind, 200)]
        assert len(small) == 50 and len(big) == 200 and set(ours) <= set(small) <= set(big)
        assert [n for n in big if n in set(small)] == small  # 순서가 같음
    assert "tool_299" in pools[("similar", 50)] and "tool_000" not in pools[("similar", 200)]


def test_summary_counts_distractor_mistakes_and_pairs_with_the_baseline():
    def rec(condition, i, tool):
        return {"condition": condition, "id": i, "gold": "best", "tool": tool, "offered": 8, "gold_offered": True,
                "search_seconds": 0.0, "prompt_tokens": 100, "seconds": 1.0}

    records = [rec("base-8", "a", "best"), rec("base-8", "b", "best"),
               rec("random-50-all", "a", "get_weather"), rec("random-50-all", "b", "results")]
    out = ev.summarize(records, set(kb_ask.TOOLS))
    assert out["base-8"]["accuracy"] == 1.0
    assert (out["random-50-all"]["wrong"], out["random-50-all"]["wrong_distractor"]) == (2, 1)
    assert out["random-50-all"]["vs_base"]["diff"] == -1.0

import unittest

from paper_research_agent import kb_ask

ROWS = [{"relation": "CLIP2TV (2111.05610) compared with Frozen in Time (2104.00650)",
         "evidence": ["2111.05610 Table 1 (written as FROZEN)"]},
        {"method": "VindLU (2212.05051)", "dataset": "didemo", "split": "test", "setting": "25M",
         "evidence": "2212.05051 Table 4 (read by code)"}]


class LatexTest(unittest.TestCase):
    def test_escapes_read_as_control_characters_are_restored(self):
        import json
        broken = json.loads('"$\\text{softmax}(\\frac{Q K}{\\boldsymbol{D}}\\right)$"')
        self.assertEqual(kb_ask.restore_latex(broken), "$\\text{softmax}(\\frac{Q K}{\\boldsymbol{D}}\\right)$")

    def test_stray_closing_brace_is_removed(self):
        self.assertEqual(kb_ask.restore_latex("pooling [W1] }"), "pooling [W1]")
        self.assertEqual(kb_ask.restore_latex("$z_{v}$"), "$z_{v}$")

    def test_newline_is_restored_only_inside_math(self):
        text = "uses $\nabla f$ here.\nnext line"
        self.assertEqual(kb_ask.restore_latex(text), "uses $\\nabla f$ here.\nnext line")


class CitationTest(unittest.TestCase):
    def test_cited_ids(self):
        self.assertEqual(kb_ask.cited_ids("a [2] b [1, 2] c [W1] d [2020]"), ["2", "1", "W1", "2020"])

    def test_sources_come_from_rows(self):
        answer, check = kb_ask.attach_sources("* CLIP2TV [1]\n* VindLU 61.2 [2] [W1]\n* Other", ROWS,
                                              {"W1": "2212.05051"})
        self.assertIn("[1] CLIP2TV (2111.05610) compared with Frozen in Time (2104.00650): "
                      "2111.05610 Table 1 (written as FROZEN)", answer)
        self.assertIn("[2] VindLU (2212.05051) didemo test 25M: 2212.05051 Table 4 (read by code)", answer)
        self.assertIn("[W1] wiki page of 2212.05051", answer)
        self.assertEqual((check["cited"], check["list_items"], check["uncited_items"]), (3, 3, 1))

    def test_unknown_id_is_reported(self):
        _, check = kb_ask.attach_sources("x [7] [W3]", ROWS, {})
        self.assertEqual(check["unknown_ids"], ["7", "W3"])


class SupportTest(unittest.TestCase):
    TEXTS = {"1": '{"method": "CLIP-ViP (2209.06430)", "R@1": 57.7}', "2": '{"method": "VLAB (2305.13167)", "R@1": 55.1}'}

    def test_supported(self):
        answer = "Higher methods:\n* **CLIP-ViP** (2209.06430): 57.7 [1]\n* **VLAB**: 55.1 [2]\n\nSources\n[1] x"
        self.assertEqual(kb_ask.unsupported(answer, self.TEXTS), [])

    def test_wrong_number_and_name(self):
        answer = "* **CLIP-ViP** (2209.06430): 58.7 [1]\n* **FakeNet**: 55.1 [2]"
        found = kb_ask.unsupported(answer, self.TEXTS)
        self.assertEqual([(f["numbers"], f["name"]) for f in found], [([58.7], ""), ([], "FakeNet")])

    def test_unknown_ids_and_arxiv_ignored(self):
        # 자료에 없는 id는 다른 점검(unknown_ids)이 맡고, arXiv id는 수치로 보지 않습니다
        self.assertEqual(kb_ask.unsupported("* **X-Pool** 46.9 [9]", self.TEXTS), [])
        self.assertEqual(kb_ask.numbers_in("CLIP-ViP (2209.06430) 57.7"), {57.7})

    def test_item_name_only_method_like(self):
        self.assertEqual(kb_ask.item_name("* **CLIP4Clip** (2104.08860) [1]"), "CLIP4Clip")
        self.assertEqual(kb_ask.item_name("* CLIP4Clip with ViT-B/32 [1]."), "CLIP4Clip")
        self.assertEqual(kb_ask.item_name("1. Input data augmentation: It creates pairs [11]."), "")
        self.assertEqual(kb_ask.item_name("* Ensemble of Video and Zero-Shot CLIP scores [5]"), "")

    def test_flag_block_before_sources(self):
        check = {}
        out = kb_ask.flag_unsupported("* **CLIP-ViP**: 58.7 [1]\n\nSources\n[1] x", check, self.TEXTS)
        self.assertIn("Check (added by code)", out.split("\n\nSources\n")[0])
        self.assertEqual(len(check["unsupported"]), 1)


class FakeKB:
    """두 방법, 한 데이터셋. A의 결과만 있습니다."""
    kb = {"methods": {"a": {"paper": "1111.11111"}, "b": {"paper": "2222.22222"}, "c": {"paper": "3333.33333"}}}

    reported_by = kb_ask.KnowledgeBase.reported_by

    def method(self, name):
        return {"A": "a", "B": "b", "C": "c"}.get(name)

    def dataset(self, name):
        return "d" if name else None

    def results(self, method=None, dataset=None, direction=None, ranks=False):
        return [{"method": "A", "paper": "1111.11111", "R@1": 40.0}, {"method": "C", "paper": "3333.33333", "R@1": 50.0},
                {"method": "D", "paper": "4444.44444", "R@1": 30.0}]


class ReferenceTest(unittest.TestCase):
    def test_reference_block_before_sources(self):
        rows = [{"method": "A", "split": "1k-A", "setting": "ViT-B/32", "R@1": 43.4, "evidence": "1111.11111 Table 1",
                 "role": "the asked method (reference)"}, {"method": "C", "R@1": 50.0, "role": "higher than 43.4"}]
        out = kb_ask.with_reference("C reports 50.0 [2].\n\nSources\n[2] C", rows, "R@1")
        body, sources = out.split("\n\nSources\n")
        self.assertIn("- A 1k-A ViT-B/32: 1111.11111 Table 1: R@1 43.4", body)
        self.assertEqual(sources, "[2] C")
        self.assertEqual(kb_ask.with_reference("x", [{"method": "C", "R@1": 1.0}], "R@1"), "x")  # 기준 행이 없으면 그대로


class HigherThanTest(unittest.TestCase):
    def plan(self, method):
        return {"tool": "higher_than", "method": method, "dataset": "d", "metric": "R@1", "direction": "text-to-video"}

    def test_with_baseline(self):
        rows, _, notes = kb_ask.run(FakeKB(), self.plan("A"))
        self.assertEqual([r["method"] for r in rows], ["A", "C"])  # 기준 행과 더 높은 행만
        self.assertEqual([r["role"] for r in rows],
                         ["the asked method (reference)", "higher than the reference value 40, but the split may differ"])
        self.assertEqual(notes, ["reference value: A R@1 40"])

    def test_same_split_only(self):
        rows = [{"method": "A", "paper": "a", "R@1": 40.0, "split_group": "1k-A"},
                {"method": "A", "paper": "a", "R@1": 30.0, "split_group": "full"},
                {"method": "C", "paper": "c", "R@1": 35.0, "split_group": "full"},   # full의 기준 30보다 높음
                {"method": "D", "paper": "d", "R@1": 38.0, "split_group": "1k-A"},   # 1k-A의 기준 40보다 낮음
                {"method": "E", "paper": "e", "R@1": 45.0, "split_group": "1k-B"},   # 기준 행이 없는 분할: 비교하지 않음
                {"method": "F", "paper": "f", "R@1": 41.0, "split_group": kb_ask.NOT_STATED}]  # 분할 미상: 최고 기준 40과 비교
        notes = []
        out = kb_ask.higher_than(rows, ["a"], "R@1", notes)
        self.assertEqual([(r["method"], r["R@1"]) for r in out], [("A", 40.0), ("A", 30.0), ("C", 35.0), ("F", 41.0)])
        self.assertIn("same split (full)", out[2]["role"])
        self.assertIn("split may differ", out[3]["role"])
        self.assertIn("1 rows on other test splits", notes[1])

    def test_without_baseline(self):
        # 기준값이 없으면 상위 행을 주지 않습니다(답이 그것을 '더 높다'고 나열하던 것)
        rows, _, notes = kb_ask.run(FakeKB(), self.plan("B"))
        self.assertEqual(rows, [])
        self.assertIn("cannot tell", notes[0])


class OnePerPaperTest(unittest.TestCase):
    def test_keeps_the_highest_row_of_each_paper_and_split(self):
        rows = [{"method": "V 25M", "paper": "v", "R@1": 61.0, "split_group": "test"},
                {"method": "V 17M", "paper": "v", "R@1": 59.0, "split_group": "test"},
                {"method": "V zero-shot", "paper": "v", "R@1": 58.0, "split_group": "zero-shot"},  # 다른 분할 묶음은 둠
                {"method": "C", "paper": "c", "R@1": 50.0, "split_group": "test"}]
        kept, dropped = kb_ask.one_per_paper(rows)
        self.assertEqual([r["method"] for r in kept], ["V 25M", "V zero-shot", "C"])
        self.assertEqual(dropped, 1)

    def test_higher_than_lists_each_paper_once_and_says_how_many_were_left_out(self):
        rows = [{"method": "V 25M", "paper": "v", "R@1": 61.0, "split_group": "t"},
                {"method": "V 17M", "paper": "v", "R@1": 59.0, "split_group": "t"},
                {"method": "C", "paper": "c", "R@1": 50.0, "split_group": "t"},
                {"method": "A", "paper": "a", "R@1": 40.0, "split_group": "t"}]
        notes = []
        out = kb_ask.higher_than(rows, ["a"], "R@1", notes)
        self.assertEqual([r["method"] for r in out], ["A", "V 25M", "C"])
        self.assertEqual(out[0]["role"], "the asked method (reference)")  # 기준 행은 그대로
        self.assertTrue(any("1 more rows" in n for n in notes))


class PairKB:
    """A, B 둘 다 결과가 있고 E는 결과가 없는 방법."""
    kb = {"methods": {"a": {"paper": "1111.11111"}, "b": {"paper": "2222.22222"}, "e": {"paper": "5555.55555"}}}

    reported_by = kb_ask.KnowledgeBase.reported_by

    def method(self, name):
        return {"A": "a", "B": "b", "E": "e"}.get(name)

    def dataset(self, name):
        return "d" if name else None

    def label(self, mid):
        return mid.upper()

    def results(self, method=None, dataset=None, direction=None, ranks=False):
        rows = {"a": [{"method": "A", "paper": "1111.11111", "R@1": 40.0}],
                "b": [{"method": "B", "paper": "2222.22222", "R@1": 45.0}, {"method": "B", "paper": "2222.22222", "R@1": 44.0}]}
        return rows.get(method, [])


class PairwiseTest(unittest.TestCase):
    def plan(self, tool="results", other="B"):
        return {"tool": tool, "method": "A", "other_method": other, "dataset": "d", "metric": "R@1",
                "direction": "text-to-video"}

    def test_both_methods_rows_and_their_papers_are_given(self):
        rows, papers, notes = kb_ask.run(PairKB(), self.plan())
        self.assertEqual([(r["method"], r["role"]) for r in rows],
                         [("A", "the first asked method"), ("B", "the second asked method"),
                          ("B", "the second asked method")])
        self.assertEqual(papers, ["1111.11111", "2222.22222"])
        self.assertTrue(any("same" in n and "split" in n for n in notes))

    def test_a_planner_that_chose_higher_than_still_gets_both_methods(self):
        rows, _, _ = kb_ask.run(PairKB(), self.plan(tool="higher_than"))
        self.assertEqual({r["method"] for r in rows}, {"A", "B"})

    def test_unknown_second_method_and_method_without_results_are_noted(self):
        rows, _, notes = kb_ask.run(PairKB(), self.plan(other="Z"))
        self.assertIn('method "Z" is not in the knowledge base', notes)
        self.assertEqual({r["method"] for r in rows}, {"A"})  # 한 방법만 있으면 원래대로 그 방법의 결과
        rows, _, notes = kb_ask.run(PairKB(), self.plan(other="E"))
        self.assertTrue(any("no text-to-video R@1 result of E" in n for n in notes))
        self.assertEqual({r["method"] for r in rows}, {"A"})

    def test_relation_tools_ignore_the_second_method(self):
        class Rel(PairKB):
            def edges(self, method, relation):
                return [], []
        rows, _, _ = kb_ask.run(Rel(), self.plan(tool="baselines_of_method"))
        self.assertEqual(rows, [])


class SplitGroupTest(unittest.TestCase):
    def test_msrvtt(self):
        g = lambda split, name="MSR-VTT", setting="": kb_ask.split_group("msrvtt", split, name, setting)
        self.assertEqual([g("Test-1k-A"), g("1K validation set"), g("training-9k / test 1k-A"), g("full(7k)", "MSR-VTT-1k-A"),
                          g("Training-7K"), g("1k-B Split"), g("full clean"), g("", "MSR-VTT full split"), g("validation set")],
                         ["1k-A", "1k-A", "1k-A", "full", "1k-A test, 7k training", "1k-B", "full clean", "full",
                          kb_ask.NOT_STATED])
        self.assertEqual(g("", setting="zero-shot"), "zero-shot")

    def test_other_datasets(self):
        self.assertEqual(kb_ask.split_group("mscoco", "", "MSCOCO (5K)", ""), "5K test")
        self.assertIsNone(kb_ask.split_group("didemo", "test", "DiDeMo", ""))
        self.assertEqual(kb_ask.split_group("didemo", "zero-shot", "DiDeMo", ""), "zero-shot")

    def test_rank_by_split(self):
        rows = [{"R@1": 50.0, "split_group": "full"}, {"R@1": 60.0, "split_group": "1k-A"}, {"R@1": 55.0, "split_group": "1k-A"}]
        picked, notes = kb_ask.rank_by_split(rows, "R@1", per_group=1)
        self.assertEqual([r["R@1"] for r in picked], [60.0, 50.0])
        self.assertIn("1k-A (2 rows, best 60)", notes[0])


if __name__ == "__main__":
    unittest.main()

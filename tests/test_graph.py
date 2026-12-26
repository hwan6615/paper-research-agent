"""근거 그래프(원본 test_kb_graph.py를 옮김)."""
import re
import unittest

from paper_research_agent import graph


class FakeKB:
    kb = {"methods": {"ssb": {"aliases": ["Support-set Bottleneck", "SSB"], "paper": None}}}

    def reported_by(self, mid):
        return mid

    def method(self, name):
        return "ssb" if name else None

    def label(self, mid):
        return "Support-set Bottleneck"


RELATION_ROWS = [
    {"relation": "X-Pool (2203.15086) compared with Support-set Bottleneck", "method": "X-Pool (2203.15086)",
     "paper": "2203.15086", "evidence": ["2203.15086 Table 1 (written as SSB)"]},
    {"relation": "CLIP4Clip (2104.08860) compared with Support-set Bottleneck", "method": "CLIP4Clip (2104.08860)",
     "paper": "2104.08860", "evidence": ["2104.08860 Table 2 (written as Support-set Bottleneck)"]},
]


class RelationGraphTest(unittest.TestCase):
    def setUp(self):
        plan = {"tool": "papers_using_method_as_baseline", "method": "SSB"}
        self.g = graph.answer_graph(FakeKB(), plan, RELATION_ROWS, ["2"])

    def test_incoming_edges_point_to_the_asked_method(self):
        self.assertEqual([n["id"] for n in self.g["right"]], ["c"])
        self.assertEqual({(e["from"], e["to"]) for e in self.g["edges"]}, {("n1", "c"), ("n2", "c")})
        # 논문 번호 순(2104 다음 2203)
        self.assertEqual([n["label"] for n in self.g["left"]], ["CLIP4Clip", "X-Pool"])

    def test_other_written_name_and_citation(self):
        by_row = {e["row"]: e for e in self.g["edges"]}
        self.assertEqual(by_row["1"]["label"], "[1] as SSB")   # 다른 이름으로 쓰인 것을 선에 적습니다
        self.assertEqual(by_row["2"]["label"], "[2]")          # 같은 이름이면 적지 않습니다
        self.assertEqual((by_row["1"]["cited"], by_row["2"]["cited"]), (False, True))

    def test_outgoing_puts_the_asked_method_on_the_left(self):
        g = graph.answer_graph(FakeKB(), {"tool": "baselines_of_method", "method": "SSB"}, RELATION_ROWS, [])
        self.assertEqual([n["id"] for n in g["left"]], ["c"])
        self.assertTrue(all(e["from"] == "c" for e in g["edges"]))

    def test_svg_has_clickable_rows_and_escapes(self):
        rows = [dict(RELATION_ROWS[0], method="A<b> (2203.15086)")]
        out = graph.svg(graph.answer_graph(FakeKB(), {"tool": "papers_using_method_as_baseline",
                                                            "method": "SSB"}, rows, ["1"]))
        self.assertIn('class="edge cited" data-id="1"', out)
        self.assertIn("A&lt;b&gt;", out)
        self.assertNotIn("<b>", out)
        self.assertEqual(out.count("<svg"), 1)


class ResultGraphTest(unittest.TestCase):
    def test_rows_grouped_by_split(self):
        rows = [{"method": "CLIP4Clip (2104.08860)", "paper": "2104.08860", "dataset": "msrvtt", "R@1": 44.5,
                 "split_group": "1k-A", "role": "the asked method (reference)"},
                {"method": "X-Pool (2203.15086)", "paper": "2203.15086", "dataset": "msrvtt", "R@1": 46.9,
                 "split_group": "1k-A"},
                {"method": "VLAB (2305.13167)", "paper": "2305.13167", "dataset": "msrvtt", "R@1": None, "R@5": 70.1}]
        g = graph.answer_graph(None, {"tool": "higher_than", "metric": "R@1"}, rows, ["2"])
        self.assertEqual([n["label"] for n in g["right"]], ["msrvtt: 1k-A", "msrvtt: split as reported"])
        self.assertEqual([n["role"] for n in g["left"]], ["asked", "", ""])
        self.assertEqual([e["label"] for e in g["edges"]], ["[1] R@1 44.5", "[2] R@1 46.9", "[3] R@5 70.1"])
        out = graph.svg(g)
        self.assertEqual(len(re.findall(r'class="line"', out)), 3)   # 선 3개, 글자는 선 위에 따로
        self.assertEqual(len(re.findall(r'class="elabel"', out)), 3)

    def test_rows_sorted_by_split_group(self):
        rows = [{"method": f"M{i}", "dataset": "d", "R@1": 50.0 - i, "split_group": g}
                for i, g in enumerate(["1k-A", "full", "1k-A", "full"])]
        g = graph.answer_graph(None, {"tool": "best", "metric": "R@1"}, rows, [])
        self.assertEqual([n["label"] for n in g["left"]], ["M0", "M2", "M1", "M3"])

    def test_nothing_to_draw(self):
        self.assertIsNone(graph.answer_graph(None, {"tool": "best"}, [], []))
        self.assertEqual(graph.svg(None), "")

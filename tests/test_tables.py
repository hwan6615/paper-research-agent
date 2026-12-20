import unittest

from paper_research_agent import tables

# VindLU 표 4에서 줄인 것: 두 줄 머리, 이어지는 행은 앞 칸(방법, #Frames)이 비어 칸이 밀림
VINDLU = """Table 4: Comparison on MSRVTT, DiDeMo.

| Method | Pretrain | MSRVTT | DiDeMo | Avg |
| #Data | #Frames | Time | R1 | R5 | R10 | Avg | R1 | R5 | R10 | Avg |
| ClipBERT [32] | 5.4M | 1 | 32 | 22.0 | 46.8 | 59.9 | 42.9 | 20.4 | 48.0 | 60.8 | 43.1 | 43.0 |
| VindLU | 5M | 4 | 15 | 43.8 | 70.3 | 79.5 | 64.5 | 54.6 | 81.3 | 89.0 | 75.0 | 70.8 |
| 25M | 82 | 46.5 | 71.5 | 80.4 | 66.1 | 61.2 | 85.8 | 91.0 | 79.3 | 73.6 |
"""
# LAFF 표 7에서 줄인 것: 머리에 방법 열이 없고, 묶음 사이에 빈 칸, 값이 없는 칸은 n.a
LAFF = """Table 7: Comparison on MSR-VTT, MSVD and VATEX.

| Model | MV-test3k | | MSVD | | VATEX |
| R1 | R5 | R10 | | R1 | R5 | R10 | | R1 | R5 | R10 |
| LAFF | 28.0 | 53.8 | 64.9 | | 45.2 | 75.8 | 84.3 | | 57.7 | 91.3 | 95.9 |
| LAFF | n.a | n.a | n.a | | 45.4 | 75.5 | 84.1 | | 58.3 | 91.7 | 96.3 |
"""
DATASETS = {"msrvtt", "didemo", "msvd", "vatex"}


def pick(rows, label, group):
    return [(r["R@1"], r["R@5"], r["R@10"]) for r in rows if r["label"] == label and r["group"] == group]


class TableReaderTest(unittest.TestCase):
    def test_shifted_continuation_row(self):
        rows = tables.read(VINDLU, "4", DATASETS)
        self.assertEqual(pick(rows, "VindLU", "DiDeMo"), [(54.6, 81.3, 89.0), (61.2, 85.8, 91.0)])
        self.assertEqual(pick(rows, "ClipBERT [32]", "MSRVTT"), [(22.0, 46.8, 59.9)])

    def test_continuation_keeps_setting(self):
        rows = [r for r in tables.read(VINDLU, "4", DATASETS) if r["R@1"] == 61.2]
        # 셀이 합쳐진 행은 어느 열인지 모르므로 값 뒤에 열 이름 후보만 붙입니다
        self.assertEqual(rows[0]["setting"], "25M, 82 (merged cells: these values belong to some of the columns "
                                             "#Data, #Frames, Time; which value belongs to which column is unknown)")

    def test_named_setting(self):
        rows = [r for r in tables.read(VINDLU, "4", DATASETS) if r["R@1"] == 54.6]
        self.assertEqual(rows[0]["setting"], "#Data 5M, #Frames 4, Time 15")

    def test_group_names_from_filled_cells_and_na(self):
        rows = tables.read(LAFF, "7", DATASETS)
        self.assertEqual(pick(rows, "LAFF", "MV-test3k"), [(28.0, 53.8, 64.9)])  # n.a 행은 MV-test3k 없음
        self.assertEqual(pick(rows, "LAFF", "VATEX"), [(57.7, 91.3, 95.9), (58.3, 91.7, 96.3)])

    def test_ieee_uppercase_table_caption(self):
        # IEEE 형식(RoME)은 'TABLE II:'로 쓰는데, 예전에는 번호를 못 읽어 표 7개가 모두 번호 없음이었습니다
        source = ("TABLE II: We Compare Our Approach with SOTA Methods on MSR-VTT.\n\n"
                  "| Method | R@1 | R@5 | R@10 |\n| CE, 2019 [8] | 18.2 | 46.0 | 60.7 |\n\n"
                  "Table 3: Another table.\n\n| Method | R@1 | R@5 | R@10 |\n| X | 1.0 | 2.0 | 3.0 |")
        found = tables.tables(source)
        self.assertEqual([t["number"] for t in found], ["II", "3"])
        self.assertTrue(found[0]["caption"].startswith("Table II:"))
        self.assertEqual(found[0]["rows"][1][0], "CE, 2019 [8]")


if __name__ == "__main__":
    unittest.main()

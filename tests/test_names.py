import unittest

from paper_research_agent import names

CORPUS = {"titles": {names.title_key("CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval"): "2104.08860"}, "names": {}}


class NamesTest(unittest.TestCase):
    def test_plus_is_kept(self):
        self.assertNotEqual(names.key("VSE"), names.key("VSE++"))

    def test_clean_removes_quotes_and_year(self):
        self.assertEqual(names.clean("“Multi-modal Transformer for Video Retrieval”, 2020"),
                         "Multi-modal Transformer for Video Retrieval")

    def test_citation_from_table_and_no_partial_word(self):
        source = "| ClipBERT [28] | 22.0 |\nWe follow the BERT-wwm [11] to mask words."
        self.assertEqual(names.citations("ClipBERT", source), ["28"])
        self.assertEqual(names.citations("BERT", source), ["11"])  # ClipBERT [28]에 걸리지 않음

    def test_author_year_citation_in_the_name(self):
        # CLIP-ViP는 표에 이름과 저자-연도 인용을 함께 적고, 모델이 그대로 옮겼습니다
        self.assertEqual(names.split_cited("CLIP4Clip (Luo et al., 2021)"), ("CLIP4Clip", ["luo2021"]))
        self.assertEqual(names.split_cited("DRL† (Wang et al., 2022b)"), ("DRL", ["wang2022b"]))
        self.assertEqual(names.split_cited("CLIP4Clip [76]"), ("CLIP4Clip", ["76"]))   # QB-Norm의 번호 인용
        self.assertEqual(names.split_cited("TT-CE+[27]"), ("TT-CE+", ["27"]))
        self.assertEqual(names.split_cited("PO(M)"), ("PO(M)", []))
        self.assertEqual(names.split_cited("UniVL (FT-Joint)"), ("UniVL (FT-Joint)", []))
        linked = names.link("CLIP4Clip (Luo et al., 2021)", "", {"luo2021": "CLIP4Clip: An empirical study"})
        self.assertEqual((linked["base"], linked["cites"], linked["title"]),
                         ("CLIP4Clip", ["luo2021"], "CLIP4Clip: An empirical study"))

    def test_ieee_title_in_quotes(self):
        block = ("Y. Ma, G. Xu, X. Sun, M. Yan, J. Zhang, and R. Ji, “X-clip: End-to-end multi-grained contrastive "
                 "learning for video-text retrieval,” in Proceedings of the 30th ACM International Conference on "
                 "Multimedia, 2022, pp. 638–647.")
        self.assertEqual(names.title_of([block]),
                         "X-clip: End-to-end multi-grained contrastive learning for video-text retrieval")

    def test_several_numbers_need_the_name_as_a_word(self):
        bib = {"15": "An image is worth 16x16 words", "2": "Vivit: A video vision transformer"}
        self.assertIsNone(names.link("ViT", "ViT [15, 2]", bib)["title"])

    def test_shared_citation_keeps_methods_apart(self):
        ref = "Learning joint embedding with multimodal cues"
        mentions = [{"paper": "A", "name": n, "title": ref} for n in ("VSE", "VSE++", "Multi Cues")]
        mentions += [{"paper": "B", "name": "VSE", "title": ref}]
        target = names.resolve(mentions, CORPUS)
        self.assertEqual(len({target[("A", n)] for n in ("VSE", "VSE++", "Multi Cues")}), 3)
        self.assertEqual(target[("A", "VSE")], target[("B", "VSE")])

    def test_abbreviation_and_sole_names_are_merged(self):
        ref = "Support-set bottlenecks for video-text representation learning"
        mentions = [{"paper": "A", "name": "SSB", "title": ref},
                    {"paper": "A", "name": "Support-set Bottleneck", "title": ref},
                    {"paper": "B", "name": "SupportSet", "title": ref}]
        target = names.resolve(mentions, CORPUS)
        self.assertEqual(len(set(target.values())), 1)

    def test_author_year_key(self):
        self.assertEqual(names.author_year("Amrani\net al. (2020)"), "amrani2020")
        self.assertEqual(names.author_year("Xu et al. (2021a)"), "xu2021a")
        self.assertEqual(names.author_year("Patrick and Smith, 2020"), "patrick2020")
        self.assertIsNone(names.author_year("[13]"))

    def test_author_year_citation(self):
        source = "| Frozen (Bain et al., 2021) | 31.0 |\nwe compare with MMT (Gabeur et al., 2020; Liu et al., 2019)."
        self.assertEqual(names.citations("Frozen", source), ["bain2021"])
        self.assertEqual(names.citations("MMT", source), ["gabeur2020", "liu2019"])

    def test_glued_name_is_not_taken(self):
        source = "| CLIP4Clip (Luo et al., 2021) | 44.5 |\n| ClipBERT [7] | 22.0 |\n| VSE++ [3] | 12.0 |"
        self.assertEqual(names.citations("CLIP", source), [])
        self.assertEqual(names.citations("VSE", source), [])

    def test_exact_name_before_tailed_name(self):
        source = "| CLIP-straight [33] | 31.2 |\nX-CLIP [41] uses CLIP [34] weights."
        self.assertEqual(names.citations("CLIP", source), ["34"])

    def test_title_without_venue(self):
        self.assertEqual(names.title_of(["Liu et al.", "Use what you have: Video retrieval. In BMVC", "2019"]),
                         "Use what you have: Video retrieval")

    def test_title_variants_are_one_reference(self):
        mentions = [{"paper": "A", "name": "TACO", "title": "TACO: Token-aware cascade contrastive learning for video"},
                    {"paper": "B", "name": "TACO", "title": "Token-aware cascade contrastive learning for video"},
                    {"paper": "C", "name": "CLIP4Clip",
                     "title": "CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval and Captioning"}]
        target = names.resolve(mentions, CORPUS)
        self.assertEqual(target[("A", "TACO")], target[("B", "TACO")])
        self.assertEqual(target[("C", "CLIP4Clip")], "paper:2104.08860")

    def test_longer_title_is_another_paper(self):
        a = names.title_key("MDMMT: Multidomain Multimodal Transformer for Video Retrieval")
        b = names.title_key("MDMMT-2: Multidomain Multimodal Transformer for Video Retrieval, One More Step Towards "
                            "Generalization")
        self.assertFalse(names.same_title(a, b))

    def test_uncited_name_follows_cited_majority(self):
        ref = "Multi-modal transformer for video retrieval"
        mentions = [{"paper": p, "name": "MMT", "title": ref} for p in ("A", "B")]
        mentions += [{"paper": "C", "name": "MMT", "title": None}, {"paper": "C", "name": "Table", "title": None}]
        target = names.resolve(mentions, CORPUS)
        self.assertEqual(target[("C", "MMT")], target[("A", "MMT")])
        self.assertEqual(target[("C", "Table")], "name:table")

    def test_footnote_letter_is_dropped_only_when_needed(self):
        ref = "Multi-modal transformer for video retrieval"
        mentions = [{"paper": p, "name": "MMT", "title": ref} for p in ("A", "B")]
        mentions += [{"paper": "C", "name": "MMTp", "title": None}, {"paper": "C", "name": "MMTx2", "title": None}]
        target = names.resolve(mentions, CORPUS)
        self.assertEqual(target[("C", "MMTp")], target[("A", "MMT")])
        self.assertEqual(target[("C", "MMTx2")], "name:mmtx2")

    def test_uncited_name_with_one_citing_paper_stays_apart(self):
        mentions = [{"paper": "A", "name": "VLM", "title": "VLM: Task-agnostic video-language model pre-training"},
                    {"paper": "B", "name": "VLM", "title": None}]
        self.assertEqual(names.resolve(mentions, CORPUS)[("B", "VLM")], "name:vlm")

    def test_corpus_title_links_to_paper(self):
        mentions = [{"paper": "A", "name": "CLIP4Clip", "title": "CLIP4Clip: An Empirical Study of CLIP for End to End Video Clip Retrieval"}]
        self.assertEqual(names.resolve(mentions, CORPUS)[("A", "CLIP4Clip")], "paper:2104.08860")


if __name__ == "__main__":
    unittest.main()

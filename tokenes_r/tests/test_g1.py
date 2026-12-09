"""Exercise G1 title alignment and fixed-prefix metrics without services."""

import unittest

from tokenes_r.g1_coverage import classify, gold_keys, title_key
from tokenes_r.g1_recall import first_match, per_question
from tokenes_r.g1_retrieval import reader_prefix


class G1Tests(unittest.TestCase):
    def test_frames_urls_align_without_translating_non_english(self):
        links = ["https://en.m.wikipedia.org/wiki/Cafe%CC%81_Name#History",
                 "https://en.wikipedia.org/wiki/Caf%C3%A9_Name",
                 "https://simple.wikipedia.org/wiki/Caf%C3%A9_Name"]
        keys = gold_keys(dict(dataset="frames", gold_links=links))
        self.assertEqual(keys[("en.wikipedia.org", title_key("CAFÉ Name"))], links[:2])
        self.assertEqual(keys[("simple.wikipedia.org", title_key("CAFÉ Name"))], links[2:])

    def test_live_redirect_requires_target_id_in_the_snapshot(self):
        old = ("en.wikipedia.org", title_key("Old title"))
        new = dict(article_id="1", title="New title")
        live = dict(status="live_page", page_id="1", redirects=[dict(to="New title")])
        self.assertEqual(classify(old, [], live, {})["status"], "absent_from_snapshot")
        found = classify(old, [], live, {"1": new})
        self.assertEqual((found["status"], found["snapshot"]), ("redirect_to_snapshot", new))
        self.assertEqual(classify(old, [new, dict(new, article_id="2")], None, {})["status"], "ambiguous_title")
        variants = [new, dict(article_id="2", title="NEW TITLE")]
        self.assertEqual(classify(old, variants, None, {}, {"New title"})["snapshot"], new)
        repaired = dict(live, redirects=[], encoding_repair=dict(original="New%20title", decoded="New title"))
        self.assertEqual(classify(old, [], repaired, {"1": new})["status"], "encoding_repair_to_snapshot")

    def test_article_hits_and_answer_hits_use_the_same_prefix_independently(self):
        hits = [dict(id=f"20231101.en:{i}:000000", title=f"Title {i}", text="gold" if i == 32 else "text",
                     rank=i, score=65 - i, url=f"https://en.wikipedia.org/wiki/Title_{i}", article_id=str(i))
                for i in range(1, 65)]
        row = dict(status="ok", hits=hits)
        q = dict(dataset="hotpotqa", split="train", qid="q", question="Who?", answers=["gold"], gold_titles=["Title 16", "Absent"])
        articles = {
            ("hotpotqa", "en.wikipedia.org", "title 16"): dict(status="direct", snapshot=dict(article_id="16", title="Title 16")),
            ("hotpotqa", "en.wikipedia.org", "absent"): dict(status="title_absent"),
        }
        result = per_question(q, row, articles)
        self.assertEqual(reader_prefix(row, 16), hits[:16])
        self.assertEqual(reader_prefix(row, 0), [])
        self.assertEqual(result["prefix"]["8"]["matched_evidence"], 0)
        self.assertEqual(result["prefix"]["16"]["matched_evidence"], 1)
        self.assertFalse(result["prefix"]["16"]["answer_hit"])
        self.assertTrue(result["prefix"]["32"]["answer_hit"])
        self.assertEqual(result["prefix"]["64"]["total_evidence"], 2)

    def test_short_aliases_can_inflate_substring_hits(self):
        texts = ["not there", "no"]
        self.assertEqual(first_match(texts, ["no"], bounded=False), 1)
        self.assertEqual(first_match(texts, ["no"], bounded=True), 2)
        self.assertIsNone(first_match(texts, [], bounded=False))

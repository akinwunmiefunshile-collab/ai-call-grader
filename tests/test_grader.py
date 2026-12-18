"""Unit tests for the checks that stand between the model and the scoreboard. No network calls."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import grader  # noqa: E402

RUBRIC = grader.load_rubric(os.path.join(ROOT, "samples", "rubric.json"))
with open(os.path.join(ROOT, "samples", "transcript-booked.txt"), encoding="utf-8") as f:
    BOOKED = f.read()


def answer(**over):
    """A well-formed model answer for the booked call; override pieces per test."""
    base = {
        "opener": (2, "Hi, this is Dana with Northwind Front Office."),
        "discovery": (3, "what happens to the calls that come in?"),
        "listening": (2, "Most just call the next shop on Google."),
        "objection": (3, "is there anything else in the way?"),
        "close": (3, "Would Tuesday at 10 or Thursday at 2 work better"),
    }
    base.update(over)
    return {"scores": [{"criterion": k, "score": s, "evidence": q, "fix": ""} for k, (s, q) in base.items()],
            "summary": "Strong call."}


class CheckTests(unittest.TestCase):
    def test_clean_grade_passes(self):
        g = grader.check(answer(), BOOKED, RUBRIC, "x")
        self.assertEqual((g.total, g.out_of), (13, 13))
        self.assertTrue(g.passed)
        self.assertFalse(g.needs_human_review)

    def test_invented_quote_is_flagged(self):
        g = grader.check(answer(close=(3, "So it's a deal, sign me up today")), BOOKED, RUBRIC, "x")
        self.assertTrue(g.needs_human_review)
        self.assertFalse(g.passed)
        self.assertIn("not in the transcript", g.review_reasons[0])

    def test_quote_matching_ignores_case_and_punctuation(self):
        g = grader.check(answer(opener=(2, "hi this is dana with northwind front office")), BOOKED, RUBRIC, "x")
        self.assertFalse(g.needs_human_review)

    def test_score_out_of_range_is_clamped_and_flagged(self):
        g = grader.check(answer(opener=(9, "Hi, this is Dana")), BOOKED, RUBRIC, "x")
        self.assertEqual(g.scores[0]["score"], 2)
        self.assertTrue(any("outside 0-2" in r for r in g.review_reasons))

    def test_missing_criterion_scores_zero_and_is_flagged(self):
        raw = answer()
        raw["scores"] = [s for s in raw["scores"] if s["criterion"] != "close"]
        g = grader.check(raw, BOOKED, RUBRIC, "x")
        self.assertEqual(g.total, 10)
        self.assertIn("close: not scored", g.review_reasons)

    def test_points_without_evidence_are_flagged(self):
        g = grader.check(answer(listening=(2, "")), BOOKED, RUBRIC, "x")
        self.assertTrue(any("no evidence" in r for r in g.review_reasons))

    def test_total_is_recomputed_not_trusted(self):
        raw = answer()
        raw["total"] = 99
        self.assertEqual(grader.check(raw, BOOKED, RUBRIC, "x").total, 13)


class PipelineTests(unittest.TestCase):
    def test_tool_schema_lists_every_criterion(self):
        enum = grader.grade_tool(RUBRIC)["input_schema"]["properties"]["scores"]["items"]["properties"]["criterion"]["enum"]
        self.assertEqual(enum, [c.id for c in RUBRIC])

    def test_model_answer_is_read_from_the_tool_call(self):
        block = mock.Mock(type="tool_use", input=answer())
        block.name = "submit_grade"
        fake = mock.Mock()
        fake.messages.create.return_value = mock.Mock(content=[block], stop_reason="tool_use")
        with mock.patch.dict(sys.modules, {"anthropic": mock.Mock(Anthropic=lambda: fake)}):
            raw = grader.ask_claude(BOOKED, RUBRIC, "claude-haiku-5-5")
        kwargs = fake.messages.create.call_args.kwargs
        self.assertEqual(kwargs["tool_choice"], {"type": "tool", "name": "submit_grade"})
        self.assertIn("<transcript>", kwargs["messages"][0]["content"])
        self.assertEqual(len(raw["scores"]), 5)

    def test_offline_run_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "g.jsonl")
            samples = [os.path.join(ROOT, "samples", n) for n in ("transcript-booked.txt", "transcript-missed.txt")]
            grader.main(samples + ["--rubric", os.path.join(ROOT, "samples", "rubric.json"), "--offline", "--out", out])
            rows = [json.loads(l) for l in open(out, encoding="utf-8")]
        self.assertEqual(len(rows), 2)
        self.assertGreater(rows[0]["total"], rows[1]["total"])


if __name__ == "__main__":
    unittest.main()

import unittest

from evaluation.qa_eval_metrics import eval_from_spec


class PhraseMatchTest(unittest.TestCase):
    def test_preserved_punctuation_at_phrase_boundaries(self) -> None:
        for name in ("norm_phrase_set_match", "norm_phrase_set_match_ordered"):
            spec = f"{name}|strip_punct=false|separators=;"
            with self.subTest(matcher=name):
                answer = "Laptop (Mac); Laptop (PC)"
                self.assertTrue(eval_from_spec(spec, answer, answer))
                self.assertTrue(
                    eval_from_spec(spec, "Use [fast] and f/.", "[fast]; f/")
                )
                self.assertFalse(
                    eval_from_spec(spec, "Laptop (Mac)Book", "Laptop (Mac)")
                )
                self.assertFalse(eval_from_spec(spec, "a[fast]b", "[fast]"))
                self.assertFalse(eval_from_spec(spec, "fast", "[fast]"))

    def test_preserved_punctuation_respects_phrase_order(self) -> None:
        prediction = "Beta (2); Alpha (1)"
        answer = "Alpha (1); Beta (2)"
        self.assertTrue(
            eval_from_spec(
                "norm_phrase_set_match|strip_punct=false", prediction, answer
            )
        )
        self.assertFalse(
            eval_from_spec(
                "norm_phrase_set_match_ordered|strip_punct=false", prediction, answer
            )
        )

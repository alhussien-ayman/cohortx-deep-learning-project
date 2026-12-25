"""Checks that need no trained models: python -m unittest arch_a.test_pipeline"""
import unittest

import numpy as np

from arch_a.inputs import MAX_CANDIDATES, age_candidates
from arch_a.pipeline import choose_age
from shared.schema import Article, Section
from shared.segment import split_sentences


def article(*sections: tuple[str, str]) -> Article:
    return Article("1", body=[Section(h, ["Methods", h], "methods", [text]) for h, text in sections])


def candidates(*sections: tuple[str, str]) -> list[dict]:
    a = article(*sections)
    return age_candidates(a, split_sentences(a))


class AgeCandidates(unittest.TestCase):
    def test_marks_each_number_with_its_unit(self):
        found = candidates(("Eligibility", "Children aged 6 months to 12 years were enrolled."))
        self.assertEqual([c["answer"] for c in found], ["6 Months", "12 Years"])
        self.assertIn("aged [ 6 ] months", found[0]["text"])

    def test_skips_other_quantities(self):
        self.assertEqual(candidates(("Doses", "Adults received 50 mg daily, and 40% improved.")), [])
        self.assertEqual(candidates(("Doses", "The drug was given for 12 weeks.")), [])

    def test_criteria_come_first_and_the_list_is_limited(self):
        found = candidates(("Results", "The mean age was 55 years. " * 60), ("Inclusion criteria", "Age over 18 years."))
        self.assertEqual(found[0]["answer"], "18 Years")
        self.assertEqual(len(found), MAX_CANDIDATES)


class ChooseAge(unittest.TestCase):
    options = [{"answer": "18 Years", "sid": 3}, {"answer": "65 Years", "sid": 7}]

    def test_best_candidate_at_the_threshold(self):
        self.assertEqual(choose_age(self.options, np.array([0.2, 0.5]), 0.5, ""), ("65 Years", 7))

    def test_default_below_the_threshold_or_without_candidates(self):
        self.assertEqual(choose_age(self.options, np.array([0.2, 0.4]), 0.5, "18 Years"), ("18 Years", None))
        self.assertEqual(choose_age([], np.zeros(0), 0.5, ""), ("", None))


if __name__ == "__main__":
    unittest.main()

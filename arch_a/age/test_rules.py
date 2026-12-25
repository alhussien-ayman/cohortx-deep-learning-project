"""Run from the repo root: python -m unittest arch_a.age.test_rules"""
import unittest

from arch_a.age.rules import find_limits, predict_ages
from shared.schema import Article, Section


def article(text: str, heading: str = "Inclusion criteria") -> Article:
    return Article("1", body=[Section(heading, ["Methods", heading], "methods", [text])])


class FindLimits(unittest.TestCase):
    def check(self, text, expected, excluded=False):
        self.assertEqual(find_limits(text, excluded), expected)

    def test_minimum(self):
        for text in ("Age ≥ 18 years", "aged 18 years or older", "18 y of age or older",
                     "patients > 18 years old", "patients aged at least 18 years",
                     "Patients over the age of 18", "Adult patients (≥18 years of age)",
                     "aged 18 years old and more", "Minimal age of 18 years"):
            with self.subTest(text):
                self.check(text, ("18 Years", None))

    def test_range(self):
        for text in ("aged 18–75 years", "aged between 18 and 75 years", "18 to 75 years of age",
                     "age ≥ 18 and ≤ 75 years"):
            with self.subTest(text):
                self.check(text, ("18 Years", "75 Years"))

    def test_maximum(self):
        self.check("aged 65 years or younger", (None, "65 Years"))
        self.check("age < 65 years", (None, "65 Years"))

    def test_exclusion_reverses_direction(self):
        self.check("age < 18 years", ("18 Years", None), excluded=True)
        self.check("age > 80 years", (None, "80 Years"), excluded=True)
        self.check("Patients younger than 18 years were excluded", ("18 Years", None))
        self.check("Inclusion criteria: age ≥ 18 years. Exclusion criteria: age > 80 years",
                   ("18 Years", "80 Years"))
        self.check("Exclusion criteria included stroke, age > 75 years", (None, "75 Years"))

    def test_sentence_overrides_exclusion_heading(self):
        self.check("Adults (older than 18 years) were included", ("18 Years", None), excluded=True)

    def test_units(self):
        self.check("infants aged 6 to 24 months", ("6 Months", "24 Months"))

    def test_not_an_age_limit(self):
        for text in ("mean age 54 years", "aged 34 ± 6.5 years", "disease duration ≥ 5 years",
                     "treatment within the previous 3 years", "a radiologist with 27 years of experience",
                     "BMI > 18", "Risk factors include age > 70 years", "Gestational age of > 25 weeks",
                     "age range 12-86 years", "Grieco et al. enrolled patients aged 75 years and older"):
            with self.subTest(text):
                self.check(text, (None, None))


class PredictAges(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(predict_ages(article("Patients with asthma."))[:2], ("18 Years", ""))

    def test_uses_heading_for_exclusion(self):
        self.assertEqual(predict_ages(article("Age > 80 years.", "Exclusion criteria"))[:2],
                         ("18 Years", "80 Years"))

    def test_adult_default_not_added_to_a_child_only_study(self):
        self.assertEqual(predict_ages(article("Aged 12 years or younger."))[:2], ("", "12 Years"))

    def test_observed_ages_in_results_are_ignored(self):
        a = Article("1", body=[Section("Results", ["Results"], "results",
                                       ["Included patients were aged 23 to 71 years."])])
        self.assertEqual(predict_ages(a)[:2], ("18 Years", ""))


if __name__ == "__main__":
    unittest.main()

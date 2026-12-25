"""Run from the repo root: python -m unittest arch_a.sex.test_rules"""
import unittest

from arch_a.sex.rules import predict_sex
from shared.schema import Article


class PredictSex(unittest.TestCase):
    def check(self, expected, title, keywords=()):
        self.assertEqual(predict_sex(Article("1", title=title, keywords=list(keywords))), expected)

    def test_male(self):
        for title in ("PSMA PET in prostate cancer", "Testicular seminoma follow-up", "Sperm retrieval in azoospermia"):
            with self.subTest(title):
                self.check("MALE", title)

    def test_female(self):
        for title in ("Outcomes of pregnancy in lupus", "Ovarian cancer staging", "HER2 positive disease",
                      "Intrauterine growth", "Breast density and MRI"):
            with self.subTest(title):
                self.check("FEMALE", title)

    def test_all_is_the_default(self):
        self.check("ALL", "Atrial fibrillation ablation")

    def test_all_when_both_sides_match(self):
        self.check("ALL", "Prostate and breast cancer screening")

    def test_keywords_count(self):
        self.check("MALE", "Robotic surgery outcomes", ["Prostatectomy"])

    def test_words_that_only_look_alike(self):
        for title in ("Computer-aided detection", "Deuterium imaging", "Adjusting for covariates"):
            with self.subTest(title):
                self.check("ALL", title)


if __name__ == "__main__":
    unittest.main()

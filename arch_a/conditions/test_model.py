"""Run from the repo root: python -m unittest arch_a.conditions.test_model"""
import unittest

import numpy as np

from arch_a.conditions.model import parse_conditions, source_text, split_generated, vote
from shared.schema import Article, Section


class FakeEmbedder:
    """Two groups of names: cancers point one way, everything else another."""

    def matrix(self, texts):
        return np.array([[1.0, 0.0] if "cancer" in t.lower() else [0.0, 1.0] for t in texts])


class Conditions(unittest.TestCase):
    def test_parse_gold_cell(self):
        self.assertEqual(parse_conditions("['Stroke', 'stroke', ' Asthma. ']"), ["Stroke", "Asthma"])
        self.assertEqual(parse_conditions("Stroke"), ["Stroke"])

    def test_split_generated(self):
        self.assertEqual(split_generated("Stroke ; Asthma ; Stroke"), ["Stroke", "Asthma"])

    def test_source_text(self):
        article = Article("1", title="T", keywords=["k1", "k2"],
                          abstract=[Section("Aim", ["Abstract"], "abstract", ["A" * 9000])])
        text = source_text(article)
        self.assertIn("Title: T\nKeywords: k1, k2\nAbstract: A", text)
        self.assertLess(len(text), 2700)

    def test_vote_follows_the_majority(self):
        voters = [[(["Lung Cancer"], -0.1)], [(["Cancer"], -0.2)], [(["Stroke"], -0.1)]]
        self.assertIn("Cancer", vote(voters, FakeEmbedder()))

    def test_vote_weights_beams_by_probability(self):
        voters = [[(["Stroke"], -0.1), (["Lung Cancer"], -5.0)]]
        self.assertEqual(vote(voters, FakeEmbedder()), "Stroke")


if __name__ == "__main__":
    unittest.main()

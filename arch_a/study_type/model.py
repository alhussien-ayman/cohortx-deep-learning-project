"""TF-IDF + logistic regression baseline for study type.

    model = build_model().fit([article_text(a) for a in train_articles], labels)
    model.predict([article_text(article)])      # INTERVENTIONAL or OBSERVATIONAL
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from shared.schema import Article


def article_text(article: Article, include_methods: bool = True) -> str:
    """Title, abstract and methods, where the study design is usually stated."""
    parts = [article.title, article.abstract_text]
    if include_methods:
        parts += [s.text for s in article.body if s.section_type == "methods"]
    return "\n".join(parts)


def build_model() -> Pipeline:
    """Class weights stop the model from ignoring the smaller OBSERVATIONAL class."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", C=5, max_iter=2000),
    )

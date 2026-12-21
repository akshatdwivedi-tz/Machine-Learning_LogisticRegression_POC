"""Model factory and hyperparameter choice: TF-IDF features + logistic regression."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from aitc.training.config import TrainingConfig


def build_pipeline(cfg: TrainingConfig, c: float) -> Pipeline:
    """TF-IDF vectoriser and classifier in ONE pipeline, so the vocabulary is fitted on training text only."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, cfg.ngram_max), min_df=cfg.min_df,
                                  sublinear_tf=True, strip_accents="unicode")),
        # scikit-learn 1.10 deprecates C in favour of alpha = 1 / C (same model). Config keeps C.
        ("clf", LogisticRegression(alpha=1.0 / c, class_weight=None if cfg.class_weight == "none" else "balanced",
                                   max_iter=2000)),
    ])


def tune_c(cfg: TrainingConfig, train: pd.DataFrame, val: pd.DataFrame, target: str) -> tuple[float, dict[float, float]]:
    """Fit each candidate C on train, score macro F1 on validation, return (best C, scores).

    A tie goes to the smaller C, which is the stronger regularisation (simpler model).
    """
    scores: dict[float, float] = {}
    for c in cfg.c_grid:
        model = build_pipeline(cfg, c).fit(train["text"], train[target])
        scores[c] = float(f1_score(val[target], model.predict(val["text"]), average="macro", zero_division=0))
    best = max(scores, key=lambda c: (scores[c], -c))
    return best, scores

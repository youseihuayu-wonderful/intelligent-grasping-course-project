"""Importable preprocessing and raw-feature accounting for sparse experiments."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from baseline import FEATURES
from train_lasso import selection_record


class RawFeatureSubset(TransformerMixin, BaseEstimator):
    """Project dictionaries inside a fitted pipeline, before vocabulary learning."""

    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        names = tuple(self.features)
        if not names or len(set(names)) != len(names) or not set(names) <= set(FEATURES):
            raise ValueError("Subset must contain distinct allowed raw feature names")
        self.features_ = names
        self.transform(X)
        return self

    def transform(self, X):
        check_is_fitted(self, "features_")
        return [{name: row[name] for name in self.features_} for row in X]


def raw_names(encoded_names):
    """A retained categorical dummy represents one raw input, not one per level."""
    represented = {str(name).split("=", 1)[0] for name in encoded_names}
    if not represented <= set(FEATURES):
        raise ValueError("Encoded names contain an undeclared raw feature")
    return [name for name in FEATURES if name in represented]


def feature_record(model):
    names = model.named_steps["vectorizer"].get_feature_names_out().tolist()
    if "selector" in model.named_steps:
        result = selection_record(model)
        selected = result["selected_names"]
    else:
        selected = names
        result = {"encoded_count": len(names), "selected_count": len(names),
                  "selected_names": selected}
    raw = raw_names(selected)
    result.update(encoded_names=names, selected_raw_features=raw, raw_count=len(raw),
                  selected_encoded_count=len(selected),
                  raw_feature_selected_if_any_encoded_column_retained=True)
    if "logistic" in model.named_steps and hasattr(model.named_steps["logistic"], "coef_"):
        result["logistic_coefficients"] = dict(zip(
            selected, np.asarray(model.named_steps["logistic"].coef_[0], dtype=float).tolist(),
            strict=True))
        result["logistic_intercept"] = float(model.named_steps["logistic"].intercept_[0])
    return result

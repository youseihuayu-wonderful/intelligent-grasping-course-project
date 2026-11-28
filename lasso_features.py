"""Squared-loss LASSO screening; its regression outputs are not probabilities."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Lasso
from sklearn.utils.validation import check_array, check_is_fitted


class NoSelectedFeaturesError(ValueError):
    """A declared LASSO candidate selected no usable encoded columns."""


class LassoSelector(TransformerMixin, BaseEstimator):
    """Retain coefficients strictly above the predeclared absolute threshold."""

    def __init__(self, *, alpha, coefficient_threshold=1e-8, lasso_parameters=None):
        self.alpha = alpha
        self.coefficient_threshold = coefficient_threshold
        self.lasso_parameters = lasso_parameters

    def fit(self, X, y):
        if not np.isfinite(self.coefficient_threshold) or self.coefficient_threshold < 0:
            raise ValueError("Coefficient threshold must be finite and nonnegative")
        X = check_array(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        self.estimator_ = Lasso(alpha=self.alpha, **(self.lasso_parameters or {})).fit(X, y)
        if not np.isfinite(self.estimator_.coef_).all():
            raise ValueError("LASSO emitted nonfinite coefficients")
        self.support_ = np.abs(self.estimator_.coef_) > self.coefficient_threshold
        return self

    def get_support(self):
        check_is_fitted(self, "support_")
        return self.support_.copy()

    def transform(self, X):
        check_is_fitted(self, "support_")
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Encoded feature count differs from fitted selector")
        if not self.support_.any():
            raise NoSelectedFeaturesError("LASSO selected zero encoded features; no fallback")
        return X[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "support_")
        names = (np.asarray(input_features, dtype=object) if input_features is not None
                 else np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object))
        if names.shape != (self.n_features_in_,):
            raise ValueError("Feature names do not match fitted selector")
        return names[self.support_]

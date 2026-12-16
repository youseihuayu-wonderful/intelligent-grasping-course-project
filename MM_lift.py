# AUTHOR    : M. MIKALSEN
# USED ON   : INTELLIGENT GRASPING COURSE PROJECT, EECE 5644, FALL 2026
# CREATED   : DEC. 2026

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class NumericInteractions(TransformerMixin, BaseEstimator):
    """Matt's exact 15-to-60 column lift, after sorted dense DictVectorizer.

    The five family indicators come first, followed by ten numeric main
    effects and their 45 products in the original outer-i, inner-j, i > j order.
    This named, importable transformer keeps lifting inside serialized pipelines.
    The original lift/liftDataset functions below remain unchanged for CV callers.
    """

    numeric_indices = (0, 1, 2, 3, 4, 5, 6, 12, 13, 14)

    def fit(self, X, y=None):
        if X.ndim != 2 or X.shape[1] != 15:
            raise ValueError("Matt's frozen feature mapping requires 15 encoded columns")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Encoded feature count differs from the fitted mapping")
        result = np.empty((X.shape[0], 60), dtype=X.dtype)
        result[:, :5] = X[:, 7:12]
        for position, column in enumerate(self.numeric_indices, start=5):
            result[:, position] = X[:, column]
        position = 15
        for i, column_i in enumerate(self.numeric_indices):
            for column_j in self.numeric_indices[:i]:
                np.multiply(X[:, column_i], X[:, column_j], out=result[:, position])
                position += 1
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is None or len(input_features) != self.n_features_in_:
            raise ValueError("Pass the fitted DictVectorizer feature names")
        names = list(input_features)
        if not all(name.startswith("target=") for name in names[7:12]):
            raise ValueError("Family indicators must occupy sorted encoded columns 7–11")
        numeric = [names[column] for column in self.numeric_indices]
        products = [
            f"{numeric[i]} * {numeric[j]}"
            for i in range(len(numeric)) for j in range(i)
        ]
        return np.asarray(names[7:12] + numeric + products, dtype=object)

def lift(x):
    """
    input   x   : list of integers
    output  xp  : lifted list of input integers
    """
    # x = np.array(x)
    N = x.size
    xp = np.array([])
    for i in range(0,N):
        for j in range(0,N):
            if (i > j):
                xp = np.hstack((xp,x[i]*x[j]))
    xp = np.append(x,xp)
    return xp

def liftDataset(X):
    """
    input   X   : array of integers
    output  Xp  : lifted array of input integers
    """
    # X = np.array(X)
    Nrows = np.size(X,axis=0)
    Xp = lift(X[0,:])
    for i in range(1,Nrows):
        Xp = np.vstack([Xp,lift(X[i,:])])
    return Xp
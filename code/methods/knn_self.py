# -*- coding: utf-8 -*-
"""A compact self-implemented KNN classifier (distance + k voting)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class SelfKNN(BaseEstimator, ClassifierMixin):
    """K-nearest neighbours with uniform or inverse-distance voting."""

    def __init__(self, n_neighbors: int = 5, weights: str = "uniform", metric: str = "euclidean"):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric

    def _pairwise_distances(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        if self.metric == "euclidean":
            x2 = np.sum(X * X, axis=1)[:, None]
            y2 = np.sum(Y * Y, axis=1)[None, :]
            d2 = x2 + y2 - 2.0 * (X @ Y.T)
            return np.sqrt(np.maximum(d2, 0.0))
        if self.metric == "manhattan":
            d = np.zeros((X.shape[0], Y.shape[0]), dtype=float)
            for j in range(X.shape[1]):
                d += np.abs(X[:, j][:, None] - Y[:, j][None, :])
            return d
        raise ValueError(f"Unsupported metric: {self.metric}")

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if len(X) == 0:
            raise ValueError("Cannot fit on an empty training set")
        self.X_ = X
        self.y_ = y
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_proba(self, X):
        if not hasattr(self, "X_"):
            raise RuntimeError("SelfKNN must be fitted before predict_proba")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        k = min(int(self.n_neighbors), len(self.X_))
        if k < 1:
            raise ValueError("n_neighbors must be >= 1")
        dist = self._pairwise_distances(X, self.X_)
        if k < len(self.X_):
            idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        else:
            idx = np.tile(np.arange(len(self.X_)), (len(X), 1))
        neighbor_dist = np.take_along_axis(dist, idx, axis=1)
        neighbor_y = self.y_[idx]
        if self.weights == "uniform":
            w = np.ones_like(neighbor_dist, dtype=float)
        elif self.weights == "distance":
            w = np.where(neighbor_dist > 0, 1.0 / np.maximum(neighbor_dist, 1e-12), 1e12)
        else:
            raise ValueError(f"Unsupported weights: {self.weights}")
        proba = np.zeros((len(X), len(self.classes_)), dtype=float)
        for pos, cls in enumerate(self.classes_):
            proba[:, pos] = np.sum(w * (neighbor_y == cls), axis=1)
        proba /= np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
        return proba

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

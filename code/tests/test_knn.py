# -*- coding: utf-8 -*-
from pathlib import Path

from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from methods.knn_self import SelfKNN


def test_knn_matches_sklearn():
    X = [[0, 0], [1, 0], [0, 1], [5, 5], [6, 5], [5, 6]]
    y = [0, 0, 0, 1, 1, 1]
    X_test = [[0.2, 0.1], [5.2, 5.3]]
    own = SelfKNN(n_neighbors=3, weights="uniform", metric="euclidean").fit(X, y)
    sk = KNeighborsClassifier(n_neighbors=3, weights="uniform", metric="minkowski", p=2).fit(X, y)
    assert accuracy_score(own.predict(X_test), sk.predict(X_test)) == 1.0
    proba = own.predict_proba(X_test)
    assert proba.shape == (2, 2)
    assert (proba >= 0).all() and (proba <= 1).all()
    assert (abs(proba.sum(axis=1) - 1) < 1e-8).all()


def test_manhattan_distance():
    X = [[0, 0], [1, 0], [0, 1], [5, 5], [6, 5], [5, 6]]
    y = [0, 0, 0, 1, 1, 1]
    own = SelfKNN(n_neighbors=1, weights="uniform", metric="manhattan").fit(X, y)
    assert own.predict([[0.9, 0.1]]).tolist() == [0]

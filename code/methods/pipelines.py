# -*- coding: utf-8 -*-
"""Model pipelines, preprocessing choices and hyperparameter grids."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import CATEGORICAL_COLUMNS, INNER_CV_FOLDS, NUMERIC_COLUMNS, RANDOM_SEED
from methods.knn_self import SelfKNN


def linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def nb_preprocessor() -> ColumnTransformer:
    """Discretise numeric features and one-hot encode categories for a
    multinomial naive Bayes model with Laplace smoothing.
    """
    return ColumnTransformer(
        [
            (
                "num",
                KBinsDiscretizer(n_bins=5, encode="onehot-dense", strategy="quantile", subsample=None),
                NUMERIC_COLUMNS,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def raw_columns() -> ColumnTransformer:
    return ColumnTransformer(
        [("num", "passthrough", NUMERIC_COLUMNS), ("cat", "passthrough", CATEGORICAL_COLUMNS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_model(name: str):
    name = name.upper()
    if name == "DUMMY":
        return DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED), {}
    if name == "KNN":
        pipe = Pipeline([("prep", linear_preprocessor()), ("model", SelfKNN())])
        grid = {
            "model__n_neighbors": [5, 11, 21],
            "model__weights": ["uniform", "distance"],
            "model__metric": ["euclidean", "manhattan"],
        }
        return pipe, grid
    if name == "NB":
        pipe = Pipeline([("prep", nb_preprocessor()), ("model", MultinomialNB(alpha=1.0))])
        grid = {"model__alpha": [0.5, 1.0, 2.0]}
        return pipe, grid
    if name == "DT":
        pipe = Pipeline([("prep", raw_columns()), ("model", DecisionTreeClassifier(random_state=RANDOM_SEED))])
        grid = {
            "model__criterion": ["gini", "entropy"],
            "model__max_depth": [4, 8, None],
            "model__min_samples_leaf": [1, 5],
        }
        return pipe, grid
    if name == "LR":
        pipe = Pipeline(
            [("prep", linear_preprocessor()), ("model", LogisticRegression(max_iter=5000, solver="lbfgs", random_state=RANDOM_SEED))]
        )
        grid = {"model__C": [0.01, 0.1, 1.0, 10.0]}
        return pipe, grid
    if name == "SVM":
        pipe = Pipeline(
            [
                ("prep", linear_preprocessor()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        probability=True,
                        random_state=RANDOM_SEED,
                        cache_size=1000,
                    ),
                ),
            ]
        )
        grid = {
            "model__C": [0.1, 1.0, 10.0],
            "model__gamma": ["scale", 0.01, 0.1],
        }
        return pipe, grid
    if name == "MLP":
        pipe = Pipeline(
            [
                ("prep", linear_preprocessor()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(64,),
                        alpha=1e-4,
                        learning_rate_init=1e-3,
                        max_iter=500,
                        early_stopping=True,
                        n_iter_no_change=20,
                        validation_fraction=0.15,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
        grid = {
            "model__hidden_layer_sizes": [(64,), (64, 32)],
            "model__alpha": [1e-4, 1e-2],
        }
        return pipe, grid
    if name == "RF":
        pipe = Pipeline(
            [
                ("prep", raw_columns()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=RANDOM_SEED,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        grid = {
            "model__n_estimators": [200, 500],
            "model__max_depth": [None, 8],
            "model__min_samples_leaf": [1, 5],
        }
        return pipe, grid
    raise ValueError(f"Unknown model: {name}")


def inner_cv():
    from sklearn.model_selection import StratifiedKFold

    return StratifiedKFold(n_splits=INNER_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

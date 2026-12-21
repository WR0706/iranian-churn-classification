# -*- coding: utf-8 -*-
"""Metrics, threshold-cost analysis, significance tests and result summaries."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_rel
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score_safe(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": threshold,
    }


def recall_score_safe(y_true, y_pred) -> float:
    from sklearn.metrics import recall_score

    return float(recall_score(y_true, y_pred, zero_division=0))


def expected_cost(y_true, y_prob, threshold: float, c_fn: float = 5.0, c_fp: float = 1.0) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((c_fn * fn + c_fp * fp) / max(len(y_true), 1))


def threshold_cost_table(y_true, y_prob, thresholds: Iterable[float], ratios=((1, 1), (5, 1), (10, 1))) -> pd.DataFrame:
    rows = []
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    for c_fn, c_fp in ratios:
        for th in thresholds:
            m = classification_metrics(y_true, y_prob, float(th))
            m["cost_fn"] = c_fn
            m["cost_fp"] = c_fp
            m["expected_cost"] = expected_cost(y_true, y_prob, float(th), c_fn, c_fp)
            rows.append(m)
    return pd.DataFrame(rows)


def best_threshold_by_cost(y_true, y_prob, c_fn: float, c_fp: float, thresholds: Iterable[float]) -> tuple[float, float]:
    best = None
    for th in thresholds:
        cost = expected_cost(y_true, y_prob, float(th), c_fn, c_fp)
        if best is None or cost < best[1]:
            best = (float(th), cost)
    assert best is not None
    return best


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on two paired binary predictions."""
    y_true = np.asarray(y_true).astype(int)
    a = np.asarray(pred_a).astype(int)
    b = np.asarray(pred_b).astype(int)
    correct_a = a == y_true
    correct_b = b == y_true
    n10 = int(np.sum(correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))
    n = n10 + n01
    if n == 0:
        p = 1.0
    else:
        p = float(binomtest(min(n10, n01), n, 0.5).pvalue)
    return {"n10": n10, "n01": n01, "p_value": p}


def paired_ttest(scores_a, scores_b) -> dict:
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b):
        raise ValueError("paired samples must have same length")
    if len(a) < 2:
        return {"statistic": float("nan"), "p_value": float("nan")}
    res = ttest_rel(a, b)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def summarize_folds(fold_df: pd.DataFrame, model_col: str = "model", metric_cols: Iterable[str] = None) -> pd.DataFrame:
    if metric_cols is None:
        metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]
    rows = []
    for model, sub in fold_df.groupby(model_col, sort=False):
        row = {"model": model}
        for m in metric_cols:
            row[f"{m}_mean"] = float(sub[m].mean())
            row[f"{m}_std"] = float(sub[m].std(ddof=1)) if len(sub) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)

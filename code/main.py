# -*- coding: utf-8 -*-
"""Main experiment runner for the Iranian Churn classification project.

Usage:
    python main.py --stage core
    python main.py --stage extra
    python main.py --stage figures
    python main.py --stage all
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import export_text

from config import (
    CATEGORICAL_COLUMNS,
    COST_RATIOS,
    CV_FOLDS,
    FEATURES,
    FIGURES_DIR,
    INNER_CV_FOLDS,
    MODEL_NAMES,
    RESULTS_DIR,
    RANDOM_SEED,
    THRESHOLDS,
)
from data_loader import load_data
from evaluate import (
    best_threshold_by_cost,
    classification_metrics,
    expected_cost,
    holm_adjust,
    mcnemar_exact,
    paired_ttest,
    threshold_cost_table,
)
from methods.knn_self import SelfKNN
from methods.pipelines import linear_preprocessor, make_model, raw_columns

warnings.filterwarnings("ignore")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = RESULTS_DIR / "churn_run_log.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_PATH, encoding="utf-8")],
)
LOGGER = logging.getLogger("churn")


def pr_auc_scorer(estimator, X, y):
    """Scorer using P(y=1) so binary pipelines work with average_precision."""
    return average_precision_score(y, estimator.predict_proba(X)[:, 1])


def inner_cv():
    return StratifiedKFold(n_splits=INNER_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)


def fold_indices(y):
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    return list(skf.split(np.zeros(len(y)), y))


def run_nested_cv(model_name: str, X_train: pd.DataFrame, y_train: pd.Series, folds):
    """Return OOF probabilities, fold metrics and outer-fold best params."""
    pipe, grid = make_model(model_name)
    oof = np.zeros(len(y_train), dtype=float)
    fold_rows = []
    best_params_per_fold = []
    t0 = time.time()
    for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]
        if model_name.upper() == "DUMMY":
            est = pipe
            est.fit(X_tr, y_tr)
            best_params = {}
            best_score = float("nan")
        else:
            gs = GridSearchCV(
                estimator=pipe,
                param_grid=grid,
                scoring=pr_auc_scorer,
                cv=inner_cv(),
                n_jobs=1,
                refit=True,
                error_score="raise",
                verbose=0,
            )
            gs.fit(X_tr, y_tr)
            est = gs.best_estimator_
            best_params = gs.best_params_
            best_score = float(gs.best_score_)
        proba = est.predict_proba(X_va)[:, 1]
        oof[va_idx] = proba
        metrics = classification_metrics(y_va, proba, threshold=0.5)
        metrics.update({"model": model_name, "fold": fold_id, "best_params": json.dumps(best_params, ensure_ascii=False)})
        fold_rows.append(metrics)
        best_params_per_fold.append({"fold": fold_id, "best_params": best_params, "inner_pr_auc": best_score})
        LOGGER.info(
            "%s fold %d: PR-AUC=%.4f Recall=%.4f F1=%.4f params=%s",
            model_name, fold_id, metrics["pr_auc"], metrics["recall"], metrics["f1"], best_params,
        )
    LOGGER.info("%s nested CV done in %.1fs", model_name, time.time() - t0)
    return oof, fold_rows, best_params_per_fold


def fit_final(model_name: str, X_train: pd.DataFrame, y_train: pd.Series):
    pipe, grid = make_model(model_name)
    if model_name.upper() == "DUMMY":
        pipe.fit(X_train, y_train)
        return pipe, {}, float("nan"), None
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=grid,
        scoring=pr_auc_scorer,
        cv=inner_cv(),
        n_jobs=1,
        refit=True,
        error_score="raise",
        verbose=0,
    )
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_, float(gs.best_score_), gs


def default_model_rows(X_train, y_train, X_test, y_test):
    rows = []
    for name in ["LR", "DT"]:
        pipe, _ = make_model(name)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        m = classification_metrics(y_test, proba, threshold=0.5)
        m["model"] = f"{name}(default)"
        rows.append(m)
    return pd.DataFrame(rows)


def stage_core():
    t0 = time.time()
    df = load_data()
    from preprocess import clean_data, data_dictionary, make_splits

    res = clean_data(df)
    clean = res.clean
    X_train, X_test, y_train, y_test, rid_train, rid_test, split_info = make_splits(clean)
    folds = fold_indices(y_train)

    # Data quality and dictionary
    data_dictionary(clean).to_csv(RESULTS_DIR / "churn_data_dictionary.csv", index=False)
    quality_rows = [
        {"阶段": "去重前", "行数": int(len(res.raw)), "列数": int(res.raw.shape[1]), "缺失单元格": int(res.raw.isna().sum().sum()), "重复行(除record_id)": int(res.raw.drop(columns=["record_id"]).duplicated().sum()), "流失数": int(res.raw["Churn"].sum()), "流失率": float(res.raw["Churn"].mean())},
        {"阶段": "去重后", "行数": int(len(clean)), "列数": int(clean.shape[1]), "缺失单元格": int(clean.isna().sum().sum()), "重复行(除record_id)": int(clean.drop(columns=["record_id"]).duplicated().sum()), "流失数": int(clean["Churn"].sum()), "流失率": float(clean["Churn"].mean())},
    ]
    pd.DataFrame(quality_rows).to_csv(RESULTS_DIR / "churn_data_quality.csv", index=False)
    preprocess_log = pd.DataFrame(
        [
            {"处理动作": "列名规范化", "依据": "原始 CSV 列名含双空格", "影响行数": 0, "潜在偏差": "无"},
            {"处理动作": "删除完全重复记录", "依据": "除 record_id 外 14 个字段完全一致，共 300 行重复", "影响行数": int(res.deleted_duplicates), "潜在偏差": "若重复来自不同客户会丢失样本；已作为局限说明"},
            {"处理动作": "删除 Age 列", "依据": "Age 与 Age Group 一一对应，保留 Age Group 避免重复表达", "影响行数": 0, "潜在偏差": "个体级年龄细节减少"},
            {"处理动作": "缺失值检查", "依据": "原始与清洗后缺失单元格均为 0", "影响行数": 0, "潜在偏差": "无缺失并不代表无质量风险"},
            {"处理动作": "最终建模数据", "依据": "12 个特征 + 二分类标签", "影响行数": 0, "潜在偏差": "去除重复后为 2850 行"},
        ]
    )
    preprocess_log.to_csv(RESULTS_DIR / "churn_preprocess_log.csv", index=False)
    split_info.to_csv(RESULTS_DIR / "churn_split_indices.csv", index=False)

    fold_rows = []
    oof_dict = {}
    for name in ["Dummy"] + MODEL_NAMES:
        oof, rows, _ = run_nested_cv(name, X_train, y_train, folds)
        oof_dict[name] = oof
        fold_rows.extend(rows)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(RESULTS_DIR / "churn_cv.csv", index=False)

    # Final models on the whole training set
    model_params = {}
    test_probs = {}
    models = {}
    test_rows = []
    for name in ["Dummy"] + MODEL_NAMES:
        est, best_params, inner_score, gs = fit_final(name, X_train, y_train)
        proba = est.predict_proba(X_test)[:, 1]
        test_probs[name] = proba
        models[name] = est
        model_params[name] = {"best_params": best_params, "inner_pr_auc": inner_score}
        m = classification_metrics(y_test, proba, threshold=0.5)
        m["model"] = name
        test_rows.append(m)
        LOGGER.info("FINAL %s test PR-AUC=%.4f Recall=%.4f F1=%.4f", name, m["pr_auc"], m["recall"], m["f1"])

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(RESULTS_DIR / "churn_test_metrics.csv", index=False)
    defaults = default_model_rows(X_train, y_train, X_test, y_test)
    defaults.to_csv(RESULTS_DIR / "churn_defaults.csv", index=False)

    # OOF and test prediction files
    oof_df = pd.DataFrame({"record_id": rid_train.values, "y_true": y_train.values})
    for name in ["Dummy"] + MODEL_NAMES:
        oof_df[f"prob_{name}"] = oof_dict[name]
    oof_df.to_csv(RESULTS_DIR / "churn_oof.csv", index=False)
    test_df_pred = pd.DataFrame({"record_id": rid_test.values, "y_true": y_test.values})
    for name in ["Dummy"] + MODEL_NAMES:
        test_df_pred[f"prob_{name}"] = test_probs[name]
    test_df_pred.to_csv(RESULTS_DIR / "churn_test_predictions.csv", index=False)

    # Combined CV summary + test metrics
    summary_rows = []
    for name in ["Dummy"] + MODEL_NAMES:
        sub = fold_df[fold_df["model"] == name]
        row = {"model": name}
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]:
            row[f"cv_{metric}_mean"] = float(sub[metric].mean())
            row[f"cv_{metric}_std"] = float(sub[metric].std(ddof=1))
        test_row = test_df[test_df["model"] == name].iloc[0]
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]:
            row[f"test_{metric}"] = float(test_row[metric])
        summary_rows.append(row)
    metrics_wide = pd.DataFrame(summary_rows)
    metrics_wide.to_csv(RESULTS_DIR / "churn_metrics.csv", index=False)

    # Save models and params
    joblib.dump(models, RESULTS_DIR / "churn_models.joblib", compress=3)
    with open(RESULTS_DIR / "churn_model_params.json", "w", encoding="utf-8") as f:
        json.dump(model_params, f, ensure_ascii=False, indent=2)

    best_model = metrics_wide.loc[metrics_wide["cv_pr_auc_mean"].idxmax(), "model"]
    best_row = metrics_wide[metrics_wide["model"] == best_model].iloc[0]
    summary = {
        "raw_n": int(len(res.raw)),
        "clean_n": int(len(clean)),
        "deleted_duplicates": int(res.deleted_duplicates),
        "raw_churn": int(res.raw["Churn"].sum()),
        "clean_churn": int(clean["Churn"].sum()),
        "clean_churn_rate": float(clean["Churn"].mean()),
        "train_n": int(len(X_train)),
        "test_n": int(len(X_test)),
        "train_churn": int(y_train.sum()),
        "test_churn": int(y_test.sum()),
        "folds": int(CV_FOLDS),
        "best_model_by_oof_pr_auc": best_model,
        "best_model_cv_pr_auc": float(best_row["cv_pr_auc_mean"]),
        "best_model_test_pr_auc": float(best_row["test_pr_auc"]),
        "elapsed_sec_core": float(time.time() - t0),
    }
    with open(RESULTS_DIR / "churn_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    LOGGER.info("CORE DONE in %.1fs best=%s", time.time() - t0, best_model)


def stage_extra():
    t0 = time.time()
    df = load_data()
    from preprocess import clean_data, make_splits

    res = clean_data(df)
    clean = res.clean
    X_train, X_test, y_train, y_test, rid_train, rid_test, _ = make_splits(clean)
    folds = fold_indices(y_train)
    summary = json.loads((RESULTS_DIR / "churn_summary.json").read_text(encoding="utf-8"))
    best_model = summary["best_model_by_oof_pr_auc"]
    oof = pd.read_csv(RESULTS_DIR / "churn_oof.csv")
    test_pred = pd.read_csv(RESULTS_DIR / "churn_test_predictions.csv")
    metrics_wide = pd.read_csv(RESULTS_DIR / "churn_metrics.csv")
    models = joblib.load(RESULTS_DIR / "churn_models.joblib")

    # threshold and cost analysis using OOF and test
    thr_rows = []
    threshold_summary = []
    for name in ["Dummy"] + MODEL_NAMES:
        y_prob = oof[f"prob_{name}"].values
        for c_fn, c_fp in COST_RATIOS:
            th, cost = best_threshold_by_cost(oof["y_true"].values, y_prob, c_fn, c_fp, THRESHOLDS)
            m = classification_metrics(y_test, test_pred[f"prob_{name}"].values, th)
            threshold_summary.append(
                {
                    "model": name,
                    "cost_fn": c_fn,
                    "cost_fp": c_fp,
                    "best_threshold": th,
                    "oof_expected_cost": cost,
                    "test_precision_at_th": m["precision"],
                    "test_recall_at_th": m["recall"],
                    "test_f1_at_th": m["f1"],
                    "test_expected_cost_at_th": expected_cost(
                        y_test.values, test_pred[f"prob_{name}"].values, th, c_fn, c_fp
                    ),
                }
            )
        best_ratio = (5, 1)
        th, _ = best_threshold_by_cost(oof["y_true"].values, y_prob, *best_ratio, THRESHOLDS)
        table = threshold_cost_table(oof["y_true"].values, y_prob, THRESHOLDS, ratios=[best_ratio])
        table["model"] = name
        thr_rows.append(table)
    pd.concat(thr_rows, ignore_index=True).to_csv(RESULTS_DIR / "churn_threshold_cost.csv", index=False)
    pd.DataFrame(threshold_summary).to_csv(RESULTS_DIR / "churn_threshold_summary.csv", index=False)

    # Significance: best vs each other, McNemar on OOF at 0.5 and paired t on fold PR-AUC
    best_oof = oof[f"prob_{best_model}"].values >= 0.5
    fold_df = pd.read_csv(RESULTS_DIR / "churn_cv.csv")
    sig_rows = []
    pvals = []
    for name in ["Dummy"] + MODEL_NAMES:
        if name == best_model:
            continue
        other = oof[f"prob_{name}"].values >= 0.5
        mc = mcnemar_exact(oof["y_true"].values, best_oof, other)
        a = fold_df[fold_df["model"] == best_model].sort_values("fold")["pr_auc"].values
        b = fold_df[fold_df["model"] == name].sort_values("fold")["pr_auc"].values
        pt = paired_ttest(a, b)
        sig_rows.append(
            {
                "best": best_model,
                "other": name,
                "mcnemar_n10": mc["n10"],
                "mcnemar_n01": mc["n01"],
                "mcnemar_p": mc["p_value"],
                "paired_t_stat": pt["statistic"],
                "paired_t_p": pt["p_value"],
                "delta_oof_pr_auc": float(
                    metrics_wide.loc[metrics_wide["model"] == best_model, "cv_pr_auc_mean"].iloc[0]
                    - metrics_wide.loc[metrics_wide["model"] == name, "cv_pr_auc_mean"].iloc[0]
                ),
            }
        )
        pvals.append(mc["p_value"])
    sig_df = pd.DataFrame(sig_rows)
    if len(sig_df):
        sig_df["mcnemar_holm"] = holm_adjust(sig_df["mcnemar_p"].tolist())
    sig_df.to_csv(RESULTS_DIR / "churn_significance.csv", index=False)

    # Fairness on test predictions by Age Group
    age_groups = X_test["Age Group"].reset_index(drop=True)
    y_true = y_test.reset_index(drop=True)
    best_prob = test_pred[f"prob_{best_model}"].values
    best_pred = (best_prob >= 0.5).astype(int)
    fair_rows = []
    for g in sorted(age_groups.unique()):
        mask = age_groups == g
        yt = y_true[mask].values
        yp = best_pred[mask]
        tn, fp, fn, tp = (
            int(np.sum((yt == 0) & (yp == 0))),
            int(np.sum((yt == 0) & (yp == 1))),
            int(np.sum((yt == 1) & (yp == 0))),
            int(np.sum((yt == 1) & (yp == 1))),
        )
        fair_rows.append(
            {
                "Age Group": int(g),
                "n": int(mask.sum()),
                "churn_rate": float(yt.mean()),
                "TPR": float(tp / (tp + fn)) if (tp + fn) else np.nan,
                "FPR": float(fp / (fp + tn)) if (fp + tn) else np.nan,
                "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
                "mean_pred": float(best_prob[mask].mean()),
            }
        )
    pd.DataFrame(fair_rows).to_csv(RESULTS_DIR / "churn_fairness.csv", index=False)

    # Misclassified cases: select 2 FN, 2 FP and 1 boundary case
    mis = pd.DataFrame(
        {
            "record_id": rid_test.reset_index(drop=True).values,
            "y_true": y_true.values,
            "y_prob": best_prob,
            "y_pred": best_pred,
            "age_group": age_groups.values,
        }
    )
    fn = mis[(mis.y_true == 1) & (mis.y_pred == 0)].sort_values("y_prob", ascending=False)
    fp = mis[(mis.y_true == 0) & (mis.y_pred == 1)].sort_values("y_prob", ascending=False)
    # 3 false negatives + 2 false positives: two confident errors of each type,
    # plus a third false negative (the one closest to the decision boundary).
    selected = pd.concat([fn.head(2), fp.head(2), fn.iloc[2:3]]).drop_duplicates().set_index("record_id")
    feature_cols = FEATURES
    selected = selected.join(X_test.assign(record_id=rid_test.values).set_index("record_id")[feature_cols], how="left")
    selected = selected.reset_index()
    selected.to_csv(RESULTS_DIR / "churn_misclassified.csv", index=False)

    # LR coefficients
    lr_model = models["LR"]
    lr_prep = lr_model.named_steps["prep"]
    lr_clf = lr_model.named_steps["model"]
    coef_rows = pd.DataFrame(
        {
            "feature": lr_prep.get_feature_names_out(),
            "coefficient": lr_clf.coef_[0],
            "odds_ratio": np.exp(lr_clf.coef_[0]),
        }
    ).sort_values("coefficient", ascending=False)
    coef_rows.to_csv(RESULTS_DIR / "churn_lr_coefficients.csv", index=False)

    # RF permutation importance
    rf_model = models["RF"]
    pi = permutation_importance(
        rf_model, X_test, y_test, scoring=pr_auc_scorer, n_repeats=10, random_state=RANDOM_SEED, n_jobs=1
    )
    pd.DataFrame(
        {"feature": X_test.columns, "mean_importance": pi.importances_mean, "std_importance": pi.importances_std}
    ).sort_values("mean_importance", ascending=False).to_csv(RESULTS_DIR / "churn_rf_importance.csv", index=False)

    # Decision tree rules
    dt_model = models["DT"]
    dt_clf = dt_model.named_steps["model"]
    rules = export_text(dt_clf, feature_names=list(X_train.columns), decimals=4, show_weights=True)
    (RESULTS_DIR / "churn_tree_rules.txt").write_text(rules, encoding="utf-8")

    # MLP training curves
    mlp_clf = models["MLP"].named_steps["model"]
    mlp_curve = pd.DataFrame({"epoch": np.arange(1, len(mlp_clf.loss_curve_) + 1), "train_loss": mlp_clf.loss_curve_})
    if hasattr(mlp_clf, "validation_scores_") and mlp_clf.validation_scores_ is not None:
        mlp_curve["val_accuracy"] = mlp_clf.validation_scores_
    mlp_curve.to_csv(RESULTS_DIR / "churn_mlp_curve.csv", index=False)

    # KNN self vs sklearn
    knn_model = models["KNN"]
    knn_prep = knn_model.named_steps["prep"]
    knn_self = knn_model.named_steps["model"]
    knn_sk = KNeighborsClassifier(
        n_neighbors=knn_self.n_neighbors, weights=knn_self.weights, metric=knn_self.metric
    )
    from sklearn.pipeline import Pipeline as SkPipeline

    knn_sk_pipe = SkPipeline([("prep", clone(knn_prep)), ("model", knn_sk)])
    knn_sk_pipe.fit(X_train, y_train)
    p_self = knn_model.predict(X_test)
    p_sk = knn_sk_pipe.predict(X_test)
    prob_self = knn_model.predict_proba(X_test)[:, 1]
    prob_sk = knn_sk_pipe.predict_proba(X_test)[:, 1]
    pd.DataFrame(
        [
            {
                "metric": "prediction_agreement",
                "value": float(np.mean(p_self == p_sk)),
            },
            {"metric": "max_prob_abs_diff", "value": float(np.max(np.abs(prob_self - prob_sk)))},
            {"metric": "mean_prob_abs_diff", "value": float(np.mean(np.abs(prob_self - prob_sk)))},
            {"metric": "n_neighbors", "value": knn_self.n_neighbors},
            {"metric": "weights", "value": knn_self.weights},
            {"metric": "metric_distance", "value": knn_self.metric},
        ]
    ).to_csv(RESULTS_DIR / "churn_knn_consistency.csv", index=False)

    # SVM kernel comparison (5-fold CV on training, fixed C=1, gamma=scale)
    from sklearn.svm import SVC
    from sklearn.pipeline import Pipeline as SkPipeline

    kernel_rows = []
    for kernel in ["linear", "rbf", "poly"]:
        pipe = SkPipeline(
            [
                ("prep", make_model("SVM")[0].named_steps["prep"]),
                (
                    "model",
                    SVC(kernel=kernel, C=1.0, gamma="scale", probability=True, random_state=RANDOM_SEED),
                ),
            ]
        )
        cvres = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED),
            scoring={"pr_auc": pr_auc_scorer, "recall": "recall", "f1": "f1"},
            n_jobs=1,
        )
        kernel_rows.append(
            {
                "kernel": kernel,
                "pr_auc_mean": float(cvres["test_pr_auc"].mean()),
                "pr_auc_std": float(cvres["test_pr_auc"].std(ddof=1)),
                "recall_mean": float(cvres["test_recall"].mean()),
                "f1_mean": float(cvres["test_f1"].mean()),
            }
        )
    pd.DataFrame(kernel_rows).to_csv(RESULTS_DIR / "churn_svm_kernels.csv", index=False)

    # Imbalance strategies on LR and RF using 5-fold CV on training.
    # We run the folds manually so SMOTENC is applied only inside each
    # training fold and never touches a validation fold.
    from imblearn.over_sampling import SMOTENC
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    cat_idx = [FEATURES.index(c) for c in CATEGORICAL_COLUMNS]
    best_params = json.loads((RESULTS_DIR / "churn_model_params.json").read_text(encoding="utf-8"))
    lr_params = best_params["LR"]["best_params"]
    rf_params = best_params["RF"]["best_params"]
    lr_c = lr_params.get("model__C", 1.0)
    rf_clean = {k.replace("model__", ""): v for k, v in rf_params.items()}
    imbalance_rows = []
    for model_name in ["LR", "RF"]:
        for strategy_name in ["none", "class_weight", "smote"]:
            fold_metrics = []
            for tr_idx, va_idx in folds:
                X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
                y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]
                if strategy_name == "smote":
                    sampler = SMOTENC(categorical_features=cat_idx, random_state=RANDOM_SEED)
                    X_res, y_res = sampler.fit_resample(X_tr, y_tr)
                else:
                    X_res, y_res = X_tr, y_tr
                if model_name == "LR":
                    prep = linear_preprocessor()
                    X_res_t = prep.fit_transform(X_res)
                    X_va_t = prep.transform(X_va)
                    clf = LogisticRegression(
                        max_iter=5000,
                        solver="lbfgs",
                        random_state=RANDOM_SEED,
                        C=lr_c,
                        class_weight="balanced" if strategy_name == "class_weight" else None,
                    )
                else:
                    X_res_t, X_va_t = X_res, X_va
                    clf = RandomForestClassifier(
                        n_jobs=1,
                        random_state=RANDOM_SEED,
                        class_weight="balanced" if strategy_name == "class_weight" else None,
                        **rf_clean,
                    )
                clf.fit(X_res_t, y_res)
                prob = clf.predict_proba(X_va_t)[:, 1]
                fold_metrics.append(classification_metrics(y_va, prob))
            frame = pd.DataFrame(fold_metrics)
            imbalance_rows.append(
                {
                    "model": model_name,
                    "strategy": strategy_name,
                    "pr_auc_mean": float(frame["pr_auc"].mean()),
                    "pr_auc_std": float(frame["pr_auc"].std(ddof=1)),
                    "recall_mean": float(frame["recall"].mean()),
                    "precision_mean": float(frame["precision"].mean()),
                    "f1_mean": float(frame["f1"].mean()),
                    "brier_mean": float(frame["brier"].mean()),
                }
            )
            LOGGER.info("IMBALANCE %s/%s done", model_name, strategy_name)
    pd.DataFrame(imbalance_rows).to_csv(RESULTS_DIR / "churn_imbalance.csv", index=False)

    # SVM C/gamma grid results from a fresh grid search on full training
    from sklearn.model_selection import GridSearchCV
    svm_pipe, svm_grid = make_model("SVM")
    gs = GridSearchCV(
        estimator=svm_pipe,
        param_grid=svm_grid,
        scoring=pr_auc_scorer,
        cv=inner_cv(),
        n_jobs=1,
        error_score="raise",
        verbose=0,
    )
    gs.fit(X_train, y_train)
    grid_df = pd.DataFrame(gs.cv_results_)
    keep = ["param_model__C", "param_model__gamma", "mean_test_score", "std_test_score", "rank_test_score"]
    grid_df[keep].to_csv(RESULTS_DIR / "churn_svm_grid.csv", index=False)

    # Learning curve for the best model
    best_pipe = models[best_model]
    sizes, train_scores, valid_scores = learning_curve(
        best_pipe,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED),
        scoring=pr_auc_scorer,
        n_jobs=1,
        train_sizes=np.linspace(0.2, 1.0, 5),
        random_state=RANDOM_SEED,
    )
    pd.DataFrame(
        {
            "train_size": sizes,
            "train_mean": train_scores.mean(axis=1),
            "train_std": train_scores.std(axis=1, ddof=1),
            "valid_mean": valid_scores.mean(axis=1),
            "valid_std": valid_scores.std(axis=1, ddof=1),
        }
    ).to_csv(RESULTS_DIR / "churn_learning_curve.csv", index=False)

    # Calibration curve for best model on test
    from sklearn.calibration import calibration_curve

    frac_pos, mean_pred = calibration_curve(y_test, best_prob, n_bins=10, strategy="quantile")
    pd.DataFrame({"mean_pred": mean_pred, "fraction_pos": frac_pos}).to_csv(
        RESULTS_DIR / "churn_calibration.csv", index=False
    )

    LOGGER.info("EXTRA DONE in %.1fs", time.time() - t0)


def stage_figures():
    from visualize import make_all_figures

    make_all_figures()
    LOGGER.info("FIGURES DONE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["core", "extra", "figures", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("core", "all"):
        stage_core()
    if args.stage in ("extra", "all"):
        stage_extra()
    if args.stage in ("figures", "all"):
        stage_figures()


if __name__ == "__main__":
    main()



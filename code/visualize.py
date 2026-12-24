# -*- coding: utf-8 -*-
"""Generate all analysis figures from saved experiment results."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression

from config import CATEGORICAL_COLUMNS, FEATURES, FIGURES_DIR, NUMERIC_COLUMNS, RESULTS_DIR, RANDOM_SEED
from data_loader import load_data
from methods.pipelines import linear_preprocessor
from preprocess import clean_data, make_splits

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)
MODELS = ["Dummy", "KNN", "NB", "DT", "LR", "SVM", "MLP", "RF"]
MODEL_LABELS = {
    "Dummy": "多数类基线",
    "KNN": "KNN",
    "NB": "朴素贝叶斯",
    "DT": "决策树",
    "LR": "Logistic",
    "SVM": "SVM",
    "MLP": "MLP",
    "RF": "随机森林",
}
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#64B5CD"]


def _save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_3_1():
    q = pd.read_csv(RESULTS_DIR / "churn_data_quality.csv")
    summary = json.loads((RESULTS_DIR / "churn_summary.json").read_text(encoding="utf-8"))
    raw, clean = q.iloc[0], q.iloc[1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ax = axes[0]
    ax.bar(["原始数据", "去重后"], [raw["行数"], clean["行数"]], color=["#A6CEE3", "#1F78B4"])
    ax.set_ylabel("记录数")
    ax.set_title("(a) 记录数变化")
    for i, v in enumerate([raw["行数"], clean["行数"]]):
        ax.text(i, v + 40, f"{int(v)}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 3600)
    ax.set_xticks([0, 1], ["原始数据", "去重后"])
    ax = axes[1]
    classes = ["Churn=0", "Churn=1"]
    raw_counts = [int(raw["行数"] - raw["流失数"]), int(raw["流失数"])]
    clean_counts = [int(clean["行数"] - clean["流失数"]), int(clean["流失数"])]
    x = np.arange(2)
    ax.bar(x - 0.18, raw_counts, width=0.35, label="原始", color="#A6CEE3")
    ax.bar(x + 0.18, clean_counts, width=0.35, label="去重后", color="#1F78B4")
    ax.set_xticks(x, classes)
    ax.set_ylabel("样本数")
    ax.set_title("(b) 类别分布")
    for i in range(2):
        ax.text(x[i] - 0.18, raw_counts[i] + 30, str(raw_counts[i]), ha="center", fontsize=7.5)
        ax.text(x[i] + 0.18, clean_counts[i] + 30, str(clean_counts[i]), ha="center", fontsize=7.5)
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, max(raw_counts) * 1.18)
    fig.suptitle(f"数据质量前后对照（重复行 {summary['deleted_duplicates']} 行；缺失 0）", fontsize=12)
    fig.tight_layout()
    _save(fig, "fig_3_1")


def fig_6_1():
    df = load_data()
    res = clean_data(df)
    clean = res.clean
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.2))
    ax = axes[0, 0]
    counts = clean["Churn"].value_counts().sort_index()
    ax.bar(["未流失 (0)", "流失 (1)"], counts.values, color=["#4C72B0", "#C44E52"])
    ax.set_ylabel("客户数")
    ax.set_title("(a) 类别分布（去重后 n=2850）")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 40, str(int(v)), ha="center", fontsize=9)
    ax.set_ylim(0, max(counts.values) * 1.15)

    ax = axes[0, 1]
    for label, color, name in [(0, "#4C72B0", "未流失"), (1, "#C44E52", "流失")]:
        vals = clean.loc[clean["Churn"] == label, "Customer Value"]
        ax.hist(np.log1p(vals), bins=30, alpha=0.55, label=name, color=color, density=True)
    ax.set_xlabel("log1p(Customer Value)")
    ax.set_ylabel("密度")
    ax.set_title("(b) 客户价值分布（对数尺度）")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for label, color, name in [(0, "#4C72B0", "未流失"), (1, "#C44E52", "流失")]:
        vals = clean.loc[clean["Churn"] == label, "Frequency of use"]
        ax.hist(np.log1p(vals), bins=30, alpha=0.55, label=name, color=color, density=True)
    ax.set_xlabel("log1p(Frequency of use)")
    ax.set_ylabel("密度")
    ax.set_title("(c) 主叫频次分布（对数尺度）")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    corr = clean[NUMERIC_COLUMNS].corr(numeric_only=True)
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(corr.columns)), corr.columns, fontsize=7)
    ax.set_title("(d) 数值特征相关系数")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Iranian Churn 探索性分析（去重后数据）", fontsize=12)
    fig.tight_layout()
    _save(fig, "fig_6_1")


def _read_preds():
    return pd.read_csv(RESULTS_DIR / "churn_test_predictions.csv")


def fig_6_2():
    pred = _read_preds()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.8))
    for i, name in enumerate(MODELS):
        fpr, tpr, _ = roc_curve(pred["y_true"], pred[f"prob_{name}"])
        axes[0].plot(fpr, tpr, label=f"{MODEL_LABELS[name]} ({roc_auc_score(pred['y_true'], pred[f'prob_{name}']):.3f})", color=PALETTE[i], lw=1.6)
        precision, recall, _ = precision_recall_curve(pred["y_true"], pred[f"prob_{name}"])
        axes[1].plot(recall, precision, label=f"{MODEL_LABELS[name]} ({average_precision_score(pred['y_true'], pred[f'prob_{name}']):.3f})", color=PALETTE[i], lw=1.6)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="随机分类器")
    axes[0].set_xlabel("假阳性率 FPR")
    axes[0].set_ylabel("真阳性率 TPR")
    axes[0].set_title("(a) ROC 曲线（测试集）")
    axes[1].axhline(pred["y_true"].mean(), ls="--", color="k", lw=1, label="随机分类器")
    axes[1].set_xlabel("召回率 Recall")
    axes[1].set_ylabel("精确率 Precision")
    axes[1].set_title("(b) PR 曲线（测试集）")
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.30),
                  ncol=2, fontsize=6.5, frameon=False)
    fig.tight_layout()
    _save(fig, "fig_6_2")


def fig_6_3():
    pred = _read_preds()
    names = ["Dummy", "LR", "RF"]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.0))
    for ax, name in zip(axes, names):
        y_pred = (pred[f"prob_{name}"] >= 0.5).astype(int)
        cm = confusion_matrix(pred["y_true"], y_pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["预测 0", "预测 1"])
        ax.set_yticks([0, 1], ["真实 0", "真实 1"])
        ax.set_title(MODEL_LABELS[name])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="black" if cm[i, j] < cm.max() * 0.7 else "white", fontsize=10)
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
    fig.suptitle("阈值 0.5 下的混淆矩阵（测试集 n=570）", fontsize=12)
    fig.tight_layout()
    _save(fig, "fig_6_3")


def fig_6_4():
    metrics = pd.read_csv(RESULTS_DIR / "churn_metrics.csv").set_index("model").loc[MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.8))
    labels = [MODEL_LABELS[m] for m in MODELS]
    x = np.arange(len(MODELS))
    w = 0.36
    ax = axes[0]
    ax.bar(x - w / 2, metrics["test_pr_auc"], width=w, label="测试集 PR-AUC", color="#1F78B4")
    ax.bar(x + w / 2, metrics["cv_pr_auc_mean"], width=w, yerr=metrics["cv_pr_auc_std"], capsize=2.5, label="5折 CV PR-AUC", color="#A6CEE3")
    ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("PR-AUC")
    ax.set_title("(a) PR-AUC：CV 与测试")
    ax = axes[1]
    ax.bar(x - w / 2, metrics["test_recall"], width=w, label="测试集 Recall", color="#C44E52")
    ax.bar(x + w / 2, metrics["cv_recall_mean"], width=w, yerr=metrics["cv_recall_std"], capsize=2.5, label="5折 CV Recall", color="#F4A6A6")
    ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall")
    ax.set_title("(b) Recall：CV 与测试")
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.35),
                  ncol=2, fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, "fig_6_4")


def fig_6_5():
    models = joblib.load(RESULTS_DIR / "churn_models.joblib")
    dt = models["DT"].named_steps["model"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    plot_tree(
        dt,
        max_depth=2,
        feature_names=FEATURES,
        class_names=["未流失", "流失"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("决策树（CART）前 3 层结构（完整树见代码输出）")
    fig.tight_layout()
    _save(fig, "fig_6_5")


def fig_6_6():
    df = load_data()
    res = clean_data(df)
    X_train, X_test, y_train, y_test, *_ = make_splits(res.clean)
    prep = linear_preprocessor()
    Z_train = prep.fit_transform(X_train)
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    Z2 = pca.fit_transform(Z_train)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharex=True, sharey=True)
    models = [
        ("逻辑回归", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_SEED)),
        ("SVM-RBF", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=RANDOM_SEED)),
        ("决策树", DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RANDOM_SEED)),
    ]
    x_min, x_max = Z2[:, 0].min() - 0.8, Z2[:, 0].max() + 0.8
    y_min, y_max = Z2[:, 1].min() - 0.8, Z2[:, 1].max() + 0.8
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]
    rng = np.random.default_rng(RANDOM_SEED)
    point_idx = rng.choice(len(Z2), size=min(900, len(Z2)), replace=False)
    for ax, (title, clf) in zip(axes, models):
        clf.fit(Z2, y_train)
        Z = clf.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.22, cmap=ListedColormap(["#4C72B0", "#C44E52"]), levels=[-0.5, 0.5, 1.5])
        for cls, color, name in [(0, "#1F4E79", "未流失"), (1, "#7F1D1D", "流失")]:
            mask = y_train.values[point_idx] == cls
            ax.scatter(Z2[point_idx][mask, 0], Z2[point_idx][mask, 1], s=5, alpha=0.40, c=color, label=name)
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("PCA 二维投影上的示意决策边界（仅用于可视化，不参与模型评价）", fontsize=11)
    fig.tight_layout()
    _save(fig, "fig_6_6")


def fig_6_7():
    grid = pd.read_csv(RESULTS_DIR / "churn_svm_grid.csv")
    grid["C"] = grid["param_model__C"].astype(float)
    grid["gamma"] = grid["param_model__gamma"].astype(str)
    pivot = grid.pivot_table(index="gamma", columns="C", values="mean_test_score")
    order = ["scale", "0.01", "0.1"]
    pivot = pivot.reindex([g for g in order if g in pivot.index])
    lc = pd.read_csv(RESULTS_DIR / "churn_learning_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    ax = axes[0]
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto", vmin=np.nanmin(pivot.values), vmax=np.nanmax(pivot.values))
    ax.set_xticks(range(pivot.shape[1]), [f"{v:g}" for v in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    ax.set_xlabel("C")
    ax.set_ylabel("gamma")
    ax.set_title("(a) SVM（RBF）C × gamma 的 CV PR-AUC")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color="white" if val < np.nanmean(pivot.values) else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax = axes[1]
    ax.plot(lc["train_size"], lc["train_mean"], marker="o", label="训练集", color="#1F78B4")
    ax.fill_between(lc["train_size"], lc["train_mean"] - lc["train_std"], lc["train_mean"] + lc["train_std"], alpha=0.18, color="#1F78B4")
    ax.plot(lc["train_size"], lc["valid_mean"], marker="s", label="5折验证", color="#C44E52")
    ax.fill_between(lc["train_size"], lc["valid_mean"] - lc["valid_std"], lc["valid_mean"] + lc["valid_std"], alpha=0.18, color="#C44E52")
    ax.set_xlabel("训练样本数")
    ax.set_ylabel("PR-AUC")
    ax.set_title("(b) 最优模型学习曲线")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    _save(fig, "fig_6_7")


def fig_6_8():
    curve = pd.read_csv(RESULTS_DIR / "churn_mlp_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    ax = axes[0]
    ax.plot(curve["epoch"], curve["train_loss"], marker="o", markersize=3, color="#1F78B4", label="训练损失")
    ax.set_xlabel("迭代轮次")
    ax.set_ylabel("损失")
    ax.set_title("(a) MLP 训练损失")
    ax.legend(frameon=False)
    ax = axes[1]
    if "val_accuracy" in curve.columns:
        ax.plot(curve["epoch"], curve["val_accuracy"], marker="s", markersize=3, color="#C44E52", label="验证准确率")
        ax.set_ylabel("准确率")
        ax.set_title("(b) MLP 验证准确率")
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "验证分数未记录", ha="center", va="center")
        ax.set_axis_off()
    ax.set_xlabel("迭代轮次")
    fig.tight_layout()
    _save(fig, "fig_6_8")


def fig_6_9():
    summary = json.loads((RESULTS_DIR / "churn_summary.json").read_text(encoding="utf-8"))
    model = summary["best_model_by_oof_pr_auc"]
    tc = pd.read_csv(RESULTS_DIR / "churn_threshold_cost.csv")
    tc = tc[(tc["model"] == model) & (tc["cost_fn"] == 5) & (tc["cost_fp"] == 1)]
    cal = pd.read_csv(RESULTS_DIR / "churn_calibration.csv")
    metrics = pd.read_csv(RESULTS_DIR / "churn_metrics.csv").set_index("model")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
    ax = axes[0]
    ax.plot(tc["threshold"], tc["precision"], label="Precision", color="#1F78B4")
    ax.plot(tc["threshold"], tc["recall"], label="Recall", color="#C44E52")
    ax.plot(tc["threshold"], tc["f1"], label="F1", color="#55A868")
    ax.set_xlabel("阈值")
    ax.set_ylabel("指标")
    ax.set_ylim(0, 1.02)
    ax.set_title("(a) 阈值与精确率 / 召回 / F1")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    ax.plot(tc["threshold"], tc["expected_cost"], color="#8172B3")
    ax.set_xlabel("阈值")
    ax.set_ylabel("OOF 期望代价")
    ax.set_title("(b) 阈值与期望代价（FN:FP=5:1）")
    ax = axes[2]
    ax.plot(cal["mean_pred"], cal["fraction_pos"], marker="o", color="#DD8452", label="校准曲线")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="理想校准")
    ax.set_xlabel("平均预测概率")
    ax.set_ylabel("实际流失比例")
    ax.set_title("(c) 校准曲线")
    ax.legend(frameon=False, fontsize=7)
    fig.suptitle(f"最优模型（{MODEL_LABELS[model]}）的阈值、代价与校准分析", fontsize=12)
    fig.tight_layout()
    _save(fig, "fig_6_9")


def fig_6_10():
    lr = pd.read_csv(RESULTS_DIR / "churn_lr_coefficients.csv")
    rf = pd.read_csv(RESULTS_DIR / "churn_rf_importance.csv")
    lr["abs"] = lr["coefficient"].abs()
    lr = lr.sort_values("abs", ascending=False).head(10).sort_values("coefficient")
    rf = rf.sort_values("mean_importance").tail(10)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    ax = axes[0]
    colors = ["#C44E52" if v > 0 else "#1F78B4" for v in lr["coefficient"]]
    ax.barh(range(len(lr)), lr["coefficient"], color=colors)
    ax.set_yticks(range(len(lr)), lr["feature"])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Logistic 回归系数")
    ax.set_title("(a) LR 系数（绝对值前 10）")
    ax = axes[1]
    ax.barh(range(len(rf)), rf["mean_importance"], xerr=rf["std_importance"], color="#55A868", capsize=2)
    ax.set_yticks(range(len(rf)), rf["feature"])
    ax.set_xlabel("置换重要性（PR-AUC 下降）")
    ax.set_title("(b) RF 置换重要性（前 10）")
    fig.tight_layout()
    _save(fig, "fig_6_10")


def make_all_figures():
    fig_3_1()
    fig_6_1()
    fig_6_2()
    fig_6_3()
    fig_6_4()
    fig_6_5()
    fig_6_6()
    fig_6_7()
    fig_6_8()
    fig_6_9()
    fig_6_10()
    print("figures written to", FIGURES_DIR)


if __name__ == "__main__":
    make_all_figures()



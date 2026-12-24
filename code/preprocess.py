# -*- coding: utf-8 -*-
"""Cleaning, data dictionary, split and leakage checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import (
    CATEGORICAL_COLUMNS,
    CV_FOLDS,
    DROP_COLUMNS,
    FEATURES,
    RANDOM_SEED,
    RESULTS_DIR,
    TARGET,
    TEST_SIZE,
)


@dataclass
class CleanResult:
    raw: pd.DataFrame
    clean: pd.DataFrame
    deleted_duplicates: int
    dropped_columns: list[str]


def clean_data(df: pd.DataFrame) -> CleanResult:
    raw = df.copy()
    raw.insert(0, "record_id", np.arange(1, len(raw) + 1))
    before = len(raw)
    work = raw.copy()
    dup_mask = work.drop(columns=["record_id"]).duplicated(keep="first")
    deleted = int(dup_mask.sum())
    work = work.loc[~dup_mask].copy()
    for col in DROP_COLUMNS:
        if col in work.columns:
            work = work.drop(columns=[col])
    work = work.reset_index(drop=True)
    if len(work) != before - deleted:
        raise AssertionError("row count mismatch after deduplication")
    if TARGET not in work.columns:
        raise AssertionError("target is missing")
    if any(c in work.columns for c in DROP_COLUMNS):
        raise AssertionError("dropped column still present")
    return CleanResult(raw=raw, clean=work, deleted_duplicates=deleted, dropped_columns=list(DROP_COLUMNS))


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    examples = {
        "Call Failure": ("数值离散", "次", "观察期为 9 个月内的未接通次数"),
        "Complains": ("二元", "0/1", "是否有投诉：1=投诉，0=无"),
        "Subscription Length": ("数值离散", "月", "订阅时长"),
        "Charge Amount": ("序数", "0–10 档", "资费等级，0 最低、10 最高（按实际数据）"),
        "Seconds of Use": ("数值离散", "秒", "累计通话秒数"),
        "Frequency of use": ("数值离散", "次", "累计主叫次数"),
        "Frequency of SMS": ("数值离散", "条", "累计短信条数"),
        "Distinct Called Numbers": ("数值离散", "个", "不同被叫号码数"),
        "Age Group": ("序数", "1–5", "年龄组，1 最年轻、5 最年长"),
        "Tariff Plan": ("二元", "1/2", "1=预付费，2=合约"),
        "Status": ("二元", "1/2", "1=活跃，2=非活跃"),
        "Age": ("数值离散", "岁", "年龄（原始值，建模前删除）"),
        "Customer Value": ("连续", "客户价值分", "基于客户行为的计算值"),
        "Churn": ("二元", "0/1", "目标标签：1=流失，0=未流失"),
    }
    for col in df.columns:
        if col == "record_id":
            continue
        s = df[col]
        typ, unit, desc = examples.get(col, ("未知", "", ""))
        if pd.api.types.is_numeric_dtype(s):
            rng = f"{s.min():.3f}–{s.max():.3f}"
        else:
            rng = "–"
        rows.append(
            {
                "字段": col,
                "属性类型": typ,
                "单位/编码": unit,
                "含义": desc,
                "取值范围": rng,
                "缺失率": float(s.isna().mean()),
                "唯一值数": int(s.nunique()),
            }
        )
    return pd.DataFrame(rows)


def make_splits(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, pd.DataFrame]:
    X = clean[FEATURES].copy()
    y = clean[TARGET].astype(int).copy()
    record_id = clean["record_id"].copy()
    X_train, X_test, y_train, y_test, rid_train, rid_test = train_test_split(
        X, y, record_id, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    split_info = pd.DataFrame(
        {
            "record_id": pd.concat([rid_train, rid_test]).values,
            "split": ["train"] * len(rid_train) + ["test"] * len(rid_test),
            "y": pd.concat([y_train, y_test]).values,
        }
    )
    split_info.to_csv(RESULTS_DIR / "churn_split_indices.csv", index=False)
    return X_train, X_test, y_train, y_test, rid_train, rid_test, split_info


def fold_indices(y_train: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    return list(skf.split(np.zeros(len(y_train)), y_train))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import load_data

    df = load_data()
    res = clean_data(df)
    print("raw", res.raw.shape, "clean", res.clean.shape, "deleted", res.deleted_duplicates)
    print(res.clean[TARGET].value_counts().to_dict())
    print(data_dictionary(res.clean).to_string())


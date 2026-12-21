# -*- coding: utf-8 -*-
from data_loader import load_data
from preprocess import clean_data, make_splits
from config import FEATURES, TARGET


def test_no_duplicates_after_cleaning():
    df = load_data()
    res = clean_data(df)
    assert res.deleted_duplicates == 300
    assert len(res.clean) == 2850
    assert res.clean.drop(columns=["record_id"]).duplicated().sum() == 0


def test_target_and_features():
    df = load_data()
    res = clean_data(df)
    assert "Age" not in res.clean.columns
    assert TARGET not in FEATURES
    assert all(c in res.clean.columns for c in FEATURES)
    assert len(FEATURES) == 12


def test_split_stratified_and_disjoint():
    df = load_data()
    res = clean_data(df)
    X_train, X_test, y_train, y_test, rid_train, rid_test, _ = make_splits(res.clean)
    assert len(X_test) == 570
    assert len(X_train) == 2280
    assert set(rid_train).isdisjoint(set(rid_test))
    assert abs(y_train.mean() - res.clean[TARGET].mean()) < 0.01

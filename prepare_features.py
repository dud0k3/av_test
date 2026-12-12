"""Подготовка признаков из исходных train и test."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import base_features as f


def numeric_features(frame):
    x = frame.drop(
        columns=["query", "title", "day", "search_id", "item_id", "target", "location_id"],
        errors="ignore",
    ).astype("float32")
    group = frame.search_id.factorize()[0]
    x["log_price"] = np.log1p(x.price.clip(lower=0))
    x["budget_distance"] = x.price_vs_user_logcat_median_7d.abs()
    x["group_size"] = frame.groupby("search_id", sort=False).price.transform("size")
    columns = [
        "pctr",
        "log_price",
        "item_age_days",
        "budget_distance",
        "user_item_views_7d",
        "user_item_hours_since_view",
        "user_logcat_views_7d",
        "user_logcat_hours_since_view",
    ]
    for col in columns:
        by = x[col].groupby(group, sort=False)
        x[col + "_rank"] = by.rank(pct=True)
        x[col + "_diff"] = x[col] - by.transform("median")
    x["pctr_std"] = x.pctr.groupby(group, sort=False).transform("std")
    x["pctr_z"] = x.pctr_diff / (x.pctr_std + 0.001)
    names = [
        "q_words",
        "t_words",
        "t_length",
        "coverage",
        "stem_coverage",
        "number_coverage",
        "phrase",
        "token_ratio",
        "char_ratio",
        "first_word",
    ]
    values = np.empty((len(frame), len(names)), np.float32)
    for i, (query, title) in enumerate(zip(frame["query"].fillna(""), frame.title.fillna(""))):
        values[i] = f.text_features(query, title)
    x[names] = values
    for col in ["coverage", "stem_coverage", "token_ratio", "char_ratio"]:
        by = x[col].groupby(frame.search_id, sort=False)
        x[col + "_rank"] = by.rank(pct=True)
        x[col + "_diff"] = x[col] - by.transform("mean")
    return x.astype("float32")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    full = f.read_data(a.data / "train.csv.gz")
    test = f.read_data(a.data / "test.csv.gz")
    full.to_pickle(a.work / "full.pkl")
    print("Считаю базовые признаки", flush=True)
    train, x, titles = f.training_features(full)
    tx = f.features(test)
    f.add_title_score(test, tx, f.title_scores(titles, train.target, f.make_sparse(test)))
    f.add_history(test, tx, full)
    x, tx = f.extra_features(train, x), f.extra_features(test, tx)
    train_sem, test_sem = f.load_semantic_features(
        train, test, a.work / "semantic_features.npz"
    )
    f.add_semantic(train, x, train_sem)
    f.add_semantic(test, tx, test_sem)
    x.to_pickle(a.work / "x_semantic.pkl")
    tx[x.columns].to_pickle(a.work / "x_test.pkl")
    train[["search_id", "item_id", "day", "target"]].to_pickle(a.work / "d_train.pkl")
    test[["search_id", "item_id", "day"]].to_pickle(a.work / "d_test.pkl")
    del x, tx, titles, train, test
    print("Считаю признаки для модели pctr", flush=True)
    numeric_features(full).to_pickle(a.work / "x_all.pkl")
    print("Базовые признаки сохранены", flush=True)


if __name__ == "__main__":
    main()

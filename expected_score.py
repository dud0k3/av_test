"""Вспомогательный прогноз известного pctr с разделением по поискам."""

import os
import gc
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from common import ROOT
from base_features import text_features

f = pd.read_pickle(ROOT / "full.pkl")
t = pd.read_csv(str(Path(os.environ["AVITO_DATA"]) / "test.csv.gz"), engine="pyarrow").sort_values(
    ["search_id", "item_id"], ignore_index=True
)
train = pd.read_pickle(ROOT / "x_all.pkl")
g = t.search_id.factorize()[0]
test = t.drop(columns=["query", "title", "day", "search_id", "item_id", "location_id"]).astype(
    "float32"
)
test["log_price"] = np.log1p(test.price.clip(lower=0))
test["budget_distance"] = test.price_vs_user_logcat_median_7d.abs()
test["group_size"] = t.groupby("search_id", sort=False).price.transform("size")
for col in [
    "pctr",
    "log_price",
    "item_age_days",
    "budget_distance",
    "user_item_views_7d",
    "user_item_hours_since_view",
    "user_logcat_views_7d",
    "user_logcat_hours_since_view",
]:
    by = test[col].groupby(g, sort=False)
    test[col + "_rank"] = by.rank(pct=True)
    test[col + "_diff"] = test[col] - by.transform("median")
test["pctr_std"] = test.pctr.groupby(g, sort=False).transform("std")
test["pctr_z"] = test.pctr_diff / (test.pctr_std + 0.001)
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
matches = np.array(
    [text_features(q, title) for q, title in zip(t["query"].fillna(""), t.title.fillna(""))],
    dtype=np.float32,
)
test[names] = matches
for col in ["coverage", "stem_coverage", "token_ratio", "char_ratio"]:
    by = test[col].groupby(t.search_id, sort=False)
    test[col + "_rank"] = by.rank(pct=True)
    test[col + "_diff"] = test[col] - by.transform("mean")
test = test[train.columns].astype("float32")
test.to_pickle(ROOT / "x_all_test.pkl")
columns = [c for c in train if "pctr" not in c]
x = pd.concat([train[columns], test[columns]], ignore_index=True)
x["day"] = np.r_[f.day.to_numpy(), t.day.to_numpy()]
pctr = np.r_[f.pctr.to_numpy(), t.pctr.to_numpy()].clip(1e-4, 0.9999)
# Здесь обучающая цель — известный pctr. Target действий не используется.
y = np.log(pctr / (1 - pctr))
all_search = pd.concat([f.search_id, t.search_id], ignore_index=True)
fold = (pd.util.hash_pandas_object(all_search, index=False).to_numpy() % 2).astype("int8")
active = f.groupby("search_id", sort=False).target.transform("max").gt(0).to_numpy()
ntrain = len(f)
for field in ["item_id", "title"]:
    values = pd.concat([f[field].fillna(""), t[field].fillna("")], ignore_index=True)
    ids = pd.factorize(values, sort=False)[0]
    counts = np.bincount(ids)
    sums = np.bincount(ids, weights=y)
    x[field + "_pctr_prior"] = ((sums[ids] - y + 3 * y.mean()) / (counts[ids] - 1 + 3)).astype(
        "float32"
    )
del f, t, train, test, values, ids
gc.collect()
prediction = np.empty(len(x))
rng = np.random.default_rng(744)
for split in [0, 1]:
    fit = np.flatnonzero(fold != split)
    va = np.flatnonzero(fold == split)
    if len(fit) > 700000:
        fit = np.sort(rng.choice(fit, 700000, replace=False))
    data = lgb.Dataset(x.iloc[fit], y[fit])
    params = dict(
        objective="huber",
        alpha=0.85,
        learning_rate=0.13,
        num_leaves=40,
        min_data_in_leaf=140,
        max_bin=63,
        feature_fraction=0.87,
        lambda_l2=5,
        verbosity=-1,
        num_threads=3,
        seed=941 + split,
    )
    model = lgb.train(params, data, num_boost_round=100)
    for start in range(0, len(va), 100000):
        rows = va[start : start + 100000]
        prediction[rows] = model.predict(x.iloc[rows], num_threads=3)
    print(
        "Expected pctr fold",
        split,
        "logit MAE",
        np.mean(np.abs(prediction[va] - y[va])),
        flush=True,
    )
extra = pd.DataFrame(
    {
        "expected_pctr": prediction,
        "expected_pctr_residual": y - prediction,
        "expected_pctr_abs_residual": np.abs(y - prediction),
    }
)
for col in list(extra):
    by = extra[col].groupby(all_search, sort=False)
    extra[col + "_rank"] = by.rank(pct=True)
    extra[col + "_diff"] = extra[col] - by.transform("median")
extra.astype("float32").iloc[:ntrain].loc[active].reset_index(drop=True).to_pickle(
    ROOT / "expected_train.pkl"
)
extra.astype("float32").iloc[ntrain:].reset_index(drop=True).to_pickle(ROOT / "expected_test.pkl")
print("Saved expected pctr", extra.shape, flush=True)

"""Сравнение показов одного объявления, близких по времени."""

import os
from pathlib import Path
import gc
import numpy as np
import pandas as pd
from common import ROOT

f = pd.read_pickle(ROOT / "full.pkl")
active = f.groupby("search_id", sort=False).target.transform("max").gt(0).to_numpy()
ntrain = len(f)
cols = ["search_id", "item_id", "query", "pctr", "item_age_days"]
t = pd.read_csv(
    str(Path(os.environ["AVITO_DATA"]) / "test.csv.gz"), usecols=cols, engine="pyarrow"
).sort_values(["search_id", "item_id"], ignore_index=True)
rows = pd.concat([f[cols], t], ignore_index=True)
del f, t
gc.collect()
rows["query"] = (
    rows["query"]
    .fillna("")
    .str.lower()
    .str.replace("ё", "е")
    .str.replace(r"[^a-zа-я0-9]+", " ", regex=True)
    .str.strip()
)
p = rows.pctr.to_numpy().clip(1e-4, 0.9999)
v = np.log(p / (1 - p))
age = rows.item_age_days.to_numpy()
extra = {}
for cols, label in [(["item_id"], "item_time"), (["query", "item_id"], "pair_time")]:
    keys = rows[cols[0]] if len(cols) == 1 else pd.MultiIndex.from_frame(rows[cols])
    groups = pd.factorize(keys, sort=False)[0]
    order = np.lexsort((age, groups))
    g = groups[order]
    clock = age[order]
    score = v[order]
    n = len(order)
    position = np.arange(n)
    previous = np.r_[False, g[1:] == g[:-1]]
    following = np.r_[g[1:] == g[:-1], False]
    prev_gap = np.full(n, np.inf)
    next_gap = np.full(n, np.inf)
    prev_gap[1:] = np.diff(clock)
    next_gap[:-1] = np.diff(clock)
    prev_gap[~previous] = np.inf
    next_gap[~following] = np.inf
    nearest = np.where(prev_gap <= next_gap, position - 1, position + 1).clip(0, n - 1)
    has = previous | following

    def store(name, values):
        result = np.empty(n, np.float32)
        result[order] = values
        extra[label + "_" + name] = result

    store("nearest_delta", np.where(has, score - score[nearest], np.nan))
    store("nearest_hours", np.where(has, np.log1p(np.minimum(prev_gap, next_gap) * 24), np.nan))
    store("previous_hours", np.where(previous, np.log1p(prev_gap * 24), np.nan))
    store("next_hours", np.where(following, np.log1p(next_gap * 24), np.nan))
    records = np.empty(n, dtype=[("group", "int64"), ("time", "float64")])
    records["group"] = g
    records["time"] = clock
    probe = records.copy()
    prefix = np.r_[0, np.cumsum(score)]
    for hours in [6, 24]:
        probe["time"] = clock - hours / 24
        left = np.searchsorted(records, probe, side="left")
        probe["time"] = clock + hours / 24
        right = np.searchsorted(records, probe, side="right")
        peers = right - left - 1
        mean = (prefix[right] - prefix[left] - score) / np.maximum(peers, 1)
        delta = np.where(peers > 0, score - mean, np.nan)
        store(f"window{hours}_count", peers)
        store(f"window{hours}_delta", delta)
        peer_prob = 1 / (1 + np.exp(np.clip(-(score - delta), -40, 40)))
        store(f"window{hours}_prob_delta", 1 / (1 + np.exp(-score)) - peer_prob)
    print("Timing context", label, flush=True)
result = pd.DataFrame(extra)
result.iloc[:ntrain].loc[active].reset_index(drop=True).to_pickle(ROOT / "timing_train.pkl")
result.iloc[ntrain:].reset_index(drop=True).to_pickle(ROOT / "timing_test.pkl")
print("Saved timing", result.shape, flush=True)

"""Сравнение pctr одного объявления в разных выдачах. Метки действий не нужны."""

import os
from pathlib import Path
import gc
import numpy as np
import pandas as pd
from common import ROOT


def peer_order(groups, values):
    order = np.lexsort((values, groups))
    g = groups[order]
    v = values[order]
    n = len(v)
    starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    sizes = np.diff(np.r_[starts, n])
    begin = np.repeat(starts, sizes)
    size = np.repeat(sizes, sizes)
    position = np.arange(n) - begin
    tie_starts = np.r_[0, np.flatnonzero((g[1:] != g[:-1]) | (v[1:] != v[:-1])) + 1]
    tie_sizes = np.diff(np.r_[tie_starts, n])
    low = np.repeat(tie_starts, tie_sizes) - begin
    equal = np.repeat(tie_sizes, tie_sizes)
    peers = np.maximum(size - 1, 1)
    out = np.full((n, 5), np.nan, np.float32)
    out[:, 0] = size - 1
    ok = size > 1
    out[ok, 1] = ((low + 0.5 * (equal - 1)) / peers)[ok]
    left = (size - 2) // 2
    right = (size - 1) // 2
    left = begin + left + (left >= position)
    right = begin + right + (right >= position)
    out[ok, 2] = v[ok] - 0.5 * (v[left[ok]] + v[right[ok]])
    out[ok, 3] = ((equal - 1) / peers)[ok]
    high = np.repeat(starts + sizes - 1, sizes)
    out[ok, 4] = ((v - v[begin]) / np.maximum(v[high] - v[begin], 1e-8))[ok]
    result = np.empty_like(out)
    result[order] = out
    return result


def generate():
    f = pd.read_pickle(ROOT / "full.pkl")
    active = f.groupby("search_id", sort=False).target.transform("max").gt(0).to_numpy()
    columns = ["search_id", "item_id", "day", "query", "title", "category", "pctr"]
    t = pd.read_csv(
        str(Path(os.environ["AVITO_DATA"]) / "test.csv.gz"), usecols=columns, engine="pyarrow"
    ).sort_values(["search_id", "item_id"], ignore_index=True)
    ntrain = len(f)
    rows = pd.concat([f[columns], t], ignore_index=True)
    del f, t
    gc.collect()
    for col in ["query", "title"]:
        rows[col] = (
            rows[col]
            .fillna("")
            .str.lower()
            .str.replace("ё", "е")
            .str.replace(r"[^a-zа-я0-9]+", " ", regex=True)
            .str.strip()
        )
    values = np.log(
        rows.pctr.to_numpy().clip(1e-4, 0.9999) / (1 - rows.pctr.to_numpy().clip(1e-4, 0.9999))
    )

    def codes(cols):
        if len(cols) == 1:
            return pd.factorize(rows[cols[0]], sort=False)[0]
        return pd.factorize(pd.MultiIndex.from_frame(rows[cols]), sort=False)[0]

    search = codes(["search_id"])
    item = codes(["item_id"])

    def mean(ids, v, penalty=0):
        return np.bincount(ids, weights=v) / (np.bincount(ids) + penalty)

    search_mean = mean(search, values)
    # По очереди оцениваю общий эффект поиска и объявления.
    for _ in range(3):
        item_mean = mean(item, values - search_mean[search], 3)
        search_mean = mean(search, values - item_mean[item])
    centered = values - search_mean[search]
    extra = {
        "pctr_search_effect": search_mean[search].astype("float32"),
        "pctr_search_adjusted": centered.astype("float32"),
    }
    plans = [
        (["item_id"], "item", values),
        (["item_id", "day"], "item_day", values),
        (["query", "item_id"], "query_item", values),
        (["category", "title"], "title", values),
        (["item_id"], "adjusted_item", centered),
        (["query", "item_id"], "adjusted_pair", centered),
    ]
    for cols, name, v in plans:
        ids = codes(cols)
        counts = np.bincount(ids)
        sums = np.bincount(ids, weights=v)
        peers = counts[ids] - 1
        prior = (sums[ids] - v) / np.maximum(peers, 1)
        extra[name + "_pctr_loo"] = np.where(peers > 0, prior, np.nan).astype("float32")
        extra[name + "_pctr_delta"] = np.where(peers > 0, v - prior, np.nan).astype("float32")
        table = peer_order(ids, v)
        for i, col in enumerate(["support", "percentile", "median_delta", "tie_share", "range"]):
            extra[name + "_" + col] = table[:, i]
        print("pctr peers", name, len(counts), flush=True)
    result = pd.DataFrame(extra)
    result.iloc[:ntrain].loc[active].reset_index(drop=True).to_pickle(
        ROOT / "pctr_context_train.pkl"
    )
    result.iloc[ntrain:].reset_index(drop=True).to_pickle(ROOT / "pctr_context_test.pkl")
    print("Saved pctr context", result.shape, flush=True)


if __name__ == "__main__":
    generate()

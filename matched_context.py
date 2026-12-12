"""Для сравнения показов учитываю город, цену и запрос."""

import numpy as np, pandas as pd
from raw import rows, save

r, active, nt = rows()
N = len(r)
p = r.pctr.to_numpy()
ids, _ = pd.factorize(r.item_id)
counts = np.bincount(ids)
order = np.argsort(ids, kind="stable")
starts = np.r_[0, np.cumsum(counts)[:-1]]
a = []
b = []
for size in np.unique(counts):
    if size < 2 or size > 128:
        continue
    groups = np.flatnonzero(counts == size)
    mat = order[starts[groups, None] + np.arange(size)]
    i, j = np.where(~np.eye(size, dtype=bool))
    a.append(mat[:, i].ravel())
    b.append(mat[:, j].ravel())
a = np.concatenate(a)
b = np.concatenate(b)
hours = np.abs(r.item_age_days.to_numpy()[a] - r.item_age_days.to_numpy()[b]) * 24
loc = r.location_id.to_numpy()
query = r["query"].to_numpy()
price = r.price.to_numpy()
title = r.title.to_numpy()
cat = r.category.to_numpy()
same_loc = loc[a] == loc[b]
same_query = query[a] == query[b]
same_price = price[a] == price[b]
same_title = title[a] == title[b]
same_cat = cat[a] == cat[b]
quality = (
    (0.1 + 0.9 * same_loc)
    * (0.3 + 0.7 * same_query)
    * np.exp(-np.abs(np.log1p(price[a]) - np.log1p(price[b])) / 0.2)
    * (0.4 + 0.6 * same_title)
)
extra = {}
plans = [
    ("city", same_loc),
    ("city_query", same_loc & same_query),
    ("price", same_price),
    ("city_price", same_loc & same_price),
    ("city6h", same_loc & (hours <= 6)),
    ("city24h", same_loc & (hours <= 24)),
    ("variant", same_cat & same_title & same_price),
    ("matched_kernel", quality * np.exp(-hours / 6)),
    ("other_city", ~same_loc),
]
for tag, weight in plans:
    weight = np.asarray(weight, dtype=float)
    den = np.bincount(a, weights=weight, minlength=N)
    mean = np.bincount(a, weights=weight * p[b], minlength=N) / np.maximum(den, 1e-10)
    second = np.bincount(a, weights=weight * p[b] ** 2, minlength=N) / np.maximum(den, 1e-10)
    std = np.sqrt(np.maximum(second - mean**2, 0))
    valid = den > 1e-9
    extra[tag + "_peer_count"] = np.log1p(den)
    extra[tag + "_peer_delta"] = np.where(valid, p - mean, np.nan)
    extra[tag + "_peer_ratio"] = np.where(valid, p / (mean + 0.001), np.nan)
    extra[tag + "_peer_std"] = np.where(valid, std, np.nan)
    extra[tag + "_peer_z"] = np.where(valid, (p - mean) / (std + 0.002), np.nan)
    print(tag, "coverage", float(valid.mean()), flush=True)
# Средний pctr остальных кандидатов в том же городе внутри текущей выдачи.
for cols, tag in [
    (["search_id", "location_id"], "search_city"),
    (["query", "location_id"], "query_city"),
]:
    by = r.groupby(cols, sort=False).pctr
    n = by.transform("size").to_numpy() - 1
    mean = (by.transform("sum").to_numpy() - p) / np.maximum(n, 1)
    extra[tag + "_delta"] = np.where(n > 0, p - mean, np.nan)
    extra[tag + "_count"] = n
x = pd.DataFrame(extra).astype("float32")
for name in list(x):
    if name.endswith(("_delta", "_ratio")):
        by = x[name].groupby(r.search_id, sort=False)
        x[name + "_qrank"] = by.rank(pct=True).astype("float32")
        x[name + "_qdiff"] = (x[name] - by.transform("median")).astype("float32")
save(x, "matched", active, nt)
print("Saved matched context", x.shape, flush=True)

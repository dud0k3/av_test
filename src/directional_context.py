"""Разделяю сравнения pctr с предыдущими и следующими показами."""

import numpy as np, pandas as pd
from raw import rows, save

r, active, nt = rows()
N = len(r)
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
p = r.pctr.to_numpy()
gap = (r.item_age_days.to_numpy()[b] - r.item_age_days.to_numpy()[a]) * 24
hours = np.abs(gap)
loc = r.location_id.to_numpy()
query = r["query"].to_numpy()
price = np.log1p(r.price.to_numpy())
quality = (
    (0.1 + 0.9 * (loc[a] == loc[b]))
    * (0.2 + 0.8 * (query[a] == query[b]))
    * np.exp(-np.abs(price[a] - price[b]) / 0.2)
)
extra = {}
means = {}
for sign, side in [(-1, "past"), (1, "future")]:
    for h in [6, 24]:
        for matched in [False, True]:
            tag = f"{side}{h}" + ("_matched" if matched else "")
            valid = (gap * sign > 0) & (hours <= h)
            weight = valid * (quality if matched else 1)
            den = np.bincount(a, weights=weight, minlength=N)
            mean = np.bincount(a, weights=weight * p[b], minlength=N) / np.maximum(den, 1e-10)
            spread = np.sqrt(
                np.maximum(
                    np.bincount(a, weights=weight * p[b] ** 2, minlength=N) / np.maximum(den, 1e-10)
                    - mean**2,
                    0,
                )
            )
            good = den > 1e-6
            extra[tag + "_count"] = np.log1p(den)
            extra[tag + "_delta"] = np.where(good, p - mean, np.nan)
            extra[tag + "_ratio"] = np.where(good, p / (mean + 0.001), np.nan)
            extra[tag + "_spread"] = np.where(good, spread, np.nan)
            means[tag] = np.where(good, mean, np.nan)
            lo = np.full(N, np.inf)
            hi = np.full(N, -np.inf)
            take = valid & (weight > 0.1)
            np.minimum.at(lo, a[take], p[b[take]])
            np.maximum.at(hi, a[take], p[b[take]])
            extra[tag + "_min_delta"] = np.where(np.isfinite(lo), p - lo, np.nan)
            extra[tag + "_max_delta"] = np.where(np.isfinite(hi), p - hi, np.nan)
for h in [6, 24]:
    for suffix in ["", "_matched"]:
        past = means[f"past{h}{suffix}"]
        future = means[f"future{h}{suffix}"]
        extra[f"temporal{h}{suffix}_trend"] = future - past
        extra[f"temporal{h}{suffix}_bridge_delta"] = p - (future + past) / 2
x = pd.DataFrame(extra).astype("float32")
for name in list(x):
    if name.endswith(("_delta", "_trend")):
        x[name + "_qrank"] = (
            x[name].groupby(r.search_id, sort=False).rank(pct=True).astype("float32")
        )
save(x, "directional", active, nt)
print("Saved directional context", x.shape, flush=True)

"""Сравниваю близкие показы одного объявления. Только атрибуты кандидатов."""

from pathlib import Path
import gc
import numpy as np, pandas as pd
from scipy.special import expit, logit
from raw import rows, save, ROOT

r, active, nt = rows()
N = len(r)
p = r.pctr.to_numpy()
z = logit(p.clip(0.0001, 0.9999))
age = r.item_age_days.to_numpy() * 24
q = pd.factorize(r["query"].fillna("").str.lower().str.replace("ё", "е"))[0]
ids = pd.factorize(r.item_id)[0]
order = np.argsort(ids, kind="stable")
counts = np.bincount(ids)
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
gap = age[b] - age[a]
hours = np.abs(gap)
same = q[a] == q[b]
print("Directed item pairs:", len(a), flush=True)
extra = {}


def put(name, val):
    extra[name] = val.astype("float32")


def aggregate(tag, weights):
    support = np.bincount(a, weights=weights, minlength=N)
    mean = np.bincount(a, weights=weights * p[b], minlength=N) / np.maximum(support, 1e-10)
    second = np.bincount(a, weights=weights * p[b] ** 2, minlength=N) / np.maximum(support, 1e-10)
    sd = np.sqrt(np.maximum(second - mean**2, 0))
    valid = support > 1e-9
    put(tag + "_count", support)
    put(tag + "_delta", np.where(valid, p - mean, np.nan))
    put(tag + "_ratio", np.where(valid, p / (mean + 0.001), np.nan))
    put(tag + "_z", np.where(valid, (p - mean) / (sd + 0.002), np.nan))
    put(tag + "_spread", np.where(valid, sd, np.nan))
    lower = np.bincount(a, weights=weights * (p[b] < p[a] - 0.00001), minlength=N)
    equal = np.bincount(a, weights=weights * (np.abs(p[b] - p[a]) < 0.00001), minlength=N)
    put(
        tag + "_percentile",
        np.where(valid, (lower + 0.5 * equal) / np.maximum(support, 1e-10), np.nan),
    )


for h in [0.5, 2, 12, 72]:
    aggregate("local" + str(h).replace(".", "p"), (hours <= h).astype(float))
for tau in [1, 4, 16]:
    aggregate("kernel" + str(tau), np.exp(-hours / tau))
    aggregate("querykernel" + str(tau), np.exp(-hours / tau) * same)
# Ближайшие предыдущий и следующий показы: разности и линейная интерполяция.
near = {}
for sign, label in [(-1, "before"), (1, "after")]:
    g = np.where(gap * sign > 1e-8, hours, np.inf)
    ix = np.lexsort((g, a))
    aa = a[ix]
    first = np.r_[True, aa[1:] != aa[:-1]]
    best = ix[first]
    aa = a[best]
    h = np.full(N, np.nan)
    peer = np.full(N, np.nan)
    h[aa] = np.where(np.isfinite(g[best]), g[best], np.nan)
    peer[aa] = np.where(np.isfinite(g[best]), p[b[best]], np.nan)
    put("nearest_" + label + "_hours", np.log1p(h))
    put("nearest_" + label + "_delta", p - peer)
    put("nearest_" + label + "_ratio", p / (peer + 0.001))
    near[label] = (h, peer)
h0, p0 = near["before"]
h1, p1 = near["after"]
interpolated = (p0 * h1 + p1 * h0) / (h0 + h1)
put("time_interpolation_delta", p - interpolated)
put("time_neighbor_trend", (p1 - p0) / (h0 + h1 + 0.1))
put("time_neighbor_gap", np.log1p(h0 + h1))
# Нормировка полезных новых величин внутри выдачи.
x = pd.DataFrame(extra)
for name in list(x):
    if name.endswith(("_delta", "_ratio", "_percentile")):
        by = x[name].groupby(r.search_id, sort=False)
        x[name + "_qrank"] = by.rank(pct=True).astype("float32")
x.iloc[:nt].loc[active].reset_index(drop=True).to_pickle(ROOT / "local_train.pkl")
x.iloc[nt:].reset_index(drop=True).to_pickle(ROOT / "local_test.pkl")
print("Saved local context", x.shape, flush=True)

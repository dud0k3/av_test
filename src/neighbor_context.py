"""Сравниваю кандидата с похожими объявлениями в той же выдаче."""

import gc, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from raw import rows, save, ROOT

r, active, nt = rows()
N = len(r)
title_codes, titles = pd.factorize(r.title.fillna(""))
qcodes, queries = pd.factorize(r["query"].fillna(""))


def words(text):
    return [
        w[:5] if not any(c.isdigit() for c in w) else w
        for w in re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е"))
        if w != "скрыто"
    ]


vec = TfidfVectorizer(
    tokenizer=words, token_pattern=None, max_features=100000, min_df=2, dtype=np.float32
)
tv = vec.fit_transform(titles)
qv = vec.transform(queries)
hashvec = HashingVectorizer(
    analyzer="char_wb", ngram_range=(3, 3), n_features=2**15, alternate_sign=False, dtype=np.float32
)
cv = hashvec.transform(titles)
print("Title vectors", tv.shape, "queries", len(queries), flush=True)
s, _ = pd.factorize(r.search_id)
sizes = np.bincount(s)
starts = np.r_[0, np.cumsum(sizes)[:-1]]
p = r.pctr.to_numpy()
lp = np.log1p(r.price.clip(lower=0).to_numpy())
age = np.log1p(r.item_age_days.clip(lower=0).to_numpy())
seen = r.user_item_views_7d.fillna(0).to_numpy()
names = [
    "title_nn_similarity",
    "title_nn_mean_similarity",
    "title_nn_count",
    "title_nn_pctr_delta",
    "title_nn_pctr_ratio",
    "title_nn_pctr_z",
    "title_nn_price_delta",
    "title_nn_age_delta",
    "title_nn_seen_similarity",
    "title_nn_seen_mass",
    "title_nn_twin_pctr_delta",
    "title_nn_twin_count",
    "query_tfidf_similarity",
    "title_nn_best_pctr_delta",
    "title_nn_best_price_delta",
]
x = np.full((N, len(names)), np.nan, np.float32)
for k, (st, size) in enumerate(zip(starts, sizes)):
    ix = np.arange(st, st + size)
    tc = title_codes[ix]
    vv = tv[tc]
    cc = cv[tc]
    sim = 0.65 * (vv @ vv.T).toarray() + 0.35 * (cc @ cc.T).toarray()
    np.fill_diagonal(sim, 0)
    best = sim.argmax(axis=1)
    maximum = sim[np.arange(size), best]
    top = np.argsort(sim, axis=1)[:, -min(5, size) :]
    mask = np.zeros_like(sim)
    np.put_along_axis(mask, top, 1, axis=1)
    weight = sim**4 * mask
    den = weight.sum(axis=1)
    mean = weight @ p[ix] / np.maximum(den, 1e-10)
    spread = np.sqrt(np.maximum(weight @ (p[ix] ** 2) / np.maximum(den, 1e-10) - mean**2, 0))
    valid = den > 0.0001
    x[ix, 0] = maximum
    x[ix, 1] = sim.mean(axis=1)
    x[ix, 2] = (sim > 0.35).sum(axis=1)
    x[ix, 3] = np.where(valid, p[ix] - mean, np.nan)
    x[ix, 4] = np.where(valid, p[ix] / (mean + 0.001), np.nan)
    x[ix, 5] = np.where(valid, (p[ix] - mean) / (spread + 0.002), np.nan)
    x[ix, 6] = np.where(valid, lp[ix] - weight @ lp[ix] / np.maximum(den, 1e-10), np.nan)
    x[ix, 7] = np.where(valid, age[ix] - weight @ age[ix] / np.maximum(den, 1e-10), np.nan)
    viewed = seen[ix] > 0
    if viewed.any():
        x[ix, 8] = sim[:, viewed].max(axis=1)
        x[ix, 9] = (sim[:, viewed] ** 2).sum(axis=1)
    priceweight = weight * np.exp(-np.abs(lp[ix, None] - lp[ix][None, :]) / 0.3)
    dd = priceweight.sum(axis=1)
    ref = priceweight @ p[ix] / np.maximum(dd, 1e-10)
    x[ix, 10] = np.where(dd > 0.0001, p[ix] - ref, np.nan)
    x[ix, 11] = dd
    x[ix, 12] = (vv @ qv[qcodes[st]].T).toarray().ravel()
    x[ix, 13] = np.where(maximum > 0.1, p[ix] - p[ix[best]], np.nan)
    x[ix, 14] = np.where(maximum > 0.1, lp[ix] - lp[ix[best]], np.nan)
    if k % 20000 == 0:
        print("Queries", k, "/", len(sizes), flush=True)
extra = pd.DataFrame(x, columns=names)
for name in [
    "title_nn_pctr_delta",
    "title_nn_twin_pctr_delta",
    "query_tfidf_similarity",
    "title_nn_seen_similarity",
]:
    by = extra[name].groupby(r.search_id, sort=False)
    extra[name + "_qrank"] = by.rank(pct=True).astype("float32")
    extra[name + "_qdiff"] = (extra[name] - by.transform("median")).astype("float32")
save(extra, "neighbor", active, nt)
print("Saved neighbor context", extra.shape, flush=True)

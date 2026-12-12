"""Сравнение выдач по общим объявлениям."""

import os
from pathlib import Path
import gc
import numpy as np
import pandas as pd
from scipy import sparse
from common import ROOT

f = pd.read_pickle(ROOT / "full.pkl")
active = f.groupby("search_id", sort=False).target.transform("max").gt(0).to_numpy()
cols = ["search_id", "item_id", "day", "pctr", "item_age_days"]
ntrain = len(f)
t = pd.read_csv(
    str(Path(os.environ["AVITO_DATA"]) / "test.csv.gz"), usecols=cols, engine="pyarrow"
).sort_values(["search_id", "item_id"], ignore_index=True)
rows = pd.concat([f[cols], t], ignore_index=True)
del f, t
gc.collect()
search, search_ids = pd.factorize(rows.search_id, sort=False)
item, _ = pd.factorize(rows.item_id, sort=False)
counts = np.bincount(item)
eligible = (counts[item] > 1) & (counts[item] <= 64)
selected = np.flatnonzero(eligible)
small_item, _ = pd.factorize(item[selected], sort=False)
size = np.bincount(search)
nsearch = len(search_ids)
prob = rows.pctr.to_numpy().clip(1e-4, 0.9999)
logit = np.log(prob / (1 - prob))
day = rows.day.to_numpy()
age = rows.item_age_days.to_numpy()
shape = (nsearch, int(small_item.max()) + 1)
a = sparse.csr_matrix(
    (np.ones(len(selected), np.float32), (search[selected], small_item)), shape=shape
)
d = sparse.csr_matrix(
    (logit[selected].astype("float32"), (search[selected], small_item)), shape=shape
)
c = (a @ a.T).tocoo()
keep = (c.row != c.col) & (c.data >= 2)
keys = c.row[keep].astype("int64") * nsearch + c.col[keep]
values = c.data[keep]
order = np.argsort(keys)
keys = keys[order]
values = values[order]
print("Overlapping search pairs", len(keys), flush=True)
shift = (d @ a.T - a @ d.T).tocoo()
shift_keys = shift.row.astype("int64") * nsearch + shift.col
order = np.argsort(shift_keys)
shift_keys = shift_keys[order]
shift_values = shift.data[order]
del a, d, c, shift
gc.collect()
group_order = np.argsort(small_item, kind="stable")
ordered = selected[group_order]
cnt = np.bincount(small_item)
starts = np.r_[0, np.cumsum(cnt)[:-1]]
lengths = cnt[small_item[group_order]]
left = np.repeat(ordered, lengths)
pair_starts = np.r_[0, np.cumsum(lengths)[:-1]]
offset = np.arange(len(left)) - np.repeat(pair_starts, lengths)
right = ordered[np.repeat(starts[small_item[group_order]], lengths) + offset]
different = search[left] != search[right]
left, right = left[different], right[different]
pair_keys = search[left].astype("int64") * nsearch + search[right]
where = np.searchsorted(keys, pair_keys)
valid = where < len(keys)
valid[valid] = keys[where[valid]] == pair_keys[valid]
left, right, where = left[valid], right[valid], where[valid]
pair_keys = pair_keys[valid]
common = values[where]
where = np.searchsorted(shift_keys, pair_keys)
has = where < len(shift_keys)
has[has] = shift_keys[where[has]] == pair_keys[has]
total_diff = np.zeros(len(left), np.float32)
total_diff[has] = shift_values[where[has]]

# Сдвиг поисков оценивается по остальным общим объявлениям, без текущего.
focal = logit[left] - logit[right]
correction = focal - (total_diff - focal) / (common - 1)
overlap = (common - 1) / np.maximum(size[search[left]] + size[search[right]] - common - 1, 1)
hours = np.abs(age[left] - age[right]) * 24
same_day = day[left] == day[right]
quality = overlap + 0.05 * same_day + 0.01 / (1 + hours / 12)
weight = np.square(overlap + 0.01) / (1 + hours / 48)
result = np.full((len(rows), 9), np.nan, np.float32)


def best(mask, delta_col, share_col):
    take = np.flatnonzero(mask)
    order = np.lexsort((-quality[take], left[take]))
    take = take[order]
    first = np.r_[True, left[take][1:] != left[take][:-1]]
    take = take[first]
    result[left[take], delta_col] = correction[take]
    result[left[take], share_col] = overlap[take]


best(np.ones(len(left), bool), 0, 1)
best(same_day, 2, 3)
total = np.bincount(left, weights=weight, minlength=len(rows))
summed = np.bincount(left, weights=weight * correction, minlength=len(rows))
ok = total > 0
result[ok, 4] = summed[ok] / total[ok]
result[:, 5] = np.bincount(left, minlength=len(rows))
current = prob
for delta_col, out_col in [(0, 6), (2, 7), (4, 8)]:
    reference = 1 / (1 + np.exp(np.clip(-(logit - result[:, delta_col]), -40, 40)))
    result[:, out_col] = current - reference
names = [
    "overlap_delta",
    "overlap_share",
    "overlap_same_day_delta",
    "overlap_same_day_share",
    "overlap_weighted_delta",
    "overlap_peer_count",
    "overlap_prob_delta",
    "overlap_same_day_prob_delta",
    "overlap_weighted_prob_delta",
]
extra = pd.DataFrame(result, columns=names)
extra.iloc[:ntrain].loc[active].reset_index(drop=True).to_pickle(ROOT / "overlap_train.pkl")
extra.iloc[ntrain:].reset_index(drop=True).to_pickle(ROOT / "overlap_test.pkl")
print("Saved overlap context", extra.shape, "coverage", float(ok.mean()), flush=True)

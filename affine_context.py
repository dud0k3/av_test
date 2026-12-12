"""Сравниваю pctr в пересекающихся выдачах с поправкой на сдвиг и масштаб."""

import gc
import numpy as np, pandas as pd
from scipy import sparse
from raw import rows, save

r, active, nt = rows()
N = len(r)
s, _ = pd.factorize(r.search_id)
item, _ = pd.factorize(r.item_id)
counts = np.bincount(item)
ns = int(s.max() + 1)
selected = np.flatnonzero((counts[item] > 1) & (counts[item] <= 128))
ids, _ = pd.factorize(item[selected])
p = r.pctr.to_numpy()
nsizes = np.bincount(s)
a = sparse.csr_matrix(
    (np.ones(len(selected), np.float64), (s[selected], ids)), shape=(ns, int(ids.max() + 1))
)
# Координаты в CSR отсортированы по столбцам, значения задаю через COO.
b = sparse.csr_matrix((p[selected], (s[selected], ids)), shape=a.shape)
b2 = b.copy()
b2.data **= 2
c = (a @ a.T).tocoo()
keep = (c.row != c.col) & (c.data >= 2)
sr = c.row[keep]
sc = c.col[keep]
common = c.data[keep]
key = sr.astype("int64") * ns + sc
ix = np.argsort(key)
key = key[ix]
sr = sr[ix]
sc = sc[ix]
common = common[ix]


def values(matrix):
    return np.asarray(matrix.tocsr()[sr, sc]).ravel()


print("Overlapping queries", len(key), flush=True)
s1 = values(b @ a.T)
s2 = values(a @ b.T)
s11 = values(b2 @ a.T)
s22 = values(a @ b2.T)
s12 = values(b @ b.T)
del a, b, b2, c
gc.collect()
order = np.argsort(ids, kind="stable")
ordered = selected[order]
cnt = np.bincount(ids)
st = np.r_[0, np.cumsum(cnt)[:-1]]
length = cnt[ids[order]]
left = np.repeat(ordered, length)
base = np.r_[0, np.cumsum(length)[:-1]]
offset = np.arange(len(left)) - np.repeat(base, length)
right = ordered[np.repeat(st[ids[order]], length) + offset]
keep = left != right
left, right = left[keep], right[keep]
k = s[left].astype("int64") * ns + s[right]
where = np.searchsorted(key, k)
ok = where < len(key)
ok[ok] = key[where[ok]] == k[ok]
left, right, where = left[ok], right[ok], where[ok]
n = common[where] - 1
px, py = p[left], p[right]
mx = (s1[where] - px) / n
my = (s2[where] - py) / n
vx = np.maximum((s11[where] - px * px) / n - mx * mx, 0)
vy = np.maximum((s22[where] - py * py) / n - my * my, 0)
cov = (s12[where] - px * py) / n - mx * my
slope = (cov + 0.0001) / (vy + 0.0001)
slope = slope.clip(0.1, 10)
resid = px - mx - slope * (py - my)
shift = px - py - (mx - my)
rho = cov / np.sqrt((vx + 1e-9) * (vy + 1e-9))
scatter = np.sqrt(np.maximum(vx - 2 * slope * cov + slope * slope * vy, 0))
overlap = n / np.maximum(nsizes[s[left]] + nsizes[s[right]] - common[where] - 1, 1)
hours = np.abs(r.item_age_days.to_numpy()[left] - r.item_age_days.to_numpy()[right]) * 24
same = r["query"].to_numpy()[left] == r["query"].to_numpy()[right]
day = r.day.to_numpy()
same_day = day[left] == day[right]
quality = overlap + 0.1 * same + 0.05 * same_day + 0.03 / (1 + hours / 6) + 0.02 * rho
extra = {}


def put(name, v):
    extra[name] = v.astype("float32")


for tag, mask in [
    ("affine", np.ones(len(left), bool)),
    ("affine_near", hours <= 6),
    ("affine_samequery", same),
]:
    take = np.flatnonzero(mask)
    o = np.lexsort((-quality[take], left[take]))
    take = take[o]
    first = np.r_[True, left[take][1:] != left[take][:-1]]
    take = take[first]
    for name, v in [
        ("delta", resid),
        ("shift_delta", shift),
        ("slope", slope),
        ("correlation", rho),
        ("scatter", scatter),
        ("share", overlap),
        ("support", n),
    ]:
        out = np.full(N, np.nan)
        out[left[take]] = v[take]
        put(tag + "_" + name, out)
    weights = (overlap + 0.01) ** 2 / (1 + hours / 12) * (1 + 0.5 * same) * mask
    den = np.bincount(left, weights=weights, minlength=N)
    for name, v in [
        ("weighted_delta", resid),
        ("weighted_abs_delta", np.abs(resid)),
        ("weighted_shift", shift),
    ]:
        mean = np.bincount(left, weights=weights * v, minlength=N) / np.maximum(den, 1e-9)
        put(tag + "_" + name, np.where(den > 0, mean, np.nan))
    put(tag + "_count", np.bincount(left[mask], minlength=N))
x = pd.DataFrame(extra)
for name in list(x):
    if "delta" in name or name.endswith("weighted_shift"):
        x[name + "_qrank"] = (
            x[name].groupby(r.search_id, sort=False).rank(pct=True).astype("float32")
        )
save(x, "affine", active, nt)
print("Saved affine context", x.shape, flush=True)

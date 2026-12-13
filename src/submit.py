"""Blend within-search scores and apply the repeated-impression correction."""

import sys
from pathlib import Path

import numpy as np
import polars as pl

data, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
b = pl.read_parquet("teststr.parquet", columns=["search_id", "item_id"])
sample = pl.read_csv(data / "sample_submission.csv", columns=b.columns)
assert sample.equals(b), "Unexpected order of test rows"
g = b["search_id"].rle_id().to_numpy()
size = np.bincount(g)


def scale(z):
    z = z - (np.bincount(g, weights=z) / size)[g]
    return z / z.std()


def ensemble(*tags):
    return np.mean([scale(np.load("t" + tag + ".npy")) for tag in tags], axis=0)


first = ensemble("2soft160_42", "2cross_entropy210_42", "2nn11_131")
has = (
    pl.read_parquet("testpairs.parquet", columns=["nextdp"])["nextdp"]
    .is_not_null()
    .to_numpy()
)
mask = np.repeat(np.maximum.reduceat(has, np.r_[0, np.cumsum(size)[:-1]]), size)
second = ensemble("v7soft210_42", "v7cross_entropy210_42", "v7net9_123", "v7net9_567")
second = np.where(mask, second, 0.75 * first + 0.25 * second)
third = 0.75 * second + 0.25 * ensemble(
    "v9soft210_42", "v9cross_entropy150_42", "v9net9_102", "v9net9_241", "v9ds6_13"
)
fourth = 0.5 * third + 0.5 * ensemble(
    "origv10soft210_42", "origv11soft210_42", "origv11net9_102", "origv11net9_241"
)


def adjustment(prefix):
    return np.load(prefix + "model.npy") - np.load(prefix + "base.npy")


scores = fourth.copy()
scores[has] += 1.5 * adjustment("tboostfocused") - 0.25 * adjustment("taux")
scores = scale(scores)
assert np.isfinite(scores).all()
b.with_columns(score=pl.Series(scores)).write_csv(out / "submission.csv")
print(len(b), "rows,", len(size), "searches")

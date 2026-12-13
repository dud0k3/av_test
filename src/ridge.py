import gc

import numpy as np
import polars as pl
from polars import col as c
from scipy import sparse


def load(name):
    d = pl.read_parquet(
        name + ".parquet",
        columns=[
            "search_id",
            "item_id",
            "category",
            "title",
            "price",
            "pctr",
            "item_age_days",
        ],
    )
    return d.select(
        c("item_id").hash().alias("id"),
        c("category").cast(pl.Int16).alias("cat"),
        c("title")
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all("ё", "е")
        .alias("t"),
        c("price").clip(1).log().cast(pl.Float32).alias("lp"),
        (c("pctr") + 0.002).log().cast(pl.Float32).alias("p"),
        ((c("pctr") + 0.002) / (c("pctr").mean().over("search_id") + 0.002))
        .log()
        .cast(pl.Float32)
        .alias("rel"),
        c("item_age_days").log1p().cast(pl.Float32).alias("age"),
    )


base = (
    pl.concat([load("train"), load("test")])
    .group_by("id")
    .agg(c("cat", "t", "lp", "age").first(), c("p", "rel").mean())
    .sort("id")
)
print(base.shape)
Y = base.select(
    [(c(k) - c(k).mean().over("cat")).alias(k) for k in ["lp", "p", "rel", "age"]]
).to_numpy(order="c")


def matrix(d):
    toks = c("t").str.extract_all("[а-яa-z]{2,}|[0-9]+")
    words = (
        d.with_row_index("idx")
        .select("idx", "cat", toks.alias("word"))
        .explode("word")
        .with_columns(c("word").fill_null(""))
    )
    inds = words["idx"].to_numpy()

    def hashed(x):
        return (words.select(x.hash().alias("id"))["id"].to_numpy() % 524288).astype(
            np.int32
        )

    cols = [
        hashed(c("word")),
        hashed(pl.struct("cat", c("word").str.slice(0, 4))),
        hashed(pl.struct("word", c("word").shift(1).over("idx").alias("prev"))),
    ]
    X = sparse.csr_matrix(
        (np.ones(3 * len(inds), np.float32), (np.tile(inds, 3), np.concatenate(cols))),
        shape=(len(d), 524288),
    )
    X.data.fill(1)
    return X


X = sparse.vstack([matrix(d) for d in base.iter_slices(250000)], format="csr")
print(X.shape, X.nnz)
gc.collect()
# simultaneous preconditioned regression for the four outcomes
P = np.empty_like(Y)
for k in range(2):
    sl = slice(k, None, 2)
    tr = slice(1 - k, None, 2)
    A = X[tr]
    B = A.T.tocsr()
    reg = 30
    inv = (1 / (np.diff(B.indptr).astype("f") + reg))[:, None]
    r = B @ Y[tr]
    v = inv * r
    u = v.copy()
    coef = np.zeros_like(v)
    for it in range(13):
        z = B @ (A @ u) + reg * u
        rho = (r * v).sum(0)
        alpha = rho / ((u * z).sum(0) + 1e-10)
        coef += u * alpha
        r -= z * alpha
        v = inv * r
        u = v + u * ((r * v).sum(0) / (rho + 1e-10))
    P[sl] = X[sl] @ coef
    print(k, P[sl].std(0))
    del A, B
del X
f = (
    base.select("id")
    .hstack(pl.DataFrame(P, schema=["rlp", "rp", "rrel", "rage"], orient="row"))
    .hstack(pl.DataFrame(Y - P, schema=["dlp", "dpred", "drel", "dage"], orient="row"))
)
for name in ["train", "test"]:
    b = pl.read_parquet(name + "str.parquet", columns=["item_id"]).select(
        c("item_id").hash().alias("id")
    )
    b = b.join(f, on="id", how="left", maintain_order="left").drop("id")
    b.write_parquet(name + "ridge.parquet")
    print(name, b.shape)

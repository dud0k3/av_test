import polars as pl
from polars import col as c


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
        c("pctr").cast(pl.Float32).alias("p"),
        (c("pctr") / (c("pctr").mean().over("search_id") + 0.002))
        .cast(pl.Float32)
        .alias("rel"),
        c("item_age_days").log1p().cast(pl.Float32).alias("age"),
    )


base = (
    pl.concat([load("train"), load("test")])
    .group_by("id")
    .agg(c("cat", "t", "lp", "age").first(), c("p", "rel").mean())
)
base = base.with_row_index("idx")
print(base.shape)
tokens = c("t").str.extract_all("[а-яa-z]{2,}|[0-9]+").list.unique()
ds = []
for i in range((len(base) + 499999) // 500000):
    t = (
        base.slice(i * 500000, 500000)
        .select("idx", tokens.alias("word"))
        .explode("word")
        .with_columns(c("word").str.slice(0, 6).hash().cast(pl.UInt64))
    )
    ds.append(t)
m = pl.concat(ds)
del ds
print(m.shape)
cat = base["cat"].gather(m["idx"])
m = m.with_columns(pl.struct(c("word"), cat.alias("cat")).hash().alias("key")).drop(
    "word"
)
print(m.shape)
m = m.with_columns(freq=pl.len().over("key"))
feats = []
for k in ["lp", "p", "age", "rel"]:
    v = base[k].gather(m["idx"])
    x = (
        m.with_columns(v)
        .with_columns(loo=(c(k).sum().over("key") - c(k)) / (c("freq") - 1).clip(1))
        .filter(c("freq") >= 6)
    )
    a = x.group_by("idx").agg(
        c("loo").mean().alias("m" + k),
        c("loo").min().alias("min" + k),
        c("loo").max().alias("max" + k),
        c("loo").sort_by("freq").first().alias("rare" + k),
        ((c("loo") / c("freq").log()).sum() / (1 / c("freq").log()).sum()).alias(
            "wt" + k
        ),
    )
    print(k, a.shape)
    feats.append(a)
    del x
f = m.group_by("idx").agg(
    c("freq").min().alias("rare"),
    c("freq").max().alias("pop"),
    c("freq").log().mean().alias("freqm"),
)
del m
for a in feats:
    f = f.join(a, on="idx", how="left")
f = f.join(base.select("idx", "id"), on="idx").drop("idx")
for name in ["train", "test"]:
    b = pl.read_parquet(name + "str.parquet", columns=["item_id"]).select(
        c("item_id").hash().alias("id")
    )
    b = (
        b.join(f, on="id", how="left", maintain_order="left")
        .drop("id")
        .cast(pl.Float32)
    )
    b.write_parquet(name + "market.parquet")
    print(name, b.shape)

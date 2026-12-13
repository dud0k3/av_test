import polars as pl
from polars import col as c

for name in ["train", "test"]:
    d = pl.read_parquet(name + ".parquet")
    if name == "test":
        d = d.with_columns(target=pl.lit(-1))
    d = d.with_columns(active=c("target").abs().max().over("search_id")).with_row_index(
        "idx"
    )
    keys = [
        "day",
        "user_known",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
        "category",
        "item_id",
    ]
    x = d.select(
        "idx",
        c("search_id").rle_id().alias("s"),
        pl.struct(keys).hash().alias("key"),
        c("item_age_days").alias("age"),
        c("pctr").alias("p"),
        c("query").fill_null("").str.to_lowercase().hash().alias("q"),
        c("user_logcat_hours_since_view").alias("h"),
        c("price").alias("pr"),
    )
    x = x.filter(pl.len().over("key") > 1)
    z = (
        x.join(x, on="key", suffix="2")
        .filter(c("idx") != c("idx2"))
        .with_columns(
            dt=pl.coalesce((c("h2") - c("h")) * 3600, (c("age2") - c("age")) * 86400),
            dp=c("p") - c("p2"),
            logdiff=((c("p") + 0.0005) / (c("p2") + 0.0005)).log(),
            sameq=(c("q") == c("q2")).cast(pl.Int8),
            ds=((c("age2") - c("age")) * 86400 - (c("h2") - c("h")) * 3600).abs(),
        )
    )
    z = z.filter((c("ds").fill_null(0) < 20) & (c("dt").abs() < 18000))
    print(name, len(z))
    pair = ["s", "s2"]
    z = z.with_columns(
        matches=pl.len().over(pair),
        rmed=c("logdiff").median().over(pair),
        amed=c("logdiff").abs().median().over(pair),
        pmed=c("dp").median().over(pair),
        rmax=c("logdiff").max().over(pair),
        rmin=c("logdiff").min().over(pair),
        rstd=c("logdiff").std().over(pair),
        rank=c("logdiff").rank(descending=True).over(pair),
    )
    z = z.with_columns(
        res=c("logdiff") - c("rmed"),
        norm=(c("logdiff") - c("rmed")) / (0.001 + c("amed")),
        dres=c("dp") - c("pmed"),
        zval=(c("logdiff") - c("rmed")) / (c("rstd") + 0.0001),
        mx=c("logdiff") - c("rmax"),
        mn=c("logdiff") - c("rmin"),
        abstime=c("dt").abs(),
    )
    out = d.filter(c("active") > 0).select("idx")
    for prefix, condition in [("next", c("dt") >= 0), ("prev", c("dt") < 0)]:
        subset = z.filter(condition).sort("abstime")
        fields = "abstime p2 dp logdiff sameq matches rmed amed rstd rank res norm dres zval mx mn".split()
        agg = subset.group_by("idx").agg(
            [c(k).first().alias(prefix + k) for k in fields]
            + [
                c(k).max().alias(prefix + "max" + k)
                for k in ["dp", "logdiff", "res", "norm", "matches", "zval"]
            ]
            + [
                c(k).min().alias(prefix + "min" + k)
                for k in ["dp", "logdiff", "res", "norm"]
            ]
            + [pl.len().alias(prefix + "count")]
        )
        out = out.join(agg, on="idx", how="left", maintain_order="left")
    out = out.drop("idx").cast(pl.Float32)
    out.write_parquet(name + "pairs.parquet")
    print(out.shape)

import polars as pl
from polars import col as c

for name in ["train", "test"]:
    d = pl.read_parquet(name + ".parquet")
    if name == "test":
        d = d.with_columns(target=pl.lit(-1))
    d = d.with_columns(
        c("query", "title").fill_null("").str.to_lowercase(),
        active=c("target").abs().max().over("search_id"),
        logp=c("price").clip(1).log(),
    )
    d = d.with_columns(
        key=pl.struct(
            "day",
            "query",
            "user_views_7d",
            "user_logcat_views_7d",
            "user_logcat_median_view_price_7d",
            "user_known",
        ).hash(),
        uid=pl.struct(
            "day",
            "user_views_7d",
            "user_logcat_views_7d",
            "user_logcat_median_view_price_7d",
            "category",
        ).hash(),
    )
    d = d.with_columns(
        ses=pl.len().over("key"),
        reps=pl.len().over(["key", "item_id"]),
        ureps=pl.len().over(["uid", "item_id"]),
        qreps=pl.len().over(["query", "item_id"]),
        n=pl.len().over("search_id"),
    )
    print(
        name,
        d.filter(c("active") > 0)
        .group_by("reps")
        .agg(pl.len(), c("target").mean(), c("pctr").mean())
        .sort("reps")
        .head(10)
        .rows(),
    )
    d = d.with_columns(
        qmed=c("logp").median().over("key"),
        qdev=c("logp").std().over("key"),
        qp=c("pctr").mean().over("key"),
        qage=c("item_age_days").median().over("key"),
        qpricepct=c("logp").rank().over("key") / c("ses"),
    )
    d = d.with_columns(
        repage=c("item_age_days") - c("item_age_days").min().over(["uid", "item_id"]),
        repmax=c("item_age_days").max().over(["uid", "item_id"]) - c("item_age_days"),
        repctr=c("pctr") - c("pctr").mean().over(["uid", "item_id"]),
        repstd=c("pctr").std().over(["uid", "item_id"]),
    )
    d = d.filter(c("active") > 0)
    d = d.with_columns(
        qrel=c("logp") - c("qmed"),
        qdist=(c("logp") - c("qmed")).abs(),
        qpr=c("pctr") - c("qp"),
        qaz=(c("item_age_days") + 1).log() - (c("qage") + 1).log(),
        pages=c("ses") / c("n"),
    )
    d.select(
        c(
            "pages",
            "reps",
            "ureps",
            "qreps",
            "qdev",
            "qpricepct",
            "qrel",
            "qdist",
            "qpr",
            "qaz",
            "repage",
            "repmax",
            "repctr",
            "repstd",
        ).cast(pl.Float32)
    ).write_parquet(name + "rep.parquet")

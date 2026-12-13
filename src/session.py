import polars as pl
from polars import col as c


def getraw(name):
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
    ]
    key = (
        pl.when((c("user_views_7d") >= 10) & (c("user_logcat_views_7d") > 0))
        .then(pl.struct(keys).hash())
        .otherwise(pl.struct(keys + ["query"]).hash())
    )
    x = d.select(
        "idx",
        "active",
        "target",
        c("search_id").rle_id().alias("s"),
        key.alias("uid"),
        c("item_id").hash().alias("iid"),
        c("item_age_days").alias("age"),
        c("pctr").alias("p"),
        c("query").fill_null("").str.to_lowercase().alias("q"),
        c("title").fill_null("").str.to_lowercase().alias("t"),
        c("user_logcat_hours_since_view").alias("h"),
        c("price").clip(1).log().alias("lp"),
        c("location_id").alias("loc"),
    )
    return x

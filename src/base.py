import polars as p
from polars import col as c

for name in ["train", "test"]:
    d = p.read_parquet(name + ".parquet")
    s = "search_id"
    if name == "test":
        d = d.with_columns(target=p.lit(-1))
    d = d.with_columns(
        c("query", "title").fill_null("").str.to_lowercase(),
        n=p.len().over(s),
        active=c("target").abs().max().over(s),
        lp=c("price").clip(1).log(),
        la=c("item_age_days").clip(0).log1p(),
        hist=c("price_vs_user_logcat_median_7d").abs(),
    )
    for field in ["item_id", "title"]:
        d = d.with_columns(
            p.len().over(field).alias(field + "freq"),
            p.len().over([field, "day"]).alias(field + "today"),
            c("pctr").mean().over(field).alias(field + "p"),
        )
    d = d.filter(c("active") > 0)
    d.select(s, "item_id", "query", "title").write_parquet(name + "str.parquet")
    d = d.with_columns(
        tlen=c("title").str.len_chars(),
        qlen=c("query").str.len_chars(),
        digits=c("title").str.count_matches(r"\d"),
        pround=c("price") % 100,
        pround2=c("price") % 1000,
        td=p.len().over([s, "title"]),
        pd=p.len().over([s, "price"]),
        ad=p.len().over([s, c("item_age_days").round(2)]),
        uv=p.len().over([s, "user_logcat_views_7d"]),
        recent=c("user_item_hours_since_view") - c("user_logcat_hours_since_view"),
        seen=c("user_item_views_7d").sum().over(s),
        queryfreq=p.len().over("query"),
    )
    for field in [
        "pctr",
        "lp",
        "la",
        "hist",
        "tlen",
        "user_logcat_views_7d",
        "user_item_views_7d",
        "item_idfreq",
        "titlefreq",
    ]:
        x = c(field)
        r = x.rank("average").over(s)
        d = d.with_columns(
            **{
                field + "r": r / c("n"),
                field + "center": x - x.median().over(s),
                field + "std": x.std().over(s),
                field + "z": (x - x.mean().over(s)) / (x.std().over(s) + 1e-6),
            }
        )
    d = d.with_columns(
        pr=c("pctr").rank("min", descending=True).over(s),
        pdelta=c("pctr") - c("pctr").max().over(s),
        pfrac=c("pctr") / c("pctr").mean().over(s),
        pmax=c("pctr").max().over(s),
        pm=c("pctr").mean().over(s),
        pabs=c("lpcenter").abs(),
        aprice=c("lpz").abs(),
        pricenear=c("lp") - c("lp").sort_by("pctr", descending=True).first().over(s),
        med=c("lp").median().over(s),
        agefrac=c("item_age_days") % 1,
    )
    d = d.select(
        c(s).rle_id().alias("g"),
        p.exclude(s, "item_id", "query", "title", "active").cast(p.Float32),
    )
    print(name, d.shape)
    d.write_parquet(name + "base.parquet")

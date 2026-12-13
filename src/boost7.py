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
    d = d.with_columns(
        m=c("pctr").mean().over("search_id"),
        sig=c("pctr").std().over("search_id"),
        n=pl.len().over("search_id"),
        r=c("pctr").rank(descending=True).over("search_id"),
    )
    x = d.select(
        "m",
        "sig",
        "r",
        "n",
        "target",
        "day",
        "active",
        "user_item_views_7d",
        "user_views_7d",
        "category",
        c("price_vs_user_logcat_median_7d").abs().alias("dist"),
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
        x.join(
            x.drop(
                "target",
                "active",
                "day",
                "user_item_views_7d",
                "user_views_7d",
                "category",
                "dist",
            ),
            on="key",
            suffix="2",
        )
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

    z = z.filter(c("dt") >= 0).sort("dt")
    z = z.with_columns(
        ld=((c("p") + 0.0001) / (1.0001 - c("p"))).log()
        - ((c("p2") + 0.0001) / (1.0001 - c("p2"))).log(),
        adj=c("logdiff") - (c("m") / c("m2")).log(),
        dr=c("r") - c("r2"),
        pfrac=c("p") / c("m"),
        pfrac2=c("p2") / c("m2"),
        cnt=pl.len().over("idx"),
        fr=c("matches") / c("n"),
    )
    z = z.with_columns(
        mad=c("res").abs().median().over(pair),
        p25=c("res").quantile(0.25).over(pair),
        p75=c("res").quantile(0.75).over(pair),
        lm=c("ld").median().over(pair),
        nup=(c("logdiff") < -0.04).sum().over(pair),
        ndown=(c("logdiff") > 0.04).sum().over(pair),
        nexttime=c("dt").min().over("s"),
        maxtime=c("dt").max().over("s"),
    )
    z = z.with_columns(
        robust=c("res") / (c("mad") + 0.001),
        logitres=c("ld") - c("lm"),
        frac=c("dt") / (1 + c("maxtime")),
        wide=c("p75") - c("p25"),
        near=(c("res") - c("p25")) / (0.001 + c("p75") - c("p25")),
        change=(c("pr") != c("pr2")).cast(pl.Int8),
        last=c("dt").max().over("idx"),
        signed=(c("p2") - c("p")) / (c("p2") + c("p") + 0.0001),
    )
    z = z.with_columns(
        meanp=c("p").mean().over(pair),
        meanp2=c("p2").mean().over(pair),
        denom=c("p").var().over(pair),
        cov=pl.cov("p", "p2").over(pair),
        small=c("ld").abs().min().over(pair),
        upp=c("res").rank().over(pair) / c("matches"),
        down=c("dp").rank().over(pair) / c("matches"),
        minjump=c("ld").min().over(pair),
        wmax=c("ld").max().over(pair),
        maxabs=c("ld").abs().max().over(pair),
        dtime=c("dt") - c("nexttime"),
        nearest=c("dt").min().over("idx"),
        pre=c("p2").shift(1).over("idx").fill_null(c("p")),
        numreps=c("idx").n_unique().over("s"),
        mp=c("p2").mean().over("idx"),
        mpmax=c("p2").max().over("idx"),
        mpmin=c("p2").min().over("idx"),
    )
    z = z.with_columns(
        slope=(c("cov") + 0.00001) / (c("denom") + 0.00001),
        relative=c("ld") / (0.002 + c("maxabs")),
        dmin=c("ld") - c("minjump"),
        ratio=c("ld") / (0.001 + c("mad")),
        anom=(c("p2") - c("pre")) / (0.001 + c("pre")),
        relcnt=c("numreps") / c("n"),
        dpnorm=(c("dp") - c("pmed")) / (0.001 + c("pmed").abs()),
        second=c("p2") - c("mp"),
        dmax=c("p") - c("mpmax"),
        gap=c("p") - c("mp"),
    )
    z = z.with_columns(err=c("p2") - c("meanp2") - c("slope") * (c("p") - c("meanp")))
    z = z.with_columns(errz=c("err") / (c("err").abs().median().over(pair) + 0.0001))
    cols = [
        k
        for k in z.columns
        if k
        not in ["idx", "key", "s", "s2", "q", "q2", "age2", "h", "h2", "idx2", "pr2"]
    ]
    aggs = [c(k).first() for k in cols] + [
        f.alias(k + post)
        for k in [
            "errz",
            "err",
            "dmin",
            "relative",
            "anom",
            "dpnorm",
            "logdiff",
            "dp",
            "norm",
            "robust",
            "res",
            "zval",
            "adj",
            "dr",
            "pfrac2",
            "sameq",
            "matches",
            "near",
            "ld",
            "logitres",
        ]
        for f, post in [
            (c(k).min(), "_min"),
            (c(k).max(), "_max"),
            (c(k).last(), "_last"),
        ]
    ]
    a = z.group_by("idx").agg(aggs).sort("idx").cast(pl.Float32)
    a.write_parquet(name + "new.parquet")
    print(name, a.shape)

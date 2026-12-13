import numpy as np
import polars as pl
from polars import col as c


def data(name, ver):
    d = pl.read_parquet(name + "base.parquet")
    if ver >= 1:
        d = d.hstack(pl.read_parquet(name + "text.parquet"))
        for k in [
            "stemratio",
            "fuzzy",
            "recall",
            "precision",
            "numhit",
            "ratio",
            "pos",
            "partial",
        ]:
            a = pl.col(k)
            d = d.with_columns(
                (a - a.mean().over("g")).alias(k + "diff"),
                (a.rank().over("g") / pl.col("n")).alias(k + "rank"),
            )
    if ver >= 2:
        d = d.hstack(pl.read_parquet(name + "extra.parquet"))
    return d


def info(d):
    g = d["g"].to_numpy()
    sizes = np.diff(np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(g)])
    y = d["target"].to_numpy()
    idx = np.repeat(np.arange(len(sizes)), sizes)
    disc = 1 / np.log2(2 + np.arange(max(sizes)))
    disc[10:] = 0
    w = disc[np.arange(len(y)) - np.repeat(np.cumsum(sizes) - sizes, sizes)]

    def dcg(score):
        return np.bincount(idx, weights=y[np.lexsort((-score, idx))] * w)

    ideal = dcg(y)
    return sizes, y, ideal[idx], lambda score: dcg(score) / ideal


def get(name, ver):
    d = data(name, 2)
    d = d.hstack(pl.read_parquet(name + "rep.parquet"))
    if ver >= 5:
        d = d.hstack(pl.read_parquet(name + "char.parquet"))
    d = d.with_columns(
        lprank=(1 + c("pr")).log(),
        lpc=(0.005 + c("pctr")).log(),
        pbonus=(c("pr") == 1).cast(pl.Float32),
        prel=(c("pctr") + 0.01) / (c("pm") + 0.01),
        phistory=c("hist").clip(0, 4),
        pclose=(c("hist") < 0.25).cast(pl.Float32),
        newage=(c("la") < 1).cast(pl.Float32),
        seenitem=(c("user_item_views_7d") > 0).cast(pl.Float32),
        userseen=c("user_item_views_7d").log1p(),
        uage=c("user_item_hours_since_view").log1p(),
        diffp=(c("pctr") - c("item_idp")),
        difft=c("pctr") - c("titlep"),
        factor=(c("pctr") + 0.01) / (c("item_idp") + 0.01),
        factorT=(c("pctr") + 0.01) / (c("titlep") + 0.01),
        ppromo=c("pctr") - c("pm"),
        pctrgap=c("pctr")
        - c("pctr").sort_by("pctr", descending=True).get(1, null_on_oob=True).over("g"),
        age1=c("la").clip(0, 3),
        histgap=c("hist") - c("hist").min().over("g"),
        histuser=(c("user_logcat_views_7d") + 1).log(),
        times1=(c("repage") * 86400).log1p(),
        times2=(c("repmax") * 86400).log1p(),
    )
    ks = "lpc phistory histuser la lp pr reps ureps times1 times2 idfsum recall fuzzy precision stemratio tlen".split()
    if ver >= 5:
        ks += " c3cos c3rare c2cos c2rare wmin".split()
    d = d.with_columns(
        [
            ((c(k) - c(k).mean().over("g")) / (c(k).std().over("g") + 0.001)).alias(
                k + "norm"
            )
            for k in ks
        ]
    )
    if ver >= 7:
        d = d.hstack(pl.read_parquet(name + "pairs.parquet"))
    if ver >= 9:
        d = d.hstack(pl.read_parquet(name + "rel.parquet"))
    return d


def market(d, name):
    x = pl.read_parquet(name + "market.parquet")
    d = d.hstack(x)
    ks = "mlp wtlp minlp maxlp rarelp mp wtp minp maxp mrel wtrel mage".split()
    fields = {}
    for k in ks:
        raw = (
            "lp"
            if k.endswith("lp")
            else "pctr"
            if k.endswith("p")
            else "la"
            if k.endswith("age")
            else "prel"
        )
        fields["gap" + k] = c(raw) - c(k)
        fields["ratio" + k] = (c(raw) + 0.01) / (c(k) + 0.01)
    d = d.with_columns(**fields)
    norm = (
        ks
        + ["gap" + k for k in ks]
        + ["ratiowtp", "ratiomp", "ratiomrel", "freqm", "rare"]
    )
    d = d.with_columns(
        [
            ((c(k) - c(k).mean().over("g")) / (c(k).std().over("g") + 0.001)).alias(
                k + "Z"
            )
            for k in norm
        ]
    )
    return d


def enrich(d, name):
    x = pl.read_parquet(name + "ridge.parquet")
    d = d.hstack(x)
    d = d.with_columns(
        res_p=c("lpc") - c("rp"),
        res_r=c("prel").log() - c("rrel"),
        res_lp=c("lp") - c("rlp"),
        estimate=c("rlp")
        - c("price_vs_user_logcat_median_7d").fill_null(0)
        + c("lpcenter"),
    )
    d = d.with_columns(
        [
            ((c(k) - c(k).mean().over("g")) / (c(k).std().over("g") + 0.001)).alias(
                k + "Z"
            )
            for k in x.columns + ["res_p", "res_r", "res_lp", "estimate"]
        ]
    )
    return d


def features(name, ver):
    if ver == 2:
        return data(name, 2)
    d = get(name, min(ver, 9))
    if ver >= 10:
        d = market(d, name)
    if ver >= 11:
        d = enrich(d, name)
    return d

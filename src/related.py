from collections import defaultdict

import numpy as np
import polars as pl
from polars import col as c

from session import getraw
from words import fuzz, parse


def sim(a, b):
    u = a[3]
    v = b[3]
    m = len(u & v)
    return [
        m / max(1, len(u)),
        m / max(1, len(v)),
        fuzz.ratio(a[5], b[5]) * 0.01,
        len(a[4] & b[4]),
    ]


def build(name):
    x = getraw(name)
    x = x.with_columns(
        dup=pl.len().over(["uid", "iid"]),
        n=pl.len().over("s"),
        med=c("lp").median().over("s"),
    )
    g = x.filter(c("dup") > 1).select("uid", "iid", "s", "idx", "age", "p", "h")
    z = (
        g.join(g, on=["uid", "iid"], suffix="2")
        .filter(c("s") != c("s2"))
        .with_columns(
            dt=pl.coalesce((c("h2") - c("h")) * 3600, (c("age2") - c("age")) * 86400),
            ld=((c("p2") + 0.0005) / (c("p") + 0.0005)).log(),
        )
        .filter(c("dt").is_between(1, 10800))
    )
    z = z.with_columns(
        r=c("ld") - c("ld").median().over("s", "s2"),
        mad=c("ld").abs().median().over("s", "s2"),
        ov=pl.len().over("s", "s2"),
    )
    z = z.with_columns(
        boost=pl.when(c("ov") >= 3)
        .then(c("r") / (0.02 + c("mad")))
        .otherwise(c("ld") / 0.06)
    )
    hits = z.group_by("idx").agg(c("boost").max())
    x = x.join(hits, on="idx", how="left", maintain_order="left")
    queries = defaultdict(list)
    clicks = defaultdict(list)
    for uid, s, q, h, lp, loc in (
        x.unique(subset=["uid", "s"])
        .select("uid", "s", "q", "h", "med", "loc")
        .iter_rows()
    ):
        queries[uid].append((s, q, h, lp, loc))
    for uid, s, t, h, lp, iid, b in (
        x.filter(c("boost") > 1.3)
        .select("uid", "s", "t", "h", "lp", "iid", "boost")
        .iter_rows()
    ):
        clicks[uid].append((s, t, h, lp, iid, b))
    print(name, len(clicks), sum(map(len, clicks.values())))
    d = x.filter(c("active") > 0)
    keys = "qothers qnext qprev qdiff qtime qpdist qpsign qmdist hitcount hitprice hitmin hitsigned hitweight hitmax".split()
    for p in ["after", "before", "clicked"]:
        keys += [p + k for k in ["rec", "prec", "sim", "nums"]]
    out = np.full((len(d), len(keys)), np.nan, np.float32)
    last = None
    for i, (uid, s, q, t, h, lp, loc, iid) in enumerate(
        d.select("uid", "s", "q", "t", "h", "lp", "loc", "iid").iter_rows()
    ):
        if (uid, s) != last:
            last = (uid, s)

            def dt(v):
                return (v - h) * 3600 if h is not None and v is not None else 0

            others = [
                (dt(b), a, m, location)
                for j, a, b, m, location in queries[uid]
                if j != s and abs(dt(b)) < 7200
            ]
            alt = sorted(
                (abs(v), v, a, m) for v, a, m, location in others if a != q and v != 0
            )
            after = next((parse(a) for _, v, a, m in alt if v > 0), None)
            before = next((parse(a) for _, v, a, m in alt if v < 0), None)
            median = np.median([m for v, a, m, location in others]) if others else None
            cand = [
                (parse(a), m, k, w)
                for j, a, b, m, k, w in clicks.get(uid, [])
                if j != s and abs(dt(b)) < 7200
            ]
            const = [
                len(others),
                sum(v > 0 for v, *_ in others),
                sum(v < 0 for v, *_ in others),
                len(alt),
                alt[0][0] if alt else None,
            ]
        y = out[i]
        y[:5] = const
        if alt:
            y[5:7] = abs(lp - alt[0][-1]), lp - alt[0][-1]
        if median is not None:
            y[7] = abs(lp - median)
        if after:
            y[14:18] = sim(after, parse(t))
        if before:
            y[18:22] = sim(before, parse(t))
        if cand:
            hits2 = [(a, m, w) for a, m, k, w in cand if k != iid]
            if hits2:
                prices = [lp - m for a, m, w in hits2]
                ss = [sim(a, parse(t)) for a, m, w in hits2]
                y[8:14] = (
                    len(prices),
                    sum(map(abs, prices)) / len(prices),
                    min(map(abs, prices)),
                    sum(prices) / len(prices),
                    max(w for a, m, w in hits2),
                    max(row[2] for row in ss),
                )
                y[22:26] = np.mean(ss, 0)
    f = pl.DataFrame(out, schema=keys, orient="row").fill_nan(None).with_columns(d["s"])
    ks = keys[5:8] + keys[9:12] + keys[13:]
    f = f.with_columns(
        [
            ((c(k) - c(k).mean().over("s")) / (c(k).std().over("s") + 0.01)).alias(
                k + "Z"
            )
            for k in ks
        ]
    )
    f.drop("s").write_parquet(name + "rel.parquet")
    print(name, f.shape)


for name in ["train", "test"]:
    build(name)

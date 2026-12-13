import math
from collections import Counter

from words import np, parse, pl


def gen(q, titles, lp, p, age):
    a, b, u, v, n, h = parse(q)
    words = [parse(t)[1] for t in titles]
    sets = [set(w) for w in words]
    cnt = Counter(x for s in sets for x in s)
    f = len(titles)
    idf = {k: math.log((f + 1) / (i + 0.5)) for k, i in cnt.items()}
    qwt = {x: idf.get(x, math.log(f + 1)) for x in v}
    denom = sum(qwt.values()) + 1e-5
    out = []
    for w, s in zip(words, sets):
        hit = v & s
        weights = [qwt[x] for x in hit]
        common = sum(cnt[k] for k in s) / f
        out.append(
            [
                sum(weights) / denom,
                max(weights, default=0),
                sum(weights),
                sum(cnt[x] for x in hit) / f,
                common,
                common / max(len(s), 1),
                sum(cnt[k] for k in s - v) / f,
                len(s - v),
                sum(k in v for k in w[:2]),
                int(b[:1] == w[:1]),
                len(set(zip(w, w[1:])) & set(zip(b, b[1:]))),
                sum(1 for x in v if x[:4] in {k[:4] for k in w}),
            ]
        )
    X = np.zeros((f, len(cnt)), dtype=np.float32)
    ids = {x: i for i, x in enumerate(cnt)}
    for i, s in enumerate(sets):
        for x in s:
            X[i, ids[x]] = 1
    X /= np.maximum(1, np.linalg.norm(X, axis=1, keepdims=True))
    sim = X @ X.T
    np.fill_diagonal(sim, 0)

    def dist(x):
        return np.abs(x[:, None] - x)

    delta = dist(lp)
    da = dist(age)
    dp = dist(p)

    def avg(M, x):
        return (M @ x) / (M.sum(1) + 1e-6)

    top = p.argsort()[-5:]
    return np.column_stack(
        [
            out,
            sim.max(1),
            sim.mean(1),
            sim[:, top].mean(1),
            avg(sim, lp) - lp,
            avg(sim, p) - p,
            avg(sim**3, lp) - lp,
            (sim * np.exp(-delta)).max(1),
            delta[:, top].mean(1),
            lp - lp[top].mean(),
            (delta < 0.2).sum(1),
            (da < 0.01).sum(1),
            (da < 1).sum(1),
            (dp < 0.003).sum(1),
            p - avg(np.exp(-delta * 4), p),
            np.sort(da + np.eye(f) * 1e6)[:, 0],
        ]
    )


for name in ["train", "test"]:
    d = pl.read_parquet(name + "str.parquet", columns=["query", "title"])
    x = pl.read_parquet(
        name + "base.parquet", columns=["g", "lp", "pctr", "item_age_days"]
    )
    g, log_prices, p, a = [x[k].to_numpy() for k in x.columns]
    cuts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(g)]
    res = np.empty((len(x), 27), np.float32)
    for i, j in zip(cuts, cuts[1:]):
        res[i:j] = gen(
            d["query"][int(i)],
            d["title"][int(i) : int(j)].to_list(),
            log_prices[i:j],
            p[i:j],
            a[i:j],
        )
    z = pl.DataFrame(
        res,
        schema="idfrec idfmax idfsum commonhit common commonavg other otherlen two first bigram prefix simmax simmean simtop simlp simp simlp3 simpr topgap topprice closeprice closeage ageday closep pricep agediff".split(),
        orient="row",
    ).with_columns(x["g"])
    z = z.with_columns(
        [
            (pl.col(k) - pl.col(k).mean().over("g")).alias(k + "rel")
            for k in z.columns[:15]
        ]
    ).drop("g")
    z.write_parquet(name + "extra.parquet")
    print(name, z.shape)

from collections import Counter

from words import fuzz, lru_cache, np, parse, pl


@lru_cache(80000)
def grams(t):
    a, b, u, v, n, h = parse(t)
    r = " " + " ".join(a) + " "
    return set(zip(r, r[1:], r[2:])), set(zip(h, h[1:])), b


def calc(q, titles):
    sets = [grams(t) for t in titles]
    query = grams(q)
    cols = []
    for k in range(2):
        a = query[k]
        c = Counter(x for s in sets for x in s[k] if x in a)
        weight = {x: 1 / (1 + c[x]) for x in a}
        total = sum(weight.values()) + 0.001
        common = sum(c.values()) + 0.001
        scores = []
        for s in sets:
            b = s[k]
            hit = a & b
            scores.append(
                [
                    len(hit) / (len(a) + 0.01),
                    len(hit) / (len(b) + 0.01),
                    len(hit) / ((len(a) * len(b)) ** 0.5 + 0.01),
                    sum(weight[x] for x in hit) / total,
                    sum(c[x] for x in hit) / common,
                ]
            )
        cols.append(scores)
    w = query[2]
    arr = []
    for s in sets:
        v = s[2]
        matches = [max([fuzz.ratio(x, y) for y in v], default=0) for x in w]
        arr.append(
            [
                min(matches, default=0),
                max(matches, default=0),
                sum(m >= 75 for m in matches),
                sum(m >= 90 for m in matches),
                sum(m * m for m in matches) / (1 + len(matches)),
                sum(x.isdigit() and x not in w for x in v),
                sum(
                    x.isdigit()
                    and x not in v
                    and any(
                        y.isdigit() and abs(int(y[:9]) - int(x[:9])) <= 2 for y in v
                    )
                    for x in w
                ),
            ]
        )
    return np.column_stack(cols + [arr])


for name in ["train", "test"]:
    d = pl.read_parquet(name + "str.parquet", columns=["query", "title"])
    x = pl.read_parquet(name + "base.parquet", columns=["g"])
    g = x["g"].to_numpy()
    cuts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(g)]
    res = np.empty((len(x), 17), np.float32)
    for i, j in zip(cuts, cuts[1:]):
        res[i:j] = calc(d["query"][int(i)], d["title"][int(i) : int(j)].to_list())
    z = pl.DataFrame(
        res,
        schema="c3r c3p c3cos c3rare c3common c2r c2p c2cos c2rare c2common wmin wmax w75 w90 wavg numextra nearnum".split(),
        orient="row",
    ).with_columns(x["g"])
    z = z.with_columns(
        [
            (pl.col(k) - pl.col(k).mean().over("g")).alias(k + "rel")
            for k in z.columns[:-1]
        ]
    ).drop("g")
    z.write_parquet(name + "char.parquet")
    print(name, z.shape)

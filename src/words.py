import re
from functools import lru_cache

import numpy as np
import polars as pl
import Stemmer
from rapidfuzz import fuzz

stem = Stemmer.Stemmer("russian")
tr = str.maketrans(
    dict(
        zip(
            "абвгдежзийклмнопрстуфхцчшщъыьэюяё",
            "a b v g d e zh z i i k l m n o p r s t u f h c ch sh sh _ y _ e yu ya e".split(),
        )
    )
)


@lru_cache(140000)
def st(t):
    return stem.stemWord(t).translate(tr)


tok = re.compile("[а-яёa-z]+|[0-9]+").findall


@lru_cache(40000)
def parse(t):
    a = tok(t)
    b = [st(x) for x in a]
    return a, b, set(a), set(b), set(x for x in a if x.isdigit()), "".join(b)


def row(q, t):
    a, b, u, v, n, h = parse(q)
    A, B, U, V, N, H = parse(t)
    m = len(v & V)
    return (
        len(a),
        len(A),
        len(U),
        len(n),
        len(N),
        len(n & N),
        len(n - N),
        len(u - U),
        len(u & U),
        len(v - V),
        m,
        m / max(1, len(v)),
        m / max(1, len(V)),
        q == t,
        t.startswith(q),
        q in t,
        h in H,
        fuzz.ratio(q, t),
        fuzz.partial_ratio(q, t),
        fuzz.ratio(h, H),
        fuzz.token_sort_ratio(q, t),
        sum(x in H for x in v),
        next((i for i, x in enumerate(B) if x in v), 100),
        sum(max((fuzz.ratio(x, y) for y in V), default=0) for x in v) / max(len(v), 1),
    )


for name in ["train", "test"] if __name__ == "__main__" else []:
    d = pl.read_parquet(name + "str.parquet", columns=["query", "title"])
    x = np.empty((len(d), 24), np.float32)
    for i, (q, t) in enumerate(d.iter_rows()):
        x[i] = row(q, t)
    print(name, len(d))
    pl.DataFrame(
        x,
        schema="qn tn unique numq numt numhit nummiss missing hit smiss shit recall precision exact start inside steminside ratio partial stemratio sortsim contain pos fuzzy".split(),
        orient="row",
    ).write_parquet(name + "text.parquet")

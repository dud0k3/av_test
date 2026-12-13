"""Measure incremental evidence from repeated impressions on two populations."""

import lightgbm as lgb
import numpy as np
import polars as pl

for suffix, focused, params in [
    (
        "aux",
        False,
        dict(
            learning_rate=0.06,
            num_leaves=13,
            min_data_in_leaf=140,
            feature_fraction=0.8,
        ),
    ),
    (
        "new",
        True,
        dict(
            learning_rate=0.048,
            num_leaves=21,
            min_data_in_leaf=90,
            feature_fraction=0.76,
            seed=59,
        ),
    ),
]:
    a, b = [pl.read_parquet(part + suffix + ".parquet") for part in ["train", "test"]]
    if focused:
        a = a.filter(pl.col("active") > 0)
    fields = [k for k in a.columns if k not in ["idx", "day", "target", "active"]]
    for title, keys in [
        ("model", fields),
        (
            "base",
            "p m sig n r age user_item_views_7d user_views_7d category dist pr pfrac".split(),
        ),
    ]:
        ds = lgb.Dataset(
            a.select(keys).to_numpy(),
            label=(a["target"].to_numpy() > 0).astype(float),
            feature_name=keys,
        )
        m = lgb.train(
            dict(
                objective="binary", lambda_l2=2, num_threads=5, verbosity=-1, **params
            ),
            ds,
            220 if focused else 170,
        )
        p = m.predict(b.select(keys).to_numpy(), raw_score=True, num_threads=5)
        np.save(("tboostfocused" if focused else "taux") + title, p)

import sys

import lightgbm as l
import numpy as np

from model import features, info


def train(a, b, obj, seed, n):
    cols = [x for x in a.columns if x not in ["g", "target", "day", "queryfreq"]]
    size, y, ideal, _ = info(a)
    idx = np.repeat(np.arange(len(size)), size)
    target = y / ideal
    mass = np.bincount(idx, weights=target)[idx]

    def loss(pred, d):
        e = np.exp(pred.clip(-25, 25))
        p = e / np.bincount(idx, weights=e)[idx]
        return mass * p - target, mass * p * (1 - p) + 1e-6

    ds = l.Dataset(a.select(cols).to_numpy(), label=target, feature_name=cols)
    return l.train(
        dict(
            objective=loss if obj == "soft" else obj,
            learning_rate=0.058,
            num_leaves=18,
            min_data_in_leaf=300,
            lambda_l2=3,
            feature_fraction=0.74,
            verbosity=-1,
            num_threads=5,
            seed=seed,
        ),
        ds,
        n,
    ), b.select(cols).to_numpy()


ver = int(sys.argv[1])
a = features("train", ver)
b = features("test", ver)
for spec in sys.argv[2:]:
    tag, objective, n, seed = spec.split(",")
    model, Z = train(a, b, objective, int(seed), int(n))
    np.save(tag, model.predict(Z, num_threads=5, raw_score=True))
    del model, Z

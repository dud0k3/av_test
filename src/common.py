"""Линейный NDCG@10 и веса поисковых выдач."""

from pathlib import Path
import numpy as np
import pandas as pd

import os

ROOT = Path(os.environ["AVITO_CACHE"])


def query_parts(frame):
    groups = frame.search_id.factorize()[0]
    sizes = np.bincount(groups)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    return groups, sizes, starts


def per_query(frame, score):
    groups, sizes, starts = query_parts(frame)
    positions = np.arange(len(frame)) - np.repeat(starts, sizes)
    discount = (positions < 10) / np.log2(positions + 2)
    y = frame.target.to_numpy()

    def dcg(values):
        order = np.lexsort((frame.item_id.to_numpy(), -np.asarray(values), groups))
        return np.add.reduceat(y[order] * discount, starts)

    ideal = dcg(y)
    return np.divide(dcg(score), ideal, out=np.full(len(sizes), np.nan), where=ideal > 0)


def row_weights(frame, zero_weight=0):
    _, sizes, starts = query_parts(frame)
    y = frame.target.to_numpy()
    positives = np.add.reduceat((y > 0).astype(int), starts).clip(max=10)
    contacts = np.add.reduceat((y == 3).astype(int), starts).clip(max=10)
    discounts = np.r_[0, (1 / np.log2(np.arange(2, 12))).cumsum()]
    ideal = discounts[positives] + 2 * discounts[contacts]
    weights = np.where(ideal > 0, 1 / np.maximum(ideal, 1), zero_weight)
    return np.repeat(weights, sizes)

"""Табличные и текстовые признаки. Статистика target считается только по прошлым дням."""

import gc
import os
import hashlib
import re
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression


@lru_cache(maxsize=60000)
def tokenize(text):
    return tuple(re.findall(r"[a-zа-я]+|\d+", text.lower().replace("ё", "е")))


def text_features(query, title):
    q, t = tokenize(query), tokenize(title)
    words = set(t)
    stems = {word[:4] for word in t}
    numbers = [word for word in q if word.isdigit()]
    a, b = " ".join(q), " ".join(t)
    return (
        len(q),
        len(t),
        len(title),
        sum(w in words for w in q) / max(len(q), 1),
        sum(w[:4] in stems for w in q) / max(len(q), 1),
        sum(w in words for w in numbers) / max(len(numbers), 1),
        int(bool(a) and a in b),
        fuzz.token_set_ratio(a, b),
        fuzz.ratio(a, b),
        int(bool(q and t) and q[0] == t[0]),
    )


def title_tokens(d):
    # Одно слово может иметь разный смысл для разных запросов.
    for q, t, category in zip(d["query"].fillna(""), d.title.fillna(""), d.category):
        query = " ".join(tokenize(q))
        words = set(tokenize(t))
        yield [key for w in words for key in (w, f"{category}:{w}", f"{query}|{w}")]


def make_sparse(d):
    hasher = FeatureHasher(n_features=2**20, input_type="string", dtype=np.float32)
    return hasher.transform(title_tokens(d))


def title_scores(train_x, train_y, predict_x):
    model = LogisticRegression(solver="liblinear", C=0.1, max_iter=80, random_state=42)
    model.fit(train_x, train_y > 0, sample_weight=np.where(train_y == 3, 3.0, 1.0))
    return model.decision_function(predict_x).astype("float32")


def add_title_score(d, x, score):
    x["title_score"] = score
    s = x.groupby(d.search_id, sort=False).title_score
    x["title_score_diff"] = score - s.transform("mean")
    x["title_score_rank"] = s.rank(pct=True)


def context_features(queries, titles, group):
    # Совпадение редкого в выдаче слова часто важнее совпадения общего слова.
    result = np.zeros((len(titles), 3), dtype="float32")
    starts = np.r_[0, np.flatnonzero(group[:-1] != group[1:]) + 1, len(group)]
    for start, stop in zip(starts[:-1], starts[1:]):
        q = {w[:5] for w in tokenize(queries[start])}
        tokens = [{w[:5] for w in tokenize(t)} for t in titles[start:stop]]
        counts = Counter(w for words in tokens for w in words)
        size = stop - start
        idf = {w: np.log1p(size / (1 + counts[w])) for w in q}
        total = sum(idf.values()) or 1
        for i, words in enumerate(tokens, start):
            result[i] = (
                sum(idf[w] for w in q & words) / total,
                sum(counts[w] for w in words) / (size * max(1, len(words))),
                len(words - q),
            )
    return result


def features(d):
    x = d.drop(
        columns=["query", "title", "day", "search_id", "item_id", "target"], errors="ignore"
    ).astype("float32")
    q, t = (d[col].fillna("").to_numpy() for col in ["query", "title"])
    names = [
        "q_words",
        "t_words",
        "t_length",
        "coverage",
        "stem_coverage",
        "number_coverage",
        "phrase",
        "token_ratio",
        "char_ratio",
        "first_word",
    ]
    matches = np.empty((len(x), len(names)), dtype="float32")
    for i, (query, title) in enumerate(zip(q, t)):
        matches[i] = text_features(query, title)
    x[names] = matches
    group = d.search_id.factorize()[0]
    x[["weighted_coverage", "word_frequency", "extra_words"]] = context_features(q, t, group)
    by_search = x.groupby(group, sort=False)
    x["group_size"] = by_search.price.transform("size")
    x["log_price"] = np.log1p(x.price.clip(lower=0))
    x["budget_distance"] = x.price_vs_user_logcat_median_7d.abs()
    for col in [
        "pctr",
        "log_price",
        "item_age_days",
        "budget_distance",
        "token_ratio",
        "coverage",
        "user_logcat_view_share_7d",
    ]:
        s = by_search[col]
        x[col + "_rank"] = s.rank(pct=True)
        x[col + "_diff"] = x[col] - s.transform("median")
    x["pctr_max_diff"] = x.pctr - by_search.pctr.transform("max")
    x["pctr_std"] = by_search.pctr.transform("std")
    x["price_distance"] = x.log_price_diff.abs()
    for col in ["location_id", "price", "title", "user_logcat_views_7d"]:
        n = d.groupby([group, col], sort=False, dropna=False)[col].transform("size")
        x[col + "_share"] = n.to_numpy() / x.group_size
    return x.astype("float32")


def add_history(d, x, history):
    # Для обучающих строк статистика берётся только из предыдущих дней.
    clicks = history.loc[history.target.gt(0)]
    for col in ["query", "title"]:
        median = d[col].map(clicks.groupby(col, sort=False).price.median())
        gap = np.log1p(d.price.clip(lower=0)) - np.log1p(median.clip(lower=0))
        x[col + "_typical_price_diff"] = gap.astype("float32")
        x[col + "_typical_price_distance"] = gap.abs().astype("float32")
    for cols, name in [
        (["item_id"], "item"),
        (["title"], "title"),
        (["query", "item_id"], "query_item"),
    ]:
        stats = history.groupby(cols, sort=False, observed=True).target.agg(["sum", "size"])
        keys = d[cols[0]] if len(cols) == 1 else pd.MultiIndex.from_frame(d[cols])
        s = stats.reindex(keys)
        n = s["size"].fillna(0).to_numpy()
        x[name + "_shows"] = np.log1p(n).astype("float32")
        x[name + "_rate"] = ((s["sum"].fillna(0).to_numpy() + 0.1) / (n + 5)).astype("float32")


def extra_features(frame, features):
    groups = frame.search_id.factorize()[0]
    result = features.copy()
    relative_columns = [
        "price_vs_user_logcat_median_7d",
        "user_item_views_7d",
        "user_item_hours_since_view",
        "user_logcat_views_7d",
        "user_logcat_hours_since_view",
        "char_ratio",
        "stem_coverage",
        "number_coverage",
        "t_words",
        "t_length",
        "weighted_coverage",
        "word_frequency",
        "title_score",
    ]
    for column in relative_columns:
        values = result[column]
        grouped = values.groupby(groups, sort=False)
        result[column + "_relative"] = values - grouped.transform("median")
        result[column + "_pct"] = grouped.rank(pct=True)

    for column in ["pctr", "log_price", "item_age_days", "title_score"]:
        values = result[column]
        grouped = values.groupby(groups, sort=False)
        result[column + "_z"] = (values - grouped.transform("mean")) / (
            grouped.transform("std") + 1e-4
        )
        result[column + "_range"] = (values - grouped.transform("min")) / (
            grouped.transform("max") - grouped.transform("min") + 1e-4
        )
        result[column + "_top_gap"] = values - grouped.transform("max")

    history_columns = [
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
        "user_logcat_hours_since_view",
        "user_item_hours_since_view",
    ]
    for column in history_columns:
        result[column + "_log"] = np.log1p(result[column])

    result["view_item_share"] = result.user_item_views_7d / (1 + result.user_views_7d)
    result["view_item_cat_share"] = result.user_item_views_7d / (1 + result.user_logcat_views_7d)
    result["user_cat_price_distance"] = np.abs(
        np.log1p(frame.price.clip(lower=0))
        - np.log1p(frame.user_logcat_median_view_price_7d.clip(lower=0))
    )
    result["user_cat_price_rank"] = result.user_cat_price_distance.groupby(groups, sort=False).rank(
        pct=True
    )
    result["price_unique_share"] = (
        frame.groupby(groups, sort=False).price.transform("nunique") / result.group_size
    )
    result["pctr_cv"] = result.pctr_std / (
        result.pctr.groupby(groups, sort=False).transform("mean") + 0.001
    )
    result["title_token_difference"] = result.t_words - result.q_words
    result["price_round_100"] = frame.price.mod(100).eq(0).astype("float32")
    clipped_pctr = result.pctr.clip(0.001, 0.999)
    result["pctr_logit"] = np.log(clipped_pctr / (1 - clipped_pctr))
    return result.astype("float32")


SEMANTIC_MODEL = "intfloat/multilingual-e5-small"

SEMANTIC_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def text_fingerprint(frame):
    columns = ["search_id", "item_id", "query", "title"]
    hashes = pd.util.hash_pandas_object(frame[columns], index=False).to_numpy()
    return hashlib.sha256(hashes.tobytes()).hexdigest()


def semantic_similarity(frame):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(3)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = SentenceTransformer(SEMANTIC_MODEL, revision=SEMANTIC_REVISION, device=device)
    encoder.max_seq_length = 48
    if device == "mps":
        encoder.half()

    query_codes, queries = pd.factorize(frame["query"].fillna(""))
    title_codes, titles = pd.factorize(frame.title.fillna(""))
    query_vectors = encoder.encode(
        ["query: " + text for text in queries],
        batch_size=192,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    order = np.argsort(title_codes)
    sorted_codes = title_codes[order]
    result = np.empty(len(frame), dtype="float32")
    for start in range(0, len(titles), 10000):
        stop = min(start + 10000, len(titles))
        vectors = encoder.encode(
            ["passage: " + text for text in titles[start:stop]],
            batch_size=192,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float16")
        left, right = np.searchsorted(sorted_codes, [start, stop])
        rows = order[left:right]
        # Для каждого показа сравниваем запрос с его заголовком.
        result[rows] = np.einsum(
            "ij,ij->i",
            query_vectors[query_codes[rows]],
            vectors[title_codes[rows] - start].astype("float32"),
        )
    return result


def add_semantic(frame, feature_frame, scores):
    grouped = pd.Series(scores).groupby(frame.search_id, sort=False)
    feature_frame["semantic"] = scores
    feature_frame["semantic_rank"] = grouped.rank(pct=True)
    feature_frame["semantic_diff"] = scores - grouped.transform("mean")
    feature_frame["semantic_top_diff"] = scores - grouped.transform("max")


def load_semantic_features(train, test, cache_path):
    train_hash, test_hash = text_fingerprint(train), text_fingerprint(test)
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                if (
                    cache["train_hash"].item() == train_hash
                    and cache["test_hash"].item() == test_hash
                ):
                    train_scores, test_scores = cache["train"], cache["test"]
                    if (
                        train_scores.shape == (len(train),)
                        and test_scores.shape == (len(test),)
                        and np.isfinite(train_scores).all()
                        and np.isfinite(test_scores).all()
                    ):
                        return train_scores, test_scores
        except (OSError, ValueError, KeyError):
            pass

    print("Считаю сходство запросов и заголовков через E5", flush=True)
    train_scores, test_scores = semantic_similarity(train), semantic_similarity(test)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as temp:
        np.savez_compressed(
            temp, train=train_scores, test=test_scores, train_hash=train_hash, test_hash=test_hash
        )
        temp_path = Path(temp.name)
    temp_path.replace(cache_path)
    return train_scores, test_scores


def read_data(path):
    frame = pd.read_csv(path, engine="pyarrow")
    return frame.sort_values(["search_id", "item_id"], ignore_index=True)


def training_features(full):
    active = full.groupby("search_id", sort=False).target.transform("max").gt(0)
    d = full.loc[active].reset_index(drop=True)
    x = features(d)
    titles = make_sparse(d)
    text_scores = np.full(len(d), np.nan, dtype="float32")
    history = []

    for day, part in d.groupby("day"):
        earlier = (d.day < day).to_numpy()
        if earlier.any():
            text_scores[part.index] = title_scores(
                titles[earlier], d.target[earlier], titles[part.index]
            )
        extra = pd.DataFrame(index=part.index)
        add_history(part, extra, full[full.day < day])
        history.append(extra)

    add_title_score(d, x, text_scores)
    x = pd.concat([x, pd.concat(history).sort_index()], axis=1)
    return d, x, titles

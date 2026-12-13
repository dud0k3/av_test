"""Обучение ранкеров, проверка по дням и упаковка ответа."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

BASE_BLOCKS = ("pctr_context", "overlap", "expected", "timing")
EXTRA_BLOCKS = ("local", "affine", "neighbor", "matched", "directional")
MODELS = {
    "lgb": {
        "blocks": ["local", "affine", "matched", "directional"],
        "seeds": [287, 388],
        "rounds": 120,
        "weight": 0.5,
    },
    "xgb": {
        "blocks": ["local", "affine", "neighbor", "matched", "directional"],
        "seeds": [287, 388],
        "rounds": 400,
        "weight": 0.5,
    },
}


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_signature(data, cache):
    home = Path(__file__).parent
    signature = {name: fingerprint(data / name) for name in ["train.csv.gz", "test.csv.gz"]}
    signature["code"] = {p.name: fingerprint(p) for p in home.glob("*.py")
                         if p.name not in ("train.py", "predict.py")}
    semantic = cache / "semantic_features.npz"
    signature["semantic_cache"] = fingerprint(semantic) if semantic.exists() else None
    return signature


def prepare(data, cache, threads, rebuild=False):
    cache.mkdir(parents=True, exist_ok=True)
    home = Path(__file__).parent
    signature = cache_signature(data, cache)
    stamp = cache / "cache_complete.json"
    if not rebuild and stamp.exists() and json.loads(stamp.read_text()) == signature:
        print("Использую проверенный кэш признаков", flush=True)
        return
    stamp.unlink(missing_ok=True)
    # Эти три файла зависят от набора данных.
    for name in ("unlabeled.pkl", "active.npy", "ntrain.txt"):
        (cache / name).unlink(missing_ok=True)
    env = dict(
        os.environ,
        AVITO_CACHE=str(cache),
        AVITO_DATA=str(data),
        OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS="1",
    )
    scripts = [("prepare_features.py", ["--data", str(data), "--work", str(cache)])]
    scripts += [
        (name, [])
        for name in [
            "pctr_context.py",
            "overlap_context.py",
            "expected_score.py",
            "timing_context.py",
            "local_context.py",
            "affine_context.py",
            "neighbor_context.py",
            "matched_context.py",
            "directional_context.py",
        ]
    ]
    for script, args in scripts:
        print("Считаю", script, flush=True)
        subprocess.run([sys.executable, "-u", str(home / script), *args], env=env, check=True)
    stamp.write_text(json.dumps(cache_signature(data, cache), indent=2))


def offset(frame):
    p = frame.pctr.to_numpy().clip(0.0001, 0.9999)
    return 0.55 * np.log(p / (1 - p))


def fit_predict(x, rows, test, family, config, threads, save_to=None):
    from .common import query_parts, row_weights

    _, sizes, starts = query_parts(rows)
    group = np.repeat(np.arange(len(sizes)), sizes)
    gain = rows.target.to_numpy() * row_weights(rows)
    gain *= np.exp(0.32 * (rows.day.to_numpy() - rows.day.max()))
    mass = np.add.reduceat(gain, starts)[group]

    def objective(predictions, dataset):
        stable = predictions - np.maximum.reduceat(predictions, starts)[group]
        value = np.exp(stable)
        probability = value / np.add.reduceat(value, starts)[group]
        return mass * probability - gain, np.maximum(mass * probability * (1 - probability), 1e-10)

    initial, test_initial = offset(x), offset(test)
    predictions = []
    if family == "xgb":
        data = xgb.DMatrix(x, label=gain, base_margin=initial)
        valid = xgb.DMatrix(test, base_margin=test_initial)
    for seed in config["seeds"]:
        if family == "lgb":
            params = dict(
                objective=objective,
                metric="None",
                learning_rate=0.1,
                num_leaves=23,
                min_data_in_leaf=450,
                lambda_l2=2,
                max_bin=127,
                num_threads=threads,
                feature_fraction=0.92,
                verbosity=-1,
                seed=seed,
            )
            # Отдельный Dataset для каждого seed повторяет проверенную конфигурацию.
            data = lgb.Dataset(x, gain, group=sizes, init_score=initial)
            model = lgb.train(params, data, num_boost_round=config["rounds"])
            if save_to is not None:
                model.save_model(str(save_to / f"lgb_{seed}.txt"))
            del data
            gc.collect()
            prediction = model.predict(test, num_threads=threads, raw_score=True) + test_initial
        else:
            params = dict(
                tree_method="hist",
                max_depth=5,
                eta=0.075,
                min_child_weight=10,
                reg_lambda=2,
                reg_alpha=0.01,
                max_bin=128,
                nthread=threads,
                colsample_bytree=0.85,
                subsample=0.9,
                seed=seed,
            )
            model = xgb.train(params, data, num_boost_round=config["rounds"], obj=objective)
            if save_to is not None:
                model.save_model(str(save_to / f"xgb_{seed}.ubj"))
            # В XGBoost начальный score уже входит в прогноз через base_margin.
            prediction = model.predict(valid, output_margin=True)
        predictions.append(prediction)
        print(f"Обучен {family}, seed {seed}", flush=True)
        del model
        gc.collect()
    return np.mean(predictions, axis=0)


def read_features(cache):
    rows = pd.read_pickle(cache / "d_train.pkl")
    keys = pd.read_pickle(cache / "d_test.pkl")
    train = pd.read_pickle(cache / "x_semantic.pkl")
    test = pd.read_pickle(cache / "x_test.pkl")
    for block in BASE_BLOCKS:
        train = pd.concat([train, pd.read_pickle(cache / f"{block}_train.pkl")], axis=1)
        test = pd.concat([test, pd.read_pickle(cache / f"{block}_test.pkl")], axis=1)
    base_names = train.columns.tolist()
    extra_names = {}
    for block in EXTRA_BLOCKS:
        new_train = pd.read_pickle(cache / f"{block}_train.pkl")
        new_test = pd.read_pickle(cache / f"{block}_test.pkl")
        assert len(new_train) == len(rows) and len(new_test) == len(keys)
        assert new_train.columns.tolist() == new_test.columns.tolist()
        extra_names[block] = new_train.columns.tolist()
        train = pd.concat([train, new_train], axis=1)
        test = pd.concat([test, new_test], axis=1)
    names = {
        family: base_names + [name for block in config["blocks"] for name in extra_names[block]]
        for family, config in MODELS.items()
    }
    assert train.columns.is_unique and train.columns.tolist() == test.columns.tolist()
    return rows, keys, train, test, names


def predict_all(x, rows, test, names, threads, save_to=None):
    components = {}
    for family, config in MODELS.items():
        columns = names[family]
        components[family] = fit_predict(
            x[columns], rows, test[columns], family, config, threads, save_to
        )
    result = sum(MODELS[name]["weight"] * values for name, values in components.items())
    assert np.isfinite(result).all()
    return result, components


def write_submission(keys, score, data, out):
    sub = keys[["search_id", "item_id"]].assign(score=score)
    template = pd.read_csv(data / "sample_submission.csv", usecols=["search_id", "item_id"])
    sub = template.merge(sub, on=["search_id", "item_id"], how="left", validate="one_to_one", sort=False)
    assert len(sub) == len(keys) and np.isfinite(sub.score).all()
    csv = out / "submission.csv"
    packed = out / "submission-top10.txt"
    sub.to_csv(csv, index=False)
    subprocess.run(
        [sys.executable, str(data / "pack_submission.py"), str(csv),
         "--candidates", str(data / "test.csv.gz"), "--output", str(packed)],
        check=True,
    )
    print("Сохранил", packed, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    args.data, args.work, args.out = [p.resolve() for p in [args.data, args.work, args.out]]
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "submission-top10.txt").exists():
        parser.error("Для нового запуска укажите новую папку --out.")
    os.environ["AVITO_CACHE"] = str(args.work)
    prepare(args.data, args.work, args.threads, args.rebuild)
    if args.prepare_only:
        return
    from .common import per_query

    rows, keys, x, tx, names = read_features(args.work)
    if args.validate or args.validate_only:
        report = []
        for day in [2, 3, 4]:
            fit, valid = rows.day.lt(day), rows.day.eq(day)
            prediction, components = predict_all(x[fit], rows[fit], x[valid], names, args.threads)
            np.savez_compressed(
                args.out / f"validation_day{day}.npz", score=prediction, **components
            )
            value = float(np.nanmean(per_query(rows[valid], prediction)))
            report.append({"day": day, "ndcg": value})
            print(f"День {day}: NDCG@10 = {value:.8f}", flush=True)
        (args.out / "validation.json").write_text(json.dumps(report, indent=2))
        if args.validate_only:
            return
    models = args.out / "models"
    models.mkdir(exist_ok=True)
    prediction, components = predict_all(x, rows, tx, names, args.threads, models)
    np.savez_compressed(args.out / "components_by_keys.npz", score=prediction, **components)
    manifest = {
        "models": MODELS,
        "feature_names": names,
        "initial_score": ".55 * logit(pctr)",
        "recency_decay": 0.32,
        "data_hashes": {
            name: fingerprint(args.data / name) for name in ["train.csv.gz", "test.csv.gz"]
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    write_submission(keys, prediction, args.data, args.out)


if __name__ == "__main__":
    main()

"""Восстановление ответа по сохранённым моделям и кэшу признаков."""

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from .train import BASE_BLOCKS, EXTRA_BLOCKS, fingerprint, offset, prepare, write_submission


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work", type=Path, default=Path("cache"))
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "submission-top10.txt").exists():
        p.error("Для восстановления выберите новую папку --out.")
    manifest = json.loads((a.model_dir / "manifest.json").read_text())
    models = a.model_dir / "models"
    for name, expected in manifest["data_hashes"].items():
        if fingerprint(a.data / name) != expected:
            raise ValueError(f"Изменился {name}: сначала пересчитайте признаки и обучите модели.")
    os.environ["AVITO_CACHE"] = str(a.work.resolve())
    prepare(a.data.resolve(), a.work.resolve(), a.threads)
    x = pd.read_pickle(a.work / "x_test.pkl")
    for block in [*BASE_BLOCKS, *EXTRA_BLOCKS]:
        x = pd.concat([x, pd.read_pickle(a.work / f"{block}_test.pkl")], axis=1)
    keys = pd.read_pickle(a.work / "d_test.pkl")
    initial = offset(x)
    components = {}
    for family, config in manifest["models"].items():
        frame = x[manifest["feature_names"][family]]
        forecasts = []
        if family == "xgb":
            matrix = xgb.DMatrix(frame, base_margin=initial)
        for seed in config["seeds"]:
            if family == "lgb":
                model = lgb.Booster(model_file=str(models / f"lgb_{seed}.txt"))
                assert model.feature_name() == frame.columns.tolist()
                values = model.predict(frame, raw_score=True, num_threads=a.threads) + initial
            else:
                model = xgb.Booster()
                model.load_model(models / f"xgb_{seed}.ubj")
                model.set_param({"nthread": a.threads})
                assert model.feature_names == frame.columns.tolist()
                values = model.predict(matrix, output_margin=True)
            forecasts.append(values)
        components[family] = np.mean(forecasts, axis=0)
    score = sum(manifest["models"][name]["weight"] * value for name, value in components.items())
    assert np.isfinite(score).all()
    np.savez_compressed(a.out / "components_by_keys.npz", score=score, **components)
    write_submission(keys, score, a.data, a.out)


if __name__ == "__main__":
    main()

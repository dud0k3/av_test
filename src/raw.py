import os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ["AVITO_CACHE"])


def rows():
    p = ROOT / "unlabeled.pkl"
    if p.exists():
        return (
            pd.read_pickle(p),
            np.load(ROOT / "active.npy"),
            int((ROOT / "ntrain.txt").read_text()),
        )
    f = pd.read_pickle(ROOT / "full.pkl")
    nt = len(f)
    active = f.groupby("search_id", sort=False).target.transform("max").gt(0).to_numpy()
    t = pd.read_csv(
        str(Path(os.environ["AVITO_DATA"]) / "test.csv.gz"), engine="pyarrow"
    ).sort_values(["search_id", "item_id"], ignore_index=True)
    r = pd.concat([f.drop(columns="target"), t], ignore_index=True)
    r.to_pickle(p)
    np.save(ROOT / "active.npy", active)
    (ROOT / "ntrain.txt").write_text(str(nt))
    return r, active, nt


def save(frame, name, active, nt):
    frame.iloc[:nt].loc[active].reset_index(drop=True).to_pickle(ROOT / f"{name}_train.pkl")
    frame.iloc[nt:].reset_index(drop=True).to_pickle(ROOT / f"{name}_test.pkl")

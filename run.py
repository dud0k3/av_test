"""Run the ranking pipeline in independent processes to release memory between stages."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

src = Path(__file__).resolve().parent / "src"
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument("--out", type=Path, default=Path("output"))
parser.add_argument("--cache", type=Path, default=Path("cache"))
args = parser.parse_args()
data, out, cache = [p.resolve() for p in (args.data, args.out, args.cache)]
cache.mkdir(exist_ok=True, parents=True)
env = dict(os.environ, POLARS_MAX_THREADS="5", OPENBLAS_NUM_THREADS="1")
for k in ["train.csv.gz", "test.csv.gz", "sample_submission.csv", "pack_submission.py"]:
    if not (data / k).is_file():
        raise FileNotFoundError(data / k)
if (out / "авито7.txt").exists() or (out / "submission.csv").exists():
    raise FileExistsError("Choose an empty output directory with --out")


def run(stage, *params):
    print("Running", stage, *params, flush=True)
    subprocess.run(
        [sys.executable, src / (stage + ".py"), *map(str, params)],
        cwd=cache,
        env=env,
        check=True,
    )


run("read", data)
stages = "base words extra char repeat pairs related market ridge boost6 boost7".split()
for stage in stages:
    run(stage)
run(
    "trees", 2, "t2soft160_42,soft,160,42", "t2cross_entropy210_42,cross_entropy,210,42"
)
run("neural", 2)
run(
    "trees",
    7,
    "tv7soft210_42,soft,210,42",
    "tv7cross_entropy210_42,cross_entropy,210,42",
)
run("neural", 7, "tv7net9_123,123,9,mlp", "tv7net9_567,567,9,mlp")
run(
    "trees",
    9,
    "tv9soft210_42,soft,210,42",
    "tv9cross_entropy150_42,cross_entropy,150,42",
)
run(
    "neural", 9, "tv9net9_102,102,9,mlp", "tv9net9_241,241,9,mlp", "tv9ds6_13,13,6,sets"
)
for v in [10, 11]:
    run("trees", v, f"torigv{v}soft210_42,soft,210,42")
run("neural", 11, "torigv11net9_102,102,9,mlp", "torigv11net9_241,241,9,mlp")
run("auxiliary")
run("submit", data, out)
subprocess.run(
    [
        sys.executable,
        data / "pack_submission.py",
        out / "submission.csv",
        "--candidates",
        data / "test.csv.gz",
        "--output",
        out / "авито7.txt",
    ],
    check=True,
)

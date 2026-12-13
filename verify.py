"""Проверяет CSV и порядок объявлений в упакованном файле."""

import argparse
import base64
from pathlib import Path
import subprocess
import sys
import tempfile
import zlib


def read_packed(path):
    header, fingerprint, payload = path.read_bytes().splitlines()
    return header, fingerprint, zlib.decompress(base64.b64decode(payload, validate=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    submission = args.out / "submission.csv"
    packed = args.out / "submission-top10.txt"

    # Упаковщик проверяет покрытие пар и заново строит топ-10 из CSV.
    with tempfile.TemporaryDirectory() as temp:
        expected = Path(temp) / "submission-top10.txt"
        subprocess.run(
            [sys.executable, str(args.data / "pack_submission.py"), str(submission),
             "--candidates", str(args.data / "test.csv.gz"), "--output", str(expected)],
            check=True,
        )
        if read_packed(packed) != read_packed(expected):
            parser.exit(1, "Упакованный ответ отличается от топ-10, рассчитанного из CSV.\n")
    print("CSV и упакованный ответ прошли проверку.")


if __name__ == "__main__":
    main()

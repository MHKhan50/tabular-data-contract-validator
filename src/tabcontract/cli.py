from __future__ import annotations

import argparse

from .data import load_heart
from .experiment import run


def main(argv=None):
    ap = argparse.ArgumentParser(description="Data-contract experiments on the UCI Heart Disease data")
    ap.add_argument("--data", default=None, help="folder with processed.*.data (default: download and cache)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=50)
    a = ap.parse_args(argv)
    df = load_heart(a.data)
    print(f"{len(df)} rows: " + ", ".join(f"{k} {v}" for k, v in df.site.value_counts(sort=False).items()))
    run(df, a.out, a.repeats)
    print(open(f"{a.out}/summary.md").read())


if __name__ == "__main__":
    main()

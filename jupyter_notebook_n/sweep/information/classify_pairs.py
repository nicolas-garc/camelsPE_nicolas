"""Label every (observable pair, parameter) combination by what the pair knows.

Reads each pair's results/dual_r2_df.csv and writes two small tables to data/:
  pair_information.csv        one row per pair and parameter
  single_observable_r2.csv    R2 of each observable alone, averaged over pairs

Columns of pair_information.csv:
  rA, rB   R2 of observable A (o1) and B (o2) alone
  rAB      R2 of both together, trained without noise
  s, w     the larger and the smaller of rA and rB
  g        gain from combining, rAB - s
  cls      Uninformative, Sufficient or Complementary
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

R2_MIN = 0.10      # informative if the better single or the combined R2 reaches this
GAIN_MIN = 0.075   # complementary if the gain also reaches this (3x the null scatter)
NULL_MAX = 0.20    # never-learned parameter: every R2 in the sweep stays below this


def load_r2(sweep_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(sweep_dir, "pair_*", "results", "dual_r2_df.csv"))):
        pair = os.path.basename(os.path.dirname(os.path.dirname(path)))
        o1, o2 = sorted(re.match(r"pair_\d+_(.+)__(.+)", pair).groups())
        for th, g in pd.read_csv(path).groupby("param"):
            r = g.set_index("case")["r2_aligned"]
            rows.append(dict(pair=pair, o1=o1, o2=o2, p=int(th[1:]),
                             rA=r["A_clean"], rB=r["B_clean"], rAB=r["B_0.0_A_0.0"]))
    if not rows:
        raise SystemExit(f"no pair_*/results/dual_r2_df.csv under {sweep_dir}")
    return pd.DataFrame(rows)


def classify(R):
    R = R.copy()
    R["s"] = R[["rA", "rB"]].max(axis=1)
    R["w"] = R[["rA", "rB"]].min(axis=1)
    R["g"] = R.rAB - R.s
    informative = R[["s", "rAB"]].max(axis=1) >= R2_MIN
    R["cls"] = np.select([~informative, R.g >= GAIN_MIN],
                         ["Uninformative", "Complementary"], "Sufficient")
    return R


def never_learned(R):
    """Reference parameters. They are picked from the same R2 values, so the
    chance rates below describe this sweep and are not an independent test."""
    peak = R.groupby("p")[["rA", "rB", "rAB"]].max().max(axis=1)
    return sorted(int(p) for p in peak[peak < NULL_MAX].index)


def single_observable_table(R):
    long = pd.concat([R[["o1", "p", "rA"]].set_axis(["obs", "p", "r"], axis=1),
                      R[["o2", "p", "rB"]].set_axis(["obs", "p", "r"], axis=1)])
    return long.groupby(["obs", "p"]).r.mean().unstack()


def report(R):
    null = never_learned(R)
    N, O = R[R.p.isin(null)], R[~R.p.isin(null)]
    vals = np.r_[N.rA, N.rB, N.rAB]
    fp = (N.g >= GAIN_MIN).mean()
    print(f"{R.pair.nunique()} pairs, {len(R)} combinations")
    for c, n in R.cls.value_counts().items():
        print(f"  {c:14s} {n:4d}  ({100 * n / len(R):.0f}%)")
    print("parameters uninformative everywhere:",
          int(R.groupby("p").cls.apply(lambda c: (c == "Uninformative").all()).sum()))
    print(f"never-learned parameters ({len(null)}): {null}")
    print(f"  R2 >= {R2_MIN}: {(vals >= R2_MIN).sum()} of {len(vals)}, max {vals.max():.3f}")
    print(f"  gain sd {N.g.std():.3f}; gain >= {GAIN_MIN}: {(N.g >= GAIN_MIN).sum()} of {len(N)} ({100 * fp:.1f}%)")
    print(f"  expected chance gains in the other {len(O)} combinations: {fp * len(O):.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep-dir", default=os.path.dirname(HERE),
                    help="folder holding the trained pair_*/results (default: the sweep folder)")
    a = ap.parse_args()
    R = classify(load_r2(os.path.expanduser(a.sweep_dir)))
    os.makedirs(DATA, exist_ok=True)
    R.to_csv(os.path.join(DATA, "pair_information.csv"), index=False)
    single_observable_table(R).to_csv(os.path.join(DATA, "single_observable_r2.csv"))
    report(R)

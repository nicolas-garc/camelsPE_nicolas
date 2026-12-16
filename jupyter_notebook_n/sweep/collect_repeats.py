"""Mean and error of every network's R2 over the repeats (training seeds).

Reads <results-dir>/repeats/pair_*/seed_*/dual_r2_df.csv (one row per case and
parameter: the aligned R2 and the two shuffle R2s) and writes into
<results-dir>/repeats/:

  repeats_r2_all.csv      every repeat: pair, obs1, obs2, seed, case, param, r2_*
  repeats_r2_summary.csv  per pair, case and parameter: n_seeds, and for each R2
                          its mean, std (between seeds) and sem = std / sqrt(n_seeds)

    python collect_repeats.py --results-dir /nevis/tehanu/data/ng2890/camelsPE/sweep

No torch needed: only the CSVs are read.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from make_pairs import PAIR_RE

HERE = os.path.dirname(os.path.abspath(__file__))
R2_COLUMNS = ["r2_aligned", "r2_shuf_obs1", "r2_shuf_obs2"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default=HERE,
                    help="sweep folder that holds repeats/ (default: this folder)")
    a = ap.parse_args()
    repeats_dir = os.path.join(a.results_dir, "repeats")

    tables = []
    for path in sorted(glob.glob(os.path.join(repeats_dir, "pair_*", "seed_*", "dual_r2_df.csv"))):
        seed_dir = os.path.dirname(path)
        pair = os.path.basename(os.path.dirname(seed_dir))
        obs1, obs2 = sorted(PAIR_RE.match(pair).group(2, 3))
        df = pd.read_csv(path)[["case", "param"] + R2_COLUMNS]
        df.insert(0, "seed", int(os.path.basename(seed_dir).split("_")[1]))
        df.insert(0, "obs2", obs2)
        df.insert(0, "obs1", obs1)
        df.insert(0, "pair", pair)
        tables.append(df)
    if not tables:
        raise SystemExit(f"no repeats found under {repeats_dir}")
    everything = pd.concat(tables, ignore_index=True)
    everything.to_csv(os.path.join(repeats_dir, "repeats_r2_all.csv"), index=False)

    # one row per pair, case and parameter: mean, std and sem of each R2 over the seeds
    groups = everything.groupby(["pair", "obs1", "obs2", "case", "param"], sort=False)
    summary = groups.size().rename("n_seeds").to_frame()
    for column in R2_COLUMNS:
        summary[column + "_mean"] = groups[column].mean()
        summary[column + "_std"] = groups[column].std(ddof=1)            # nan with a single seed
        summary[column + "_sem"] = summary[column + "_std"] / np.sqrt(summary["n_seeds"])
    summary = summary.reset_index()
    summary.to_csv(os.path.join(repeats_dir, "repeats_r2_summary.csv"), index=False)

    seeds_per_pair = everything.groupby("pair")["seed"].nunique()
    print(f"{len(seeds_per_pair)} pairs, {seeds_per_pair.min()}-{seeds_per_pair.max()} seeds each "
          f"({len(everything)} rows) -> {repeats_dir}/repeats_r2_all.csv, repeats_r2_summary.csv")
    print("median std of the aligned R2 between seeds, per case:")
    print(summary.groupby("case", sort=False)["r2_aligned_std"].median().to_string(float_format="%.4f"))

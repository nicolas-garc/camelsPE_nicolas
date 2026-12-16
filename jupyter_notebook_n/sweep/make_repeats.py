"""List every (pair, training seed) still to train for the repeats, in repeats.txt.

Every pair_NN_<A>__<B> folder of the sweep (all 78 pairs) is trained --n-seeds
times, with training seeds 0 ... n-1 (run_repeat.py). A repeat counts as done if
<results-dir>/repeats/<pair>/seed_<k>/results.pt exists, so running this again
lists only what is missing: failed jobs, or new seeds after raising --n-seeds.

    python make_repeats.py                                     # 5 seeds, results next to this script
    python make_repeats.py --results-dir /nevis/tehanu/data/ng2890/camelsPE/sweep

Writes repeats.txt (one "pair_dir seed" per line) for repeats.sub.
"""
import argparse
import glob
import os

from make_pairs import PAIR_RE

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-seeds", type=int, default=5, help="training seeds per pair (default 5)")
    ap.add_argument("--results-dir", default=HERE,
                    help="sweep folder that holds repeats/ (default: this folder)")
    a = ap.parse_args()

    pairs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(HERE, "pair_*"))
                   if os.path.isdir(p) and PAIR_RE.match(os.path.basename(p)))
    todo, n_done = [], 0
    for pair in pairs:
        for seed in range(a.n_seeds):
            if os.path.exists(os.path.join(a.results_dir, "repeats", pair, f"seed_{seed}", "results.pt")):
                n_done += 1
            else:
                todo.append(f"{pair} {seed}")

    with open(os.path.join(HERE, "repeats.txt"), "w") as f:
        f.write("".join(line + "\n" for line in todo))
    print(f"{len(pairs)} pairs x {a.n_seeds} seeds: {n_done} done, {len(todo)} to train -> repeats.txt")

"""Create run.py for every observable pair not yet trained, and list them in pairs.txt.

All 78 pairs of the 13 observables (SFRH left out: it contains NaNs; SFRH_100Myr
carries the same signal). A pair counts as finished if any pair_NN_<A>__<B>
directory for it, matched by its two observables (not its number), has
results/results.pt under --results-dir. An existing directory without results
is reused rather than duplicated. New pairs are numbered after the highest
number in use.

    python make_pairs.py                                  # results next to this script
    python make_pairs.py --results-dir /data/.../sweep    # results somewhere else

Writes pairs.txt (one pair directory per line, the pairs still to train).
"""
import argparse
import glob
import os
import re
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
OBSERVABLES = [
    "MBH_Mh_s61", "MBH_Mh_s90", "Mg_Mh_s61", "Mg_Mh_s90",
    "Ms_Mh_s61", "Ms_Mh_s90", "Rs_Ms_s61", "Rs_Ms_s90",
    "SFR_Ms_s61", "SFR_Ms_s90", "Zs_Ms_s61", "Zs_Ms_s90",
    "SFRH_100Myr",
]
PAIR_RE = re.compile(r"pair_(\d+)_(.+)__(.+)$")

# Same as pair_26_*/run.py, plus --epochs/--out-dir for test runs
TEMPLATE = '''# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: py311-main
#     language: python
#     name: py311-main
# ---

# %% [markdown]
# # Sweep pair {n:02d}: {a} × {b}
#
# Written by make_pairs.py to complete all 78 pairs of the 13 observables.
#
# Runs the noise-model-only pipeline (7 cases: 5 mixed + 2 single-observable,
# 1500 epochs each, all 35 parameters) and saves R2 CSVs + results.pt in ./results/.
# Test run:  python run.py --epochs 5 --out-dir /tmp/test_results

# %%
import sys, os, argparse
_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, os.path.dirname(_HERE))  # sweep/
from _pair_pipeline import run_pair

_ap = argparse.ArgumentParser()
_ap.add_argument("--epochs", type=int, default=1500)
_ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
_args, _ = _ap.parse_known_args()   # known-only: Jupyter adds its own arguments

# %%
run_pair(
    obs_a="{a}",
    obs_b="{b}",
    out_dir=_args.out_dir,
    epochs=_args.epochs,
)
'''


def existing_dirs(sweep_dir):
    """{frozenset(A, B): [dir names]} and the highest pair number, in one sweep folder."""
    found, top = {}, 0
    for path in glob.glob(os.path.join(sweep_dir, "pair_*")):
        m = PAIR_RE.match(os.path.basename(path))
        if m and os.path.isdir(path):
            found.setdefault(frozenset(m.group(2, 3)), []).append(os.path.basename(path))
            top = max(top, int(m.group(1)))
    return found, top


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default=HERE,
                    help="sweep folder holding the trained pair_*/results (default: this folder)")
    a = ap.parse_args()

    here, top_here = existing_dirs(HERE)
    there, top_there = existing_dirs(a.results_dir)
    n = max(top_here, top_there)
    todo, n_done, n_new = [], 0, 0
    for o1, o2 in combinations(sorted(OBSERVABLES), 2):
        key = frozenset((o1, o2))
        if any(os.path.exists(os.path.join(a.results_dir, d, "results", "results.pt"))
               for d in there.get(key, [])):
            n_done += 1
            continue
        if key in here:                       # directory exists, no results yet: reuse it
            todo.append(here[key][0])
            continue
        n += 1
        d = f"pair_{n:02d}_{o1}__{o2}"
        os.makedirs(os.path.join(HERE, d))
        with open(os.path.join(HERE, d, "run.py"), "w") as f:
            f.write(TEMPLATE.format(n=n, a=o1, b=o2))
        todo.append(d)
        n_new += 1

    with open(os.path.join(HERE, "pairs.txt"), "w") as f:
        f.write("".join(d + "\n" for d in todo))
    print(f"{n_done} pairs finished, {len(todo)} to train ({n_new} new run.py written) -> pairs.txt")

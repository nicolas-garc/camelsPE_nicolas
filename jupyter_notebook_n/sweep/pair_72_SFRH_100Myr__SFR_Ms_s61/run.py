# ---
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
# # Sweep pair 72: SFRH_100Myr × SFR_Ms_s61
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
    obs_a="SFRH_100Myr",
    obs_b="SFR_Ms_s61",
    out_dir=_args.out_dir,
    epochs=_args.epochs,
)

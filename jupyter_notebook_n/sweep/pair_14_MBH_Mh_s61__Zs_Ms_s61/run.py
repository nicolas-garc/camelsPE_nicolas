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
# # Sweep pair 14: MBH_Mh_s61 × Zs_Ms_s61
#
# Hand-added pair (both s61) — black-hole-halo-mass relation crossed with
# stellar metallicity, both at the same snapshot. Probes AGN feedback +
# metal enrichment. Not in generate_sweep.py's random pairs (01-11).
#
# Runs the noise-model-only pipeline (7 cases: 5 mixed + 2 single-observable,
# 1500 epochs each, all 35 parameters, no focus params) for this observable
# pair, saves R2 heatmaps + a torch.save results.pt in ./results/.

# %%
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, os.path.dirname(_HERE))  # sweep/
from _pair_pipeline import run_pair

# %%
run_pair(
    obs_a="MBH_Mh_s61",
    obs_b="Zs_Ms_s61",
    out_dir=os.path.join(_HERE, "results"),
    epochs=1500,
)

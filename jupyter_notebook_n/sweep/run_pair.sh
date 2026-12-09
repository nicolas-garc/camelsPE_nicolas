#!/bin/bash
# Train one observable pair (condor job, or by hand on tehanu).
#   bash run_pair.sh <pair_dir> [run.py args]
#   bash run_pair.sh pair_27_MBH_Mh_s61__MBH_Mh_s90 --epochs 5 --out-dir /tmp/test_pair
#
# Results go to $RESULTS/<pair_dir>/results/ (dual_r2_df.csv, results.pt, plots).
# Paths use the /nevis/tehanu/... form, which every machine of the cluster sees
# (/data/... exists only on tehanu). Each variable can be overridden from the environment.
set -euo pipefail
SWEEP=${SWEEP:-/nevis/tehanu/home/ng2890/camelsPE/jupyter_notebook_n/sweep}   # code: pair_*/run.py
RESULTS=${RESULTS:-/nevis/tehanu/data/ng2890/camelsPE/sweep}                  # trained pair_*/results
export CAMELS_DATA=${CAMELS_DATA:-/nevis/tehanu/data/ng2890/camelsPE/DATA/data_L50_TNG_v3.hdf5}
# conda env "camelsPE", activated by putting its bin/ first on PATH (conda activate
# would go through /data/... paths the batch machines don't have)
ENV_SETUP=${ENV_SETUP:-"export PATH=/nevis/tehanu/data/ng2890/miniforge3/envs/camelsPE/bin:\$PATH"}
eval "$ENV_SETUP"
# the env's own C++ runtime first: pip's torch otherwise loads tehanu's older
# /lib64/libstdc++.so.6, which conda-forge scipy can't use (CXXABI_1.3.15 not found)
ENV_LIB=$(dirname "$(dirname "$(command -v python)")")/lib
export LD_LIBRARY_PATH="$ENV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MPLBACKEND=Agg TQDM_DISABLE=1 MPLCONFIGDIR=${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}/mpl

pair=${1:?usage: run_pair.sh <pair_dir> [run.py args]}; shift
echo "pair=$pair host=$(hostname) python=$(command -v python) start=$(date -u +%FT%TZ)"
# a later --out-dir in "$@" (test runs) overrides this one
python "$SWEEP/$pair/run.py" --out-dir "$RESULTS/$pair/results" "$@"
echo "end=$(date -u +%FT%TZ)"

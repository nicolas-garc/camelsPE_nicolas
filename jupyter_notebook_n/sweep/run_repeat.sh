#!/bin/bash
# Train one observable pair with one training seed (condor job, or by hand on tehanu).
#   bash run_repeat.sh <pair_dir> <seed> [run_repeat.py args]
#   bash run_repeat.sh pair_27_MBH_Mh_s61__MBH_Mh_s90 3 --epochs 5 --out-dir /tmp/test_repeat
#
# Results go to $RESULTS/repeats/<pair_dir>/seed_<seed>/ (dual_r2_df.csv, results.pt, plots).
# Same environment and paths as run_pair.sh; each variable can be overridden from the environment.
set -euo pipefail
SWEEP=${SWEEP:-/nevis/tehanu/home/ng2890/camelsPE/jupyter_notebook_n/sweep}   # code: run_repeat.py
RESULTS=${RESULTS:-/nevis/tehanu/data/ng2890/camelsPE/sweep}                  # repeats/ goes here
export CAMELS_DATA=${CAMELS_DATA:-/nevis/tehanu/data/ng2890/camelsPE/DATA/data_L50_TNG_v3.hdf5}
# conda env "camelsPE", activated by putting its bin/ first on PATH (see run_pair.sh)
ENV_SETUP=${ENV_SETUP:-"export PATH=/nevis/tehanu/data/ng2890/miniforge3/envs/camelsPE/bin:\$PATH"}
eval "$ENV_SETUP"
# the env's own C++ runtime first (see run_pair.sh)
ENV_LIB=$(dirname "$(dirname "$(command -v python)")")/lib
export LD_LIBRARY_PATH="$ENV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MPLBACKEND=Agg TQDM_DISABLE=1 MPLCONFIGDIR=${_CONDOR_SCRATCH_DIR:-${TMPDIR:-/tmp}}/mpl

pair=${1:?usage: run_repeat.sh <pair_dir> <seed> [run_repeat.py args]}
seed=${2:?usage: run_repeat.sh <pair_dir> <seed> [run_repeat.py args]}; shift 2
echo "pair=$pair seed=$seed host=$(hostname) python=$(command -v python) start=$(date -u +%FT%TZ)"
# a later --out-dir in "$@" (test runs) overrides this one
python "$SWEEP/run_repeat.py" "$pair" "$seed" --out-dir "$RESULTS/repeats/$pair/seed_$seed" "$@"
echo "end=$(date -u +%FT%TZ)"

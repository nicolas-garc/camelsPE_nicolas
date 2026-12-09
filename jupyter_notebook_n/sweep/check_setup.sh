#!/bin/bash
# Check the tehanu setup before submitting the sweep. Prints PASS/FAIL per item,
# then a time and memory estimate for one full pair. Submits nothing.
#
#   cd ~/camelsPE/jupyter_notebook_n/sweep && bash check_setup.sh
#
# What it does: checks the env, data file and the 26 finished results; runs
# make_pairs.py (writes pairs.txt); trains the first pair of pairs.txt for 5, 5 and
# 105 epochs into a temporary folder (never into the real results); and runs
# condor_submit -dry-run on sweep.sub. Takes a few minutes.
set -u
cd "$(dirname "$0")"
SWEEP=$PWD
RESULTS=${RESULTS:-/nevis/tehanu/data/ng2890/camelsPE/sweep}
DATA=${CAMELS_DATA:-/nevis/tehanu/data/ng2890/camelsPE/DATA/data_L50_TNG_v3.hdf5}
PY=${PY:-/nevis/tehanu/data/ng2890/miniforge3/envs/camelsPE/bin/python}
N_DONE=26; N_TODO=52
# same library order as run_pair.sh, so the import check tests what the jobs see
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/camelsPE_check.XXXX")
fails=0
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; fails=$((fails + 1)); }
info() { echo "      $*"; }
now()  { "$PY" -c 'import time; print(time.time())'; }

echo "== environment and data   (sweep=$SWEEP)"
if [ -x "$PY" ]; then pass "python: $PY"; else fail "no python at $PY (create the camelsPE env)"; fi
if v=$("$PY" -c "import torch, numpy, pandas, h5py, sklearn, scipy.spatial, scipy.stats, matplotlib, seaborn, tqdm
print('torch', torch.__version__, '| numpy', numpy.__version__, '| sklearn', sklearn.__version__, '| cuda', torch.cuda.is_available())" 2>&1); then
  pass "imports: $v"
else
  fail "imports: $(echo "$v" | tail -1)"
fi
if v=$("$PY" -c "import h5py; f = h5py.File('$DATA', 'r'); print(f['Parameters'].shape, len(f.keys()), 'datasets')" 2>&1); then
  pass "data: $DATA $v"
else
  fail "data not readable at $DATA: $(echo "$v" | tail -1)"
fi

echo "== finished pairs   (results=$RESULTS)"
n_pt=$(ls "$RESULTS"/pair_*/results/results.pt 2>/dev/null | wc -l | tr -d ' ')
n_csv=$(ls "$RESULTS"/pair_*/results/dual_r2_df.csv 2>/dev/null | wc -l | tr -d ' ')
if [ "$n_pt" = "$N_DONE" ] && [ "$n_csv" = "$N_DONE" ]; then
  pass "$n_pt finished pairs with results.pt and dual_r2_df.csv"
else
  fail "expected $N_DONE finished pairs, found $n_pt results.pt / $n_csv dual_r2_df.csv in $RESULTS"
fi

echo "== make_pairs.py"
mp=$("$PY" make_pairs.py --results-dir "$RESULTS" 2>&1); info "$mp"
if echo "$mp" | grep -q "^$N_DONE pairs finished, $N_TODO to train (0 new"; then
  pass "make_pairs: $N_DONE finished, $N_TODO to train, no new run.py"
else
  fail "make_pairs output differs from '$N_DONE pairs finished, $N_TODO to train (0 new ...)'"
fi
n_lines=$(grep -c . pairs.txt 2>/dev/null || echo 0)
missing=$(while read -r p; do [ -f "$p/run.py" ] || echo "$p"; done < pairs.txt)
already=$(while read -r p; do [ -f "$RESULTS/$p/results/results.pt" ] && echo "$p"; done < pairs.txt)
if [ "$n_lines" = "$N_TODO" ] && [ -z "$missing" ] && [ -z "$already" ]; then
  pass "pairs.txt: $n_lines pairs, each has run.py, none already trained"
else
  fail "pairs.txt: $n_lines lines; missing run.py: ${missing:-none}; already trained: ${already:-none}"
fi
PAIR=$(head -1 pairs.txt)

echo "== 5-epoch test of $PAIR   (output in $TMP)"
TIMEV=""; /usr/bin/time -v true > /dev/null 2>&1 && TIMEV=1   # GNU time: peak memory
run() {   # run <epochs> <out>
  local tm=(); [ -n "$TIMEV" ] && tm=(/usr/bin/time -v -o "$2.time")
  ENV_SETUP="export PATH=$(dirname "$PY"):\$PATH" SWEEP=$SWEEP RESULTS=$RESULTS CAMELS_DATA=$DATA \
    ${tm[@]+"${tm[@]}"} bash run_pair.sh "$PAIR" --epochs "$1" --out-dir "$2" > "$2.log" 2>&1
}
t0=$(now)
run 5 "$TMP/e5"
rc=$?; t5=$("$PY" -c "print($(now) - $t0)")
test_ok=0
if [ $rc = 0 ] && grep -q "\[pair\] DONE" "$TMP/e5.log"; then
  test_ok=1; pass "run_pair.sh finished (exit 0) in $(printf %.0f "$t5") s"
else
  fail "run_pair.sh exit $rc; last lines of $TMP/e5.log:"; tail -15 "$TMP/e5.log" | sed 's/^/        /'
fi
dev=$(grep -o "device=[a-z]*" "$TMP/e5.log" | head -1); info "$dev, $(grep -o "python=[^ ]*" "$TMP/e5.log")"
if v=$("$PY" - "$TMP/e5/dual_r2_df.csv" <<'EOF' 2>&1
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1])
need = {"case", "param", "r2_aligned", "r2_shuf_obs1", "r2_shuf_obs2"}
assert need <= set(d.columns), f"columns {list(d.columns)}"
assert len(d) == 7 * 35 and d.case.nunique() == 7 and d.param.nunique() == 35, f"{len(d)} rows"
assert np.isfinite(d[sorted(need - {"case", "param"})].values).all(), "NaN/inf R2"
print(f"{len(d)} rows (7 cases x 35 params), R2 finite")
EOF
); then pass "dual_r2_df.csv: $v"; else fail "dual_r2_df.csv: $(echo "$v" | tail -1)"; fi
if [ -f "$TMP/e5/results.pt" ]; then pass "results.pt written"; else fail "no results.pt in $TMP/e5"; fi
if [ ! -e "$RESULTS/$PAIR/results" ]; then pass "real results folder untouched ($RESULTS/$PAIR/results absent)"
else fail "$RESULTS/$PAIR/results exists: a test may have written there, delete it before submitting"; fi
if [ $test_ok = 0 ]; then
  info "memory and timing skipped: the test run failed"
elif [ -f "$TMP/e5.time" ]; then
  rss=$(awk -F: '/Maximum resident/ {print int($2/1024)}' "$TMP/e5.time"); info "peak memory ${rss} MB (sweep.sub requests 2 GB)"
  [ "${rss:-0}" -lt 1800 ] && pass "memory fits request_memory = 2 GB" || fail "peak ${rss} MB is close to/over 2 GB: raise request_memory"
fi

if [ $test_ok = 1 ]; then
echo "== timing: warm 5-epoch run vs 105-epoch run (the first run above pays one-time startup costs)"
t0=$(now); run 5 "$TMP/t5"; ta=$("$PY" -c "print($(now) - $t0)")
t0=$(now); run 105 "$TMP/t105"; tb=$("$PY" -c "print($(now) - $t0)")
est=$("$PY" -c "ta, tb = $ta, $tb; per = max(tb - ta, 0) / 100; print(f'{(ta + 1495 * per) / 60:.0f} min per pair ({per * 1000 / 7:.0f} ms per epoch per network)')")
info "5 epochs $(printf %.0f "$ta") s, 105 epochs $(printf %.0f "$tb") s  ->  full 1500 epochs: about $est"
fi

echo "== condor"
if command -v condor_submit > /dev/null; then
  pass "condor_submit: $(command -v condor_submit)"
  mkdir -p "$RESULTS/logs"
  if dry=$(condor_submit -dry-run "$TMP/dry.ad" sweep.sub 2>&1); then
    pass "condor_submit -dry-run: $(echo "$dry" | grep -i "job(s)" | tr -s ' ')"
    n_args=$(grep -c "^Args" "$TMP/dry.ad" 2>/dev/null || echo "?"); info "jobs with Args in dry-run ad: $n_args (expect $N_TODO)"
    grep -m3 -E "^(Args|Iwd|Cmd|RequestCpus|RequestMemory) " "$TMP/dry.ad" | sed 's/^/        /'
  else
    fail "condor_submit -dry-run: $(echo "$dry" | tail -3)"
  fi
  info "slots (count, cpus, memory MB, partitionable):"
  condor_status -af Cpus Memory PartitionableSlot 2>/dev/null | sort | uniq -c | sed 's/^/        /'
else
  fail "condor_submit not on PATH"
fi

echo
if [ $fails = 0 ]; then echo "ALL CHECKS PASSED. Test output kept in $TMP"; else echo "$fails CHECK(S) FAILED. Test output kept in $TMP"; fi
exit $fails

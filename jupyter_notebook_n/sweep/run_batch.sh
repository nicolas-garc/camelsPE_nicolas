#!/usr/bin/env bash
# Train every pair listed in a batch file, then build and execute its analysis notebook.
#
#   export CAMELS_DATA=/path/to/data_L50_TNG_v3.hdf5
#   nohup bash run_batch.sh logs/batch_19_26.txt > logs/batch.out 2>&1 &
#
# Uses whatever `python` / `jupyter` are on PATH (activate the environment first).
# Pairs that already have results/results.pt are skipped, so rerunning resumes.
set -u
cd "$(dirname "$0")"
LIST="${1:?usage: run_batch.sh <file with one pair directory per line>}"
mkdir -p logs

echo "=== batch $LIST started $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname) ===" >> logs/index.log
while read -r P; do
  [ -z "$P" ] && continue
  if [ -f "$P/results/results.pt" ]; then
    echo "=== $P SKIP (results.pt exists) ===" >> logs/index.log
    continue
  fi
  echo "=== $P START $(date -u +%H:%M:%S) ===" >> logs/index.log
  if python "$P/run.py" > "logs/$P.log" 2>&1; then
    echo "=== $P OK $(date -u +%H:%M:%S) ===" >> logs/index.log
  else
    echo "=== $P FAIL rc=$? $(date -u +%H:%M:%S) ===" >> logs/index.log
  fi
done < "$LIST"

python generate_analysis_notebook.py >> logs/index.log 2>&1
python generate_sbi_review.py >> logs/index.log 2>&1
while read -r P; do
  [ -f "$P/results/results.pt" ] && [ -f "$P/analysis.ipynb" ] || continue
  if jupyter nbconvert --to notebook --inplace --execute \
       --ExecutePreprocessor.timeout=600 "$P/analysis.ipynb" > "logs/${P}_analysis.log" 2>&1; then
    echo "--- $P analysis OK ---" >> logs/index.log
  else
    echo "--- $P analysis FAIL ---" >> logs/index.log
  fi
done < "$LIST"
echo "=== batch $LIST finished $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >> logs/index.log

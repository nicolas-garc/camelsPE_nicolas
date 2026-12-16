"""Train one observable pair again with a given training seed: one repeat of the sweep.

The train/val/test split stays the sweep's (seed 0); only the training changes
(initial weights, batches, noise draws, dropout). The scatter of the R2 values
over repeats is therefore the network-to-network error of each case.

    python run_repeat.py pair_27_MBH_Mh_s61__MBH_Mh_s90 3
    python run_repeat.py pair_27_MBH_Mh_s61__MBH_Mh_s90 3 --epochs 5 --out-dir /tmp/test_repeat

Results go to repeats/<pair_dir>/seed_<seed>/ next to this script, or --out-dir
(run_repeat.sh puts them in the data folder on tehanu).
"""
import argparse
import os

from _pair_pipeline import run_pair
from make_pairs import PAIR_RE

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pair_dir", help="a pair folder name, e.g. pair_27_MBH_Mh_s61__MBH_Mh_s90")
    ap.add_argument("seed", type=int, help="training seed")
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--out-dir", default=None,
                    help="default: repeats/<pair_dir>/seed_<seed> next to this script")
    a = ap.parse_args()

    m = PAIR_RE.match(a.pair_dir)
    if m is None:
        ap.error(f"not a pair folder name: {a.pair_dir}")
    out_dir = a.out_dir or os.path.join(HERE, "repeats", a.pair_dir, f"seed_{a.seed}")
    run_pair(obs_a=m.group(2), obs_b=m.group(3), out_dir=out_dir, epochs=a.epochs, train_seed=a.seed)

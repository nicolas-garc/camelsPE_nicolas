# What pairs of observables know about each parameter

Code for the figures and numbers in the document *How pairs of observables share
information about CAMELS parameters*.

For each pair of observables and each parameter we compare three R² values: A alone,
B alone, and both together.

| Class | Rule |
|---|---|
| Uninformative | the better single R² and the combined R² are both below 0.10 |
| Sufficient | informative, but combining gains less than 0.075 |
| Complementary | informative, and combining gains at least 0.075 |

Gain is the combined R² minus the better single R².

## Run it

Run from this folder. Figures 1–3 use the tables already in `data/`, so no training is needed:

    python make_figures.py

After training more pairs, rebuild the tables first:

    python classify_pairs.py --sweep-dir /path/to/trained/sweep

Figures 4–6 also need the trained networks and the data file:

    export CAMELS_DATA=/path/to/data_L50_TNG_v3.hdf5
    python make_figures.py --attractors --sweep-dir /path/to/trained/sweep

Needs numpy, pandas and matplotlib; Figures 4–6 also need torch, h5py and Pillow.

## Limits

- Each network was trained with one random seed, so there are no error bars.
- The chance rates come from parameters picked because their R² never reaches 0.20 in this
  same sweep. They are a guide, not an independent test.
- R² is computed in physical units, which can go below zero for log-scaled parameters.

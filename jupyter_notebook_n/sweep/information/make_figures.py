"""Draw the figures of the pair-information document into figures/.

Figures 1-3 need only the tables in data/. Figures 4-6 (attractor maps) also need
the trained networks (results.pt) and the CAMELS data file, so they are drawn only
with --attractors.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

from classify_pairs import DATA, GAIN_MIN, HERE, NULL_MAX, R2_MIN, never_learned

FIGS = os.path.join(HERE, "figures")
STYLE = {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
         "font.family": "DejaVu Sans", "savefig.dpi": 200, "figure.facecolor": "white",
         "legend.frameon": False}
LIGHT, GREY, BLUE, DARK = "#cfcfcf", "#8a8a8a", "#1f5fbf", "#222222"

OBS_ORDER = ["MBH_Mh_s61", "MBH_Mh_s90", "Mg_Mh_s61", "Mg_Mh_s90", "Ms_Mh_s61", "Ms_Mh_s90",
             "Rs_Ms_s61", "Rs_Ms_s90", "SFR_Ms_s61", "SFR_Ms_s90", "Zs_Ms_s61", "Zs_Ms_s90",
             "SFRH_100Myr"]

# figure number and class -> two (pair, parameter) examples
EXAMPLES = {
    "fig4_uninformative": [("pair_16_MBH_Mh_s61__Ms_Mh_s61", 3), ("pair_01_MBH_Mh_s61__SFR_Ms_s90", 1)],
    "fig5_sufficient": [("pair_16_MBH_Mh_s61__Ms_Mh_s61", 6), ("pair_01_Mg_Mh_s90__Rs_Ms_s90", 0)],
    "fig6_complementary": [("pair_05_Rs_Ms_s90__Zs_Ms_s90", 11), ("pair_12_Ms_Mh_s61__SFR_Ms_s61", 7)],
}


def save(fig, name, **kw):
    fig.savefig(os.path.join(FIGS, name + ".png"), **kw)
    plt.close(fig)
    print("wrote", name)


def fig1_thresholds(R):
    null = never_learned(R)
    N, O = R[R.p.isin(null)], R[~R.p.isin(null)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    bins = np.arange(-0.3, 0.95, 0.025)
    a.hist(np.r_[N.rA, N.rB, N.rAB], bins=bins, color=LIGHT, label=f"{len(null)} θ: R² never reaches {NULL_MAX:.2f}")
    a.hist(np.r_[O.rA, O.rB, O.rAB], bins=bins, histtype="step", color=BLUE, lw=1.4,
           label=f"{R.p.nunique() - len(null)} θ: R² reaches {NULL_MAX:.2f} at least once")
    a.set(xlabel="R²", ylabel="count")
    a.set_title("a   Any R² (single or combined)", loc="left", fontsize=11)
    a.legend(fontsize=9, loc="center right", handlelength=1.1, handletextpad=0.5)
    bins = np.arange(-0.12, 0.68, 0.0125)
    b.hist(N.g, bins=bins, color=LIGHT)
    b.hist(O.g, bins=bins, histtype="step", color=BLUE, lw=1.4)
    b.set_xlabel("gain = combined R² − stronger single R²")
    b.set_title("b   Gain from combining", loc="left", fontsize=11)
    for ax, x, label in ((a, R2_MIN, f"{R2_MIN:.2f}"), (b, GAIN_MIN, f"{GAIN_MIN}")):
        ax.axvline(x, c=DARK, ls="--", lw=1)
        ax.text(x + 0.01, ax.get_ylim()[1] * 0.92, label, fontsize=10)
    fig.tight_layout()
    save(fig, "fig1_thresholds")


def fig2_classes(R):
    lo = -0.32
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.add_patch(Rectangle((lo, lo), R2_MIN - lo, R2_MIN - lo, fc="#f0f0f0", ec="none", zorder=0))
    l1, = ax.plot([lo, 1], [lo, 1], c=DARK, lw=1, zorder=1, label="y = x")
    l2, = ax.plot([lo, 1 - GAIN_MIN], [lo + GAIN_MIN, 1], c=DARK, lw=.8, ls="--", zorder=1,
                  label=f"y = x + {GAIN_MIN}")
    points = []
    for z, (cls, color, size) in enumerate((("Uninformative", LIGHT, 8), ("Sufficient", GREY, 14),
                                            ("Complementary", BLUE, 22)), start=2):
        d = R[R.cls == cls]
        points.append(ax.scatter(d.s.clip(lower=-.3), d.rAB.clip(lower=-.3), s=size, c=color,
                                 lw=0, zorder=z, label=f"{cls} ({len(d)})"))
    pk = R[R.cls == "Complementary"].nlargest(1, "g").iloc[0]
    strip = lambda o: o.rsplit("_s", 1)[0] if o.endswith(("_s61", "_s90")) else o
    ax.annotate(f"θ{pk.p}: {strip(pk.o1)} + {strip(pk.o2)}", xy=(pk.s, pk.rAB), xytext=(.25, .93),
                fontsize=9.5, arrowprops=dict(arrowstyle="-", lw=.7))
    ax.set(xlim=(lo, 1), ylim=(lo, 1), aspect="equal",
           xlabel="R², stronger observable alone", ylabel="R², observables combined")
    ax.add_artist(ax.legend(handles=[l1, l2, Patch(fc="#f0f0f0", label=f"both R² < {R2_MIN:.2f}")],
                            loc="upper left", fontsize=9.5))
    ax.legend(handles=points, loc="lower right", fontsize=9.5, markerscale=1.3)
    save(fig, "fig2_classes", bbox_inches="tight", pad_inches=.15)


def fig3_heatmap(S):
    M = S.loc[OBS_ORDER].values
    fig, ax = plt.subplots(figsize=(13, 5.2))
    im = ax.imshow(np.clip(M, 0, .9), cmap="Blues", vmin=0, vmax=.9, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        if v >= .2:
            ax.text(j, i, f"{v:.2f}"[1:], ha="center", va="center", fontsize=7,
                    color="white" if v > .55 else "black")
    for j, i in enumerate(M.argmax(axis=0)):
        if M[i, j] >= .2:
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="k", lw=1.3))
    for y in (1.5, 3.5, 5.5, 7.5, 9.5, 11.5):
        ax.axhline(y, c="white", lw=2.5)
    ax.set_xticks(range(M.shape[1]), [f"θ{k}" for k in S.columns], fontsize=8.5, rotation=90)
    ax.set_yticks(range(len(OBS_ORDER)), OBS_ORDER)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.02, pad=.01)
    cb.set_label("R², observable alone")
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "fig3_single_observables")


def attractor_maps(sweep_dir):
    sys.path.insert(0, os.path.dirname(HERE))
    import _analyze_helpers as ah
    from PIL import Image
    plt.show = lambda *a, **k: None
    for name, examples in EXAMPLES.items():
        panels = []
        for pair, p in examples:
            ctx = ah.load_pair(results_path=os.path.join(sweep_dir, pair, "results", "results.pt"))
            fig, _ = ctx.plots.plot_prediction_attractor_map(param=p, figsize=(6, 5.6))
            ax = fig.axes[0]
            for t in list(ax.texts):
                if "closer to" in t.get_text():
                    t.remove()
            ax.set_title(f"θ{p}:  A = {ctx.obs1},  B = {ctx.obs2}", fontsize=11)
            tmp = os.path.join(FIGS, f"_{name}_{p}.png")
            fig.savefig(tmp, dpi=160, bbox_inches="tight")
            plt.close(fig)
            with Image.open(tmp) as im:
                panels.append(im.convert("RGB"))
            os.remove(tmp)
        out = Image.new("RGB", (sum(i.width for i in panels) + 40, max(i.height for i in panels)), "white")
        out.paste(panels[0], (0, 0))
        out.paste(panels[1], (panels[0].width + 40, 0))
        out.save(os.path.join(FIGS, name + ".png"))
        print("wrote", name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--attractors", action="store_true", help="also draw Figures 4-6")
    ap.add_argument("--sweep-dir", default=os.path.dirname(HERE),
                    help="folder holding the trained pair_*/results (Figures 4-6 only)")
    a = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    R = pd.read_csv(os.path.join(DATA, "pair_information.csv"))
    S = pd.read_csv(os.path.join(DATA, "single_observable_r2.csv"), index_col=0)
    with plt.rc_context(STYLE):
        fig1_thresholds(R)
        fig2_classes(R)
        fig3_heatmap(S)
    if a.attractors:
        attractor_maps(os.path.expanduser(a.sweep_dir))

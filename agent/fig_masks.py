"""Masks lost per fight, by attempt, on the four held-out bosses (same style and colors as figures.py fig_a).

usage: python fig_masks.py runs/heldout/results.jsonl out.png
A lost fight counts every mask (9). Equal weight per boss; shaded = 95% bootstrap CI over series.
"""
import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURF, INK, INK2, GRID = "#191919", "#efefef", "#9c9c9c", "#2e2e2e"
COL = {"learn": "#338ced", "learn_reset": "#e24d8b", "generic": "#d28e05", "reflex": "#00a888", "facetank": "#e76624"}
NAME = {"learn": "Learned prediction + planner (memory kept)", "learn_reset": "Learned prediction + planner (memory wiped)",
        "generic": "Reflexes + planner", "reflex": "Reflexes, fixed rule", "facetank": "Never dodges (walk up and swing)"}
SHORT = {"learn": "Learned, memory kept", "learn_reset": "Learned, memory wiped", "generic": "Reflexes + planner",
         "reflex": "Reflexes, fixed rule", "facetank": "Never dodges"}
BOSSES = ("broken_vessel", "dung_defender", "hive_knight", "traitor_lord")
RNG = np.random.default_rng(7)


def load(path):
    S = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        S[(r["boss"], r["series_seed"], r["arm"])][r["attempt"]] = r["masks_lost"]
    return S


def curve_ci(S, arm, n_boot=4000):
    per = {}
    for b in BOSSES:
        ser = [d for (bb, _, a), d in S.items() if bb == b and a == arm and len(d) == 5]
        per[b] = np.array([[d[t] for t in range(5)] for d in ser], float)
    est = np.mean([m.mean(axis=0) for m in per.values()], axis=0)
    boots = np.zeros((n_boot, 5))
    for m in per.values():
        boots += m[RNG.integers(0, len(m), size=(n_boot, len(m)))].mean(axis=1)
    boots /= len(per)
    return est, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0), min(len(m) for m in per.values())


def main(src, out):
    S = load(src)
    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=15)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    x = np.arange(1, 6)
    ends, n_min = [], None
    for arm in ("learn", "learn_reset", "generic", "reflex", "facetank"):
        est, lo, hi, n = curve_ci(S, arm)
        n_min = n if n_min is None else min(n_min, n)
        ax.fill_between(x, lo, hi, color=COL[arm], alpha=0.10, linewidth=0)
        ax.plot(x, est, color=COL[arm], linewidth=3, marker="o", markersize=9, markeredgecolor=SURF,
                markeredgewidth=2, label=NAME[arm])
        ends.append([est[-1], arm])
    ends.sort()
    last = -1.0
    for y, arm in ends:
        y = max(y, last + 0.38)
        last = y
        ax.text(5.12, y, SHORT[arm], color=INK, fontsize=16, va="center")
    ax.set_xlim(0.8, 6.3)
    ax.set_ylim(0, 9.4)
    ax.set_xticks(x)
    ax.set_yticks(range(0, 10))
    ax.set_xlabel("Attempt number on a held-out boss", color=INK2, fontsize=17)
    ax.set_ylabel("Masks lost per fight (out of 9)", color=INK2, fontsize=17)
    ax.set_title("Held-out bosses: masks lost per fight, by attempt", color=INK, fontsize=26, loc="left", pad=18)
    fig.text(0.01, 0.012, f"4 held-out bosses, equal weight; a lost fight counts all 9 masks. Shaded = 95% bootstrap CI "
             f"over series (n >= {n_min} series per boss per agent). Simulator.", color=INK2, fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

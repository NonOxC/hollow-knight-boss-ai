"""Video figures (1920x1080 PNG, dark surface to match the replay clips). Static: a video frame cannot hover.
Palette: the dataviz reference palette's dark steps, validated (node validate_palette.js, 6 slots, dark: all checks
pass; worst adjacent CVD dE 10.1). Colour follows the agent, fixed order, never re-assigned:
  learn = blue, facetank = orange, reflex = aqua, generic = yellow, learn_reset = magenta, perfect = green.
usage: python figures.py RESULTS.jsonl OUTDIR [--perfect PERFECT_RESULTS.jsonl] [--title-suffix TEXT]
  figA_learning_curve.png  win rate by attempt (equal boss weights) with 95% bootstrap CIs over series
  figB_ladder.png          attempt-1 win rate per agent: the information ladder at first contact (+ perfect)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURF, INK, INK2, GRID = "#191919", "#efefef", "#9c9c9c", "#2e2e2e"
COL = {"learn": "#338ced", "facetank": "#e76624", "reflex": "#00a888", "generic": "#d28e05",
       "learn_reset": "#e24d8b", "perfect": "#0aac23"}
NAME = {"learn": "Learner (memory across attempts)", "learn_reset": "Learner, memory wiped each attempt",
        "generic": "Generic motion predictor (no attack maps)", "facetank": "Never dodges (walk up and swing)",
        "reflex": "Reflex dodger", "perfect": "Perfect foresight (cheats)"}
SHORT = {"learn": "Learner", "learn_reset": "Learner, reset", "generic": "Generic", "facetank": "Never dodges",
         "reflex": "Reflex", "perfect": "Perfect foresight"}
RNG = np.random.default_rng(7)


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=15)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def load(path):
    S = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        S[(r["boss"], r["series_seed"], r["arm"])][r["attempt"]] = r["win"]
    return S


def curve_ci(S, arm, bosses, n_boot=4000):
    """Win rate by attempt, equal weight per boss; 95% CI by stratified bootstrap over series."""
    per = {}
    for b in bosses:
        ser = [d for (bb, _, a), d in S.items() if bb == b and a == arm and len(d) == 5]
        if ser:
            per[b] = np.array([[d[t] for t in range(5)] for d in ser], float)
    if not per:
        return None
    est = np.mean([m.mean(axis=0) for m in per.values()], axis=0)
    boots = np.zeros((n_boot, 5))
    for m in per.values():
        idx = RNG.integers(0, len(m), size=(n_boot, len(m)))
        boots += m[idx].mean(axis=1)
    boots /= len(per)
    return est, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0), \
        min(len(m) for m in per.values())


def fig_a(S, bosses, out, suffix="", title=None, foot=None, legend_at=(0.0, 0.315)):
    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(SURF)
    style(ax)
    x = np.arange(1, 6)
    ends = []
    n_min = None
    for arm in ("learn", "learn_reset", "generic", "reflex", "facetank"):
        c = curve_ci(S, arm, bosses)
        if c is None:
            continue
        est, lo, hi, n = c
        n_min = n if n_min is None else min(n_min, n)
        ax.fill_between(x, lo, hi, color=COL[arm], alpha=0.10, linewidth=0)
        ax.plot(x, est, color=COL[arm], linewidth=3, marker="o", markersize=9,
                markeredgecolor=SURF, markeredgewidth=2, label=NAME[arm])
        ends.append([est[-1], arm])
    ends.sort()                                   # direct labels at the right end, nudged apart
    last = -1.0
    for y, arm in ends:
        y = max(y, last + 0.045)
        last = y
        ax.text(5.12, y, SHORT[arm], color=INK, fontsize=16, va="center")
    ax.set_xlim(0.8, 5.9)
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xlabel("Attempt number on a held-out boss", color=INK2, fontsize=17)
    ax.set_ylabel("Win rate (mortal fights)", color=INK2, fontsize=17)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title or f"Held-out bosses: win rate by attempt{suffix}", color=INK, fontsize=26, loc="left", pad=18)
    leg = ax.legend(loc="center left", bbox_to_anchor=legend_at, frameon=False, fontsize=15, labelcolor=INK)
    fig.text(0.01, 0.012, foot or (f"{len(bosses)} held-out bosses, equal weight; shaded = 95% bootstrap CI over "
             f"series (n >= {n_min} series per boss per agent). Simulator (Windows)."),
             color=INK2, fontsize=13)
    del leg
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


def fig_b(S, bosses, out, perfect=None, suffix=""):
    rows = []
    for arm in ("facetank", "reflex", "generic", "learn_reset", "learn"):
        c = curve_ci(S, arm, bosses)
        if c is not None:
            rows.append((arm, c[0][0], c[1][0], c[2][0]))
    if perfect is not None:
        c = None
        per = {}
        for (b, _, a), d in perfect.items():
            if a == "perfect" and b in bosses and 0 in d:
                per.setdefault(b, []).append(d[0])
        if per:
            est = float(np.mean([np.mean(v) for v in per.values()]))
            rows.append(("perfect", est, None, None))
    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(SURF)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ys = np.arange(len(rows))[::-1]
    for y, (arm, est, lo, hi) in zip(ys, rows):
        ax.barh(y, est, height=0.55, color=COL[arm], edgecolor=SURF, linewidth=2)
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=INK, linewidth=2)
        ax.text(est + 0.015, y + 0.3, f"{est:.0%}", color=INK, fontsize=16, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([NAME[r[0]] for r in rows], color=INK, fontsize=16)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Win rate on the FIRST attempt against a held-out boss", color=INK2, fontsize=17)
    ax.set_title(f"What each kind of prediction is worth{suffix}", color=INK, fontsize=26, loc="left", pad=18)
    note = "Held-out bosses, equal weight; white bars = 95% bootstrap CI over series (32 per boss per agent)."
    if perfect is not None:
        note += " Perfect foresight clones the simulator (impossible in the real game): descriptive, 4 series per boss."
    fig.text(0.01, 0.012, note, color=INK2, fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


def fig_c(belief_dir, out, exclude=()):
    """Prediction quality by attempt on held-out bosses: AUC of P(hazard at the knight 0.3 s ahead), one thin line
    per boss (labelled), bold line = mean. Face-tank fights so every attack is observed; seeds 900000 (descriptive)."""
    files = sorted(Path(belief_dir).glob("*.json"))
    curves = {}
    for fn in files:
        if fn.stem in exclude:
            continue
        d = json.load(open(fn))
        curves[fn.stem] = [r["lead18"]["all"]["auc"] for r in sorted(d, key=lambda r: r["attempt"])]
    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(SURF)
    style(ax)
    x = np.arange(1, 6)
    nice = {"broken_vessel": "Broken Vessel", "dung_defender": "Dung Defender", "traitor_lord": "Traitor Lord",
            "hive_knight": "Hive Knight", "enraged_guardian": "Enraged Guardian"}
    ends = []
    for b, c in curves.items():
        ax.plot(x, c, color=INK2, linewidth=2, alpha=0.8)
        ends.append([c[-1], nice.get(b, b)])
    mean = np.mean(np.array(list(curves.values()), float), axis=0)
    ax.plot(x, mean, color=COL["learn"], linewidth=4, marker="o", markersize=10, markeredgecolor=SURF,
            markeredgewidth=2, label=f"Mean over {len(curves)} held-out bosses")
    ends.sort()
    last = -1.0
    for y, name in ends:
        y = max(y, last + 0.022)
        last = y
        ax.text(5.08, y, name, color=INK2, fontsize=15, va="center")
    ax.text(5.08, mean[-1] + 0.0, "", color=INK)
    ax.axhline(0.5, color=GRID, linewidth=2, linestyle=(0, (4, 4)))
    ax.text(1.0, 0.51, "chance", color=INK2, fontsize=14)
    ax.set_xlim(0.8, 5.9)
    ax.set_ylim(0.45, 1.0)
    ax.set_xticks(x)
    ax.set_xlabel("Attempt on the boss", color=INK2, fontsize=17)
    ax.set_ylabel("Prediction quality (AUC), 0.3 s ahead", color=INK2, fontsize=17)
    ax.set_title("Prediction quality (AUC, 0.3 s ahead) by attempt", color=INK,
                 fontsize=26, loc="left", pad=18)
    ax.legend(loc="lower right", frameon=False, fontsize=15, labelcolor=INK)
    fig.text(0.01, 0.012, "AUC of the belief's P(hitbox overlaps the knight 0.3 s later) vs what happened; 1 fight per "
             "attempt per boss (face-tank fights, seeds 9000000-9000004), descriptive. Simulator.", color=INK2,
             fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


def main():
    if sys.argv[1] == "--rehearsal":
        S = load(sys.argv[2])
        S = {k: v for k, v in S.items() if k[0] == "troupe_master_grimm"}
        fig_a(S, ["troupe_master_grimm"], Path(sys.argv[3]) / "figR_grimm_rehearsal.png",
              title="Troupe Master Grimm from empty memory (simulator rehearsal): win rate by attempt",
              foot="16 series per agent, 5 attempts each, memory empty at the start; shaded = 95% bootstrap CI. "
                   "Simulator rehearsal; chose the real-game showcase boss.",
              legend_at=(0.45, 0.25))
        print("wrote figR")
        return
    excl = tuple(sys.argv[sys.argv.index("--exclude") + 1].split(",")) if "--exclude" in sys.argv else ()
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    if sys.argv[1] == "--belief":
        fig_c(sys.argv[2], Path(sys.argv[3]) / f"figC_belief{tag}.png", excl)
        print("wrote figC")
        return
    S = load(sys.argv[1])
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    perfect = load(sys.argv[sys.argv.index("--perfect") + 1]) if "--perfect" in sys.argv else None
    suffix = sys.argv[sys.argv.index("--title-suffix") + 1] if "--title-suffix" in sys.argv else ""
    S = {k: v for k, v in S.items() if k[0] not in excl}
    bosses = sorted({k[0] for k in S})
    fig_a(S, bosses, outdir / f"figA_learning_curve{tag}.png", suffix, **({"legend_at": (0.0, 0.80)} if excl else {}))
    fig_b(S, bosses, outdir / f"figB_ladder{tag}.png", perfect, suffix)
    print("wrote", outdir)


if __name__ == "__main__":
    main()

"""Macro-actions and their kinematic path templates (recorded from the sim), and the candidate paths the onset
decision rule scores.

Escape macros (phase2/online_planning/common.py MACROS / macro_input, reused): open-loop inputs for a fixed number of
frames relative to the boss direction at macro start, then the engage controller resumes.
Templates: knight transform displacement per frame (dx along the toward-the-boss direction, dy) for TEMPLATE_FRAMES
frames after the macro starts from standing on the ground, with no input after the macro's own frames. Recorded in
the sim (record_templates): median over clean executions (no hurt, no lockout, no wall within reach).

Engage (control.Engage = the no-dodge heuristic's decision logic): per 6-frame window, run toward the boss if
|bx - kx| > 2.5 else turn to face and press attack on frames 0-1. In a candidate path the boss is assumed to stay at
its onset position; runs use the recorded run displacement per frame; swings happen at window starts when in range
and the attack cooldown (ATTACK_COOLDOWN_TIME 0.41 s, plus the measured press-to-swing latency) has elapsed.

A candidate = (macro, delay): engage for `delay` s, then the macro, then engage; ("engage", 0) = never deviate.
compose() returns per-frame knight offsets (x toward, y), swing press frames and the frames with shadow-dash
immunity; to_masks() turns them into flattened cell masks (hazard path per frame type, one mask per swing).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from . import grid as G
from .recorder import KNIGHT_BOX_REL

_OP = Path(__file__).resolve().parents[1] / "phase2" / "online_planning"
if str(_OP) not in sys.path:
    sys.path.insert(0, str(_OP))
from common import MACROS as _MACROS, macro_input  # noqa: E402  (reused, phase 2)

ESC = {k: v for k, v in _MACROS.items() if k != "stay"}     # name -> frames
DELAYS = (0.0, 0.2, 0.4, 0.6)
CANDIDATES = [("engage", 0.0)] + [(m, d) for d in DELAYS for m in ESC]
TEMPLATE_FRAMES = G.NT * 6                                  # 90 frames = 1.5 s
RANGE = 2.5
DEC, PRESS = 6, 2
SWING_LAG = 2           # slash collider enabled 2 frames after the press (measured, probe)
SWING_LEN = 5           # NailSlash: live fixed steps 1-5
SLASH_REL = (0.0, -1.47, 3.28, 1.18)    # Slash AABB relative to the knight transform when facing right (measured)
ATTACK_CD = 0.41
DASH_TIME = 0.25
TEMPLATE_PATH = Path(__file__).resolve().parent / "data" / "templates.json"


def load_templates(path: Path = TEMPLATE_PATH) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: np.asarray(v, float) for k, v in d["paths"].items()}, d


def compose(T: dict, cand, D0: float, attack_cd: float, shadow_cd: float, dash_ok: bool,
            xlim=(-1e9, 1e9)):
    """Per-frame (x_toward, y) offsets of the knight transform for TEMPLATE_FRAMES frames, swing press frames
    (with facing sign +1 toward / -1 away along the onset toward-axis), shadow-immune frame flags, and feasibility.
    D0 = |bx0 - kx0| at onset; x is measured along the onset toward-axis (boss at x = D0). xlim = (lo, hi): the
    walls along that axis (from raycasts at the decision), the path is clamped to them."""
    lo, hi = xlim
    name, delay = cand
    nf = TEMPLATE_FRAMES
    xs = np.zeros(nf)
    ys = np.zeros(nf)
    immune = np.zeros(nf, bool)
    swings = []
    run = T["toward"]
    step_run = float(run[min(30, len(run) - 1), 0] - run[min(29, len(run) - 1), 0])   # steady run speed per frame
    m_start = int(round(delay * 60)) if name != "engage" else nf + 1
    if name != "engage":
        if name.startswith("dash") and not dash_ok and delay < 0.6 - 1e-9:
            return None
    m_len = ESC.get(name, 0)
    tpl = T.get(name)
    x = 0.0
    cd = attack_cd
    k = DEC          # frame within the engage window; DEC -> decide at the next engage frame
    act = None
    for i in range(nf):
        if m_start <= i:
            # inside the macro (or its no-input tail): template increments; engage resumes after m_len frames
            j = i - m_start
            if j < m_len:
                dx = tpl[j + 1, 0] - tpl[j, 0]
                x = min(hi, max(lo, x + dx))
                xs[i] = x
                ys[i] = tpl[j + 1, 1]
                if name.startswith("dash") and shadow_cd - i / 60.0 <= 0 and j < int(DASH_TIME * 60):
                    immune[i] = True
                cd -= 1 / 60
                continue
            ys[i] = tpl[min(j + 1, len(tpl) - 1), 1]
            if j == m_len:
                k = DEC
        # engage
        if k >= DEC:
            rel = D0 - x
            act = ("toward", 1.0 if rel >= 0 else -1.0) if abs(rel) > RANGE else ("attack", 1.0 if rel >= 0 else -1.0)
            k = 0
            if act[0] == "attack" and cd <= 0:
                swings.append((i, act[1]))
                cd = ATTACK_CD
        if act[0] == "toward":
            x = min(hi, max(lo, x + act[1] * step_run))
        xs[i] = x
        cd -= 1 / 60
        k += 1
    return xs, ys, immune, swings


def to_masks(path, bxy0, bface, kxy0, inv_left: float = 0.0):
    """Flattened (NT*NX*NY) boolean masks: hazard path cells per frame type (2, NFLAT) and per-swing slash cells
    [(slices, mask (2, NFLAT))]. Slices fully inside the knight's remaining i-frames or shadow-dash immunity are
    left empty (P(hit) = 0 there)."""
    xs, ys, immune, swings = path
    d = 1.0 if bxy0[0] >= kxy0[0] else -1.0          # world direction toward the boss at onset
    s0 = -d
    sg = (bface, s0)
    origin = (bxy0, kxy0)
    hz = np.zeros((2, G.NT, G.NX, G.NY), bool)
    for j in range(G.NT):
        fr = slice(6 * j, 6 * j + 6)
        live = ~immune[fr]
        tt = (np.arange(6 * j, 6 * j + 6) + 1) / 60.0
        live &= tt > inv_left
        if not live.any():
            continue
        wx = kxy0[0] + d * xs[fr][live]
        wy = kxy0[1] + ys[fr][live]
        x0, x1 = wx.min() + KNIGHT_BOX_REL[0], wx.max() + KNIGHT_BOX_REL[2]
        y0, y1 = wy.min() + KNIGHT_BOX_REL[1], wy.max() + KNIGHT_BOX_REL[3]
        for f in (0, 1):
            ax, ay = G.to_frame(origin[f], sg[f], x0, y0)
            bx, by = G.to_frame(origin[f], sg[f], x1, y1)
            G.raster_aabb(hz[f, j], min(ax, bx), ay, max(ax, bx), by)
    sw = []
    for (i, fsign) in swings:
        a, b = i + SWING_LAG, i + SWING_LAG + SWING_LEN
        sl = sorted({q // 6 for q in range(a, b) if q // 6 < G.NT})
        if not sl:
            continue
        m = np.zeros((2, G.NT, G.NX, G.NY), bool)
        q = min(i, len(xs) - 1)
        wx = kxy0[0] + d * xs[q]
        wy = kxy0[1] + ys[q]
        dirw = d * fsign
        if dirw > 0:
            x0, x1 = wx + SLASH_REL[0], wx + SLASH_REL[2]
        else:
            x0, x1 = wx - SLASH_REL[2], wx - SLASH_REL[0]
        y0, y1 = wy + SLASH_REL[1], wy + SLASH_REL[3]
        for f in (0, 1):
            ax, ay = G.to_frame(origin[f], sg[f], x0, y0)
            bx, by = G.to_frame(origin[f], sg[f], x1, y1)
            for j in sl:
                G.raster_aabb(m[f, j], min(ax, bx), ay, max(ax, bx), by)
        sw.append(m.reshape(2, -1))
    return hz.reshape(2, -1), sw


def predicted_world(path, kxy0, bxy0):
    """Predicted world knight transform per slice midpoint (frame 6j+3) for validation."""
    xs, ys = path[0], path[1]
    d = 1.0 if bxy0[0] >= kxy0[0] else -1.0
    return [(kxy0[0] + d * xs[6 * j + 2], kxy0[1] + ys[6 * j + 2]) for j in range(G.NT)]

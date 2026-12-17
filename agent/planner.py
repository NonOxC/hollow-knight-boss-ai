"""Phase 10, component D: receding-horizon planner (textbook Ch 9: online planning, open-loop search re-planned every
0.1 s) over short input primitives, rolled out with the exact knight model (km.py) against the belief (belief.py).

Primitives (6 frames = 0.1 s), relative to the boss direction at the decision:
  stand / toward / away  x  jump released / jump held,  plus  dash toward / dash away (press on frame 0, then hold the
  direction; the dash itself lasts 0.25 s and cannot be cancelled -- the knight model knows).
Swings are not planned: the same rule presses attack in rollouts and in execution whenever a swing can start, the
knight faces the boss, and the slash box will overlap a (velocity-extrapolated) boss hurtbox.
Paths: every first primitive a held for k slices then switched to b (all k, all b): 8 + 8*7*4 = 232 paths over
H = 5 slices (0.5 s), sharing prefixes.
Score of a path = expected damage dealt - mask cost:
  damage   = 21 per predicted landed swing (+ terminal: minus the damage lost while walking back into range)
  P(hit)   = max over the path of the belief's P(hazard overlaps the knight hurtbox), checked every 2 frames;
             0 while invulnerable (i-frames after a hit) or shadow-dashing
  cost     = P(hit) * masks_per_hit * (lambda - nu * IFRAME_VALUE)
  lambda   = kappa * (boss HP still needed) / (masks left): the exchange rate that keeps a win reachable. It rises
             automatically as masks run out. Boss HP is not visible to a player: the agent uses an estimate (training
             bosses' median HP, raised to whatever it has already dealt, exact once it has won).
"""
from __future__ import annotations

import math

import km
import slashes as SLM

km.EXACT_FLOOR = True       # the knight model's exact floor contact (validated: max 0.007 u at 0.5 s)

NAIL = 21
SWING_LAG = 2                               # slash live 2 frames after the press (hkagent/templates.py, measured)
SLASH_REL = (0.0, -1.47, 3.28, 1.18)        # slash AABB relative to the knight transform, facing right (measured)
KREL = (-0.2275, -1.28, 0.2275, -0.11)      # knight hurtbox relative to the transform
RANGE = 2.5
SWING_RATE = NAIL / 0.41                    # HP/s while in range
IFRAME_VALUE = NAIL * (1.3 / 0.41) * 0.8    # damage one can deal during the 1.3-s i-frames after a hit (~65)
PRIMS_BASE = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (1, 1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, 1)]
PRIMS_DJ = [(0, 2, 0), (1, 2, 0), (-1, 2, 0)]     # jump code 2: release on frame 0, press + hold from frame 1
PRIMS = PRIMS_BASE + PRIMS_DJ
PRIM_NAME = {(0, 0, 0): "stand", (1, 0, 0): "toward", (-1, 0, 0): "away", (0, 1, 0): "jump",
             (1, 1, 0): "jump-toward", (-1, 1, 0): "jump-away", (1, 0, 1): "dash-toward", (-1, 0, 1): "dash-away",
             (0, 2, 0): "double-jump", (1, 2, 0): "double-jump-toward", (-1, 2, 0): "double-jump-away"}
H = 5
SL = 6


def prim_buttons(prim, k, tdir):
    """World buttons for frame k (0..5) of a primitive. tdir = +1 if the boss is to the right."""
    h, j, d = prim
    wd = h * tdir
    jump = (k >= 1) if j == 2 else bool(j)
    return wd < 0, wd > 0, jump, bool(d) and k == 0


class Ctx:
    """What the planner needs at a decision."""
    __slots__ = ("belief", "targets", "bvx", "bvy", "bx", "t", "invul_until", "lam", "nu", "mph", "recoil_mag",
                 "tdir", "kw", "pend0", "_rb")


SIDE_BOX = (0.226, -1.422, 3.2465, 1.1146)  # Slash and AltSlash intersect here (either may come out)
UP_BOX, DOWN_BOX, WALL_BOX = SLM.SLASH_AABB["u"], SLM.SLASH_AABB["d"], SLM.SLASH_AABB["w"]


def _box(s, rel):
    if s.fr:
        return s.x + rel[0], s.y + rel[1], s.x + rel[2], s.y + rel[3]
    return s.x - rel[2], s.y + rel[1], s.x - rel[0], s.y + rel[3]


def _hits(box, ctx, dtl):
    x0, y0, x1, y1 = box
    ox, oy = ctx.bvx * dtl, ctx.bvy * dtl
    for a0, b0, a1, b1 in ctx.targets:
        if a0 + ox <= x1 and a1 + ox >= x0 and b0 + oy <= y1 and b1 + oy >= y0:
            return True
    return False


REACH_X0 = min(SIDE_BOX[0], UP_BOX[0], DOWN_BOX[0], WALL_BOX[0], -SIDE_BOX[2], -UP_BOX[2], -DOWN_BOX[2], -WALL_BOX[2])
REACH_X1 = max(SIDE_BOX[2], UP_BOX[2], DOWN_BOX[2], WALL_BOX[2], -SIDE_BOX[0], -UP_BOX[0], -DOWN_BOX[0], -WALL_BOX[0])
REACH_Y0 = min(SIDE_BOX[1], UP_BOX[1], DOWN_BOX[1], WALL_BOX[1])
REACH_Y1 = max(SIDE_BOX[3], UP_BOX[3], DOWN_BOX[3], WALL_BOX[3])


def _reach_box(ctx):
    """Union of the targets' AABBs over every shift a swing check can apply (fr 0..H*SL), grown by the slashes'
    reach: a knight transform outside it cannot hit anything (exact pre-check, only skips impossible hits)."""
    rb = getattr(ctx, "_rb", None)
    if rb is None:
        if not ctx.targets:
            rb = (1.0, 1.0, -1.0, -1.0)
        else:
            dmax = (H * SL + SWING_LAG + 2) / 60.0
            sx = (min(0.0, ctx.bvx * dmax), max(0.0, ctx.bvx * dmax))
            sy = (min(0.0, ctx.bvy * dmax), max(0.0, ctx.bvy * dmax))
            rb = (min(t[0] for t in ctx.targets) + sx[0] - REACH_X1, min(t[1] for t in ctx.targets) + sy[0] - REACH_Y1,
                  max(t[2] for t in ctx.targets) + sx[1] - REACH_X0, max(t[3] for t in ctx.targets) + sy[1] - REACH_Y0)
        ctx._rb = rb
    return rb


def choose_swing(s, ctx, fr=0, vertical=True):
    """The swing rule (rollouts and execution): None, or the slash to press now: 'n' side (facing the boss),
    'u' up slash (boss above), 'd' down slash (airborne, boss below: pogo). Wall sliding makes any press a wall
    slash, which points away from the wall."""
    if s.acd > 0 or s.atk or s.dash or not ctx.targets:
        return None
    rb = _reach_box(ctx)
    if s.x < rb[0] - 1e-6 or s.x > rb[2] + 1e-6 or s.y < rb[1] - 1e-6 or s.y > rb[3] + 1e-6:
        return None
    dtl = (fr + SWING_LAG + 1) / 60.0         # middle of the live window (frames 2..6 after the press)
    if s.ws:
        return "n" if _hits(_box(s, WALL_BOX), ctx, dtl) else None
    if (1 if s.fr else -1) == ctx.tdir and _hits(_box(s, SIDE_BOX), ctx, dtl):
        return "n"
    if vertical:
        if _hits(_box(s, UP_BOX), ctx, dtl):
            return "u"
        if s.air and _hits(_box(s, DOWN_BOX), ctx, dtl):
            return "d"
    return None


def want_attack(s, ctx, fr=0):
    """Back-compat: (attack, up, down) for the current state."""
    sw = choose_swing(s, ctx, fr)
    return sw is not None, sw == "u", sw == "d"


class Roll:
    __slots__ = ("s", "fr", "risk", "dmg", "pend", "path")

    def copy(self):
        r = Roll.__new__(Roll)
        r.s, r.fr, r.risk, r.dmg, r.pend, r.path = self.s.copy(), self.fr, self.risk, self.dmg, list(self.pend), \
            list(self.path)
        return r


def _advance(r, prim, ctx, w):
    """Roll one 6-frame primitive (in place). Predicted slash hits feed the knight model's events: side slash ->
    nail recoil, up slash -> recoil_down, down slash -> pogo bounce, at the slash's first live frame."""
    s = r.s
    for k in range(SL):
        left, right, jump, dash = prim_buttons(prim, k, ctx.tdir)
        sw = choose_swing(s, ctx, r.fr)
        attack = sw is not None
        recoil, pogo, rdown = 0, 0, False
        while r.pend and r.pend[0][0] <= r.fr:
            _, kind, val = r.pend.pop(0)
            if kind == "r":
                recoil = val
            elif kind == "p":
                pogo = 1
            else:
                rdown = True
        acc0 = s.acc
        km.frame(s, w, left, right, jump, dash, attack, recoil, up=(sw == "u"), down=(sw == "d"), pogo=pogo,
                 rdown=rdown)
        if attack and s.atk and s.at == 0.0:
            r.dmg += NAIL
            ev = r.fr + min(SLM.live_frames(acc0))
            if s.sdir == "u":
                r.pend.append((ev, "u", 0))
            elif s.sdir == "d":
                r.pend.append((ev, "p", 0))
            elif s.sdir != "w":
                r.pend.append((ev, "r", ctx.recoil_mag * (-1 if s.fr else 1)))
            r.pend.sort(key=lambda e: e[0])
        r.fr += 1
        if r.fr % 2 == 0:
            t_abs = ctx.t + r.fr / 60.0
            if not s.sdash and t_abs >= ctx.invul_until:
                box = (s.x + KREL[0], s.y + KREL[1], s.x + KREL[2], s.y + KREL[3])
                p = ctx.belief.risk(r.fr / 60.0, box)
                if not km.in_model(s, w):              # terrain the knight model doesn't have (ceilings, slopes)
                    p = max(p, 0.3)
                if p > r.risk:
                    r.risk = p
        if r.fr % 3 == 0:
            r.path.append((round(s.x, 2), round(s.y, 2)))


def _score(r, ctx):
    gap = max(0.0, abs(ctx.bx + ctx.bvx * r.fr / 60.0 - r.s.x) - RANGE)
    term = -SWING_RATE * 0.8 * gap / km.RUN
    cost = r.risk * ctx.mph * (ctx.lam - ctx.nu * IFRAME_VALUE)
    return r.dmg + term - cost


def _cont(p):
    """A primitive continued past its first slice: a dash keeps only its direction; a double-jump keeps holding."""
    if p[2]:
        return (p[0], 0, 0)
    if p[1] == 2:
        return (p[0], 1, 0)
    return p


def plan(s0, w, ctx, keep=6, prims=None, horizon=None):
    """-> (best first primitive, list of (score, first, risk, dmg, path)) sorted best first (top `keep`)."""
    prims = PRIMS if prims is None else prims
    Hn = H if horizon is None else horizon
    results = []
    dash_ok = s0.dcd <= 0 and not s0.dash and (s0.og or not s0.ad)
    for a in prims:
        if a[2] and not dash_ok:
            continue
        r = Roll()
        pend0 = sorted(getattr(ctx, "pend0", None) or [])
        r.s, r.fr, r.risk, r.dmg, r.pend, r.path = s0.copy(), 0, 0.0, 0.0, list(pend0),             [(round(s0.x, 2), round(s0.y, 2))]
        prefix = []
        for k in range(1, Hn + 1):
            _advance(r, a if k == 1 else _cont(a), ctx, w)
            prefix.append(r.copy())
        results.append((_score(prefix[-1], ctx), a, prefix[-1]))
        for k in range(1, Hn):
            for b in prims:
                if b == a or (b[2] and not dash_ok) or (a[2] and b[2]):
                    continue
                rb = prefix[k - 1].copy()
                for m in range(k, Hn):
                    _advance(rb, b if m == k else _cont(b), ctx, w)
                results.append((_score(rb, ctx), a, rb))
    best = {}
    for sc, a, r in results:
        if a not in best or sc > best[a][0]:
            best[a] = (sc, a, r)
    ranked = sorted(best.values(), key=lambda t: -t[0])
    return ranked[0][1], [(round(sc, 1), PRIM_NAME[a], round(r.risk, 3), r.dmg, r.path) for sc, a, r in ranked[:keep]]

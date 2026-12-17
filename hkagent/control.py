"""Controllers. All read the knight's view (Percept) only; none reads FSM state, boss HP or clip names.

Engage      the no-dodge heuristic of phase2/headroom/headroom.py (= model_free_rl/qpilot.py `heuristic`, as BossEnv
            executes it): per 6-frame window, 'toward' if |bx - kx| > 2.5 else 'attack' (face the boss on frame 0,
            attack pressed frames 0-1); lockout frames run with no input. bx = last visible boss x.
            Optional randomisation for data collection (range and swing probability per window).
Safety      every frame, off while the knight is invulnerable or shadow-dashing: if a visible damaging box (attack
            box, projectile, contact-damage body), extrapolated at its finite-difference velocity, will overlap the
            knight's hurtbox (+margin) within LOOK frames and is closing in (or already overlaps), it fires a short
            escape: shadow dash through the threat if contact is imminent (<= IMMINENT frames) and the shadow dash is
            ready; else dash away (through if a wall is within 3 u behind); else jump away. Every firing is logged.
OnsetPolicy at each animation onset, one-step MEU over CANDIDATES (templates.py):
            U(c) = E_opp_upper[HP dealt](c) - lam * P90(hit along c) * masks_per_hit
            P90 = 90th posterior percentile (pessimistic), E_opp_upper = sum over the candidate's swings of the 90th
            percentile of P(swing overlaps the hurtbox) x rho x nail damage (optimistic). Slices inside i-frames or
            shadow-dash immunity carry P(hit) = 0. Ties -> engage. key = animation id ('identity') or 'pool'.
Agent       composes Engage + optional Safety + optional OnsetPolicy; priority safety > planned macro > engage.
"""
from __future__ import annotations

import math

import numpy as np

from hk_pomdp.agent.actions import locked
from hk_pomdp.world.hero import HeroInput

from . import templates as TP

DEC, PRESS, MAXLOCK = 6, 2, 240
NAIL = 21
KNIGHT_HALF_W = 0.25            # knight terrain collider half-width (approx.)
INVUL_AFTER_HIT = 1.3 + 0.3     # INVUL_TIME + hit-stop freeze (approx.) [extracted HeroController constants]


class Engage:
    def __init__(self, rng: np.random.Generator | None = None, rand: bool = False):
        self.rng = rng
        self.rand = rand
        self.reset()

    def reset(self):
        self.act = None
        self.k = 0
        self.lockc = 0
        self.bx0 = 0.0
        self.p_attack = 1.0

    def _decide(self, p):
        rng_ = TP.RANGE
        if self.rand:
            rng_ = float(self.rng.uniform(1.5, 4.0))
            self.p_attack = float(self.rng.uniform(0.4, 1.0))
        self.bx0 = p.bx
        self.act = "toward" if abs(p.bx - p.kx) > rng_ else "attack"
        if self.act == "attack" and self.rand and self.rng.random() > self.p_attack:
            self.act = "wait"
        self.k, self.lockc = 0, 0

    def input(self, f, p) -> HeroInput:
        if self.act is None:
            self._decide(p)
        while True:
            if self.k < DEC:
                hx = p.kx
                tr = self.bx0 >= hx
                left = right = False
                if self.act == "toward":
                    right, left = tr, not tr
                elif self.act == "attack" and self.k == 0 and f.hero.c.facingRight != tr:
                    right, left = tr, not tr
                inp = HeroInput(left=left, right=right, attack=(self.act == "attack" and self.k < PRESS))
                self.k += 1
                return inp
            if locked(f.hero) and self.lockc < MAXLOCK and not f.done:
                self.lockc += 1
                return HeroInput()
            self._decide(p)


def _aabb_of_obb(b):
    cx, cy, hl, hw, th = b[:5]
    c, s = abs(math.cos(th)), abs(math.sin(th))
    ex, ey = hl * c + hw * s, hl * s + hw * c
    return cx - ex, cy - ey, cx + ex, cy + ey


class Safety:
    LOOK = 8
    IMMINENT = 4
    MARGIN = 0.15

    def __init__(self):
        self.prev: dict = {}
        self.active = None       # (kind, k, dir_right, frames)
        self.log: list = []      # (t, kind, frames_to_contact, shadow_ready, dash_ready, s_since_planner_dash)
        self.ctx = 99.0          # set by Agent each frame: seconds since the planner last pressed dash

    def step(self, f, p):
        cur = {}
        threats = []
        for key, b in p.hazards:
            cur[key] = (b[0], b[1])
            pv = self.prev.get(key)
            v = ((b[0] - pv[0]) * 60.0, (b[1] - pv[1]) * 60.0) if pv is not None else (0.0, 0.0)
            if abs(v[0]) > 60 or abs(v[1]) > 60:
                v = (0.0, 0.0)           # teleports / pooled objects re-placed
            threats.append((b, v))
        self.prev = cur
        if self.active is not None:
            kind, k, dr, n = self.active
            inp = self._inp(kind, k, dr)
            self.active = (kind, k + 1, dr, n) if k + 1 < n else None
            return inp
        if p.invul or p.shadow_dashing:
            return None
        x0, y0, x1, y1 = p.kbox
        m = self.MARGIN
        x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
        kcx = (x0 + x1) / 2
        tmin, thr = None, None
        for b, v in threats:
            a0, b0, a1, b1 = _aabb_of_obb(b)
            for k in range(self.LOOK + 1):
                dx, dy = v[0] * k / 60.0, v[1] * k / 60.0
                if a0 + dx < x1 and a1 + dx > x0 and b0 + dy < y1 and b1 + dy > y0:
                    closing = k == 0 or (v[0] * (kcx - b[0]) > 0) or (v[1] * ((y0 + y1) / 2 - b[1]) > 0)
                    if closing and (tmin is None or k < tmin):
                        tmin, thr = k, b
                    break
        if tmin is None:
            return None
        away_right = kcx >= thr[0]
        if tmin <= self.IMMINENT and p.shadow_ready and p.dash_ready:
            kind, dr, n = "sdash", not away_right, 20
        elif p.dash_ready:
            hit = f.hero._ray((p.kx, p.ky), (1 if away_right else -1, 0), 30.0)
            room = hit[2] if hit else 30.0
            kind, dr, n = ("dash", away_right, 20) if room > 3.0 else ("dash_thru", not away_right, 20)
        else:
            kind, dr, n = "jump", away_right, 20
        self.log.append((round(p.t, 3), kind, tmin, int(p.shadow_ready), int(p.dash_ready), round(self.ctx, 3)))
        self.active = (kind, 1, dr, n)
        return self._inp(kind, 0, dr)

    @staticmethod
    def _inp(kind, k, dir_right):
        if kind in ("sdash", "dash", "dash_thru"):
            return HeroInput(dash=k < 2, left=not dir_right, right=dir_right)
        return HeroInput(jump=True, left=not dir_right, right=dir_right)

    def cancel(self):
        self.active = None


import os as _os
# Post-hoc debug variants (Gate-1 sanity debugging on training bosses / tuning seeds). Default "" = v0 as
# pre-registered. Comma list of: nodash (planner may not use dash macros: the dash stays available to the safety
# layer), oppmean (posterior-mean opportunity instead of the optimistic bound), margin<x> (deviate from engage only
# if U(c) - U(engage) > x HP).
VARIANT = _os.environ.get("HKAGENT_VARIANT", "")


class OnsetPolicy:
    def __init__(self, store, T: dict, lam: float, key_mode: str = "identity", masks_per_hit: float = 1.0,
                 engage_only: bool = False):
        v = [s for s in VARIANT.split(",") if s]
        self.engage_only = engage_only or ("engageonly" in v)   # phase-7 bug check: candidates = {engage}
        self.v_nodash = "nodash" in v
        self.v_oppmean = "oppmean" in v
        self.v_margin = next((float(s[6:]) for s in v if s.startswith("margin")), 0.0)
        self.store = store
        self.T = T
        self.lam = lam
        self.key_mode = key_mode
        self.mph = masks_per_hit
        self.log: list = []
        self.last_hurt_t = -1e9
        self.keep_rows = False
        self.rows: list = []
        self.voi = True              # phase 7: log model-predicted VOI per decision (needs an identity store)
        self.last_extra = {}

    def note_hurt(self, t):
        self.last_hurt_t = t

    def decide(self, f, p):
        km = None
        if self.key_mode == "identity":
            km = self.store.get(p.anim)
        if km is None:
            km = self.store.get("pool")
        if km is None:
            return None
        h = f.hero
        D0 = abs(p.bx - p.kx)
        inv_left = max(0.0, self.last_hurt_t + INVUL_AFTER_HIT - p.t) if p.invul else 0.0
        best, bu, rows = None, -1e18, []
        d = 1.0 if p.bx >= p.kx else -1.0
        rl = h._ray((p.kx, p.ky - 0.7), (-1, 0), 40.0)
        rr = h._ray((p.kx, p.ky - 0.7), (1, 0), 40.0)
        wl = (rl[2] if rl else 40.0) - KNIGHT_HALF_W
        wr = (rr[2] if rr else 40.0) - KNIGHT_HALF_W
        xlim = (-wl, wr) if d > 0 else (-wr, wl)        # along the toward axis
        built = []
        for cand in TP.CANDIDATES:
            if self.v_nodash and cand[0].startswith("dash"):
                continue
            if self.engage_only and cand[0] != "engage":
                continue
            path = TP.compose(self.T, cand, D0, p.attack_cd, h.shadow_dash_timer, p.dash_ready, xlim)
            if path is None:
                continue
            hz, sws = TP.to_masks(path, (p.bx, p.by), p.bface, (p.kx, p.ky), inv_left)
            built.append((cand, path, hz, sws))
        sc = self._score(km, built)
        for (cand, path, _, _), (u, ph, pm, eo) in zip(built, sc):
            rows.append((cand, round(u, 2), round(ph, 3), round(eo, 2)))
            if cand[0] == "engage":
                eng = (ph, pm, eo)
                u += self.v_margin
            if u > bu + 1e-9:
                bu, best = u, (cand, path)
                binfo = (ph, pm, eo)
        self.log.append((round(p.t, 3), p.anim, best[0] if best else None))
        self.last_info = (binfo, eng) if best else None
        # phase-7 mechanism logging (no effect on the choice): U gap between the two best candidates, P90 spread,
        # and the model-predicted value of identity at this decision, U_id(c_id) - U_id(c_pool), scored under the
        # exact per-animation map (only where this animation has one; store must be an identity store).
        ex = {}
        if best is not None and sc:
            us = sorted((x[0] for x in sc), reverse=True)
            phs = [x[1] for x in sc]
            ex = dict(ugap=round(us[0] - us[1], 3) if len(us) > 1 else 0.0, p90_min=round(min(phs), 3),
                      p90_max=round(max(phs), 3))
            km_id = self.store.get(p.anim)
            km_pool = self.store.get("pool")
            if self.voi and km_id is not None and km_pool is not None:
                s_id = sc if km is km_id else self._score(km_id, built)
                s_po = sc if km is km_pool else self._score(km_pool, built)
                i_id = self._argmax(s_id)
                i_po = self._argmax(s_po)
                ex.update(pvoi=round(s_id[i_id][0] - s_id[i_po][0], 3), same=int(i_id == i_po))
        self.last_extra = ex
        if self.keep_rows:
            self.rows.append((round(p.t, 3), p.anim, round(D0, 2), inv_left, rows))
        return best

    def _score(self, km, built):
        out = []
        for cand, path, hz, sws in built:
            ph, k, n, _ = self.store.p_hit_upper(km, hz)
            eo = 0.0
            for sm in sws:
                po, ko, no, mo = self.store.p_opp_upper(km, sm)
                eo += (2.0 * mo + ko) / (2.0 + no) if self.v_oppmean else po
            u = eo * km.rho * NAIL - self.lam * ph * self.mph
            out.append((u, ph, k / max(n, 1), eo))
        return out

    @staticmethod
    def _argmax(sc):
        bi, bu = 0, -1e18
        for i, x in enumerate(sc):
            if x[0] > bu + 1e-9:
                bu, bi = x[0], i
        return bi


PLANNER_ARMS = ("pooled", "identity", "pooled_nr", "identity_nr", "pooled_eo", "identity_eo")
REFLEX_ARMS = ("safety", "pooled", "identity", "pooled_eo", "identity_eo")


class Agent:
    """arm: 'nododge' | 'safety' | 'pooled' | 'identity' | 'collect'
    phase 7: 'pooled_nr' / 'identity_nr' = map planner WITHOUT the safety reflex (2x2 design);
             'pooled_eo' / 'identity_eo' = planner + reflex with candidates restricted to {engage} (bug check:
             must reproduce 'safety' seed for seed)."""

    def __init__(self, arm: str, store=None, T=None, lam: float = 42.0, rng=None):
        self.arm = arm
        self.engage = Engage(rng=rng, rand=(arm == "collect"))
        self.safety = Safety() if arm in REFLEX_ARMS else None
        self.policy = OnsetPolicy(store, T, lam, "identity" if arm.startswith("identity") else "pool",
                                  engage_only=arm.endswith("_eo")) \
            if arm in PLANNER_ARMS else None
        self.plan = None          # dict(name, start_frame, len, toward_right, k, path, kxy0, bxy0, t0)
        self.last_plan_dash_t = -1e9
        self.frame = 0
        self.decisions: list = []

    def input(self, f, p) -> HeroInput:
        self.frame += 1
        if locked(f.hero):
            if self.safety is not None:
                self.safety.cancel()
            return self.engage.input(f, p)
        if self.safety is not None:
            self.safety.ctx = min(99.0, p.t - self.last_plan_dash_t)
            s = self.safety.step(f, p)
            if s is not None:
                if self.plan is not None:
                    self.plan["interrupted"] = True
                self.engage.act = None
                return s
        pl = self.plan
        if pl is not None and pl["name"] != "engage":
            j = self.frame - pl["start"]
            if 0 <= j < pl["len"]:
                if "toward_right" not in pl:
                    pl["toward_right"] = p.bx >= p.kx
                inp = TP.macro_input(pl["name"], j, pl["toward_right"])
                if inp.dash:
                    self.last_plan_dash_t = p.t
                if j == pl["len"] - 1:
                    self.engage.act = None
                return inp
        return self.engage.input(f, p)

    def observe(self, f, p, hurt: bool):
        if self.policy is None:
            return
        if hurt:
            self.policy.note_hurt(p.t)
        if p.onset:
            r = self.policy.decide(f, p)
            if r is None:
                self.plan = None
                return
            (name, delay), path = r
            self.plan = dict(name=name, delay=delay, start=self.frame + 1 + int(round(delay * 60)),
                             len=TP.ESC.get(name, 0), path=path, kxy0=(p.kx, p.ky), bxy0=(p.bx, p.by), t0=p.t,
                             interrupted=False, anim=p.anim)
            if self.policy.last_info is not None:
                (bp90, bpm, beo), (ep90, epm, eeo) = self.policy.last_info
                self.plan.update(p90=bp90, pmean=bpm, eopp=beo, eng_p90=ep90, eng_pmean=epm, eng_eopp=eeo)
            self.plan.update(self.policy.last_extra)
            self.plan["grounded"] = bool(p.grounded)
            self.decisions.append(self.plan)

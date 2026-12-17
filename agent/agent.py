"""Phase 10: the agent. Belief (belief.py) + receding-horizon planner (planner.py) + the exact knight model (km.py),
with a per-boss Memory that persists across attempts. Source-agnostic: it consumes Obs (INTERFACES.md), so the same
code runs in the sim and in the real game through HKBridge.

Arms:
  learn    belief = generic motion prior + per-attack maps learned online (the full agent)
  generic  belief = generic motion prior only (no attack knowledge; the ablation)
(face-tank and the reflex baseline are hkagent's 'nododge' / 'safety' agents, run by fight.py.)
"""
from __future__ import annotations

from collections import deque

import planner as PL
from belief import Belief, Memory

H0 = 900            # boss HP prior before the agent has any evidence (training-boss scale; refined per boss)
INVUL = 1.3          # HeroController INVUL_TIME (real-game logs: 1.32-1.34 s)
HP_LEFT_FLOOR = 0.35  # remaining-HP estimate never below 0.35 * H0 until the boss's total is known (review2_engineer)
TELEPORT = 4.0        # u per frame: a faster boss jump is a teleport, not motion (velocity history restarts)


def _aabb(b):
    from belief import _aabb_of_obb
    return _aabb_of_obb(b)


class Agent:
    def __init__(self, memory: Memory, arm="learn", kappa=1.0, nu=0.5, S=2.0, M0=0.02, H0_=H0, boss=None,
                 djump=True, horizon=5, lag=None):
        self.prims = PL.PRIMS if djump else PL.PRIMS_BASE
        self.horizon = horizon
        self.mem = memory
        self.arm = arm
        self.kappa, self.nu = kappa, nu
        self.H0 = H0_
        if arm == "perfect":
            from perfect import PerfectBelief
            self.belief = PerfectBelief(memory, boss)
        else:
            self.belief = Belief(memory, use_maps=(arm == "learn"), S=S, M0=M0)
        self.sim_fight = None        # set by fight.py for the perfect arm only (sim cloning)
        self.prim = None
        self.k = 0
        self.tdir = 1
        self.invul_until = -1.0
        self.hp_prev = None
        self.dealt = 0
        self.bhist = deque(maxlen=7)
        self.rec_prev = False
        self.last_plan = None        # for logging
        self.decided = False
        self.nplans = 0
        self.live = None             # live runner only (live_timing.py); lag=None: the sim path, untouched
        if lag is not None:
            from live_timing import LeadBelief, LiveTiming
            self.live, self.belief = LiveTiming(lag), LeadBelief(self.belief)
        self.inflight = []           # [(frame of the predicted hit event, kind, value)] for swings already pressed

    # ---------------------------------------------------------------------------------------------- bookkeeping
    def note_damage(self, d):
        """HP dealt this frame (a player sees their hits land)."""
        self.dealt += d

    def end_attempt(self, won, boss_hp_total=None):
        self.belief.end_attempt()
        self.mem.best_dealt = max(self.mem.best_dealt, self.dealt)
        if won and boss_hp_total:
            self.mem.won_hp = boss_hp_total

    def _lam(self, hp):
        m = self.mem
        if m.won_hp:                         # the agent has beaten this boss before: it knows the total exactly
            left = max(m.won_hp - self.dealt, PL.NAIL)
        else:                                # unknown total: never assume the boss is nearly dead without evidence
            h_est = max(self.H0, 1.25 * self.dealt, 1.1 * m.best_dealt)
            left = max(h_est - self.dealt, HP_LEFT_FLOOR * self.H0)
        return self.kappa * left / max(hp, 1)

    def _mph(self):
        m = self.mem.masks_per_hit
        return (sum(m) / len(m)) if m else 1.0

    # ---------------------------------------------------------------------------------------------- per frame
    def act(self, o):
        """-> (left, right, jump, dash, attack). Also sets self.decided/self.last_plan on decision frames."""
        self.decided = False
        self.belief.update(o)
        if self.hp_prev is not None and o.hp < self.hp_prev:
            self.invul_until = o.t + INVUL
            self.mem.masks_per_hit.append(self.hp_prev - o.hp)
        self.hp_prev = o.hp
        rec = o.ks.recl or o.ks.recr
        if rec and not self.rec_prev and not o.locked:
            self.mem.recoil_long[1] += 1
            self.mem.recoil_long[0] += int(o.ks.rlong)
        self.rec_prev = rec
        if self.bhist and ((o.bx - self.bhist[-1][1]) ** 2 + (o.by - self.bhist[-1][2]) ** 2) > TELEPORT ** 2:
            self.bhist.clear()               # teleport: don't read it as a 100-u/s velocity
        self.bhist.append((o.t, o.bx, o.by))
        if o.locked:
            self.prim = None
            return False, False, False, False, False, False, False
        if self.live is not None:
            o = self.live.virtual(self, o)     # the observation predicted where this call's command lands
        ctx = PL.Ctx()
        ctx.belief = self.belief
        ctx.targets = [_aabb(b) for b in o.targets]
        t0, x0, y0 = self.bhist[0]
        dtb = o.t - t0
        ctx.bvx = (o.bx - x0) / dtb if dtb > 1e-6 else 0.0
        ctx.bvy = (o.by - y0) / dtb if dtb > 1e-6 else 0.0
        ctx.bx, ctx.t = o.bx, o.t
        ctx.invul_until = self.invul_until
        ctx.lam = self._lam(o.hp)
        ctx.nu = self.nu
        ctx.mph = self._mph()
        rl = self.mem.recoil_long
        ctx.recoil_mag = 2 if rl[1] >= 3 and rl[0] / rl[1] > 0.5 else 1
        ctx.kw = o.kw
        replan = self.prim is None or self.k >= PL.SL or self.belief.new_ids or o.onset
        if replan and not o.ks.dash:
            ctx.tdir = 1 if o.bx >= o.kx else -1
            if self.arm == "perfect" and self.sim_fight is not None:
                from hk_pomdp.world.hero import HeroInput
                pr = self.prim if self.prim is not None else (0, 0, 0)
                inputs = []
                for kk in range(PL.SL):
                    l_, r_, j_, d_ = PL.prim_buttons(pr, kk, self.tdir)
                    inputs.append(HeroInput(left=l_, right=r_, jump=j_, dash=d_))
                self.belief.refresh(self.sim_fight, inputs)
            self.tdir = ctx.tdir
            self.belief.prepare(o.kx, o.kw.floor)
            self.inflight = [e for e in self.inflight if e[0] >= o.frame]
            ctx.pend0 = [(e[0] - o.frame, e[1], e[2]) for e in self.inflight]
            first, top = PL.plan(o.ks, o.kw, ctx, prims=self.prims, horizon=self.horizon)
            self.prim, self.k = first, 0
            self.decided = True
            self.nplans += 1
            self.last_plan = dict(first=PL.PRIM_NAME[first], lam=round(ctx.lam, 1),
                                  paths=[p[4] for p in top], score=[p[0] for p in top], p_hit=[p[2] for p in top],
                                  names=[p[1] for p in top])
        else:
            ctx.tdir = self.tdir
        if self.prim is None:
            self.prim, self.k = (0, 0, 0), 0
        left, right, jump, dash = PL.prim_buttons(self.prim, self.k, self.tdir)
        self.k += 1
        sw = PL.choose_swing(o.ks, ctx, 0)
        attack, up, down = sw is not None, sw == "u", sw == "d"
        if attack:                   # remember the predicted hit event so the next plans simulate its recoil / pogo
            ev = o.frame + min(PL.SLM.live_frames(o.ks.acc))
            kind = {"u": "u", "d": "p"}.get(sw, "r")
            self.inflight.append((ev, kind, ctx.recoil_mag * (-ctx.tdir) if kind == "r" else 0))
        return left, right, jump, dash, attack, up, down

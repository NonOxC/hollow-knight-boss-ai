"""Phase 10: PERFECT-FORESIGHT belief (the "prophet" arm; sim only, it cheats on purpose).

At every planning decision the whole fight is cloned (phase-2 clone with the boss RNG copied, so the copy does exactly
what the real fight will do), rolled 0.5 s forward with the knight continuing its current plan, and every live hazard
box is recorded per frame. risk(dt, box) is then 1 if a real future hazard overlaps the box at that frame, else 0.
Same planner, same knight model, same execution as the learning agent: only the belief differs, so
  perfect - facetank = the most hitbox prediction could be worth to this controller,
  perfect - learn    = what the learner loses to imperfect prediction.
Caveat: "perfect" for the knight's nominal plan; bosses that aim at the knight react to where it actually goes.
If a clone fails (a pending generator coroutine), that decision falls back to the generic motion prior (counted).
"""
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / "phase2" / "online_planning")):
    if p not in sys.path:
        sys.path.insert(0, p)

from belief import Belief, _aabb_of_obb  # noqa: E402

_PATCHED = False


def _patch():
    global _PATCHED
    if _PATCHED:
        return
    import patches  # noqa: F401  (cloneable coroutines; behaviour-neutral, NUMBERS A11)
    from hkagent.rngstream import StreamRNG

    def _dc(self, memo):
        new = StreamRNG.__new__(StreamRNG)
        random.Random.__init__(new, 0)
        random.Random.setstate(new, random.Random.getstate(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k == "gauss_next":
                continue
            setattr(new, k, copy.deepcopy(v, memo))
        return new
    StreamRNG.__deepcopy__ = _dc
    _PATCHED = True


class PerfectBelief(Belief):
    H = 31

    def __init__(self, memory, boss):
        super().__init__(memory, use_maps=False)
        _patch()
        self.boss = boss
        self.future = None          # list over frames 1..H of [aabb, ...]
        self.t_future = 0.0
        self.n_clone = 0
        self.n_fail = 0

    def refresh(self, f, inputs):
        """Clone f and roll H frames with the given per-frame HeroInputs (padded with no input)."""
        from common import clone
        from hk_pomdp.world.hero import HeroInput
        from hkagent.perceive import AnimIdMap, Perception
        self.n_clone += 1
        g = clone(f)
        if g is None:
            self.n_fail += 1
            self.future = None
            return
        import obs as OB
        perc = OB.Perception10(g, AnimIdMap(salt=f"gate1/{self.boss}"))
        fut = []
        for k in range(self.H):
            g.step(inputs[k] if k < len(inputs) else HeroInput())
            p = perc()
            fut.append([_aabb_of_obb(b) for _, b in p.hazards])
            if g.done:
                break
        self.future = fut
        self.t_future = self.t
        try:
            g.close()
        except Exception:
            pass

    def prepare(self, kx, floor):
        self.R = None

    def risk(self, dt, box):
        if self.future is None:
            return self.p_ext(dt, box)
        k = int(round((self.t - self.t_future + dt) * 60)) - 1
        if k < 0 or k >= len(self.future):
            return 0.0
        x0, y0, x1, y1 = box
        for a0, b0, a1, b1 in self.future[k]:
            if a0 <= x1 and a1 >= x0 and b0 <= y1 and b1 >= y0:
                return 1.0
        return 0.0

"""Instance recorder (DESIGN_v3 "Maps"): every onset opens one instance, a boolean occupancy grid over
(15 slices x 24 x 12 cells) in two frames (boss, knight), for

  hazard:      every visible damaging box (attack hitboxes, projectiles, the boss body while it deals contact damage)
  opportunity: the boss's visible nail-hittable hurtboxes
  kpath:       the knight's own hurtbox (the path it actually took; used for frame selection and diagnostics)

An instance closes at 1.5 s or at the next onset, whichever is first (slices after that stay empty; `nvalid` says how
many slices were observed). Labels arrive late: an instance is usable only after it closes.

Also per instance: hurt (knight lost health while it was open), inv0 (knight was invulnerable at the onset), and the
swing bookkeeping for the opportunity correction: swings whose slash box overlapped a visible hurtbox (sw_ov) and how
many of those dealt damage (sw_land).
"""
from __future__ import annotations

import numpy as np

from . import grid as G

KNIGHT_BOX_REL = (-0.2275, -1.28, 0.2275, -0.11)    # HeroBox AABB relative to the knight transform (measured)


class Instance:
    __slots__ = ("anim", "t0", "origins", "sgn", "haz", "opp", "kpath", "nvalid", "hurt", "inv0", "sw_ov", "sw_land",
                 "kxy0", "bxy0", "closed", "f0")

    def __init__(self, anim, t0, bxy, bface, kxy, inv0):
        self.anim = anim
        self.t0 = t0
        self.bxy0, self.kxy0 = bxy, kxy
        s0 = 1 if kxy[0] >= bxy[0] else -1
        self.f0 = bface
        self.origins = (bxy, kxy)
        self.sgn = (bface, s0)
        self.haz = np.zeros((2, G.NT, G.NX, G.NY), bool)
        self.opp = np.zeros((2, G.NT, G.NX, G.NY), bool)
        self.kpath = np.zeros((2, G.NT, G.NX, G.NY), bool)
        self.nvalid = 0
        self.hurt = False
        self.inv0 = inv0
        self.sw_ov = 0
        self.sw_land = 0
        self.closed = False


class InstanceRecorder:
    def __init__(self, record_kpath: bool = True):
        self.cur: Instance | None = None
        self.done: list[Instance] = []
        self.record_kpath = record_kpath

    def frame(self, p, hurt: bool, swing_ov: int = 0, swing_land: int = 0) -> Instance | None:
        """Call once per frame after the sim step with the Percept. Returns an instance that closed this frame."""
        closed = None
        if self.cur is not None and (p.onset or p.t - self.cur.t0 >= G.H - 1e-6):
            closed = self._close()
        if p.onset:
            self.cur = Instance(p.anim, p.t, (p.bx, p.by), p.bface, (p.kx, p.ky), p.invul)
        e = self.cur
        if e is None:
            return closed
        j = int((p.t - e.t0 + 1e-6) // G.DT)
        if j >= G.NT:
            return closed
        e.nvalid = j + 1
        e.hurt |= hurt
        e.sw_ov += swing_ov
        e.sw_land += swing_land
        for f in (0, 1):
            o, s = e.origins[f], e.sgn[f]
            for _, b in p.hazards:
                G.raster_obb(e.haz[f, j], G.box_to_frame(b, o, s))
            for b in p.targets:
                G.raster_obb(e.opp[f, j], G.box_to_frame(b, o, s))
            if self.record_kpath:
                x0, y0, x1, y1 = p.kbox
                ax, ay = G.to_frame(o, s, x0, y0)
                bx, by = G.to_frame(o, s, x1, y1)
                G.raster_aabb(e.kpath[f, j], min(ax, bx), ay, max(ax, bx), by)
        return closed

    def _close(self) -> Instance:
        e = self.cur
        e.closed = True
        self.done.append(e)
        self.cur = None
        return e

    def flush(self) -> None:
        if self.cur is not None:
            self._close()


def pack_instances(insts: list[Instance]) -> dict:
    """Arrays for np.savez_compressed (bit-packed grids, flattened (slice, x, y) order)."""
    n = len(insts)

    def pk(name):
        if n == 0:
            return np.zeros((0, 2, G.NFLAT // 8), np.uint8)
        a = np.stack([getattr(e, name).reshape(2, -1) for e in insts])
        return np.packbits(a, axis=-1)
    return dict(
        anim=np.array([e.anim for e in insts], np.int32),
        t0=np.array([e.t0 for e in insts], np.float32),
        nvalid=np.array([e.nvalid for e in insts], np.int16),
        hurt=np.array([e.hurt for e in insts], bool),
        inv0=np.array([e.inv0 for e in insts], bool),
        sw_ov=np.array([e.sw_ov for e in insts], np.int16),
        sw_land=np.array([e.sw_land for e in insts], np.int16),
        dx0=np.array([e.kxy0[0] - e.bxy0[0] for e in insts], np.float32),
        dy0=np.array([e.kxy0[1] - e.bxy0[1] for e in insts], np.float32),
        bface=np.array([e.f0 for e in insts], np.int8),
        haz=pk("haz"), opp=pk("opp"), kpath=pk("kpath"),
    )

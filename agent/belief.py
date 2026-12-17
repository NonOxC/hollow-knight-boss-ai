"""Phase 10, component C: the agent's BELIEF about where hitboxes will be over the next 0.5 s.

Two sources, combined per query by max (the same object is never counted twice):
  C1 generic motion prior (any boss, from the first frame): every visible hazard collider is tracked by id; its
     velocity is its displacement over the last ~6 frames divided by the world-time elapsed (robust to 50-Hz physics
     under 60-Hz rendering); it is extrapolated dt ahead and grown by a margin m*dt; overlap with the knight box gives
     P_ext = q(dt) (q is HAND-SET, not calibrated: (1.0, .95, .9, .8, .7, .6) by 0.1-s lead).
  C2 per-attack maps, LEARNED ONLINE: every boss animation onset opens a 1.5-s instance that records hazard occupancy
     (1-u cells, 0.1-s slices) in two frames -- boss frame (origin and facing of the boss at onset) and knight frame
     (origin at the knight, +x away from the boss) -- and stays open across later onsets (no censoring). When it
     closes it is added to that animation's counts. Per cell and slice the belief is the Beta posterior mean
     (k + S*M0) / (n + S): a weak uniform prior (S pseudo-instances at rate M0) that the evidence overrides as the
     agent sees the attack more often. For each animation the frame that predicts its own past instances better
     (prequential log-likelihood) is used. Queries use the latest onset only.
  C3 per-OBJECT maps, LEARNED ONLINE (telegraphs, projectiles, minions): every object that can hurt the knight
     (armed or still dormant, e.g. a warning marker whose collider switches on later) opens an instance when it
     appears, changes animation clip, or is re-used from a pool; the instance is anchored on the object (its position
     and facing at that moment), keyed by its type + clip, and records only THAT object's own hitboxes for 1.5 s.
     So after a few sightings the agent knows "when this marker appears, its hitbox comes out here ~0.4 s later".
     Objects that are part of the boss itself are covered by C2.
Queries go through a per-decision DANGER RASTER (prepare()): for each future time point a world grid around the knight
with every map source painted in (max), plus the analytic C1 extrapolation.
Memory (the counts) persists across attempts on the same boss: that is how the agent learns a boss in a few tries.
"""
from __future__ import annotations

import base64
import math
from collections import deque
from pathlib import Path

import numpy as np

import sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from hkagent import grid as G  # noqa: E402

NT = G.NT
X0, X1, Y0, Y1 = -16.0, 16.0, -12.0, 12.0          # larger than hkagent's grid: attacks from far above/below
NX, NY = int(X1 - X0), int(Y1 - Y0)                 # 32 x 24 cells of 1 u
_SUB = 4
_FINE = 1.0 / _SUB
TELEPORT = 4.0                                      # u per frame (240 u/s): faster jumps are object reuse


def raster_obb(grid2d, b):
    """OR the 1-u cells covered (to 0.25-u resolution) by frame-coordinate OBB b into grid2d (NX, NY).
    Same rule as hkagent.grid.raster_obb, on this module's larger grid."""
    cx, cy, hl, hw, th = b[:5]
    c, s = math.cos(th), math.sin(th)
    ex = abs(hl * c) + abs(hw * s)
    ey = abs(hl * s) + abs(hw * c)
    if cx + ex < X0 or cx - ex > X1 or cy + ey < Y0 or cy - ey > Y1:
        return
    i0 = max(0, int(math.floor((cx - ex - X0) / _FINE)))
    i1 = min(NX * _SUB - 1, int(math.floor((cx + ex - X0) / _FINE)))
    j0 = max(0, int(math.floor((cy - ey - Y0) / _FINE)))
    j1 = min(NY * _SUB - 1, int(math.floor((cy + ey - Y0) / _FINE)))
    if i0 <= i1 and j0 <= j1:
        xs = X0 + (np.arange(i0, i1 + 1) + 0.5) * _FINE - cx
        ys = Y0 + (np.arange(j0, j1 + 1) + 0.5) * _FINE - cy
        u = xs[:, None] * c + ys[None, :] * s
        w = -xs[:, None] * s + ys[None, :] * c
        m = (np.abs(u) <= hl + 1e-6) & (np.abs(w) <= hw + 1e-6)
        ii, jj = np.nonzero(m)
        if len(ii):
            grid2d[(ii + i0) // _SUB, (jj + j0) // _SUB] = True
    ic, jc = int(math.floor(cx - X0)), int(math.floor(cy - Y0))
    if 0 <= ic < NX and 0 <= jc < NY:
        grid2d[ic, jc] = True


def _aabb_of_obb(b):
    cx, cy, hl, hw, th = b[:5]
    c, s = abs(math.cos(th)), abs(math.sin(th))
    ex, ey = hl * c + hw * s, hl * s + hw * c
    return cx - ex, cy - ey, cx + ex, cy + ey


class Memory:
    """Per-boss learned counts. k[anim]: (2, NT, NX, NY) occupied counts (frame 0 boss, 1 knight); v[anim]: (NT,)
    instances observed at each slice; ll[anim]: [boss, knight] prequential log-likelihood; plus simple per-boss
    facts the agent learns about itself in this fight (masks per hit, long nail recoil, damage dealt)."""

    def __init__(self):
        self.k, self.v, self.ll = {}, {}, {}
        self.masks_per_hit = []         # observed masks lost per hit
        self.recoil_long = [0, 0]       # [long, total] landed-hit recoils observed
        self.best_dealt = 0             # most boss HP dealt in any attempt
        self.won_hp = None              # exact boss HP once the agent has won once

    def n(self, anim):
        v = self.v.get(anim)
        return 0 if v is None else int(v[0])

    def add(self, anim, haz, nvalid):
        if anim not in self.k:
            self.k[anim] = np.zeros((2, NT, NX, NY), np.float32)
            self.v[anim] = np.zeros(NT, np.float32)
            self.ll[anim] = np.zeros(2)
        self.k[anim][:, :nvalid] += haz[:, :nvalid]
        self.v[anim][:nvalid] += 1

    def save(self, path):
        np.savez_compressed(path, anims=np.array(list(self.k), np.int64),
                            k=np.stack(list(self.k.values())) if self.k else np.zeros((0, 2, NT, NX, NY), np.float32),
                            v=np.stack(list(self.v.values())) if self.v else np.zeros((0, NT), np.float32),
                            ll=np.stack(list(self.ll.values())) if self.ll else np.zeros((0, 2)),
                            mph=np.array(self.masks_per_hit, np.int64), rl=np.array(self.recoil_long),
                            best=np.array([self.best_dealt, -1 if self.won_hp is None else self.won_hp]))

    @classmethod
    def load(cls, path):
        m = cls()
        a = np.load(path)
        for i, an in enumerate(a["anims"]):
            m.k[int(an)], m.v[int(an)], m.ll[int(an)] = a["k"][i].copy(), a["v"][i].copy(), a["ll"][i].copy()
        m.masks_per_hit = list(a["mph"])
        m.recoil_long = list(a["rl"])
        m.best_dealt = int(a["best"][0])
        m.won_hp = None if a["best"][1] < 0 else int(a["best"][1])
        return m


class _Inst:
    __slots__ = ("anim", "t0", "ob", "sb", "ok", "sk", "haz", "nvalid", "obj", "oid", "th")


def box_to_objframe(b, origin, hand, th):
    """World OBB -> object frame: the object's own basis at onset, ex = (cos th, sin th) (its local +x over the full
    circle) and ey = hand * (-sin th, cos th) (hand = -1 for a mirrored transform). Captures aimed/rotated
    telegraphs (e.g. a laser's warning line) without the 180-degree ambiguity of an OBB angle."""
    cx, cy, hl, hw, a = b[:5]
    dx, dy = cx - origin[0], cy - origin[1]
    c, s = math.cos(th), math.sin(th)
    x = c * dx + s * dy
    y = hand * (-s * dx + c * dy)
    return (x, y, hl, hw, hand * (a - th))


def objkey(name, clip):
    """Memory key for an object type + clip (negative, so it never collides with boss animation ids)."""
    import zlib
    return -1 - (zlib.crc32(f"{name}|{clip}".encode()) & 0x3FFFFFFF)


GC = 0.5                    # danger raster cell (u)
GW, GH = 52, 40             # 26 u x 20 u around the knight
NTP = 15                    # time points: every 2 frames up to 30 frames ahead
MAX_OBJ_INST = 32


class Belief:
    def __init__(self, memory: Memory, use_maps=True, S=2.0, M0=0.02, q=(1.0, 0.95, 0.9, 0.8, 0.7, 0.6),
                 margin=0.15, vel_frames=6, use_objects=True):
        self.mem = memory
        self.use_maps = use_maps
        self.use_objects = use_objects and use_maps
        self.S, self.M0 = S, M0
        self.q = q
        self.margin = margin
        self.vel_frames = vel_frames
        self.t = 0.0
        self.open: list[_Inst] = []
        self.cur: _Inst | None = None           # latest boss onset
        self.cur_post = None                    # (fh, P) for the latest onset
        self.hist = {}                          # hazard id -> deque[(t, cx, cy)]
        self.ext = []                           # [(aabb, vx, vy)]
        self.new_ids = False
        self.objs = {}                          # object id -> (key, x, y)
        self.R = None                           # danger raster (NTP, GW, GH)
        self.R0 = (0.0, 0.0)                    # raster world origin
        self.Rt = 0.0                           # time the raster was prepared
        self._postcache = {}
        self.Rnz = [False] * NTP

    # ------------------------------------------------------------------------------------------------ per frame
    def update(self, o):
        """o: Obs (phase10/obs.py)."""
        self.t = o.t
        seen = set()
        ext = []
        self.new_ids = False
        for hid, b in o.hazards:
            seen.add(hid)
            h = self.hist.get(hid)
            if h is None:
                h = self.hist[hid] = deque(maxlen=self.vel_frames + 1)
                self.new_ids = True
            if h and math.hypot(b[0] - h[-1][1], b[1] - h[-1][2]) > TELEPORT:  # teleported (pooled object reuse)
                h.clear()
            h.append((o.t, b[0], b[1]))
            vx = vy = 0.0
            if len(h) >= 2 and h[-1][0] - h[0][0] > 1e-6:
                dt = h[-1][0] - h[0][0]
                vx, vy = (h[-1][1] - h[0][1]) / dt, (h[-1][2] - h[0][2]) / dt
            ext.append((_aabb_of_obb(b), vx, vy))
        for hid in list(self.hist):
            if hid not in seen:
                del self.hist[hid]
        self.ext = ext
        if not self.use_maps:
            return
        still = []
        for e in self.open:
            if o.t - e.t0 >= G.H - 1e-6:
                self._close(e)
            else:
                still.append(e)
        self.open = still
        # C2: boss animation onsets
        if o.onset and o.anim != 0:
            e = self._new(o.anim, o.t, (o.bx, o.by), o.bface)
            e.ok = (o.kx, o.ky)
            e.sk = 1.0 if o.kx >= o.bx else -1.0
            self.open.append(e)
            self.cur = e
            self.cur_post = self._posterior(e.anim)
        # C3: object onsets (appear / clip change / pool re-use)
        objs_now = {}
        hz_by_id = None
        if self.use_objects:
            for ob in getattr(o, "objects", ()) or ():
                oid, name, clip, x, y, face = ob[0], ob[1], ob[2], ob[3], ob[4], ob[5]
                th = ob[7] if len(ob) > 7 and ob[7] is not None else 0.0
                hand = ob[8] if len(ob) > 8 else (1 if face >= 0 else -1)
                key = objkey(name, clip)
                objs_now[oid] = (key, x, y)
                prev = self.objs.get(oid)
                if prev is None or prev[0] != key or math.hypot(x - prev[1], y - prev[2]) > TELEPORT:
                    if sum(1 for e in self.open if e.obj) < MAX_OBJ_INST:
                        e = self._new(key, o.t, (x, y), float(hand))
                        e.obj, e.oid, e.th = True, oid, th
                        self.open.append(e)
            self.objs = objs_now
            hz_by_id = dict(o.hazards)
        for e in self.open:
            j = int((o.t - e.t0 + 1e-6) // G.DT)
            if j >= NT:
                continue
            e.nvalid = j + 1
            if e.obj:
                own = [ob for ob in (getattr(o, "objects", ()) or ()) if ob[0] == e.oid]
                for hid in (own[0][6] if own else ()):
                    b = hz_by_id.get(hid)
                    if b is not None:
                        raster_obb(e.haz[0, j], box_to_objframe(b, e.ob, e.sb, e.th))
            else:
                for _, b in o.hazards:
                    raster_obb(e.haz[0, j], G.box_to_frame(b, e.ob, e.sb))
                    raster_obb(e.haz[1, j], G.box_to_frame(b, e.ok, e.sk))

    def _new(self, key, t, origin, sgn):
        e = _Inst()
        e.anim, e.t0, e.ob, e.sb = key, t, origin, sgn
        e.ok, e.sk = origin, sgn
        e.haz = np.zeros((2, NT, NX, NY), bool)
        e.nvalid = 0
        e.obj, e.oid, e.th = False, None, 0.0
        return e

    def end_attempt(self):
        for e in self.open:
            self._close(e)
        self.open = []
        self.objs = {}

    def _close(self, e):
        if e.nvalid <= 0:
            return
        m = self.mem
        if not e.obj and e.anim in m.k:          # prequential frame choice (boss maps only)
            P = self._post_arrays(e.anim)
            nv = e.nvalid
            for fi in (0, 1):
                p = np.clip(P[fi][:nv], 1e-4, 1 - 1e-4)
                y = e.haz[fi, :nv]
                m.ll[e.anim][fi] += float(np.sum(np.where(y, np.log(p), np.log1p(-p))))
        m.add(e.anim, e.haz, e.nvalid)
        self._postcache.pop(e.anim, None)
        if self.cur is not None and self.cur.anim == e.anim:
            self.cur_post = self._posterior(e.anim)

    def _post_arrays(self, anim):
        m = self.mem
        k, v = m.k[anim], m.v[anim]
        return (k + self.S * self.M0) / (v[None, :, None, None] + self.S)

    def _posterior(self, anim):
        if anim not in self.mem.k:
            return None
        if anim < 0:
            fh = 0
        else:
            ll = self.mem.ll[anim]
            fh = 1 if ll[1] > ll[0] else 0
        return fh, self._post_arrays(anim)[fh]

    def _obj_post(self, key):
        c = self._postcache.get(key)
        if c is None and key in self.mem.k:
            c = self._postcache[key] = self._post_arrays(key)[0]
        return c

    # ------------------------------------------------------------------------------------------------ raster
    def prepare(self, kx, floor):
        """Build the danger raster for the next 0.5 s around the knight (call once per decision)."""
        self.Rt = self.t
        if not self.use_maps:
            self.R = None
            return
        ox, oy = kx - GW * GC / 2, floor - 4.0
        self.R0 = (ox, oy)
        R = np.zeros((NTP, GW, GH), np.float32)
        srcs = []
        if self.cur is not None and self.cur_post is not None:
            fh, P = self.cur_post
            e = self.cur
            srcs.append((e.t0, (e.ob, e.sb) if fh == 0 else (e.ok, e.sk), P, 0.0, False))
        if self.use_objects:
            for e in self.open:
                if e.obj and e.oid in self.objs:
                    P = self._obj_post(e.anim)
                    if P is not None:
                        srcs.append((e.t0, (e.ob, e.sb), P, e.th, True))
        thr = self.M0 + 0.01
        for t0, (org, sg), P, th, obj_src in srcs:
            for m in range(NTP):
                dt = 2 * (m + 1) / 60.0
                j = int((self.t + dt - t0 + 1e-6) // G.DT)
                if j < 0 or j >= NT:
                    continue
                Pj = P[j]
                ii, jj = np.nonzero(Pj > thr)
                if len(ii) == 0:
                    continue
                vals = Pj[ii, jj]
                if obj_src:                                  # object frame: paint each cell's centre via its basis
                    fx = X0 + ii + 0.5
                    fy = Y0 + jj + 0.5
                    c, s = math.cos(th), math.sin(th)
                    wx0 = org[0] + c * fx - sg * s * fy - 0.5
                    wy0 = org[1] + s * fx + sg * c * fy - 0.5
                else:
                    fx0 = X0 + ii
                    wy0 = org[1] + Y0 + jj
                    if sg > 0:
                        wx0 = org[0] + fx0
                    else:
                        wx0 = org[0] - fx0 - 1.0
                gx0 = np.floor((wx0 - ox) / GC).astype(int)
                gy0 = np.floor((wy0 - oy) / GC).astype(int)
                n1 = int(round(1.0 / GC))
                for di in range(n1 + 1):
                    for dj in range(n1 + 1):
                        gx, gy = gx0 + di, gy0 + dj
                        ok = (gx >= 0) & (gx < GW) & (gy >= 0) & (gy < GH)
                        if ok.any():
                            np.maximum.at(R[m], (gx[ok], gy[ok]), vals[ok])
        self.R = R
        self.Rnz = [bool(R[m].any()) for m in range(NTP)]   # slices with any danger (fast path in p_map)

    # ------------------------------------------------------------------------------------------------ queries
    def p_ext(self, dt, box):
        x0, y0, x1, y1 = box
        m = self.margin * dt / 0.1
        for (a0, b0, a1, b1), vx, vy in self.ext:
            ox, oy = vx * dt, vy * dt
            if a0 + ox - m <= x1 and a1 + ox + m >= x0 and b0 + oy - m <= y1 and b1 + oy + m >= y0:
                return self.q[min(int(round(dt / 0.1)), len(self.q) - 1)]
        return 0.0

    def p_map(self, dt, box):
        R = self.R
        if R is None:
            return 0.0
        m = int(round((self.t - self.Rt + dt) * 30)) - 1
        if m < 0:
            m = 0
        if m >= NTP or not self.Rnz[m]:
            return 0.0
        ox, oy = self.R0
        i0 = max(int((box[0] - ox) / GC), 0)
        i1 = min(int((box[2] - ox) / GC), GW - 1)
        j0 = max(int((box[1] - oy) / GC), 0)
        j1 = min(int((box[3] - oy) / GC), GH - 1)
        if i0 > i1 or j0 > j1:
            return 0.0
        return float(R[m, i0:i1 + 1, j0:j1 + 1].max())

    def risk(self, dt, box):
        pe = self.p_ext(dt, box)
        if not self.use_maps:
            return pe
        pm = self.p_map(dt, box)
        return pe if pe > pm else pm

    def n_cur(self):
        return 0 if self.cur is None else self.mem.n(self.cur.anim)

    def heat(self, dt, cx=None, floor=None):
        """The danger raster at lead dt (maps only, plus extrapolated hazards) for logs / clips."""
        ox, oy = self.R0
        m = min(max(int(round(dt * 30)) - 1, 0), NTP - 1)
        base = self.R[m] if self.R is not None else np.zeros((GW, GH), np.float32)
        img = base.T.copy()                                   # rows = y (bottom first), cols = x
        for (a0, b0, a1, b1), vx, vy in self.ext:
            x0, y0, x1, y1 = a0 + vx * dt, b0 + vy * dt, a1 + vx * dt, b1 + vy * dt
            i0, i1 = max(int((x0 - ox) / GC), 0), min(int((x1 - ox) / GC), GW - 1)
            j0, j1 = max(int((y0 - oy) / GC), 0), min(int((y1 - oy) / GC), GH - 1)
            if i0 <= i1 and j0 <= j1:
                img[j0:j1 + 1, i0:i1 + 1] = np.maximum(img[j0:j1 + 1, i0:i1 + 1], self.q[min(int(round(dt / 0.1)),
                                                                                              len(self.q) - 1)])
        out = np.clip(np.round(img * 255), 0, 255).astype(np.uint8)
        return dict(dt=dt, x0=round(ox, 3), y0=round(oy, 3), cell=GC, w=GW, h=GH,
                    p=base64.b64encode(out.tobytes()).decode())

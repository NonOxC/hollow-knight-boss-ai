"""Phase 10 Obs: what the agent sees each rendered frame, from the sim or from the real game (HKBridge).

Contract: phase10/INTERFACES.md ("Obs"). Two sources, one type:
  obs_from_sim(f, p, idmap, floor=None)   sim Fight + hkagent.perceive.Perception output (p) of the same frame
  BridgeObs(boss).convert(frame_json)     one HKBridge per-frame JSON record (stateful: onset, last pose, floor)

Both use the sim Perception's rules: main boss = hk_pomdp.agent.sensor.main_boss_go (owner of the active main FSM,
else the first active boss object), anim = AnimIdMap(salt=f"gate1/{boss}") of the clip name (0 = boss not drawn),
onset = anim id changed or the same clip restarted (clip time, in animation frames, dropped by > 0.5), hazards and
targets as hk_pomdp.agent.features.obb_of_shape OBBs that overlap the camera window around the knight (_on_screen).

Needs hk_pomdp and hkagent importable (run from hk-pomdp with `uv run`, as the other phase10 tools).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import km  # noqa: E402
from hk_pomdp.agent.features import _on_screen, obb_of_shape  # noqa: E402
from hk_pomdp.agent.sensor import SPRITE_FACES_RIGHT  # noqa: E402
from hk_pomdp.world.fight import BOSSES  # noqa: E402
from hkagent.perceive import AnimIdMap  # noqa: E402

FIELDS = ("t", "frame", "dt", "kx", "ky", "kbox", "ks", "kw", "invul", "hp", "locked", "bx", "by", "bface",
          "b_visible", "clip", "anim", "clip_t", "onset", "boss_hp", "hazards", "targets", "objects")
OPTIONAL = {"objects": ()}     # [(oid, type name, clip, x, y, facing, [own live hazard ids], angle)] (phase 10 C3)

FAR = 1e9          # wall limit when no wall information exists at all (v0.1/v0.2 logs without "kw")


class Obs:
    __slots__ = FIELDS

    def __init__(self, **kw):
        for k in FIELDS:
            setattr(self, k, kw[k] if k in kw or k not in OPTIONAL else OPTIONAL[k])

    def as_dict(self):
        return {k: getattr(self, k) for k in FIELDS}

    def __repr__(self):
        return (f"Obs(f={self.frame} t={self.t:.3f} k=({self.kx:.2f},{self.ky:.2f}) hp={self.hp} lock={self.locked} "
                f"b=({self.bx:.2f},{self.by:.2f},{self.bface}) vis={self.b_visible} clip={self.clip!r} "
                f"anim={self.anim} onset={self.onset} hz={len(self.hazards)} tg={len(self.targets)})")


class Perception10:
    """hkagent.perceive.Perception with one fix: its collider cache is also invalidated when a component is added at
    runtime (tk2d adds a sprite's BoxCollider2D on first use, e.g. Crystal Guardian's turret beams). Without this the
    cached sim perception misses such live hitboxes until the next hierarchy change; the real game (HKBridge reads
    GetComponents every frame) never does. hkagent itself stays unchanged (phase-7 reproducibility)."""

    def __new__(cls, fight, idmap):
        from hkagent.perceive import Perception

        class _P(Perception):
            def __call__(self):
                ca = getattr(self.f.world, "_components_added", None)
                if ca != getattr(self, "_ca_seen", None):
                    self._ca_seen = ca
                    self._key = None
                return super().__call__()
        return _P(fight, idmap)


def anim_idmap(boss: str) -> AnimIdMap:
    return AnimIdMap(salt=f"gate1/{boss}")


# ---------------------------------------------------------------------------------------------------------- sim
def _quad_basis(p):
    """(theta, handedness) of a box collider from its 4 world corners in the sim's local_corners order
    ((-,-), (+,-), (+,+), (-,+)): theta = direction of the local +x axis over the full circle, handedness = -1 if the
    transform is mirrored. Unlike the OBB angle (mod pi) this keeps an aimed telegraph's direction."""
    ex = (p[1][0] - p[0][0], p[1][1] - p[0][1])
    ey = (p[3][0] - p[0][0], p[3][1] - p[0][1])
    return math.atan2(ex[1], ex[0]), (1 if ex[0] * ey[1] - ex[1] * ey[0] >= 0 else -1)


def _norm_name(n: str) -> str:
    n = n.replace("(Clone)", "").strip()
    i = n.find(" (")
    return n[:i] if i > 0 and n.endswith(")") else n


def sim_objects(f, perc, kx, ky):
    """Objects that can hurt the knight (armed now or dormant), excluding the boss's own parts:
    [(oid, type name, clip, x, y, facing, [own live hazard ids], collider angle)]. Hazard ids match Percept.hazards."""
    from hk_pomdp.world.combat import DamageHero
    from hk_pomdp.world.tk2d import Animator
    by = {}
    for o, col in perc._dmg:
        if o.destroyed or not o.active:
            continue
        rec = by.get(id(o))
        if rec is None:
            r = o.root()
            if r.name in perc.names or o.name in perc.names:
                continue
            x, y = o.wpos()[:2]
            if abs(x - kx) > 22 or abs(y - ky) > 16:
                continue
            an = o.get(Animator)
            if an is None and o.parent is not None:
                an = o.parent.get(Animator)
            clip = an.clip.name if an is not None and an.clip is not None else ""
            sx = o.wscale()[0]
            rec = by[id(o)] = [id(o), _norm_name(o.name), clip, float(x), float(y), 1 if sx >= 0 else -1, [], None, 1]
        if rec[7] is None:                                          # object frame orientation (full circle + mirror)
            sh = col.world_shape()
            if sh[0] == "poly" and len(sh[1]) == 4:
                rec[7], rec[8] = _quad_basis(sh[1])
            else:
                ox, oy = o.local_to_world(0.0, 0.0)
                ax, ay = o.local_to_world(1.0, 0.0)
                bx_, by_ = o.local_to_world(0.0, 1.0)
                exv, eyv = (ax - ox, ay - oy), (bx_ - ox, by_ - oy)
                rec[7] = math.atan2(exv[1], exv[0])
                rec[8] = 1 if exv[0] * eyv[1] - exv[1] * eyv[0] >= 0 else -1
        dh = o.get(DamageHero)
        if col.enabled and dh is not None and dh.damage > 0:
            rec[6].append(id(col))
    return [tuple(v) for v in by.values()]


def obs_from_sim(f, p, idmap: AnimIdMap, floor: float | None = None, perc=None) -> Obs:
    """Obs from a sim Fight `f` and the Percept `p` that hkagent.perceive.Perception returned for the same frame.
    `floor`: fallback floor if the knight's downward ray hits nothing (pass the last grounded transform y).
    The clip name / clip time are read from the same object the Percept used (main_boss_go) when it is drawn."""
    from hk_pomdp.agent.actions import locked
    from hk_pomdp.agent.sensor import main_boss_go
    from hk_pomdp.world.tk2d import Animator
    w = f.world
    h = f.hero
    clip, clip_t = "", 0.0
    if p.b_visible:
        g = main_boss_go(f)
        an = g.get(Animator) if g is not None else None
        if an is not None and an.clip is not None:
            clip = an.clip.name
            clip_t = an.clip_time / an.fps if an.fps > 0 else 0.0
    if idmap.id(clip) != p.anim:
        raise RuntimeError(f"obs_from_sim: clip {clip!r} does not match the percept's anim id {p.anim}")
    if floor is None and h.c.onGround:
        floor = h.go.wpos()[1]
    kw = km.world_from_sim(f, floor)
    dt = float(w.delta_time) if w.frame > 0 else float(w.render_dt)     # scaled: 0 during hit-stop freezes
    return Obs(t=float(p.t), frame=int(w.frame), dt=dt, kx=float(p.kx), ky=float(p.ky), kbox=tuple(p.kbox),
               ks=km.state_from_sim(f), kw=kw, invul=bool(p.invul), hp=int(h.health), locked=bool(locked(h)),
               bx=float(p.bx), by=float(p.by), bface=int(p.bface), b_visible=bool(p.b_visible), clip=clip,
               anim=int(p.anim), clip_t=float(clip_t), onset=bool(p.onset), boss_hp=int(f.boss_hp()),
               hazards=list(p.hazards), targets=list(p.targets),
               objects=sim_objects(f, perc, p.kx, p.ky) if perc is not None else [])


# ---------------------------------------------------------------------------------------------------------- game
def _box_corners(cx, cy, hx, hy, a_deg):
    """BoxCollider2D world corners in the sim's local_corners order: (-,-), (+,-), (+,+), (-,+)."""
    c, s = math.cos(math.radians(a_deg)), math.sin(math.radians(a_deg))
    return [(cx + u * c - v * s, cy + u * s + v * c) for u, v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def sim_shape(sh):
    """HKBridge shape JSON -> the sim's world_shape tuple (BoxCollider2D -> 4-corner "poly", PolygonCollider2D ->
    "polys" of paths with >= 3 points, CircleCollider2D -> "circle"; any other collider's world AABB -> 4-corner
    "poly")."""
    t = sh["t"]
    if t == "box" and sh.get("q"):      # v0.4 "o" boxes: the 4 exact world corners (TransformPoint, sim order)
        q = sh["q"]
        return ("poly", [(float(q[i]), float(q[i + 1])) for i in range(0, 8, 2)])
    if t == "box":
        return ("poly", _box_corners(sh["c"][0], sh["c"][1], sh["h"][0], sh["h"][1], sh.get("a", 0.0)))
    if t == "circle":
        return ("circle", (sh["c"][0], sh["c"][1]), sh["r"])
    if t == "poly":
        paths = [[(fl[i], fl[i + 1]) for i in range(0, len(fl) - 1, 2)] for fl in sh["p"]]
        return ("polys", [p for p in paths if len(p) >= 3])
    if t == "aabb":
        x0, y0, x1, y1 = sh["b"]
        return ("poly", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    raise ValueError(f"unknown HKBridge shape type {t!r}")


def obb_of_bridge_shape(sh):
    return obb_of_shape(sim_shape(sh))


def _aabb_of(sh):
    s = sim_shape(sh)
    if s[0] == "circle":
        (cx, cy), r = s[1], s[2]
        return (cx - r, cy - r, cx + r, cy + r)
    pts = s[1] if s[0] == "poly" else [q for p in s[1] for q in p]
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def phys_pos(k: dict, acc: float):
    """The knight's physics position (km.KS x, y). The knight's Rigidbody2D interpolates (HeroController sets
    RigidbodyInterpolation2D.Interpolate), so the transform shows lerp(previous step, last step, acc/FDT). v0.3 logs
    carry rb.position ("px","py"); older ones are reconstructed assuming the last fixed step moved the body by
    v*FDT with the logged velocity (exact while running / mid-air without a velocity change in this frame's Update;
    off by up to (FDT-acc)*|dv| on a jump release, landing or dash start/end)."""
    if k.get("px") is not None:
        return float(k["px"]), float(k["py"])
    a = 1.0 - min(max(acc / km.FDT, 0.0), 1.0)
    return float(k["x"]) + a * km.FDT * float(k["vx"]), float(k["y"]) + a * km.FDT * float(k["vy"])


def bridge_locked(k: dict, ts: float = 1.0) -> bool:
    """hk_pomdp.agent.actions.locked on a bridge knight record: control relinquished, not accepting input,
    hero_state NO_INPUT, dead, or timescale 0."""
    return bool(k.get("cr")) or not k.get("acc", 1) or k.get("st") == "no_input" or bool(k.get("dead")) or ts == 0.0


OBJ_DX, OBJ_DY = 22.0, 16.0       # sim_objects' window around the knight's transform


def bridge_objects(fr, names, kx, ky):
    """sim_objects on an HKBridge v0.4 frame's "o" records: [(oid, type name, clip, x, y, facing, [own live hazard
    ids], collider angle)], one per active object with a DamageHero and >= 1 collider (armed or dormant), skipping
    objects whose root or own name is a boss object and those outside 22 u / 16 u of the knight's transform.
    oid = GameObject instance id; live hazard ids = instance ids of its enabled colliders while its (first)
    DamageHero.damageDealt > 0, i.e. the same ids "h" (-> Obs.hazards) uses; facing = sign of the product of
    localScale.x up the parents ("psx", the sim's wscale x; lossyScale.x "sx" for logs without it); angle =
    obb_of_shape of its first collider (enabled or not), from the exact box corners "q". Logs without "o" -> []."""
    out = []
    for ob in fr.get("o") or ():
        if ob.get("r") in names or ob.get("n") in names:
            continue
        x, y = float(ob["x"]), float(ob["y"])
        if abs(x - kx) > OBJ_DX or abs(y - ky) > OBJ_DY:
            continue
        cols = ob.get("c") or ()
        if not cols:
            continue
        sx = float(ob["psx"] if ob.get("psx") is not None else ob.get("sx", 1.0))
        live = [c["id"] for c in cols if c.get("en")] if int(ob.get("d", 0)) > 0 else []
        s0 = cols[0]["s"]
        q = s0.get("q") if isinstance(s0, dict) else None
        if s0.get("t") == "box" and q:
            th, hand = _quad_basis([(float(q[i]), float(q[i + 1])) for i in range(0, 8, 2)])
        else:
            th, hand = 0.0, (1 if sx >= 0 else -1)
        out.append((ob["id"], _norm_name(ob["n"]), ob.get("clip") or "", x, y, 1 if sx >= 0 else -1, live, th, hand))
    return out


class BridgeObs:
    """Stateful converter: HKBridge frame dicts (one per rendered frame, in order) -> Obs.

    State carried between frames: previous anim id and clip time (onset rule), the boss's last visible pose,
    the last grounded floor (fallback when "kw" is missing or its down ray missed), the last HeroBox offset
    (fallback kbox), the previous frame's buttons and an accumulator-phase estimate for logs without "fxt"."""

    # HeroBox AABB relative to the transform, as logged on Hornet (v0.1 log): used only if "box" is absent
    DEFAULT_BOX = (-0.005574 - 0.227707, -0.694267 - 0.584893, -0.005574 + 0.227707, -0.694267 + 0.584893)

    def __init__(self, boss: str, idmap: AnimIdMap | None = None, allow_showcase: bool = False, names=None):
        """names: for a boss with no BossSpec (live.py auto mode, generic boss), a set of boss GameObject names that
        the caller may grow while the fight runs (extra bodies / later phases); main boss = first one present."""
        if boss in ("pure_vessel", "troupe_master_grimm") and not allow_showcase:
            raise ValueError("showcase bosses: only the live showcase runner (live.py --showcase) may convert them")
        self.boss = boss
        self.spec = BOSSES.get(boss)
        if self.spec is None and names is None:
            raise KeyError(f"no BossSpec for {boss}: pass names= (generic boss)")
        self.names = names if names is not None else frozenset(self.spec.boss_objects)
        self.idmap = idmap or anim_idmap(boss)
        self.faces_right = SPRITE_FACES_RIGHT.get(boss, False)
        self.reset()

    def reset(self):
        self._anim, self._ctime = None, 0.0
        self.last_pose = ((0.0, 0.0), 1)
        self.floor = None
        self._box_off = self.DEFAULT_BOX
        self._prev_in = ""
        self._acc = None
        self._prev_fx = None
        self._ks_prev = None          # previous frame's full KS estimate (v2 fields the bridge doesn't send)
        self._kw_prev = None
        self._f_prev = None
        self._fx_v2 = None
        self._walls = None            # (xlo, xhi) measured while standing (rays at floor height, as world_from_sim)
        self.floor_fallback = 0       # frames whose floor came from the transform (no ray hit, never stood)

    # -- main boss: hk_pomdp.agent.sensor.main_boss_go on the bridge's (active) HealthManager records
    def main_boss(self, es):
        for go_name, fsm_name in ((self.spec.main_fsm, *self.spec.later_fsms) if self.spec is not None else ()):
            for e in es:
                if e.get("n") == go_name and go_name in self.names and fsm_name in (e.get("fsm") or {}):
                    return e
        for e in es:
            if e.get("n") in self.names:
                return e
        return None

    def _acc_phase(self, fr):
        """Fixed-step accumulator phase after this frame's fixed steps (km.KS.acc)."""
        if fr.get("fxt") is not None:
            return min(max(fr["t"] - fr["fxt"], 0.0), km.FDT)
        # older logs: integrate dt minus the game's own fixed steps, kept inside [0, FDT) (converges to the phase)
        fx = fr.get("fx")
        if self._acc is None or fx is None or self._prev_fx is None:
            self._acc = 0.0
        else:
            self._acc += fr["dt"] - (fx - self._prev_fx) * km.FDT
            self._acc = min(max(self._acc, 0.0), km.FDT - 1e-7)
        self._prev_fx = fx
        return self._acc

    def ks_from(self, fr, buttons: str) -> km.KS:
        """km.KS from the bridge's knight record. Missing in older logs (assumptions): "mi" -> from the buttons,
        "rl" -> False, dash/attack queues ("dq","dqing","aq","aqing", v0.3) -> not queuing, "fall" (v0.3) ->
        vy < 0 and not grounded, "fxt" (v0.3) -> phase estimate from the fixed-step counter, "px","py" (v0.3, the
        Rigidbody2D's physics position) -> reconstructed from the interpolated transform (phys_pos)."""
        k = fr["k"]
        s = km.KS.__new__(km.KS)
        s.acc = self._acc_phase(fr)
        s.x, s.y = phys_pos(k, s.acc)
        s.vx, s.vy, s.gs = float(k["vx"]), float(k["vy"]), float(k["gs"])
        s.og = bool(k["g"])
        s.falling = bool(k["fall"]) if "fall" in k else (s.vy < -1e-6 and not s.og)
        s.jmp, s.js, s.jd = bool(k["jmp"]), int(k["js"]), int(k["jd"])
        s.dj, s.djs, s.djd = bool(k["dj"]), int(k["djs"]), bool(k["djd"])
        s.dash, s.sdash, s.dtm = bool(k["dash"]), bool(k["sdash"]), float(k["dtm"])
        s.dcd, s.scd, s.ad = float(k["dcd"]), float(k["scd"]), bool(k["ad"])
        s.atk, s.at, s.acd = bool(k["atk"]), float(k["at"]), float(k["acd"])
        s.fr = bool(k["fr"])
        s.lp, s.rp = "L" in buttons, "R" in buttons
        s.move = float(k["mi"]) if k.get("mi") is not None else float(s.rp) - float(s.lp)
        s.jprev, s.dprev, s.aprev = "J" in buttons, "S" in buttons, "A" in buttons
        s.jqing, s.jq = bool(k["jqing"]), int(k["jq"])
        s.djqing, s.djq = bool(k["djqing"]), int(k["djq"])
        s.dqing, s.dq = bool(k.get("dqing") or 0), int(k.get("dq") or 0)
        s.aqing, s.aq = bool(k.get("aqing") or 0), int(k.get("aq") or 0)
        s.recl, s.recr, s.rs = bool(k["recl"]), bool(k["recr"]), int(k["rs"])
        s.rlong = bool(k.get("rl") or 0)
        return s

    V2_PROPAGATED = ("bt", "wsl", "wsr", "twl", "twr", "wl", "wls", "wjl", "wjr", "wjs", "wjd", "wus", "wsa", "alt",
                     "tsa", "sdir", "ss", "sst", "spc", "sen", "slive", "kf", "kl", "kr", "tns", "flt")

    def _fill_v2(self, s, k, fr, buttons, kw):
        """km v2 fields (review2_engineer B3). Sent by the bridge -> copied: air (hero_state airborne), vin and dnp
        (U/D registered this frame), bnc (bouncing), ws (wall sliding), tw (touching a wall). Not sent (bounce timer,
        wall-side flags, wall-jump lock, NailSlash progress, alt attack, contact keys, float timer) -> estimated by
        rolling the previous frame's full estimate one frame through the knight model with this frame's registered
        buttons (the observed fields then overwrite the rollout every frame). First frame / gap > 3 frames: defaults."""
        p = None
        f = int(fr["f"])
        if self._ks_prev is not None and self._kw_prev is not None and self._kw_prev.floor is not None                 and self._f_prev is not None and 1 <= f - self._f_prev <= 3:
            p = self._ks_prev.copy()
            gap = f - self._f_prev
            fx = fr.get("fx")
            nfix = (fx - self._fx_v2) if (gap == 1 and fx is not None and self._fx_v2 is not None
                                          and 0 <= fx - self._fx_v2 <= 3) else None
            try:
                for i in range(gap):
                    last = i == gap - 1
                    km.frame(p, self._kw_prev, "L" in buttons, "R" in buttons, "J" in buttons, "S" in buttons,
                             "A" in buttons, 0, dt=float(fr["dt"]) if last else None, nfix=nfix if last else None,
                             up="U" in buttons, down="D" in buttons)
            except Exception:
                p = None
        if p is not None:
            for n in self.V2_PROPAGATED:
                setattr(s, n, getattr(p, n))
        s.air = (k.get("st") == "airborne") if k.get("st") is not None else not s.og
        s.vin = float("U" in buttons) - float("D" in buttons)
        s.dnp = "D" in buttons
        s.bnc = bool(k.get("bounce") or 0)
        if not s.bnc:
            s.bt = 0.0
        elif p is None or not p.bnc:
            s.bt = 0.0                          # a bounce the rollout didn't know about (pogo hit) starts now
        s.ws = bool(k.get("ws") or 0)
        s.tw = bool(k.get("tw") or 0)
        near_left = kw.floor is not None and (s.x - kw.xlo) <= (kw.xhi - s.x)
        if s.tw and not (s.twl or s.twr):
            s.twl, s.twr = near_left, not near_left
        if not s.tw:
            s.twl = s.twr = False
        if s.ws and not (s.wsl or s.wsr):
            s.wsl, s.wsr = near_left, not near_left
        if not s.ws:
            s.wsl = s.wsr = False
        if p is None:
            s.kf = bool(s.og)
        self._ks_prev, self._kw_prev, self._f_prev, self._fx_v2 = s, kw, f, fr.get("fx")

    def kw_from(self, fr) -> km.World:
        """Floor from the bridge's down ray (else the last standing y, else -- never stood, no ray hit -- the knight's
        own transform y: counted in floor_fallback; km/belief need a number). Walls: the bridge casts its wall rays
        from the knight's CURRENT height (y - 0.7) while km.world_from_sim casts them from floor height; so walls
        measured while standing are kept and used while airborne (sloped roofs high up would otherwise move them)."""
        k = fr["k"]
        standing = k.get("g") and abs(float(k["vy"])) < 1e-6 and bridge_locked(k) is False
        if standing:
            self.floor = float(k["y"])          # standing (onGround stays set for a moment after a knockback)
        w = k.get("kw")
        if w is None:
            fl, xlo, xhi = self.floor, -FAR, FAR
        else:
            fl = w.get("floor")
            fl = float(fl) if fl is not None else self.floor
            xlo, xhi = float(w["xlo"]), float(w["xhi"])
            if standing:
                self._walls = (xlo, xhi)
            elif self._walls is not None and self._walls[0] - 0.5 <= float(k["x"]) <= self._walls[1] + 0.5:
                xlo, xhi = self._walls
        if fl is None:
            fl = float(k["y"])
            self.floor_fallback += 1
        return km.World(fl, xlo, xhi)

    def convert(self, fr: dict) -> Obs:
        k = fr["k"]
        kx, ky = float(k["x"]), float(k["y"])
        # buttons the game registered this frame ("in", v0.2+); v0.1 smoke logs: what the script wanted
        buttons = k.get("in", fr.get("in", fr.get("want", "")))
        if "box" in k:
            kbox = _aabb_of(k["box"])
            self._box_off = (kbox[0] - kx, kbox[1] - ky, kbox[2] - kx, kbox[3] - ky)
        else:
            o = self._box_off
            kbox = (kx + o[0], ky + o[1], kx + o[2], ky + o[3])
        ks = self.ks_from(fr, buttons)
        kw = self.kw_from(fr)
        self._fill_v2(ks, k, fr, buttons, kw)
        es = fr.get("e") or []
        g = self.main_boss(es)
        vis = g is not None and bool(g.get("vis", 0))
        if vis:
            bface = (1 if self.faces_right else -1) * (1 if g.get("sx", 1.0) > 0 else -1)
            self.last_pose = ((float(g["x"]), float(g["y"])), bface)
            name = g.get("clip", "") or ""
            if g.get("ctr") is not None:
                cframes = float(g["ctr"])                      # tk2d clipTime (frames), as the sim's clip_time
            else:   # pre-v0.3: seconds x fps (fps unknown before v0.3: assume 12)
                cframes = float(g.get("ct", 0.0)) * float(g.get("fps") or 12.0)
            clip_t = float(g.get("ct", 0.0))
        else:
            name, cframes, clip_t = "", 0.0, 0.0
        (bx, by), bface = self.last_pose
        aid = self.idmap.id(name)
        onset = aid != self._anim or (aid != 0 and cframes < self._ctime - 0.5)
        self._anim, self._ctime = aid, cframes
        hz = []
        for hrec in fr.get("h") or []:
            b = obb_of_bridge_shape(hrec["s"])
            if _on_screen(b, kx, ky):
                hz.append((hrec["id"], b))
        tg = []
        for e in es:
            if e.get("n") not in self.names or e.get("hp", 0) <= 0 or not e.get("vis", 0):
                continue
            for sh in (e["hb"] if "hb" in e else e.get("col") or []):
                b = obb_of_bridge_shape(sh)
                if _on_screen(b, kx, ky):
                    tg.append(b)
        boss_hp = sum(max(0, int(e.get("hp", 0))) for e in es if e.get("n") in self.names)
        self._prev_in = buttons
        return Obs(t=float(fr["t"]), frame=int(fr["f"]), dt=float(fr["dt"]), kx=kx, ky=ky, kbox=kbox, ks=ks, kw=kw,
                   invul=bool(k.get("inv", 0)), hp=int(k.get("hp", -1)), locked=bridge_locked(k, fr.get("ts", 1.0)),
                   bx=bx, by=by, bface=bface, b_visible=vis, clip=name, anim=aid, clip_t=clip_t, onset=onset,
                   boss_hp=boss_hp, hazards=hz, targets=tg, objects=bridge_objects(fr, self.names, kx, ky))

"""Per-frame perception: only what a player could see, read from the sim.

* Animation ids. The boss's current tk2d clip is mapped to an arbitrary integer (a keyed hash with a per-boss salt,
  so ids are stable across fights and processes against the same boss and unrelated across bosses). Id 0 = the main
  boss is not drawn. Clip NAMES never leave this module: everything downstream (recorder, map store, policy) sees
  only ints.
* Onset detector: an onset is a frame on which the animation id changes, or the same clip is replayed from its start
  (the animator's clip time drops; a looping clip's time keeps growing, so loops are not onsets).
* Visible boxes (oriented rectangles, world coords), each must overlap the camera window around the knight
  (hk_pomdp.agent.features._on_screen):
    hazards: every enabled collider of an object with DamageHero.damage > 0 that is not the knight's (attack
             hitboxes, projectiles, and the boss body while it does contact damage)
    targets: nail-hittable hurtboxes (layer 11, Enemies) whose HealthManager owner is a boss object that is drawn
* Knight: transform, velocity, HeroBox hurtbox AABB, grounded, invulnerable (i-frames), shadow-dashing, dash /
  shadow dash readiness, attack cooldown. Boss: position and facing of the main boss while drawn (last visible pose
  otherwise; sensor.SymbolicSensor's facing convention).
No boss HP is read here.
"""
from __future__ import annotations

import hashlib

from hk_pomdp.agent.features import ENEMY_LAYER, _on_screen, _visible, obb_of_shape
from hk_pomdp.agent.sensor import SPRITE_FACES_RIGHT, main_boss_go
from hk_pomdp.world.combat import DamageHero, HealthManager
from hk_pomdp.world.tk2d import Animator


class AnimIdMap:
    """clip name -> arbitrary int, stable per boss and across processes: a keyed 31-bit hash (BLAKE2b keyed with a
    per-boss salt) of the clip name. 0 = boss not drawn. Names never leave this module; the policy sees only ints."""

    def __init__(self, salt: str = ""):
        self.salt = salt.encode("utf-8")[:64] or b"hk"
        self._c: dict[str, int] = {}

    def id(self, name: str) -> int:
        if not name:
            return 0
        i = self._c.get(name)
        if i is None:
            h = hashlib.blake2b(name.encode("utf-8"), digest_size=4, key=self.salt).digest()
            i = (int.from_bytes(h, "little") & 0x7FFFFFFF) or 1
            self._c[name] = i
        return i

    def save(self) -> None:      # stateless (kept for API compatibility)
        pass

    def __len__(self):
        return len(self._c)


def _hm_boss_owner(go, names):
    g, depth = go, 3
    while g is not None and depth > 0:
        if g.get(HealthManager) is not None:
            return g if g.name in names else None
        g, depth = g.parent, depth - 1
    return None


class Percept:
    __slots__ = ("t", "kx", "ky", "kvx", "kvy", "kbox", "grounded", "invul", "shadow_dashing", "dash_ready",
                 "shadow_ready", "attack_cd", "facing_right", "b_visible", "bx", "by", "bface", "anim", "onset",
                 "hazards", "targets")


class Perception:
    def __init__(self, fight, idmap: AnimIdMap):
        self.f = fight
        self.idmap = idmap
        self.names = frozenset(fight.spec.boss_objects)
        self.hero_root = fight.hero.go
        self.herobox = next(c for g in fight.world.objects if g.name == "HeroBox" and g.root() is self.hero_root
                            for c in g.components if hasattr(c, "world_shape"))
        self._key = None
        self._dmg = []        # (go, collider)
        self._tgt = []        # (go, collider, owner)
        self.last_pose = ((0.0, 0.0), 1)
        self._anim = None
        self._clip_time = 0.0
        self.boss_faces_right = SPRITE_FACES_RIGHT.get(fight.spec.key, False)

    def _rebuild(self):
        w = self.f.world
        self._dmg, self._tgt = [], []
        for o in w.objects:
            if o.root() is self.hero_root:
                continue
            cols = [c for c in o.components if hasattr(c, "world_shape")]
            if not cols:
                continue
            if o.get(DamageHero) is not None:
                self._dmg.extend((o, c) for c in cols)
            if o.layer == ENEMY_LAYER:
                ow = _hm_boss_owner(o, self.names)
                if ow is not None:
                    self._tgt.extend((o, c, ow) for c in cols)

    def __call__(self) -> Percept:
        f = self.f
        w = f.world
        key = (w.hier_version, len(w.objects))
        if key != self._key:
            self._key = key
            self._rebuild()
        h = f.hero
        c = h.c
        p = Percept()
        p.t = w.time
        p.kx, p.ky = h.go.wpos()[:2]
        p.kvx, p.kvy = h.rb.vx, h.rb.vy
        p.kbox = self.herobox.aabb()
        p.grounded = bool(c.onGround)
        p.invul = bool(c.invulnerable)
        p.shadow_dashing = bool(c.shadowDashing)
        p.dash_ready = h.dash_cooldown_timer <= 0 and not (h.air_dashed and not c.onGround)
        p.shadow_ready = h.shadow_dash_timer <= 0
        p.attack_cd = h.attack_cooldown
        p.facing_right = bool(c.facingRight)
        g = main_boss_go(f)
        vis = g is not None and g.active and _visible(g)
        p.b_visible = vis
        if vis:
            bx, by, _ = g.wpos()
            bface = (1 if self.boss_faces_right else -1) * (1 if g.wscale()[0] > 0 else -1)
            self.last_pose = ((bx, by), bface)
            an = g.get(Animator)
            name = an.clip.name if an is not None and an.clip is not None else ""
            ct = an.clip_time if an is not None else 0.0
        else:
            name, ct = "", 0.0
        (p.bx, p.by), p.bface = self.last_pose
        aid = self.idmap.id(name)
        p.onset = aid != self._anim or (aid != 0 and ct < self._clip_time - 0.5)
        self._anim, self._clip_time = aid, ct
        p.anim = aid
        kx, ky = p.kx, p.ky
        hz = []
        for o, col in self._dmg:
            if o.destroyed or not o.active or not col.enabled:
                continue
            dh = o.get(DamageHero)
            if dh is None or dh.damage <= 0:
                continue
            b = obb_of_shape(col.world_shape())
            if _on_screen(b, kx, ky):
                hz.append((id(col), b))
        p.hazards = hz
        tg = []
        for o, col, ow in self._tgt:
            if o.destroyed or not o.active or not col.enabled or ow.destroyed or not ow.active:
                continue
            hm = ow.get(HealthManager)
            if hm is None or hm.hp <= 0 or not _visible(ow):
                continue
            b = obb_of_shape(col.world_shape())
            if _on_screen(b, kx, ky):
                tg.append(b)
        p.targets = tg
        return p

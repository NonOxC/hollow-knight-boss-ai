"""Frame loop: one arm, one fight. Immortal knight (huge health, real knockback and i-frames), fixed horizon tmax s
or until the boss dies. Metrics: hits taken (health-loss events) and masks, HP dealt (damage events on the boss's own
objects, as phase-2 BossEnv / headroom count it), per minute of fight time; safety firings; decisions; per-animation
attribution of hits; template validation (predicted vs actual knight position per slice)."""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict

import numpy as np

from hk_pomdp.agent.actions import locked
from hk_pomdp.agent.env import EXTRA_HIT_OBJECTS
from hk_pomdp.world.fight import Fight

from . import grid as G
from . import templates as TP
from .control import Agent
from .perceive import AnimIdMap, Perception
from .recorder import InstanceRecorder, pack_instances
from .rngstream import install

BIG = 100000


def _overlap(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _obb_aabb(b):
    import math
    cx, cy, hl, hw, th = b[:5]
    c, s = abs(math.cos(th)), abs(math.sin(th))
    ex, ey = hl * c + hw * s, hl * s + hw * c
    return cx - ex, cy - ey, cx + ex, cy + ey


def run_fight(boss: str, seed: int, arm: str, tmax: float = 60.0, store=None, T=None, lam: float = 42.0,
              idmap_path=None, record: bool = False, stream: bool = True, validate: bool = True,
              detail: bool = False, max_health: int = BIG):
    t_wall = time.perf_counter()
    f = Fight(boss, seed=seed, max_health=max_health)
    rs = install(f, seed) if stream else None
    idmap = AnimIdMap(salt=f"gate1/{boss}")
    perc = Perception(f, idmap)
    rng = np.random.default_rng(seed + 991)
    agent = Agent(arm, store=store, T=T, lam=lam, rng=rng)
    rec = InstanceRecorder() if record else None
    hit_names = set(f.spec.boss_objects) | set(EXTRA_HIT_OBJECTS.get(boss, ()))
    ev_i = 0
    hp_hero = f.hero.health
    hits = masks = dmg = 0
    n_landed = 0
    hurt_by_anim = Counter()
    onsets_by_anim = Counter()
    hurt_times = []
    dmg_times = []          # phase 7: (rendered-frame time s, HP) per frame with damage (common-window rates)
    hurt_frames = []        # phase 7: rendered frame index of each hit (hurt_times use world time)
    p = perc()
    nmax = int(round(tmax * 60))
    frame = 0
    sw_active = False
    sw_ov = False
    sw_dmg = False
    val = Counter()        # (macro_family, grounded, ok) counts
    vstate = None
    val_detail = [] if detail else None
    while frame < nmax and not f.done:
        inp = agent.input(f, p)
        f.step(inp)
        frame += 1
        d = 0
        log = f.world.events_log
        for _, kind, info in log[ev_i:]:
            if kind == "enemy_damaged" and info[0] in hit_names and info[1] > 0:
                d += info[1]
                n_landed += 1
        ev_i = len(log)
        dmg += d
        if d:
            dmg_times.append((round(frame / 60.0, 3), d))
        hurt = 0
        if f.hero.health < hp_hero:
            hurt = hp_hero - f.hero.health
        hp_hero = f.hero.health
        p = perc()
        if hurt:
            hits += 1
            masks += hurt
            hurt_by_anim[p.anim if not p.onset else p.anim] += 1
            hurt_times.append(round(p.t, 3))
            hurt_frames.append(frame)
        if p.onset:
            onsets_by_anim[p.anim] += 1
        # swing bookkeeping (opportunity correction): slash live -> overlapped a visible hurtbox? dealt damage?
        sl = f.hero.slash
        live = sl is not None and any(c.enabled for c in sl.go.components if hasattr(c, "world_shape"))
        ov_n = land_n = 0
        if live:
            if not sw_active:
                sw_active, sw_ov, sw_dmg = True, False, False
            sa = [c.aabb() for c in sl.go.components if hasattr(c, "world_shape") and c.enabled]
            if any(_overlap(a, _obb_aabb(b)) for a in sa for b in p.targets):
                sw_ov = True
            if d:
                sw_dmg = True
        elif sw_active:
            sw_active = False
            if sw_ov:
                ov_n = 1
                land_n = int(sw_dmg)
        if rec is not None:
            rec.frame(p, bool(hurt), ov_n, land_n)
        if hurt and agent.plan is not None:
            agent.plan["hurt"] = agent.plan.get("hurt", 0) + 1
        agent.observe(f, p, bool(hurt))
        # template validation
        if validate and agent.policy is not None:
            pl = agent.plan
            if vstate is None or vstate["plan"] is not pl:
                vstate = None
                if pl is not None:
                    fam = pl["name"] if pl["name"] == "engage" else f"{pl['name']}@{pl['delay']}"
                    vstate = dict(plan=pl, f0=frame, pred=TP.predicted_world(pl["path"], pl["kxy0"], pl["bxy0"]),
                                  fam=fam, grounded=None, stop=False)
            if vstate is not None:
                if vstate["grounded"] is None:
                    vstate["grounded"] = p.grounded
                if hurt or pl["interrupted"] or locked(f.hero):
                    vstate["stop"] = True
                jf = frame - vstate["f0"]
                if not vstate["stop"] and jf % 6 == 3 and jf // 6 < G.NT:
                    px, py = vstate["pred"][jf // 6]
                    ok = abs(px - p.kx) <= G.CELL and abs(py - p.ky) <= G.CELL
                    if val_detail is not None:
                        val_detail.append((vstate["fam"], jf // 6, round(p.kx - px, 2), round(p.ky - py, 2),
                                           bool(vstate["grounded"])))
                    val[(vstate["fam"], bool(vstate["grounded"]), ok)] += 1
                    pl.setdefault("terr", []).append(math.hypot(px - p.kx, py - p.ky))
    if rec is not None:
        rec.flush()
    idmap.save()
    dur = max(frame / 60.0, 1e-6)     # rendered frames / 60 (world.time runs slower during hit-stop)
    killed = f.boss_defeated()
    out = dict(boss=boss, seed=seed, arm=arm, lam=lam, t=round(dur, 2), t_world=round(f.world.time, 2), killed=bool(killed), hits=hits, masks=masks,
               max_health=max_health, dead=bool(f.hero.c.dead), boss_hp_left=int(f.boss_hp()),
               dmg=dmg, landed=n_landed, hits_min=hits / dur * 60, dmg_min=dmg / dur * 60,
               onsets=sum(onsets_by_anim.values()), hurt_by_anim=dict(hurt_by_anim),
               onsets_by_anim=dict(onsets_by_anim), hurt_times=hurt_times, dmg_times=dmg_times,
               hurt_frames=hurt_frames,
               wall=round(time.perf_counter() - t_wall, 1))
    if agent.safety is not None:
        out["safety_fires"] = len(agent.safety.log)
        out["safety_kinds"] = dict(Counter(e[1] for e in agent.safety.log))
        # phase 7 dash contention: firings with contact <= IMMINENT frames away; was the shadow dash available,
        # and did the planner press dash within the last 1.5 s (SHADOW_DASH_COOLDOWN)?
        imm = [e for e in agent.safety.log if e[2] <= 4]
        out["contention"] = dict(
            imminent=len(imm),
            imm_sdash=sum(1 for e in imm if e[1] == "sdash"),
            imm_no_sdash=sum(1 for e in imm if not (e[3] and e[4])),
            imm_no_sdash_plan15=sum(1 for e in imm if not (e[3] and e[4]) and e[5] < 1.5),
            fires_plan15=sum(1 for e in agent.safety.log if e[5] < 1.5))
        hs = set(round(x, 3) for x in hurt_times)
        # hurt within 0.5 s after an imminent firing, by whether the shadow dash was available
        def _hurt_after(t0):
            return any(t0 <= ht <= t0 + 0.5 for ht in hurt_times)
        out["contention"]["imm_sdash_hurt"] = sum(1 for e in imm if e[1] == "sdash" and _hurt_after(e[0]))
        out["contention"]["imm_no_sdash_hurt"] = sum(1 for e in imm if not (e[3] and e[4]) and _hurt_after(e[0]))
    if agent.policy is not None:
        ch = Counter(d["name"] if d["name"] == "engage" else f"{d['name']}@{d['delay']}" for d in agent.decisions)
        out["choices"] = dict(ch)
        out["n_decisions"] = len(agent.decisions)
        hb = Counter()
        for dd in agent.decisions:
            fam = dd["name"] if dd["name"] == "engage" else dd["name"] + "@" + str(dd["delay"])
            hb[fam] += dd.get("hurt", 0)
        out["hurt_by_choice"] = dict(hb)
        out["calib"] = [(dd["name"] if dd["name"] == "engage" else dd["name"] + "@" + str(dd["delay"]),
                         round(dd.get("pmean", -1), 3), round(dd.get("p90", -1), 3), dd.get("hurt", 0),
                         round(dd.get("eng_pmean", -1), 3), round(dd.get("eopp", -1), 2)) for dd in agent.decisions]
        if val_detail is not None:
            out["val_detail"] = val_detail
        out["val"] = {f"{k[0]}|{int(k[1])}|{int(k[2])}": v for k, v in val.items()}
        # per-anim: decisions where a non-engage candidate was chosen
        dec_anim = defaultdict(Counter)
        for dd in agent.decisions:
            dec_anim[dd["anim"]][dd["name"]] += 1
        out["dec_by_anim"] = {str(a): dict(c) for a, c in dec_anim.items()}
        # phase 7 per-decision rows: fam, anim, grounded, p90 chosen, pmean chosen, p90 engage, U gap 1st-2nd,
        # p90 min, p90 max, predicted VOI (or None), same choice id/pool, template error mean (u) / n slices, hurt
        out["dec"] = [[(dd["name"] if dd["name"] == "engage" else dd["name"] + "@" + str(dd["delay"])), dd["anim"],
                       int(dd.get("grounded", 0)), round(dd.get("p90", -1), 3), round(dd.get("pmean", -1), 3),
                       round(dd.get("eng_p90", -1), 3), dd.get("ugap"), dd.get("p90_min"), dd.get("p90_max"),
                       dd.get("pvoi"), dd.get("same"),
                       round(float(np.mean(dd["terr"])), 3) if dd.get("terr") else None, len(dd.get("terr", ())),
                       dd.get("hurt", 0), round(dd["t0"], 2)] for dd in agent.decisions]
    if rs is not None:
        out["rng_draws"] = [rs.n_boss, rs.n_other]
    f.close()
    if record:
        return out, pack_instances(rec.done)
    return out

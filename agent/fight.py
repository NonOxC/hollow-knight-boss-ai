"""Phase 10: real (mortal) fights in the sim, attempts in sequence with memory carried over, full replay logs.

usage (from hk-pomdp):
  uv run python ../aa228-research/phase10/fight.py BOSS SEED ARM K OUTDIR [kappa=1 nu=0.5 tmax=300 log=1]
    ARM: learn | generic | facetank | reflex
    K attempts on the same boss; attempt a uses fight seed SEED*10 + a; memory (learn arm) carries across attempts.
Writes OUTDIR/<boss>_<seed>_<arm>_a<attempt>.jsonl.gz (replay log, INTERFACES.md) and appends a summary line per
attempt to OUTDIR/results.jsonl.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import os as _os
if _os.environ.get("HK10_KM") == "v1":            # A/B switch: the pre-extension knight model
    import km_v1 as _kmv1
    sys.modules["km"] = _kmv1
import km as _km  # noqa: E402
if _os.environ.get("HK10_EXACT_FLOOR") == "1":
    _km.EXACT_FLOOR = True

SHOWCASE = {"pure_vessel", "troupe_master_grimm"}


def _r(v, n=3):
    return round(float(v), n)


def run_attempt(boss, fseed, arm, agent=None, tmax=300.0, log_path=None, attempt=0, kappa=None, rehearsal=False):
    if boss in SHOWCASE and not rehearsal:
        raise SystemExit(f"{boss} is a showcase boss: only the pre-registered rehearsal may run it")
    import obs as OB
    from hk_pomdp.agent.env import EXTRA_HIT_OBJECTS
    from hk_pomdp.world.fight import Fight
    from hk_pomdp.world.hero import HeroInput
    from hkagent.control import Agent as HKAgent
    from hkagent.perceive import AnimIdMap, Perception
    from hkagent.rngstream import install
    import numpy as np

    t_wall = time.perf_counter()
    f = Fight(boss, seed=fseed, max_health=9)
    install(f, fseed)
    idmap = AnimIdMap(salt=f"gate1/{boss}")
    perc = Perception(f, idmap) if _os.environ.get("HK10_PERC") == "old" else OB.Perception10(f, idmap)
    base = None
    if arm in ("facetank", "reflex"):
        base = HKAgent("nododge" if arm == "facetank" else "safety", rng=np.random.default_rng(fseed + 991))
    hit_names = set(f.spec.boss_objects) | set(EXTRA_HIT_OBJECTS.get(boss, ()))
    hp0_boss = f.boss_hp()
    ev_i = 0
    hits = masks = dealt = 0
    hp_prev = f.hero.health
    lg = gzip.open(log_path, "wt", encoding="utf-8") if log_path else None
    frame = 0
    nmax = int(tmax * 60)
    o = None
    p = perc()
    while frame < nmax and not f.done:
        o = OB.obs_from_sim(f, p, idmap, perc=perc)
        if base is not None:
            inp = base.input(f, p)
            btn = (inp.left, inp.right, inp.jump, inp.dash, inp.attack, inp.up, inp.down)
        else:
            agent.sim_fight = f if arm == "perfect" else None
            btn = agent.act(o)
            inp = HeroInput(left=btn[0], right=btn[1], jump=btn[2], dash=btn[3], attack=btn[4], up=btn[5],
                            down=btn[6])
        f.step(inp)
        frame += 1
        d = 0
        log = f.world.events_log
        for _, kind, info in log[ev_i:]:
            if kind == "enemy_damaged" and info[0] in hit_names and info[1] > 0:
                d += info[1]
        ev_i = len(log)
        dealt += d
        hurt = f.hero.health < hp_prev
        if hurt:
            hits += 1
            masks += hp_prev - f.hero.health
        hp_prev = f.hero.health
        p = perc()
        if base is not None:
            base.observe(f, p, hurt)
        else:
            agent.note_damage(d)
        if lg is not None:
            rec = {"f": frame, "t": _r(o.t),
                   "k": [_r(o.kx), _r(o.ky), 1 if o.ks.fr else -1, int(o.invul), int(f.hero.health)],
                   "kb": [_r(v) for v in o.kbox],
                   "b": [_r(o.bx), _r(o.by), int(o.bface), int(o.anim), o.clip],
                   "hz": [[int(h) % 1000000, _r(b[0]), _r(b[1]), _r(b[2]), _r(b[3]), _r(b[4])] for h, b in o.hazards],
                   "tg": [[_r(v) for v in b[:5]] for b in o.targets],
                   "in": ("L" if btn[0] else "") + ("R" if btn[1] else "") + ("J" if btn[2] else "")
                         + ("A" if btn[4] else "") + ("S" if btn[3] else "") + ("U" if btn[5] else "")
                         + ("D" if btn[6] else ""),
                   "hurt": int(hurt), "dmg": int(d), "boss_hp": int(f.boss_hp())}
            if base is None and agent.decided:
                pl = agent.last_plan
                rec["plan"] = dict(paths=pl["paths"], best=0, p_hit=pl["p_hit"], score=pl["score"],
                                   first=pl["first"], names=pl["names"], lam=pl["lam"])
                rec["heat"] = agent.belief.heat(0.2, o.kx, o.kw.floor)
                rec["mem"] = dict(n_inst=agent.belief.n_cur(),
                                  w=round(agent.belief.n_cur() / (agent.belief.n_cur() + agent.belief.S), 3))
            if frame == 1:
                lg.write(json.dumps({"header": 1, "boss": boss, "seed": fseed, "attempt": attempt, "arm": arm,
                                     "lam_kappa": kappa, "floor": _r(o.kw.floor), "xlo": _r(o.kw.xlo),
                                     "xhi": _r(o.kw.xhi)}) + "\n")
            lg.write(json.dumps(rec, separators=(",", ":")) + "\n")
    won = f.boss_defeated()
    res = dict(boss=boss, seed=fseed, arm=arm, attempt=attempt, win=bool(won), dead=bool(f.hero.c.dead),
               time=round(frame / 60.0, 2), dealt=dealt, boss_hp0=hp0_boss, boss_hp_end=int(f.boss_hp()),
               progress=round(1.0 if won else max(0.0, 1.0 - f.boss_hp() / max(hp0_boss, 1)), 4),
               hits=hits, masks_lost=masks,
               wall=round(time.perf_counter() - t_wall, 1))
    if base is None:
        agent.end_attempt(won, hp0_boss if won else None)
        res["plans"] = agent.nplans
        if arm == "perfect":
            res["clones"], res["clone_fail"] = agent.belief.n_clone, agent.belief.n_fail
    if lg is not None:
        lg.write(json.dumps(dict(footer=1, **res)) + "\n")
        lg.close()
    f.close()
    return res


def run_series(boss, seed, arm, K, outdir, kappa=1.0, nu=0.5, tmax=300.0, log=True, rehearsal=False, djump=True,
               horizon=5):
    from agent import Agent
    from belief import Memory
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    mem = Memory()
    out = []
    agent_arm = "learn" if arm == "learn_reset" else arm
    for a in range(K):
        if arm == "learn_reset":
            mem = Memory()                 # ablation: the same agent with its memory wiped before every attempt
        ag = Agent(mem, arm=agent_arm, kappa=kappa, nu=nu, boss=boss, djump=djump, horizon=horizon)             if agent_arm in ("learn", "generic", "perfect") else None
        lp = outdir / f"{boss}_{seed}_{arm}_a{a}.jsonl.gz" if log else None
        r = run_attempt(boss, seed * 10 + a, agent_arm if ag is not None else arm, ag, tmax, lp, a, kappa, rehearsal)
        r["arm"] = arm
        r["series_seed"] = seed
        out.append(r)
        with open(outdir / "results.jsonl", "a", encoding="utf-8") as fo:
            fo.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
    if arm == "learn":
        mem.save(outdir / f"mem_{boss}_{seed}.npz")
    return out


def main():
    boss, seed, arm, K, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
    kw = dict(a.split("=") for a in sys.argv[6:])
    run_series(boss, seed, arm, K, outdir, kappa=float(kw.get("kappa", 1.0)), nu=float(kw.get("nu", 0.5)),
               tmax=float(kw.get("tmax", 300)), log=kw.get("log", "1") == "1")


if __name__ == "__main__":
    main()

"""hkagent: per-animation Bayesian hazard / opportunity maps for Hollow Knight boss fights (DESIGN_v3, Gate 1 and
the Plan-A learner). Read-only use of hk-pomdp (import only, monkeypatches confined to this process).

Run from the hk-pomdp folder so `hk_pomdp` is importable:
    cd hk-pomdp; uv run python ../aa228-research/phase5/gate1/<script>.py ...
(the scripts put aa228-research on sys.path).

Modules
  grid      map grid (15 x 0.1 s slices, 1-u cells, 24 x 12), oriented-box rasterisation, frames
  beta      Beta quantiles without scipy
  rngstream seeded RNG stream for the boss's own FSM draws (wrapper around World.rng, no hk-pomdp edit)
  perceive  per-frame perception: animation ids (never names downstream), onset detector, visible boxes
  recorder  instance recorder (hazard + opportunity occupancy per onset, boss and knight frames)
  mapstore  instance store + Beta path queries (k of n instances intersected) + frame selection
  templates macro definitions, path templates recorded from the sim, path -> cell masks
  control   no-dodge heuristic, engage controller, safety layer, onset decision rule
  runner    frame loop that runs one arm on one fight and returns metrics + logs
"""

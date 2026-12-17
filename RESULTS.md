# Phase 10 results: every number traces to a file

Platform: Windows (laptop + AWS Windows, verified frame-identical). No Linux numbers back any claim.

## Pre-registered held-out evaluation (PREREG-10; sha256 25f7c765…)
- **Source:** runs/heldout/results.jsonl (4,000 fights) → `python analyze_eval.py runs/heldout/results.jsonl --out
  results/heldout_report.json`.
- **Design:** 5 held-out bosses × 32 series (seeds 700000–700031) × 5 attempts × 5 agents; mortal fights, tmax 300 s.
- **Agent:** snapshot v3 `575d062e…` (agent code = tune3 snapshot v2 `0fce1426…`); κ_learn = 4, κ_generic = 1.

| Hypothesis | Learner − comparator, W̄ (fraction of 5 attempts won) | 95% CI | p (one-sided) | Holm p | Bosses with Δ > 0 |
|---|---|---|---|---|---|
| H1 vs face-tank | +0.746 | [+0.725, +0.768] | 1e-5 | 4e-5 | 5/5 |
| H2 vs reflex | +0.636 | [+0.619, +0.654] | 1e-5 | 4e-5 | 5/5 |
| H3 vs generic | +0.316 | [+0.290, +0.343] | 1e-5 | 4e-5 | 4/5 |
| H4 vs learn_reset (attempts 2–5) | −0.009 | [−0.028, +0.011] | 0.796 | 0.796 | 2/5 |

- **Without enraged_guardian** (pre-specified secondary): H1 +0.892, H2 +0.755, H3 +0.434, H4 +0.037 [+0.021, +0.055]
  (Holm p 1.5e-4).
- **Reading:**
  - The learner wins far more than face-tank, the reflex and the generic predictor.
  - Carrying memory across attempts adds nothing on the primary analysis. Learning happens within the first fight.
  - On enraged_guardian, memory hurts: learn's win rate is .28/.25/.06/.09/.12 by attempt, against learn_reset's
    .28/.31/.25/.41/.34. A likely mechanism, untested: the ceiling turrets fire independently of the boss's animation,
    so the animation-keyed maps absorb unrelated beams.

Per boss, learner win rate by attempt (results/heldout_report.json → descriptive):
- **Broken Vessel:** 1.00 at every attempt (2.3 masks lost per fight).
- **Dung Defender:** 1.00 at every attempt (3.0 masks).
- **Hive Knight:** 1.00 at every attempt (2.5 masks).
- **Traitor Lord:** .88/.94/1.00/.94/.94 (4.2 masks).
- **Enraged Guardian:** see above.

| Agent | Win rate, all 5 attempts and bosses | Attempt 1 |
|---|---|---|
| Face-tank | 0.074 | 0.094 |
| Reflex | 0.184 | 0.169 |
| Generic | 0.504 | 0.525 |
| learn_reset | 0.828 | 0.831 |
| learn | 0.820 | 0.831 |

All rows are equal-weight boss means, computed exactly from runs/heldout/results.jsonl (figs/figA_learning_curve.png).

## Tuning (training bosses only; winner's curse: never quote as performance)
- **Source:** runs/tune3/results.jsonl, runs/tune3/selection.json.
- **Boss-averaged W̄:**

| Agent | W̄ |
|---|---|
| learn κ=1 / 2 / 4 | .775 / .757 / .800 |
| generic κ=1 / 2 / 4 | .250 / .236 / .246 |
| facetank | .193 |
| reflex | .239 |

## Belief accuracy (descriptive)
- **Source:** runs/belief_heldout/*.json (face-tank fights; seeds 9000000–9000004; exact rotated-box ground truth).
- **AUC 0.3 s ahead, mean of the 5 held-out bosses, attempts 1→5:** .68 / .78 / .77 / .83 / .80
  (figs/figC_belief.png).
- **Enraged Guardian:** .58 → .97.

## Knight model accuracy
- **Source:** km2_val/ (summarize_km2.py) and compare_km_smoke_20261207_001342.json.
- **Simulator** (exact floor; open floor, walls and pogo; n = 2,556 / 783 / 1,899 windows): median and p90 error
  0.000 u at 0.1, 0.3 and 0.5 s.
- **Real game:** approximate, one short log, n ≈ 40, p90 0.009 u at 0.5 s (figs/table_km.png).

## Real-time pipeline (live runner vs a simulated game; LIVE_RUNBOOK.md, runs/live_e2e/summary.txt)
- **Lockstep:** 9/9 wins.
- **Fixed 2-frame delay:** 8/9 with lag compensation, 6/9 without.
- **True real time:** 12/18, with Soul Master 0/6 (versus 4/6 run directly).
- **Planning time:** median 18 ms after exact speed-ups (from 27 ms; decisions verified identical over 1,800 frames).

## Pending
- Perfect-foresight subset (descriptive).
- Showcase rehearsal (PREREG-10S; picks the live boss).
- Real-game session.

## Presentation choice (2026-12-07)
- **Headline:** the video and slides lead with the secondary analysis without enraged_guardian (PREREG-10 §Secondary;
  stated reason: it shares mechanics with the training boss crystal_guardian). This choice was made AFTER the results;
  the primary (all 5) is shown alongside.
- **Disclosure:** the primary all-5 result (82%; H4 n.s.) is shown on the evaluation and limits slides.
- **Figures:** figs/*_4boss.png, made by `figures.py ... --exclude enraged_guardian --tag _4boss`. The 5-boss
  figures are unchanged.

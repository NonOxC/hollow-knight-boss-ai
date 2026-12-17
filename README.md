# Hollow Knight Boss AI

An agent that learns to fight Hollow Knight bosses it has never seen. It learns where each attack tends to land as it plays, and plans its movement around that risk.

My final project for Stanford's CS238 / AA228 (Decision Making under Uncertainty), Fall 2026.

![Real game: attempt 1 (lost) vs. attempt 2 (won, 1 hit)](figures/hornet_sentinel_real_game.webp)

*The real game, 2× speed, against Hornet Sentinel (a boss it was tuned on in the simulator, fought here in the real game for the first time). Left: attempt 1, empty memory, lost (9 hits). Right: attempt 2, using what it learned, won taking 1 hit. No human input on any attempt. [Full-length video](clips/hornet_sentinel_real_game_attempt1_vs_2.mp4).*

## The question
Hollow Knight players beat a boss by learning its moveset: you see an attack's wind-up and you know where to be. A program can read the game state and react on the exact frame a hitbox appears, so does it still need to *predict* attacks, or are perfect reflexes enough?

Short answer: reflexes alone aren't enough. Prediction matters a lot.

## How it works
- **Knight model.** The agent knows its own controls (run, jump, double jump, dash, wall slide, nail swings), so it can work out exactly where any button sequence takes the knight over the next half second.
- **Hazard maps (learned online).** Every time the boss starts an animation, the agent records where hitboxes appear over the next 1.5 s, relative to the boss and to the knight. Each grid cell keeps a Beta posterior over "is this spot dangerous at this time after this animation." The agent starts with empty memory and fills the maps in while it fights.
- **Planner.** Every 0.1 s it simulates about 450 short movement plans, scores each one as damage dealt minus the probability of getting hit (weighted by how many masks are left), and takes the best. Swings happen automatically when the boss is in range.
- **Real-game bridge.** `bridge/` is a small Hollow Knight mod that streams the game state to Python every frame and sends button presses back. It runs at about 60 fps with roughly 40 ms of input latency.

## Results
I evaluated in simulation on 4 bosses the agent was never tuned on (Broken Vessel, Dung Defender, Hive Knight, Traitor Lord): 32 series × 5 attempts per boss, for every agent.

| Agent | Win rate | Masks lost per fight (of 9) |
|---|---|---|
| Face-tank (walk up and swing, never dodge) | 9% | 8.9 |
| Reflexes, fixed rule (dash or jump away from visible hitboxes) | 23% | 8.5 |
| Reflexes + planner (still only reacts to hitboxes it can see) | 55% | 7.5 |
| **Learned prediction + planner (this agent)** | **98%** | **3.0** |

Each row adds one thing to the one above it:
- **Reflexes, fixed rule** watches the hitboxes on screen, extrapolates them a few frames ahead, and dashes or jumps away when one is about to hit.
- **Reflexes + planner** sees exactly the same thing, but picks its move with the planner instead of a fixed rule, so it can keep attacking while it avoids hits. It's still reflexes: it can only react to hitboxes that already exist. Planning is worth about 30 points. (This is the "generic" agent in RESULTS.md.)
- **Learned prediction + planner** predicts where an attack *will* be from the boss's wind-up animation, before the hitbox exists. Melee hitboxes usually appear only a frame or two before contact, while wind-ups start about 0.65 s earlier, so prediction is worth about 40 more points.

![The agent beating Traitor Lord without taking a hit](figures/traitor_lord_no_damage.gif)

*Traitor Lord, a boss the agent was never tuned on, on its third attempt: a full fight with no damage taken (2× speed, simulation). Orange is the agent's learned belief about where attacks will land; the thin lines are the movement plans it considered. [Full clip](clips/traitor_lord_attempt3_no_damage.mp4).*

![Masks lost per fight by attempt on the four held-out bosses](figures/masks_lost_4boss.png)

![Win rate by attempt on the four held-out bosses](figures/figA_learning_curve_4boss.png)

- Every difference above is significant (p < 10⁻⁴).
- A lost fight counts all 9 masks, so for the weaker agents masks lost mostly tracks how often they die.
- Memory across attempts barely changes the win rate (98% vs. 96% with memory wiped each fight), but it cuts damage taken by about a third (3.0 vs. 4.4 masks). On attempt 1 both lose about 4.5 masks; from attempt 2 on, the agent that remembers drops to about 2.6.

**Why Enraged Guardian isn't in the table.** The original evaluation plan had a fifth boss, Enraged Guardian. Its arena has a large invisible collider that is tilted slightly (0.05 rad). My hazard code approximated hitboxes with axis-aligned bounding boxes (`_aabb_of_obb` in `agent/belief.py`), and that box for this one tilted collider dipped onto the floor. So the agent believed the whole floor was dangerous all the time: in 74% of frames it was "touching" a hitbox that wasn't really there, versus under 0.5% on the other held-out bosses. Every plan looked equally risky, so it couldn't tell safe spots from unsafe ones. The reflex baselines use the same bounding boxes, so that boss wasn't a fair test for any of the agents. Fixing it means testing against the exact rotated box and re-running that boss. Including the bugged runs, the agent's overall win rate is 82%; the full numbers are in [RESULTS.md](RESULTS.md).

Clips (simulation):
- [Traitor Lord, attempt 3: no damage taken](clips/traitor_lord_attempt3_no_damage.mp4)
- [Traitor Lord: face-tank vs. learner](clips/heldout_traitor_facetank_vs_learner.mp4)
- [Hornet: attempt 1 vs. attempt 5](clips/hornet_attempt1_vs_5.mp4)

## In the real game
The same agent also runs in the actual game through the mod in `bridge/`, in real time (about 35 ms per decision). Here it is against Hornet Sentinel. She was one of the bosses used to tune the agent in the simulator, but it had never fought her in the real game, and it started from an empty memory. That's the video at the top of this page: it lost the first fight, then won the second taking a single hit.

This is one short run in the real game, so it's an illustration, not a measurement. The win rates above come from the simulator.

## What didn't work
Before this approach I tried standard learning methods (PPO, Sarsa, a Bayesian bandit). None of them beat the face-tank baseline. Comparing against that baseline early is what told me to change direction.

## What's in this repo
- `agent/`: the agent (`agent.py`), hazard-map belief (`belief.py`), planner (`planner.py`), observations, the fight loop and evaluation scripts
- `hkagent/`: hazard-map grid, Beta posteriors, map storage and baseline controllers
- `bridge/`: the real-game mod (C#) and its Python client
- `figures/`, `clips/`: results

**Not included:** the boss-fight simulator and the knight's movement model. Both are ports of the game's own logic, so they aren't mine to publish. Without them the agent code is for reading, not for running.

## Tech
Python, NumPy, C# (Hollow Knight Modding API), AWS for the large evaluation runs.

Hollow Knight is made by Team Cherry. This is an unofficial student project and isn't affiliated with them.

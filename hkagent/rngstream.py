"""Give the boss's own FSM draws their own seeded RNG stream, without editing hk-pomdp.

Every random PlayMaker action in the sim draws from `self.world.rng` (Action.world is `fsm.world`, fsm.py), e.g.
SendRandomEventV3 (logic.py) via weighted_index(self.world.rng, ...). The FSM being executed is always on top of
`world.exec_stack` (Fsm.start / update / fixed_update / late_update push themselves, fsm.py ~566-614). So a
random.Random subclass installed as world.rng can route each draw by the FSM that is running: draws made while an FSM
on a boss object (BossSpec.boss_objects) is executing go to a 'boss' stream, everything else (projectiles, particles,
tk2d random frames, spawners on other objects) goes to an 'other' stream. Both are seeded from the fight seed.

Effect: the knight's behaviour can no longer shift the boss's attack-choice sequence by consuming shared draws
elsewhere (e.g. hit-effect spawns). The boss's own draw count can still differ between arms when its FSM branches on
knight position (range checks), so pairing is improved, not made exact.

Overriding random() and getrandbits() is enough: every other Random method (uniform, randrange, randint, choice)
is built on these two (CPython random.py picks _randbelow_with_getrandbits when a subclass defines getrandbits).
"""
from __future__ import annotations

import random


class StreamRNG(random.Random):
    def __init__(self, world, boss_names, seed: int):
        self._w = world
        self._names = frozenset(boss_names)
        self._boss = random.Random((int(seed) * 1_000_003 + 17) & 0xFFFFFFFF)
        self._other = random.Random(int(seed))
        self.n_boss = 0
        self.n_other = 0
        super().__init__(int(seed))

    def _stream(self):
        st = self._w.exec_stack
        if st:
            go = getattr(st[-1], "go", None)
            if go is not None and go.name in self._names:
                self.n_boss += 1
                return self._boss
        self.n_other += 1
        return self._other

    def random(self):
        return self._stream().random()

    def getrandbits(self, k):
        return self._stream().getrandbits(k)


def install(fight, seed: int) -> StreamRNG:
    r = StreamRNG(fight.world, fight.spec.boss_objects, seed)
    fight.world.rng = r
    return r

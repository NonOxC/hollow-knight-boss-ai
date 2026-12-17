"""Map store: past instances per (boss, animation id), Beta path queries, frame selection.

Path query (DESIGN_v3): for a candidate path mask P (flattened cells, one frame type), k = number of stored instances
whose grid intersects P (instance-based counting, so correlated cells count once), out of n. Posterior
Beta(a0 + k, b0 + n - k) with a pooled prior worth s = 2 pseudo-instances: a0 = s*m, b0 = s*(1-m), where m is the same
query's hit rate on the pooled prior sample (training bosses).

Frame selection: per key, the frame type (boss / knight) whose map gives the higher held-out log-likelihood of
"was the knight hit during this instance" (two-fold split, even / odd instances, label from instances where the
knight was not invulnerable at the onset), predicting with P(hit) = Beta posterior mean of the knight's ACTUAL path
(kpath) against the other fold. Ties / no data -> boss frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import grid as G
from .beta import beta_ppf

PRIOR_S = 2.0
Q = 0.9


def unpack(a: np.ndarray) -> np.ndarray:
    return np.unpackbits(a, axis=-1, count=G.NFLAT).astype(bool)


@dataclass
class KeyMap:
    haz: np.ndarray        # (n, 2, NFLAT) bool
    opp: np.ndarray        # (n, 2, NFLAT) bool
    fh: int = 0            # chosen hazard frame
    fo: int = 0            # chosen opportunity frame
    rho: float = 1.0       # P(swing deals damage | slash overlapped a visible hurtbox)
    ll: tuple = ()

    @property
    def n(self):
        return self.haz.shape[0]


def hits_of(stack: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """stack (n, NFLAT) bool, mask (NFLAT,) bool -> (n,) bool: instance intersects the mask."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return np.zeros(stack.shape[0], bool)
    return stack[:, idx].any(1)


def kpath_hit_matrix(haz_f: np.ndarray, kp_f: np.ndarray) -> np.ndarray:
    """(n, n) bool: does instance i's hazard grid intersect instance j's actual knight path (frame f)."""
    a = haz_f.astype(np.float32)
    b = kp_f.astype(np.float32)
    return (a @ b.T) > 0


def frame_ll(haz: np.ndarray, kpath: np.ndarray, hurt: np.ndarray, ok: np.ndarray):
    """Two-fold held-out log-likelihood per frame type. Returns (ll_boss, ll_knight, n_eval)."""
    n = haz.shape[0]
    if n < 4 or ok.sum() < 2:
        return (0.0, 0.0, 0)
    out = []
    fold = np.arange(n) % 2
    for f in (0, 1):
        M = kpath_hit_matrix(haz[:, f], kpath[:, f])    # M[i, j]: map instance i hits path of j
        ll = 0.0
        for side in (0, 1):
            tr = fold == side
            te = (fold != side) & ok
            if tr.sum() == 0 or te.sum() == 0:
                continue
            k = M[tr][:, te].sum(0)
            p = (k + 0.5) / (tr.sum() + 1.0)
            y = hurt[te]
            ll += float(np.sum(np.where(y, np.log(p), np.log1p(-p))))
        out.append(ll)
    return (out[0], out[1], int(ok.sum()))


def frame_ll_cf(haz: np.ndarray, dx0, dy0, bface, rng, max_test: int = 150):
    """Counterfactual held-out log-likelihood per frame type (the frame-selection criterion actually used).
    Two folds (even / odd instance index). For each test instance i and each candidate path c of the decision rule
    at delay 0 (engage + 7 escapes, templates recorded from the sim, composed at instance i's own onset geometry
    dx0 = kx0 - bx0, dy0, boss facing), the label is whether c intersects instance i's own hazard grid in frame f;
    the prediction is the fraction (k + 0.5) / (n + 1) of the other fold's instances whose frame-f grid c
    intersects. Unlike the knight's actual path only, this scores the frames on the paths the agent will query
    (long approaches, escapes), where a frame that pools different knight-boss distances fails.
    Returns (ll_boss, ll_knight, n_pairs)."""
    from . import templates as TP
    T, _ = TP.load_templates()
    cands = [c for c in TP.CANDIDATES if c[1] == 0.0]
    n = haz.shape[0]
    if n < 4:
        return (0.0, 0.0, 0)
    fold = np.arange(n) % 2
    ll = [0.0, 0.0]
    npair = 0
    for side in (0, 1):
        tr = np.flatnonzero(fold == side)
        te = np.flatnonzero(fold != side)
        if te.size > max_test:
            te = rng.choice(te, max_test, replace=False)
        for i in te:
            for c in cands:
                path = TP.compose(T, c, abs(float(dx0[i])), 0.0, 99.0, True)
                if path is None:
                    continue
                hz, _ = TP.to_masks(path, (0.0, 0.0), int(bface[i]), (float(dx0[i]), float(dy0[i])))
                npair += 1
                for f in (0, 1):
                    y = bool((haz[i, f] & hz[f]).any())
                    k = hits_of(haz[tr, f], hz[f]).sum()
                    p = (k + 0.5) / (tr.size + 1.0)
                    ll[f] += math.log(p) if y else math.log1p(-p)
    return (ll[0], ll[1], npair)


def rho_of(sw_ov, sw_land) -> float:
    o, l = float(np.sum(sw_ov)), float(np.sum(sw_land))
    return (l + 1.0) / (o + 1.0)


def build_keymap(arr: dict, sel: np.ndarray, rng: np.random.Generator, cap: int | None = None,
                 ll_cap: int = 1500) -> KeyMap:
    idx = np.flatnonzero(sel)
    if cap is not None and idx.size > cap:
        idx = np.sort(rng.choice(idx, cap, replace=False))
    haz = unpack(arr["haz"][idx])
    opp = unpack(arr["opp"][idx])
    li = idx if idx.size <= ll_cap else np.sort(rng.choice(idx, ll_cap, replace=False))
    hz_l = haz if li is idx else unpack(arr["haz"][li])
    kp = unpack(arr["kpath"][li])
    ok = ~arr["inv0"][li]
    llb_a, llk_a, _ = frame_ll(hz_l, kp, arr["hurt"][li], ok)       # actual-path criterion (diagnostic only)
    llb, llk, ne = frame_ll_cf(hz_l, arr["dx0"][li], arr["dy0"][li], arr["bface"][li], rng)
    fh = 1 if llk > llb else 0
    # opportunity frame: the boss's hurtbox is anchored to the boss, so the boss frame unless the knight frame
    # predicts the knight's actual landed swings better; with no landed-hit labels per slice, keep the boss frame
    fo = 0
    return KeyMap(haz=haz, opp=opp, fh=fh, fo=fo, rho=rho_of(arr["sw_ov"][idx], arr["sw_land"][idx]),
                  ll=(llb, llk, ne, llb_a, llk_a))


class MapStore:
    """maps[key] with key = animation id (identity) or 'pool' (one map per boss); prior = pooled training sample."""

    def __init__(self, maps: dict, prior: KeyMap | None):
        self.maps = maps
        self.prior = prior

    def get(self, key):
        return self.maps.get(key)

    @staticmethod
    def _post(k, n, m, upper: bool):
        a = PRIOR_S * m + k
        b = PRIOR_S * (1 - m) + n - k
        a, b = max(a, 1e-3), max(b, 1e-3)
        if min(a, b) > 40:
            mu = a / (a + b)
            sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
            return min(1.0, max(0.0, mu + 1.2815515655446004 * sd))
        return beta_ppf(Q, a, b)

    def p_hit_upper(self, km: KeyMap, mask2: np.ndarray, frame: int | None = None):
        """90th posterior percentile of P(path hit) for mask2 (2, NFLAT); also (k, n, m)."""
        f = km.fh if frame is None else frame
        n = km.n
        k = int(hits_of(km.haz[:, f], mask2[f]).sum())
        m = float(hits_of(self.prior.haz[:, f], mask2[f]).mean()) if self.prior is not None else 0.15
        return self._post(k, n, m, True), k, n, m

    def p_opp_upper(self, km: KeyMap, mask2: np.ndarray):
        f = km.fo
        n = km.n
        k = int(hits_of(km.opp[:, f], mask2[f]).sum())
        m = float(hits_of(self.prior.opp[:, f], mask2[f]).mean()) if self.prior is not None else 0.3
        return self._post(k, n, m, True), k, n, m


def load_store(maps_npz, maps_json, prior_npz, mode: str = "identity", min_n: int = 10, pool_cap: int = 3000,
               seed: int = 0) -> MapStore:
    """Exact-map store for one boss from build_maps.py outputs. mode 'identity': per-animation maps (keys with
    >= min_n instances) + 'pool' fallback; mode 'pooled': only 'pool'. Frame choices / rho come from the json."""
    import json as _json
    a = np.load(maps_npz)
    arr = {k: a[k] for k in a.files}
    meta = _json.loads(open(maps_json, encoding="utf-8").read())
    rng = np.random.default_rng(seed)
    maps = {}
    n = len(arr["anim"])
    idx = np.arange(n)
    if n > pool_cap:
        idx = np.sort(rng.choice(n, pool_cap, replace=False))
    pm = meta["pool"]
    maps["pool"] = KeyMap(haz=unpack(arr["haz"][idx]), opp=unpack(arr["opp"][idx]), fh=pm["fh"], fo=pm["fo"],
                          rho=pm["rho"])
    if mode == "identity":
        for k, row in meta.items():
            if k == "pool" or row["n"] < min_n:
                continue
            sel = arr["anim"] == int(k)
            maps[int(k)] = KeyMap(haz=unpack(arr["haz"][sel]), opp=unpack(arr["opp"][sel]), fh=row["fh"],
                                  fo=row["fo"], rho=row["rho"])
    pr = np.load(prior_npz)
    prior = KeyMap(haz=unpack(pr["haz"]), opp=unpack(pr["opp"]))
    return MapStore(maps, prior)

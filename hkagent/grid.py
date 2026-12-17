"""Map grid of DESIGN_v3: 15 time slices of 0.1 s (0-1.5 s after onset), 1-u cells from 12 u behind to 12 u in front
(x) and 3 u below to 9 u above (y) of the frame origin.

Frames (index 0 = boss, 1 = knight), both anchored at the onset:
  boss frame   x' = (x - bx0) * f0,  y' = y - by0        f0 = boss facing (+1 right / -1 left) at onset
  knight frame x' = (x - kx0) * s0,  y' = y - ky0        s0 = sign(kx0 - bx0): +x' points away from the boss
(The knight-frame orientation is our choice; the design fixes only the boss frame.)

Boxes are oriented rectangles (cx, cy, hl, hw, theta) in world coordinates (hk_pomdp.agent.features.obb_of_shape).
A box marks every 1-u cell that contains at least one point of a 0.25-u sub-grid lying inside the box (or the cell
under the box centre for tiny boxes), i.e. cells the box really overlaps, to 0.25-u resolution.
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.1
NT = 15
H = NT * DT
CELL = 1.0
X0, X1, Y0, Y1 = -12.0, 12.0, -3.0, 9.0
NX, NY = int((X1 - X0) / CELL), int((Y1 - Y0) / CELL)   # 24 x 12
NCELL = NX * NY
NFLAT = NT * NCELL                                       # 4320 cells per instance grid
SUB = 4                                                  # sub-samples per cell per axis
FINE = CELL / SUB
FRAMES = ("boss", "knight")


def to_frame(origin, sgn, x, y):
    return (x - origin[0]) * sgn, y - origin[1]


def box_to_frame(b, origin, sgn):
    """World OBB -> frame OBB (mirroring flips the angle)."""
    cx, cy, hl, hw, th = b[:5]
    x, y = to_frame(origin, sgn, cx, cy)
    return (x, y, hl, hw, th if sgn > 0 else math.pi - th)


def raster_obb(grid2d: np.ndarray, b) -> None:
    """OR the cells covered by frame-coordinate OBB b into grid2d (NX, NY)."""
    cx, cy, hl, hw, th = b[:5]
    c, s = math.cos(th), math.sin(th)
    ex = abs(hl * c) + abs(hw * s)
    ey = abs(hl * s) + abs(hw * c)
    if cx + ex < X0 or cx - ex > X1 or cy + ey < Y0 or cy - ey > Y1:
        return
    i0 = max(0, int(math.floor((cx - ex - X0) / FINE)))
    i1 = min(NX * SUB - 1, int(math.floor((cx + ex - X0) / FINE)))
    j0 = max(0, int(math.floor((cy - ey - Y0) / FINE)))
    j1 = min(NY * SUB - 1, int(math.floor((cy + ey - Y0) / FINE)))
    if i0 <= i1 and j0 <= j1:
        xs = X0 + (np.arange(i0, i1 + 1) + 0.5) * FINE - cx
        ys = Y0 + (np.arange(j0, j1 + 1) + 0.5) * FINE - cy
        if abs(s) < 1e-9:
            mi = np.abs(xs) <= hl + 1e-6 if abs(c) > 0.5 else np.abs(xs) <= hw + 1e-6
            mj = np.abs(ys) <= hw + 1e-6 if abs(c) > 0.5 else np.abs(ys) <= hl + 1e-6
            ii = np.nonzero(mi)[0] + i0
            jj = np.nonzero(mj)[0] + j0
            if len(ii) and len(jj):
                grid2d[ii.min() // SUB: ii.max() // SUB + 1, jj.min() // SUB: jj.max() // SUB + 1] = True
        else:
            u = xs[:, None] * c + ys[None, :] * s
            w = -xs[:, None] * s + ys[None, :] * c
            m = (np.abs(u) <= hl + 1e-6) & (np.abs(w) <= hw + 1e-6)
            ii, jj = np.nonzero(m)
            if len(ii):
                grid2d[(ii + i0) // SUB, (jj + j0) // SUB] = True
    ic, jc = int(math.floor((cx - X0) / CELL)), int(math.floor((cy - Y0) / CELL))
    if 0 <= ic < NX and 0 <= jc < NY:
        grid2d[ic, jc] = True


def raster_aabb(grid2d: np.ndarray, x0, y0, x1, y1) -> None:
    """OR the cells overlapped (to 0.25-u resolution) by the axis-aligned box into grid2d."""
    raster_obb(grid2d, ((x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 2, 1e-3), max((y1 - y0) / 2, 1e-3), 0.0))


def cell_of(x, y):
    return int(math.floor((x - X0) / CELL)), int(math.floor((y - Y0) / CELL))

# Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
# SPDX-License-Identifier: BSD-3-Clause
"""Shared pieces of the ground-truth preparation of the playground sequences; frames and equations are in ../README.md."""
import os
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_MOCAP = 120.0


def load_traj(f, tag='V'):
    # lines "tag t x y z qx qy qz qw": pose of the IMU in the world of the odometry
    a = np.array([[float(x) for x in l.split()[1:]] for l in open(f) if l.startswith(tag)])
    return a[np.r_[True, np.diff(a[:, 0]) > 1e-4]]


class Mocap:
    # Mocap pose on a 2 ms grid: quadratic fit of the position and linear fit of the rotation over +-half frames, invalid near bad frames.

    def __init__(self, path, half=4, step=0.002, tol=0.004):
        G = np.load(path)
        t, p, q, bad = G['t'], G['p'], R.from_quat(G['q']), G['bad']
        self.raw_t, self.raw_p, self.raw_q, self.raw_bad = t, p, q, bad
        self.rotvec_BI_gyro = G['rotvec_BI']
        self.tg = np.arange(t[0] + 0.05, t[-1] - 0.05, step)
        n = len(self.tg)
        self.pg, self.rg, self.ok = np.full((n, 3), np.nan), np.zeros((n, 3)), np.zeros(n, bool)
        lo = np.searchsorted(t, self.tg - (half + 0.5) / F_MOCAP)
        hi = np.searchsorted(t, self.tg + (half + 0.5) / F_MOCAP)
        for j in range(n):
            z = np.arange(lo[j], hi[j])
            x = self.tg[j]
            if len(z) < 6 or bad[z].any() or t[z].min() > x - 0.012 or t[z].max() < x + 0.012:
                continue
            c = np.polyfit(t[z] - x, p[z], 2)
            r = p[z] - np.stack([np.polyval(c[:, a], t[z] - x) for a in range(3)], 1)
            if np.abs(r).max() >= tol:
                continue
            mid = z[len(z) // 2]
            rv = (q[mid].inv() * q[z]).as_rotvec()
            cr = np.polyfit(t[z] - x, rv, 1)
            self.pg[j] = c[2]
            self.rg[j] = (q[mid] * R.from_rotvec(cr[1])).as_rotvec()
            self.ok[j] = True
        self.step = step

    def valid(self, tq, before=0.03, after=0.03):
        # every grid point in [tq - before, tq + after] is valid
        c = np.r_[0, np.cumsum(~self.ok)]
        a = np.clip(np.searchsorted(self.tg, tq - before), 0, len(self.tg) - 1)
        b = np.clip(np.searchsorted(self.tg, tq + after), 1, len(self.tg))
        inside = (tq - before >= self.tg[0]) & (tq + after <= self.tg[-1])
        return inside & (c[b] - c[a] == 0) & (b > a)

    def pose(self, tq):
        # position and rotation of the body B in the mocap world M at tq; only where valid(tq)
        i = np.clip(np.searchsorted(self.tg, tq) - 1, 0, len(self.tg) - 2)
        w = ((tq - self.tg[i]) / self.step)[:, None]
        p = (1 - w) * self.pg[i] + w * self.pg[i + 1]
        r0, r1 = R.from_rotvec(self.rg[i]), R.from_rotvec(self.rg[i + 1])
        return p, r0 * R.from_rotvec((r0.inv() * r1).as_rotvec() * w)


def kabsch(a, b):
    # R, t with b ~ R a + t
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    Rm = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
    return Rm, cb - Rm @ ca


def rmse(e):
    return float(np.sqrt((np.asarray(e) ** 2).sum(-1).mean()))

# Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
# SPDX-License-Identifier: BSD-3-Clause
"""retime.py <p.npz> <gt.npz>: capture times of the mocap frames (120 Hz, delivered in WiFi bursts), clock offset and rotation to the IMU from the gyro."""
import os, sys, numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.optimize import least_squares
src, dst = sys.argv[1:3]; name = os.path.basename(src); d = np.load(src); m, im = d['mocap'], d['imu']; F = 120.0
arr = m[:, 1]; starts = np.r_[0, np.where(np.diff(arr) > 0.02)[0] + 1]; ends = np.r_[starts[1:], len(m)] - 1; L = ends - starts + 1; A = arr[ends]
def index(phi): return np.floor((A - A[0]) * F + phi).astype(int)
best = max(np.linspace(0, 1, 41)[:-1], key=lambda f: np.sum(np.diff(index(f)) == L[1:]))
nl = index(best); inc = np.diff(nl); gap = inc - L[1:]
# frames cannot overlap: push a burst later by one frame where needed
for b in range(1, len(nl)):
    if nl[b] - nl[b - 1] < L[b]: nl[b] = nl[b - 1] + L[b]
n = np.concatenate([np.arange(nl[b] - L[b] + 1, nl[b] + 1) for b in range(len(nl))])
t = A[0] + n / F
print(f"{name}: bursts {len(L)}, size median {np.median(L):.0f}, phase {best:.3f}, lossless increments {100*np.mean(gap==0):.0f}%, |gap|<=1 {100*np.mean(abs(gap)<=1):.0f}%, frames lost {int(np.diff(n).sum() - (len(n)-1))} ({100*(np.diff(n)-1).sum()/(n[-1]-n[0]):.1f}%)")

p, q = m[:, 2:5], R.from_quat(m[:, 5:9])
from scipy.interpolate import CubicSpline
off0 = np.median(im[:, 1] - im[:, 0]); ti, g = im[:, 0] + off0, im[:, 2:5]
keep = np.r_[True, np.diff(ti) > 1e-6]; ti, g = ti[keep], g[keep]
ker = np.ones(5) / 5; gsp = CubicSpline(ti, np.stack([np.convolve(g[:, c], ker, 'same') for c in range(3)], 1))
# gyro-integrated orientation (world arbitrary), bias applied later to first order by re-integration
def integrate(bias):
    dR = R.from_rotvec((0.5 * (g[1:] + g[:-1]) - bias) * np.diff(ti)[:, None]).as_matrix(); Q = np.empty((len(ti), 3, 3)); Q[0] = np.eye(3)
    for a in range(len(dR)): Q[a + 1] = Q[a] @ dR[a]
    return Slerp(ti, R.from_matrix(Q))
frozen = np.r_[False, np.all(np.diff(m[:, 2:], axis=0) == 0, axis=1)]
burst = np.repeat(np.arange(len(L)), L); shift = np.zeros(len(L), int)
def samples(nn, h=3):
    i = np.arange(len(nn) - h); ok = (nn[i + h] - nn[i] == h) & (burst[i + h] == burst[i])
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) * F / np.diff(nn).clip(1); w = np.degrees((q[:-1].inv() * q[1:]).magnitude()) * F / np.diff(nn).clip(1)
    bad = frozen.copy(); bad[1:] |= (v > 3) | (w > 300); cb = np.r_[0, np.cumsum(bad)]; ok &= (cb[i + h + 1] - cb[i] == 0); i = i[ok]
    return i, (q[i].inv() * q[i + h]).as_rotvec() * F / h, bad, v, w
def solve(nn, x0=None):
    i, wm, bad, v, w = samples(nn); tm = A[0] + 0.5 * (nn[i] + nn[i + 3]) / F
    if x0 is None:
        taus = np.arange(-0.3, 0.3, 0.005); mag = np.linalg.norm(wm, axis=1); cc = [np.corrcoef(mag, np.linalg.norm(gsp(tm + x), axis=1))[0, 1] for x in taus]; tau = taus[int(np.argmax(cc))]
        H = gsp(tm + tau).T @ wm; U, _, Vt = np.linalg.svd(H); R0 = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T; x0 = np.r_[R.from_matrix(R0).as_rotvec(), np.zeros(3), tau]
    res = lambda x: ((R.from_rotvec(x[:3]).as_matrix() @ (gsp(tm + x[6]) - x[3:6]).T).T - wm).ravel()
    s = least_squares(res, x0, loss='soft_l1', f_scale=0.03, diff_step=1e-4, x_scale=[.1, .1, .1, .01, .01, .01, .01])
    r = np.degrees(res(s.x)).reshape(-1, 3); return s, r, i, wm, bad, v, w
x = None
for it in range(5):
    nn = n + shift[burst]; s, r, i, wm, bad, v, w = solve(nn, x); x = s.x; RB = R.from_rotvec(x[:3]); SL = integrate(x[3:6])
    rr = np.linalg.norm(r, axis=1)
    if it == 0: print(f"   before DP : rot euler {RB.as_euler('xyz', degrees=True).round(3)} tau {x[6]*1e3:.2f} ms residual median {np.median(rr):.2f} p90 {np.percentile(rr,90):.2f} deg/s")
    S = np.arange(-4, 5); B = len(L); C = np.zeros((B, len(S))); bi = burst[i]
    for a, sh in enumerate(S):
        tm = A[0] + 0.5 * (n[i] + n[i + 3] + 2 * sh) / F; e = np.linalg.norm((RB.as_matrix() @ (gsp(tm + x[6]) - x[3:6]).T).T - wm, axis=1) / np.radians(1.0)
        np.add.at(C[:, a], bi, np.minimum(e ** 2, 25) / 3)
    C += 1.0 * np.abs(S)[None, :]
    D = C.copy(); bp = np.zeros((B, len(S)), int)
    for bb in range(1, B):
        a0, a1 = ends[bb - 1], starts[bb]; good = not (bad[a0] or bad[a1]); rel = (q[a0].inv() * q[a1])
        t0 = A[0] + (n[a0] + S) / F + x[6]; t1 = A[0] + (n[a1] + S) / F + x[6]
        lim = lambda z: np.clip(z, ti[0] + 1e-3, ti[-1] - 1e-3); Q0, Q1 = SL(lim(t0)), SL(lim(t1)); P = np.zeros((len(S), len(S)))
        for u in range(len(S)):
            dR = RB * (Q0[u].inv() * Q1) * RB.inv(); err = np.degrees((rel.inv() * dR).magnitude()); P[u] = np.minimum((err / 0.15) ** 2, 100) if good else 0
            P[u] += 1e6 * ((n[a1] + S) <= (n[a0] + S[u]))
        tot = D[bb - 1][:, None] + P; bp[bb] = tot.argmin(0); D[bb] = C[bb] + tot.min(0)
    path = np.zeros(B, int); path[-1] = D[-1].argmin()
    for bb in range(B - 1, 0, -1): path[bb - 1] = bp[bb, path[bb]]
    new = S[path]; ch = int((new != shift).sum()); shift = new
    if ch == 0: break
nn = n + shift[burst]; s, r, i, wm, bad, v, w = solve(nn, x); x = s.x; RB = R.from_rotvec(x[:3]); rr = np.linalg.norm(r, axis=1)
print(f"   after DP  : rot euler {RB.as_euler('xyz', degrees=True).round(3)} tau {x[6]*1e3:.2f} ms residual median {np.median(rr):.2f} p90 {np.percentile(rr,90):.2f} deg/s (signal rms {np.degrees(np.sqrt((wm**2).sum(1).mean())):.1f}), bursts shifted {100*np.mean(shift!=0):.0f}%, bad frames {100*bad.mean():.1f}%, gyro bias {np.degrees(x[3:6]).round(3)}")
# bootstrap over 10 s blocks: how well is the hand-eye rotation determined?
tm = A[0] + nn[i] / F; blk = ((tm - tm[0]) // 10).astype(int); E = []
for bb in np.unique(blk):
    z = blk == bb
    if z.sum() < 200: continue
    f = lambda y: ((R.from_rotvec(y[:3]).as_matrix() @ (gsp(A[0] + 0.5 * (nn[i[z]] + nn[i[z] + 3]) / F + x[6]) - x[3:6]).T).T - wm[z]).ravel(); E.append((R.from_rotvec(least_squares(f, x[:3], loss='soft_l1', f_scale=0.03).x) * RB.inv()).magnitude())
print(f"   hand-eye rotation of 10 s blocks vs whole bag: {np.degrees(E).round(2)} deg")
np.savez(dst, t=A[0] + nn / F + x[6] - off0, n=nn, p=p, q=m[:, 5:9], bad=bad, off0=off0, tau=x[6], rotvec_BI=x[:3], gyro_bias=x[3:6])

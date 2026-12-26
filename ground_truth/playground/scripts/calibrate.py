# Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
# SPDX-License-Identifier: BSD-3-Clause
"""calibrate.py <work dir> <trajectory dir>: IMU - mocap body extrinsics and time offset from odometry poses (playground_<k>_gslivo.txt, TUM), into calibration.yaml."""
import sys, numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from gt_common import HERE, Mocap, kabsch, rmse

SESSION = {1: 'a', 2: 'b', 3: 'b'}  # bag 1 was recorded after a restart, with a redefined mocap body
data = []
for k in (1, 2, 3):
    tr, mc = np.loadtxt(f'{sys.argv[2]}/playground_{k}_gslivo.txt')[8:-3], Mocap(f'{sys.argv[1]}/gt{k}.npz')
    tr = tr[mc.valid(tr[:, 0], 0.02, 0.04)]
    data.append((k, tr, mc))


# x = [l_I (3), dt, then per bag the alignment W -> M as rotation vector and translation]
def residual(x, sel, R_BI, split=False):
    out = []
    for n, j in enumerate(sel):
        k, tr, mc = data[j]
        pB, RB = mc.pose(tr[:, 0] + x[3])
        p_MI = pB - RB.apply(R_BI[SESSION[k]].apply(x[:3]))
        out.append(R.from_rotvec(x[4 + 6 * n:7 + 6 * n]).apply(tr[:, 1:4]) + x[7 + 6 * n:10 + 6 * n] - p_MI)
    return out if split else np.concatenate(out).ravel()


def rotations(x, sel):
    # R_BI of a session: mean over its poses of R_MB^-1 R_MW R_WI
    each = {}
    for n, j in enumerate(sel):
        k, tr, mc = data[j]
        RB = mc.pose(tr[:, 0] + x[3])[1]
        each.setdefault(SESSION[k], []).append(RB.inv() * R.from_rotvec(x[4 + 6 * n:7 + 6 * n]) * R.from_quat(tr[:, 4:8]))
    return {s: R.concatenate(v).mean() for s, v in each.items()}, each


def solve(sel, R_BI_other=None):
    x = [0, 0, 0, 0.008]
    for j in sel:
        k, tr, mc = data[j]
        Rm, t = kabsch(tr[:, 1:4], mc.pose(tr[:, 0] + 0.008)[0])
        x += list(R.from_matrix(Rm).as_rotvec()) + list(t)
    x = np.array(x, float)
    R_BI = rotations(x, sel)[0]
    for it in range(4):
        x = least_squares(residual, x, args=(sel, R_BI), loss='soft_l1', f_scale=0.005, x_scale=[.01] * 3 + [.005] + [.01, .01, .01, .1, .1, .1] * len(sel)).x
        R_BI = rotations(x, sel)[0]
    return x, R_BI


x, R_BI = solve([0, 1, 2])
e = residual(x, [0, 1, 2], R_BI, True)
_, each = rotations(x, [0, 1, 2])
deg = lambda r: np.degrees(r.magnitude())
print(f'joint: l_I mm {np.round(1e3 * x[:3], 1)} (norm {1e3 * np.linalg.norm(x[:3]):.1f})  dt {1e3 * x[3]:.2f} ms  position residual rmse mm ' + ' / '.join(f'{1e3 * rmse(v):.1f}' for v in e))
for s in R_BI:
    sc = deg(R.concatenate(each[s]) * R_BI[s].inv())
    print(f'  session {s}: R_BI quaternion xyzw {np.round(R_BI[s].as_quat(), 6)}  l_B mm {np.round(1e3 * R_BI[s].apply(x[:3]), 1)}  rotation scatter rms {np.sqrt((sc ** 2).mean()):.2f} deg')
print(f'  R_BI of session a against b: {deg(R_BI["a"].inv() * R_BI["b"]):.2f} deg')

print('leave one out (lever arm and time offset from the other bags; bag 1 keeps its own rotation):')
loo = {}
for j in range(3):
    others = [i for i in range(3) if i != j]
    xo, Ro = solve(others)
    k, tr, mc = data[j]
    Rk = Ro.get(SESSION[k], R_BI[SESSION[k]])
    pB, RB = mc.pose(tr[:, 0] + xo[3]); g = pB - RB.apply(Rk.apply(xo[:3]))
    Rm, t = kabsch(tr[:, 1:4], g); loo[k] = 1e3 * rmse(tr[:, 1:4] @ Rm.T + t - g)
    Rm0, t0 = kabsch(tr[:, 1:4], pB); none = 1e3 * rmse(tr[:, 1:4] @ Rm0.T + t0 - pB)
    print(f'  bag {k}: l_I mm {np.round(1e3 * xo[:3], 1)} dt {1e3 * xo[3]:.2f} ms -> ATE rmse {loo[k]:.1f} mm (joint fit {1e3 * rmse(e[j]):.1f}, mocap body origin without any extrinsics {none:.1f})')

with open(f'{HERE}/calibration.yaml', 'w') as f:
    f.write('# Mocap ground truth of GS_MO_LID_playground_1..3: body B tracked by the mocap, IMU frame I of the odometry.\n')
    f.write('# p_MB = p_MI + R_MI lever_I,  R_MI = R_MB R_BI,  time in the sensor clock = mocap time aligned with the gyro - time_offset.\n')
    f.write(f'lever_I: [{x[0]:.5f}, {x[1]:.5f}, {x[2]:.5f}]  # m, origin of B seen from the IMU, in I\n')
    f.write(f'time_offset: {x[3]:.5f}  # s\n')
    for k in (1, 2, 3):
        q = R_BI[SESSION[k]].as_quat(); q = q if q[3] >= 0 else -q
        f.write(f'playground_{k}:\n  R_BI_xyzw: [{q[0]:.7f}, {q[1]:.7f}, {q[2]:.7f}, {q[3]:.7f}]\n  residual_rmse_mm: {1e3 * rmse(e[k - 1]):.1f}\n  leave_one_out_rmse_mm: {loo[k]:.1f}\n  poses_used: {len(data[k - 1][1])}\n')
print('written calibration.yaml')

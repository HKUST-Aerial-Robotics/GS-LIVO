# Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
# SPDX-License-Identifier: BSD-3-Clause
"""export_gt.py <work dir>: ground truth of the playground bags as TUM files (IMU frame in the mocap world, sensor clock) and the mocap body as measured."""
import sys, numpy as np, yaml
from scipy.spatial.transform import Rotation as R
from gt_common import HERE, Mocap

cal = yaml.safe_load(open(f'{HERE}/calibration.yaml'))
l_I, dt = np.array(cal['lever_I']), cal['time_offset']


def write(path, t, p, q):
    with open(path, 'w') as f:
        for a, b, c in zip(t, p, q):
            f.write(f'{a:.6f} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {c[0]:.7f} {c[1]:.7f} {c[2]:.7f} {c[3]:.7f}\n')


for k in (1, 2, 3):
    mc = Mocap(f'{sys.argv[1]}/gt{k}.npz')
    R_BI = R.from_quat(cal[f'playground_{k}']['R_BI_xyzw'])
    ok = mc.ok
    R_MB = R.from_rotvec(mc.rg[ok])
    t = mc.tg[ok] - dt
    write(f'{HERE}/playground_{k}_gt.txt', t, mc.pg[ok] - R_MB.apply(R_BI.apply(l_I)), (R_MB * R_BI).as_quat())
    good = ~mc.raw_bad
    write(f'{HERE}/playground_{k}_mocap_body.txt', mc.raw_t[good] - dt, mc.raw_p[good], mc.raw_q[good].as_quat())
    gaps = np.diff(t); span = t[-1] - t[0]
    print(f'playground_{k}_gt.txt: {len(t)} poses at {1 / mc.step:.0f} Hz, {t[0]:.3f} .. {t[-1]:.3f} ({span:.1f} s), covered {100 * len(t) * mc.step / span:.0f} %, gaps above 0.1 s: {(gaps > 0.1).sum()} (longest {gaps.max():.2f} s)'
          f' | playground_{k}_mocap_body.txt: {good.sum()} of {len(good)} mocap frames')

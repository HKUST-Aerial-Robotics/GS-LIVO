#!/usr/bin/env python3
# Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
# SPDX-License-Identifier: BSD-3-Clause
"""Evaluate a TUM trajectory (e.g. Log/traj_tum.txt) against MARS-LVIG RTK positions from a bag or text file.

Usage:
  python3 scripts/eval_rtk.py --bag HKairport03.bag --traj Log/traj_tum.txt --tmax 275
  python3 scripts/eval_rtk.py --rtk rtk_enu.txt --traj Log/traj_tum.txt --tmax 275

Estimates a rigid SE(3) alignment, constant clock offset, and RTK antenna lever arm (in IMU frame).
Requires numpy and scipy (plus ROS `rosbag` if reading directly from a .bag file).
"""
import argparse
import math
import sys
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def lla_to_enu(lat_deg, lon_deg, alt):
    """WGS-84 geodetic coordinates to local ENU metres anchored at the first valid sample."""
    a = 6378137.0
    e2 = 6.69437999014e-3
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    N = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    X = (N + alt) * np.cos(lat) * np.cos(lon)
    Y = (N + alt) * np.cos(lat) * np.sin(lon)
    Z = (N * (1.0 - e2) + alt) * np.sin(lat)
    dX, dY, dZ = X - X[0], Y - Y[0], Z - Z[0]
    lat0, lon0 = lat[0], lon[0]
    slat, clat = math.sin(lat0), math.cos(lat0)
    slon, clon = math.sin(lon0), math.cos(lon0)
    E = -slon * dX + clon * dY
    N_e = -slat * clon * dX - slat * slon * dY + clat * dZ
    U = clat * clon * dX + clat * slon * dY + slat * dZ
    return np.column_stack([E, N_e, U])


def load_rtk_from_bag(bag_path, topic):
    import rosbag
    rows = []
    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, _ in bag.read_messages(topics=[topic]):
            t = msg.header.stamp.to_sec()
            if np.isfinite(msg.latitude) and np.isfinite(msg.longitude) and (msg.latitude != 0.0 or msg.longitude != 0.0):
                rows.append((t, msg.latitude, msg.longitude, msg.altitude))
    if not rows:
        sys.exit(f"No valid RTK messages found on topic {topic} in {bag_path}")
    arr = np.array(rows)
    arr = arr[np.argsort(arr[:, 0])]
    enu = lla_to_enu(arr[:, 1], arr[:, 2], arr[:, 3])
    return arr[:, 0], enu


def load_rtk_txt(path):
    arr = np.loadtxt(path)
    if arr.shape[1] >= 5:
        return arr[:, 0], arr[:, 2:5]
    if arr.shape[1] >= 4:
        return arr[:, 0], arr[:, 1:4]
    sys.exit(f"Unsupported RTK text format in {path}")


def main():
    p = argparse.ArgumentParser(description="Evaluate TUM trajectory against MARS-LVIG RTK ground truth.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--bag", help="ROS bag containing /dji_osdk_ros/rtk_position")
    src.add_argument("--rtk", help="Pre-extracted RTK ENU file (columns: t ... x y z)")
    p.add_argument("--topic", default="/dji_osdk_ros/rtk_position", help="RTK NavSatFix topic in bag")
    p.add_argument("--traj", default="Log/traj_tum.txt", help="Estimated TUM trajectory (default: Log/traj_tum.txt)")
    p.add_argument("--tmax", type=float, default=1e18,
                   help="Evaluate only the first TMAX seconds (e.g. 275 for HKairport03 before landing blind-zone drift)")
    args = p.parse_args()

    tg, G = load_rtk_from_bag(args.bag, args.topic) if args.bag else load_rtk_txt(args.rtk)
    tr = np.loadtxt(args.traj)
    if tr.ndim == 1:
        tr = tr[None, :]
    tr = tr[tr[:, 0] - tr[0, 0] <= args.tmax]
    t, P, Q = tr[:, 0], tr[:, 1:4], R.from_quat(tr[:, 4:8])

    best = None
    for d0 in np.arange(-6.0, 6.01, 0.25):
        M = np.stack([np.interp(t + d0, tg, G[:, k], np.nan, np.nan) for k in range(3)], axis=1)
        ok = ~np.isnan(M[:, 0])
        if ok.sum() < 50:
            continue
        x, y = P[ok] - P[ok].mean(0), M[ok] - M[ok].mean(0)
        U, _, Vt = np.linalg.svd(x.T @ y)
        Rm = Vt.T @ np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)]) @ U.T
        rmse = float(np.sqrt(((x @ Rm.T - y) ** 2).sum(1).mean()))
        if best is None or rmse < best[0]:
            best = (rmse, d0, Rm, M[ok].mean(0) - Rm @ P[ok].mean(0))
    if best is None:
        sys.exit("Could not overlap trajectory timestamps with RTK within +/- 6 s.")

    def res(params):
        M = np.stack([np.interp(t + params[6], tg, G[:, k]) for k in range(3)], axis=1)
        return (R.from_rotvec(params[:3]).apply(P + Q.apply(params[7:10])) + params[3:6] - M).ravel()

    x0 = np.r_[R.from_matrix(best[2]).as_rotvec(), best[3], best[1], 0.0, 0.0, 0.0]
    sol = least_squares(res, x0, x_scale=np.r_[np.ones(3) * 0.01, np.ones(3), 0.01, np.ones(3) * 0.1])
    e = res(sol.x).reshape(-1, 3)
    d = np.linalg.norm(e, axis=1)
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    rmse = float(np.sqrt((d ** 2).mean()))
    print(f"Trajectory : {args.traj} (n = {len(e)}, length = {L:.1f} m)")
    print(f"ATE vs RTK : RMSE = {rmse:.3f} m (xy = {np.sqrt((e[:, :2] ** 2).sum(1).mean()):.3f} m, "
          f"z = {np.sqrt((e[:, 2] ** 2).mean()):.3f} m), max = {d.max():.2f} m ({100.0 * rmse / max(L, 1e-6):.3f} %)")
    print(f"Estimated  : dt = {sol.x[6]:.3f} s, antenna lever arm (IMU frame) = {sol.x[7:10].round(3)} m")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
# SPDX-License-Identifier: BSD-3-Clause
"""Evaluate an estimated TUM trajectory against the motion-capture ground truth of playground_1/2/3.

Usage:
  python3 eval_trajectory.py <1|2|3> [traj_tum.txt] [--no-skip] [--max-diff 0.01]

Performs nearest-timestamp pairing and rigid SE(3) Umeyama alignment (translation RMSE,
matching `evo_ape tum <gt> <est> -a --pose_relation trans_part --t_start <t_start>`),
so it works even if `evo` is not installed.
"""
import argparse
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# First LiDAR scan + 1.0 s (sensor stands still during IMU initialisation).
T_START = {
    1: 946686037.5,
    2: 946684918.5,
    3: 946685092.6,
}


def load_tum(path):
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 8:
        raise ValueError(f"Expected 8 columns (t x y z qx qy qz qw) in {path}, got {data.shape[1]}")
    return data[np.argsort(data[:, 0])]


def pair_timestamps(t_est, t_gt, max_diff):
    idx = np.searchsorted(t_gt, t_est)
    idx_left = np.clip(idx - 1, 0, len(t_gt) - 1)
    idx_right = np.clip(idx, 0, len(t_gt) - 1)
    d_left = np.abs(t_est - t_gt[idx_left])
    d_right = np.abs(t_est - t_gt[idx_right])
    best_gt = np.where(d_left <= d_right, idx_left, idx_right)
    best_dt = np.minimum(d_left, d_right)
    mask = best_dt <= max_diff
    return np.where(mask)[0], best_gt[mask], best_dt[mask]


def align_se3(src, dst):
    """Rigid Umeyama alignment (no scale): R @ src.T + t ~= dst.T."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ np.diag([1.0, 1.0, np.linalg.det(Vt.T @ U.T)]) @ U.T
    t = cd - R @ cs
    return R, t


def main():
    p = argparse.ArgumentParser(description="Evaluate a TUM trajectory against playground mocap ground truth.")
    p.add_argument("seq", type=int, choices=[1, 2, 3], help="Sequence index (1, 2, or 3)")
    p.add_argument("traj", nargs="?", default=os.path.join(HERE, "..", "..", "Log", "traj_tum.txt"),
                   help="Estimated trajectory in TUM format (default: ../../Log/traj_tum.txt)")
    p.add_argument("--no-skip", action="store_true",
                   help="Include the first 1 s IMU-initialisation window (default: skip using --t_start)")
    p.add_argument("--max-diff", type=float, default=0.01,
                   help="Maximum timestamp pairing difference in seconds (default: 0.01)")
    args = p.parse_args()

    gt_path = os.path.join(HERE, f"playground_{args.seq}_gt.txt")
    if not os.path.isfile(args.traj):
        sys.exit(f"Estimated trajectory not found: {args.traj}")

    gt = load_tum(gt_path)
    est = load_tum(args.traj)
    t_start = None if args.no_skip else T_START[args.seq]
    if t_start is not None:
        est = est[est[:, 0] >= t_start]

    i_est, i_gt, dt = pair_timestamps(est[:, 0], gt[:, 0], args.max_diff)
    if len(i_est) < 3:
        sys.exit(f"Too few matched poses ({len(i_est)}). Check timestamps and sequence index.")

    P_est = est[i_est, 1:4]
    P_gt = gt[i_gt, 1:4]
    R, t = align_se3(P_est, P_gt)
    err = (P_est @ R.T + t) - P_gt
    dist_mm = np.linalg.norm(err, axis=1) * 1e3
    rmse_mm = float(np.sqrt(np.mean(dist_mm ** 2)))
    path_len = float(np.linalg.norm(np.diff(P_gt, axis=0), axis=1).sum())

    mode = "full trajectory (no --t_start)" if args.no_skip else f"t >= {t_start:.1f} (skipping first 1 s)"
    print(f"Sequence     : playground_{args.seq} ({mode})")
    print(f"Ground truth : {gt_path}")
    print(f"Estimate     : {os.path.abspath(args.traj)}")
    print(f"Matched poses: {len(i_est)} / {len(est)} (max |dt| = {dt.max() * 1e3:.2f} ms, GT length = {path_len:.2f} m)")
    print(f"APE trans (mm): RMSE = {rmse_mm:.2f} | Mean = {dist_mm.mean():.2f} | Median = {np.median(dist_mm):.2f} "
          f"| Std = {dist_mm.std():.2f} | Max = {dist_mm.max():.2f}")

    evo_flag = "" if args.no_skip else f" --t_start {T_START[args.seq]}"
    print(f"Equivalent evo: evo_ape tum {os.path.relpath(gt_path)} {os.path.relpath(args.traj)} -a --pose_relation trans_part{evo_flag}")


if __name__ == "__main__":
    main()

# Ground truth of the playground sequences

Motion-capture ground truth for `GS_MO_LID_playground_1.bag`, `_2.bag` and `_3.bag`, prepared so that a trajectory
can be evaluated directly with the bundled script (`eval_trajectory.py`) or [evo](https://github.com/MichaelGrupp/evo)
without any further calibration. Download the three ROS bags (6.4 GB total) from [Baidu Netdisk](https://pan.baidu.com/s/18eCpZVv71Nw0pEJhGVhuRg?pwd=hdi3) (extraction code: `hdi3`).

| File | Content |
|---|---|
| `playground_<k>_gt.txt` | Ground truth: pose of the IMU frame, TUM format `time x y z qx qy qz qw`, 500 Hz |
| `playground_<k>_mocap_body.txt` | The mocap body as measured, same format and clock, 120 Hz: no smoothing, no extrinsics |
| `eval_trajectory.py` | Standalone evaluation script (numpy only, no `evo` required) |
| `calibration.yaml` | Extrinsics between the mocap body and the IMU, time offset, residuals |
| `calibration.log` | Output of the calibration, including the leave-one-out test |
| `calib_input/` | The three GS-LIVO trajectories the extrinsics were estimated from |
| `scripts/` | Everything from the bags to these files |

## What the files contain

Each line of `playground_<k>_gt.txt` is the pose of the **IMU frame** $I$ in the **mocap world** $M$ at a time of the
**sensor clock**, the clock of the header stamps of `/livox/lidar` and `/livox/imu`. $I$ is the body frame of FAST-LIO style
odometry: the axes of the Livox Avia, origin at its IMU (LiDAR to IMU translation $[0.04165,\ 0.02326,\ -0.0284]$ m, rotation
identity). The $z$ axis of $M$ points up within a few degrees.

The mocap tracks a rigid body $B$ mounted on the sensor. With its pose $\mathbf{R}_{MB}(t)$, $\mathbf{p}_{MB}(t)$,

$$
\mathbf{R}_{MI}(t) = \mathbf{R}_{MB}(t)\,\mathbf{R}_{BI}, \qquad
\mathbf{p}_{MI}(t) = \mathbf{p}_{MB}(t) - \mathbf{R}_{MI}(t)\,\mathbf{l}_I ,
$$

where $\mathbf{l}_I$ is the origin of $B$ seen from the IMU, expressed in $I$, and $\mathbf{R}_{BI}$ rotates vectors from $I$ to $B$.
A mocap sample captured at $t_m$ (mocap time after alignment with the gyro, see below) is stamped

$$
t = t_m - \Delta t .
$$

| | Value |
|---|---|
| $\mathbf{l}_I$ | $[-45.8,\ -27.0,\ 26.3]$ mm, norm 59.3 mm |
| $\Delta t$ | 8.2 ms |
| $\mathbf{R}_{BI}$, `playground_1` | quaternion $(x, y, z, w) = (-0.00233,\ 0.02884,\ -0.72199,\ 0.69130)$ |
| $\mathbf{R}_{BI}$, `playground_2`, `playground_3` | quaternion $(x, y, z, w) = (0.00958,\ 0.02537,\ -0.71616,\ 0.69741)$ |

`playground_1` was recorded after a restart of the sensors. Its $\mathbf{R}_{BI}$ differs from the one of the other two bags by
1.7°, while those two agree within 0.3°, so it has its own; the lever arm is the same for all three.

`playground_<k>_mocap_body.txt` holds $\mathbf{p}_{MB}$, $\mathbf{R}_{MB}$ of the mocap frames that are not flagged as lost or frozen,
on the same clock. With it the extrinsics can be estimated again by any other method.

## Evaluating a trajectory

Write the estimated IMU poses as a TUM file (`time x y z qx qy qz qw`) with sensor-clock stamps.
You can evaluate directly with the bundled script (only `numpy` required, computes rigid SE(3) Umeyama alignment matching `evo_ape`):

```bash
# From the repository root (after running gs_livo_UAV.launch, which writes Log/traj_tum.txt)
python3 ground_truth/playground/eval_trajectory.py 1 Log/traj_tum.txt
python3 ground_truth/playground/eval_trajectory.py 2 Log/traj_tum.txt
python3 ground_truth/playground/eval_trajectory.py 3 Log/traj_tum.txt
# Add --no-skip to include the first 1 s IMU-initialisation window
```

Or evaluate with [evo](https://github.com/MichaelGrupp/evo) from this directory:

```bash
evo_ape tum playground_1_gt.txt estimate.txt -a --pose_relation trans_part --t_start 946686037.5
evo_ape tum playground_2_gt.txt estimate.txt -a --pose_relation trans_part --t_start 946684918.5
evo_ape tum playground_3_gt.txt estimate.txt -a --pose_relation trans_part --t_start 946685092.6
```

`-a` aligns the world frames with a rigid transformation. `--t_start` is the first LiDAR scan plus one second: the sensor
stands still during that second, and it is left out for the initialisation of the odometry. evo pairs every estimated pose
with the nearest ground-truth pose; at 500 Hz the pairing error is below 1 ms.

GS-LIVO writes such a file itself, `Log/traj_tum.txt` (`traj_save/traj_save_en: true`, set in the configuration of this launch file):

```bash
./run.sh gs_livo_UAV.launch
rosbag play GS_MO_LID_playground_1.bag
# stop the node with Ctrl-C, then
evo_ape tum ground_truth/playground/playground_1_gt.txt Log/traj_tum.txt -a --pose_relation trans_part --t_start 946686037.5
```

Position error of GS-LIVO after alignment (RTX 4060 Laptop; the extrinsics were estimated from earlier runs, `calib_input/`):

| Sequence | Length, duration | Ground truth available | RMSE | Median | Maximum | RMSE without `--t_start` |
|---|---|---|---|---|---|---|
| `playground_1` | 8 m, 43 s | 88 % | 6.1 mm | 4.7 mm | 18.9 mm | 8.1 mm |
| `playground_2` | 15 m, 39 s | 91 % | 5.3 mm | 4.4 mm | 15.3 mm | 6.2 mm |
| `playground_3` | 24 m, 63 s | 51 % | 9.5 mm | 7.7 mm | 27.9 mm | 9.6 mm |

In its first two frames, while the IMU is being initialised, GS-LIVO's
position can be off by several centimetres (8 cm in these runs, 16 cm in an earlier one); this is what the last column shows.

## How it was made

1. **Capture times.** `/Robot_1/pose` is recorded at 120 Hz, but it reaches the recording computer over WiFi in bursts of about
   12 frames, and its header carries the arrival time. The capture time of every frame is rebuilt from the frame count inside
   and between the bursts (`retime.py`). The raw topic must not be used as it is.
2. **Clock.** The offset between the mocap and the sensor clock is found per bag by matching the angular velocity of the
   mocap body with the gyro; no odometry is involved.
3. **Smoothing.** Around every output time the position is fitted with a quadratic and the rotation with a linear function over
   $\pm 4$ mocap frames (75 ms). Output times whose window holds a frozen or jumping frame, a gap, or a fit residual above 4 mm
   are left out, so the files have gaps where the mocap lost the body.
4. **Extrinsics.** $\mathbf{l}_I$ and $\Delta t$ are estimated jointly over the three bags from the positions of GS-LIVO
   (`calib_input/`), each bag with its own rigid alignment of the odometry world to $M$ (`calibrate.py`). $\mathbf{R}_{BI}$
   is the mean of $\mathbf{R}_{MB}^{-1}\,\mathbf{R}_{MW}\,\mathbf{R}_{WI}$ over a recording session.

## How good it is

| | `playground_1` | `playground_2` | `playground_3` |
|---|---|---|---|
| Position residual of the calibration, RMSE | 6.1 mm | 5.8 mm | 9.7 mm |
| Same with $\mathbf{l}_I$, $\Delta t$ from the other two bags | 6.9 mm | 6.2 mm | 9.8 mm |
| Same without extrinsics (mocap body origin taken as the IMU) | 29.3 mm | 18.4 mm | 37.3 mm |
| Rotation of the mocap against the odometry, RMS | 0.31° | 0.34° | 0.56° |

- **Position.** The residuals contain the error of the odometry and of the mocap together, so the ground truth is good to about
  5 mm. Differences of a few millimetres between two methods are not significant on these sequences.
- **Lever arm.** Estimated from two bags at a time it changes by up to 4 mm per axis. It comes from the positions of a
  LiDAR-inertial odometry, as in a pose-based hand-eye calibration; the bags hold no measurement that would give it
  independently of an odometry. `playground_<k>_mocap_body.txt` is there for anyone who wants to redo this step.
- **Time.** $\Delta t$ varies between 6 and 13 ms when estimated per bag; at the speeds of these sequences (median 0.1 to 0.4 m/s)
  3 ms are about 1 mm.
- **Rotation.** The orientation is given for completeness. Its noise is 0.3 to 0.6°, and $\mathbf{R}_{BI}$ is tied to the
  orientation of the odometry it was estimated from: a calibration against the gyro alone differs by 1.4°. Use
  `--pose_relation trans_part`.
- **Coverage.** In `playground_3` the mocap loses the body for half of the time; the longest gap is 7.5 s.

## Reproducing the files

From this directory, with ROS Noetic sourced (for the Python module `rosbag`) and the Python packages `numpy`, `scipy` and `pyyaml`:

```bash
mkdir -p work
for k in 1 2 3; do
  python3 scripts/extract.py /path/to/GS_MO_LID_playground_$k.bag work/p$k.npz
  python3 scripts/retime.py work/p$k.npz work/gt$k.npz
done
python3 scripts/calibrate.py work calib_input
python3 scripts/export_gt.py work
```

## License

The motion-capture ground truth files in this directory are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Copyright (c) 2024-2026 Sheng Hong). The helper scripts in `scripts/` and `eval_trajectory.py` are released under BSD-3-Clause.

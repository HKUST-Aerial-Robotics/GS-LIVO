# GS-LIVO

Real-time LiDAR-inertial-visual odometry that builds a 3D Gaussian-splatting map while it runs.

> S. Hong, C. Zheng, Y. Shen, C. Li, F. Zhang, T. Qin, and S. Shen,
> "GS-LIVO: Real-Time LiDAR, Inertial, and Visual Multisensor Fused Odometry With Gaussian Mapping,"
> *IEEE Transactions on Robotics*, vol. 41, pp. 4253–4268, 2025.
> [[IEEE T-RO](https://doi.org/10.1109/TRO.2025.3582809)] [[arXiv](https://arxiv.org/abs/2501.08672)] [[Project Page](http://gs-livo.tech:16888/)]

<p align="center">
  <img src="docs/overview.jpg" width="95%" alt="GS-LIVO system overview" />
</p>

**News:**
- **v1.0.0**: Official self-contained C++/CUDA release of GS-LIVO, featuring hash-indexed octree global mapping, sliding-window Gaussian optimisation, photometric IESKF visual update, analytical rasterizer camera-pose gradients, live rqt/web viewer, and motion-capture ground truth with evaluation scripts for `playground_1–3`.

The repository is self-contained: the Gaussian library, simple-knn, tinyply, Sophus, rpg_vikit and the
Livox message headers are in `thirdparty/` and `include/` and are compiled together with the odometry.
The only large dependency you fetch yourself is libtorch, and there is a script for it.

> **Non-commercial notice:** Because the bundled Gaussian rasterizer (`thirdparty/lib3dgs/`) and `thirdparty/simple-knn/` are governed by the Gaussian-Splatting License, the combined GS-LIVO software is for **non-commercial research and evaluation use only** (see Section 11).

## 1. Tested environments

| | Ubuntu 22.04 | Ubuntu 20.04 |
|---|---|---|
| ROS | Noetic ([ros-for-jammy PPA](https://launchpad.net/~ros-for-jammy/+archive/ubuntu/noetic)) | Noetic |
| C++ compiler | GCC 11.4 | GCC 11 (`g++-11`) |
| CMake | 3.22.1 | 3.24.0 |
| CUDA toolkit | 11.8 | 11.8 |
| libtorch | 2.0.1+cu118 | 2.0.1+cu118 |
| GPU | RTX 4060 Laptop, 8 GB | RTX 3090, 24 GB |
| Verified | build and run | build and run |

- **Platform scope:** Tested on **x86\_64** Linux with **CUDA 11.8** and RTX 30/40 series GPUs (`scripts/download_libtorch.sh` fetches the x86\_64 libtorch 2.0.1+cu118 package). Configuring with CMake 4.1 was also checked.

## 2. Prerequisites

1. **NVIDIA driver and CUDA 11.8 toolkit.** `nvcc` does not have to be on your `PATH`; `build.sh`
   checks `$CUDA_HOME` and `/usr/local/cuda-11.8` first before falling back to `/usr/local/cuda` or `PATH`.
2. **ROS Noetic, desktop-full**, which brings PCL, OpenCV, Eigen, `cv_bridge`, `pcl_ros`, RViz and `rqt`.
3. **CMake 3.18 or newer.** Ubuntu 20.04 ships 3.16, so install a newer one there (Kitware APT
   repository or pip).
4. System packages:

   ```bash
   sudo apt install ros-noetic-cmake-modules libglm-dev libyaml-cpp-dev python3-dev wget unzip
   ```

You do **not** need to install Sophus, rpg_vikit, simple-knn, tinyply or `livox_ros_driver`.

## 3. Build

```bash
git clone https://github.com/HKUST-Aerial-Robotics/GS-LIVO.git
cd GS-LIVO
./scripts/download_libtorch.sh     # 2.4 GB download, 4.2 GB extracted into thirdparty/libtorch
./build.sh
```

`build.sh` sources ROS, selects CUDA 11.8, removes any active conda environment from `PATH` for the
duration of the build, then configures and compiles into `build/`. It does not need a catkin workspace.

- **Memory.** Compiling against libtorch takes up to about 5 GB of RAM per compile job. The script uses
  at most 8 jobs; on machines with less than 32 GB use `JOBS=2 ./build.sh`.
- **Compiler.** On Ubuntu 20.04 build with GCC 11: `CXX=g++-11 ./build.sh`.
- **Multiple CUDA versions.** Set `CUDA_HOME=/usr/local/cuda-11.8 ./build.sh`.
- **libtorch somewhere else.** `./build.sh -DLIBTORCH_DIR=/path/to/libtorch`.
- **Slow download.** `download_libtorch.sh` resumes an interrupted download when run again.

## 4. Quick start

The quick-start example uses `CBD_Building_01.bag` from the
[FAST-LIVO2 dataset (Google Drive)](https://drive.google.com/drive/folders/1bf5LQ8iSxw-fD8BObZmouw7lRxNacfrA)
(Livox Avia, 1280×1024 camera, 118 s, 4.9 GB).

Terminal 1:

```bash
./run.sh gs_livo_SZB.launch
```

Terminal 2, once RViz is up:

```bash
source /opt/ros/noetic/setup.bash
rosbag play CBD_Building_01.bag
```

RViz and the live view open GUI windows, so the launch needs a desktop session. Over SSH, point it at the
machine's display first (e.g. `export DISPLAY=:0`), or run headless with `rviz:=false viewer_gui:=false`.
`run.sh` automatically removes any active conda environment from `PATH` so `rqt` uses the system ROS Python.

### What you should see

- RViz with the registered point cloud and trajectory.
- The rqt window **GS-LIVO Gaussian map** showing the map as it is built (see below), with the undistorted camera image
  and the mapping render at the same pose on the right.
- `psnr_val` printed in the terminal for every frame.

On `CBD_Building_01`, the printed PSNR climbs from about 14 dB on the first frame to about 30 dB within
60–80 frames, dipping briefly whenever the camera turns towards an unmapped area and recovering as that area fills in.

Wait until `psnr_val` stops printing (so any queued frames finish processing), then stop with `Ctrl-C` in terminal 1.
On exit, the node saves `Log/point_cloud.ply` (when `gs/save_ply: true`) and reports if any queued frames remained unprocessed.

### Watching the Gaussian map

RViz cannot display Gaussians. Every launch file opens the rqt window **GS-LIVO Gaussian map**, which shows the map while it is
built; the node renders every view on its GPU. `viewer_gui:=false` leaves the window closed, and `viewer:=false` turns the live view
off completely. The same view is served as a web page at `http://127.0.0.1:8090` for any recent browser. To watch from another machine,
either forward the port (`ssh -L 8090:127.0.0.1:8090 <user>@<host>`) and open `http://127.0.0.1:8090` locally, or start with
`viewer_address:=0.0.0.0` and open `http://<host>:8090`. The page has no authentication: with `0.0.0.0` anyone who reaches the port can see
the map and camera images. Behind an HTTP proxy, exclude the host from the proxy.

- **Moving around**: left drag rotates, right drag (or Shift) pans, wheel zooms, double click rotates about the clicked
  point, W A S D Q E move. *View* follows the sensor, follows it with its heading, looks through its camera, or stays free.
- **Shape**: splats as optimised, solid ellipsoids, or constant-size points.
- **Colour**: RGB, thin-axis direction, LiDAR normal, angle between the two, distance to the LiDAR plane, longest and
  shortest axis, opacity, depth, or the sliding window in green. Directions are coloured |x|, |y|, |z| = red, green, blue.
- **Images**: undistorted camera image and mapping render at the same pose.
- In the browser, settings can be passed in the URL hash, e.g. `http://127.0.0.1:8090/#shape=1&color=3`.

The view shows the whole map (not only the sliding window) and remains interactive after the bag ends. Views are rendered on the
GPU running GS-LIVO, capped at `gs/viewer_max_fps` (10) per second across all viewers with negligible overhead; nothing is rendered while no viewer is open.

## 5. Datasets, ground truth, and launch files

Each launch file loads one LiDAR/IMU configuration and one camera configuration from `config/`.

| Launch file | Calibration matches | Download & status |
|---|---|---|
| `gs_livo_SZB.launch` | [FAST-LIVO2 dataset](https://drive.google.com/drive/folders/1bf5LQ8iSxw-fD8BObZmouw7lRxNacfrA): `Retail_Street`, `CBD_Building_01`, `Bright_Screen_Wall` | Verified with `CBD_Building_01` |
| `gs_livo_UAV.launch` | `GS_MO_LID_playground_1–3` (recorded by the authors in a motion-capture room); same sensor rig & calibration as FAST-LIVO2 `HKU_*`, `CBD_Building_02`, `CBD_Building_03` | Bags (`playground_1–3`, 6.4 GB): [Baidu Netdisk](https://pan.baidu.com/s/18eCpZVv71Nw0pEJhGVhuRg?pwd=hdi3) (code: `hdi3`). Ground truth and evaluation script are in `ground_truth/playground/`. Verified on `playground_1–3` |
| `gs_livo_MARS_LVIG.launch` | [MARS-LVIG](https://mars.hku.hk/dataset.html) ([Google Drive folder](https://drive.google.com/drive/folders/1aG21le4QZl9LhSLE1O0vuVDQ8YgAwdas)): `HKairport01–03`, `HKisland01–03` (`AMtown`/`AMvalley` calibration commented in the config) | Verified with `HKairport03` and `HKisland03`, played from hover: `rosbag play -s 62 HKairport03.bag`, `rosbag play -s 72 HKisland03.bag` |

For MARS-LVIG, the image time offset `delta_time` depends on the sequence (per FAST-LIVO2's table): `-0.1` s for `HKairport02/03` and `HKisland03`, `0.0` for `HKisland01`, and `0.1` for `HKairport01` and `HKisland02`.

### Trajectory accuracy on the playground sequences (motion-capture ground truth)

[ground_truth/playground/](ground_truth/playground/) contains the motion-capture ground truth for `playground_1–3` as
TUM files (`time x y z qx qy qz qw` — pose of the IMU frame in the mocap world on the sensor clock, with mocap-to-IMU extrinsics
and time offset already applied), the raw mocap-body trajectories, calibration scripts, and a standalone evaluation script.
See [ground_truth/playground/README.md](ground_truth/playground/README.md) for the full coordinate-frame definitions, calibration procedure, and error budget.

Run and evaluate directly (using the bundled numpy-only script, or with [evo](https://github.com/MichaelGrupp/evo)):

```bash
./run.sh gs_livo_UAV.launch
rosbag play GS_MO_LID_playground_1.bag
# wait for mapping to finish, stop with Ctrl-C, then evaluate:

# Option 1: bundled evaluation script (only numpy required)
python3 ground_truth/playground/eval_trajectory.py 1 Log/traj_tum.txt

# Option 2: evo
evo_ape tum ground_truth/playground/playground_1_gt.txt Log/traj_tum.txt -a --pose_relation trans_part --t_start 946686037.5
```

`--t_start` is the first LiDAR scan plus one second (`946686037.5`, `946684918.5`, `946685092.6` for `playground_1–3`),
excluding the static IMU-initialisation second (`eval_trajectory.py` applies this by default; pass `--no-skip` to include it).

Position RMSE after rigid SE(3) alignment:

| Sequence | Length, duration | Ground truth coverage | RMSE (RTX 4060 Laptop) | RMSE (RTX 3090) | RMSE without `--t_start` |
|---|---|---|---|---|---|
| `playground_1` | 8 m, 43 s | 88 % | 6.1 mm | 6.1 mm | 8.1 mm |
| `playground_2` | 15 m, 39 s | 91 % | 5.3 mm | 5.4 mm | 6.2 mm |
| `playground_3` | 24 m, 63 s | 51 % | 9.5 mm | 9.5 mm | 9.6 mm |

The ground truth itself has a noise floor of about 5 mm, so differences of a few millimetres are not significant.
Without `--t_start`, the first two IMU-initialisation frames can be off by several centimetres (up to ~8 cm).

### RTK evaluation on MARS-LVIG

`config/MARS_LVIG/avia_realtime.yaml` enables `traj_save/traj_save_en: true` by default and writes `Log/traj_tum.txt`.
You can evaluate against the bag's RTK topic (`/dji_osdk_ros/rtk_position`) with the bundled script (estimates rigid SE(3) alignment, constant clock offset, and RTK antenna lever arm):

```bash
python3 scripts/eval_rtk.py --bag HKisland03.bag --traj Log/traj_tum.txt
python3 scripts/eval_rtk.py --bag HKairport03.bag --traj Log/traj_tum.txt --tmax 275
```

For `HKairport03`, `--tmax 275` stops evaluation before landing (~280 s), where ground points enter the LiDAR blind zone and LIO drifts.

## 6. Using your own sensors

Copy one pair of files from `config/` and one launch file from `launch/`, then adjust:

1. **Topics**: `common/lid_topic`, `common/imu_topic`, `camera/img_topic`. The launch files include an `image_transport/republish` node to convert compressed images to raw; if your bag already publishes raw images, update its `in:`/`out:` topic names or remove that line.
2. **LiDAR type and IMU**: `preprocess/lidar_type` (`1`: Livox Avia, `2`: Velodyne, `3`: Ouster, `4`: Hesai XT32, `5`: Livox Mid-360, `6`: Hesai Pandar128), `preprocess/scan_line`, and `preprocess/blind`. Note that **only Livox Avia has been verified** in this release, and `mapping/imu_en: true` is required in LIVO mode (`img_enable: 1`, `lidar_enable: 1`).
3. **Time offsets**: set `delta_time` (added to image timestamps, in seconds) and `uav/imu_time_offset` (subtracted from IMU timestamps) for your sensor rig — do **not** leave `0.1` or `-0.1` from the example configs if your sensors are already hardware-synchronised (`0.0`).
4. **Extrinsics**: both are given as a row-major 3×3 rotation and a 3D translation in metres.

| Parameter | Meaning |
|---|---|
| `mapping/extrinsic_R`, `mapping/extrinsic_T` | LiDAR to IMU: $p_I = R\,p_L + T$ |
| `camera/Rcl`, `camera/Pcl` | LiDAR to camera: $p_C = R_{cl}\,p_L + P_{cl}$ |

5. **Camera** (second YAML file): `cam_model: Pinhole`, `cam_width`, `cam_height`, `cam_fx`, `cam_fy`,
   `cam_cx`, `cam_cy`, and distortion `cam_d0`–`cam_d3`, all for the full-resolution image. `cam_cx`, `cam_cy` use OpenCV's convention (pixel centres at integer coordinates, as in `cv::calibrateCamera`); the loader adjusts them for `scale` and converts to the rasterizer's half-integer pixel centres. `scale` resizes the image and intrinsics before mapping (`0.5` turns 1280×1024 into 640×512). The Gaussian map requires the `Pinhole` model.

**Gaussian map parameters**

| Parameter | Meaning | Code default |
|---|---|---|
| `root_voxel_size` | Edge length in metres of a root voxel of the hash-indexed octree. One LiDAR hit brings all Gaussians of a root voxel into the window | 0.5 |
| `octree_max_level` | Subdivision levels inside a root voxel. Leaf spacing is `root_voxel_size / 2^octree_max_level` | 3 |
| `gs/max_leaves_per_root` | Maximum Gaussians per root voxel: `0` = one per leaf, `n > 0` = cap at `n` per root voxel | 0 |
| `scale_factor` | Initial in-plane size of a new Gaussian relative to the leaf spacing | 3.4 |
| `normal_rejecter` | Minimum LiDAR plane normal norm required to initialise a Gaussian | 0.03 |
| `gs/gs_iterations` | Optimisation iterations per frame | 4 |
| `gs/gs_position_lr`, `gs_feature_lr`, `gs_opacity_lr`, `gs_scaling_lr`, `gs_rotation_lr` | Learning rates (`gs_position_lr` and `gs_scaling_lr` are multiplied internally by `0.01` inside `lib3dgs`) | see `GaussianMapper::readParameters()` |
| `gs/sliding_window_size` | Maintenance trigger. Above this count, out-of-FoV root voxels are written back to the global map (least recently hit first) until the window reaches 90 % of this value. In-view Gaussians are never dropped | 100000 |
| `gs/fov_margin` | Extra image margin in pixels within which a voxel still counts as visible | 0 |
| `gs/border_gs` | Image border in pixels ignored by the field-of-view test | 4 |
| `gs/visual_update` | Photometric IESKF update of the full 6-DoF pose against the Gaussian map (see Section 7) | true |
| `gs/visual_iterations` | Gauss-Newton iterations of `visual_update` per pyramid level (3 levels) | 1 |
| `gs/visual_sigma_trans`, `gs/visual_sigma_rot_deg` | Reference-map uncertainty for `visual_update` in metres and degrees | 0.02, 0.3 |
| `gs/visual_sigma_px` | Additional depth-scaled reference-map uncertainty in pixels at median depth (`0` = off) | 0 |
| `gs/pose_refine_iterations` | Photometric refinement iterations of the mapping camera pose using analytical rasterizer pose gradients $\partial \mathcal{L} / \partial \tau$ (Eqs. 11–14 of the paper), `0` = off | 0 |
| `gs/save_ply` | Export all Gaussians to `Log/point_cloud.ply` on exit in standard 3DGS PLY format | false |
| `gs/viewer_port` | Port of the live view HTTP server (rqt & browser), `0` = off; launch files pass `8090` unless `viewer:=false` | 0 |
| `gs/viewer_address` | Listen IPv4 address (`0.0.0.0` allows remote viewing) | 127.0.0.1 |
| `gs/viewer_max_fps` | Maximum rendered views per second across all connected viewers | 10 |
| `save_GS_iter` | New Gaussians are inserted only while the current frame's rendered PSNR is below this threshold | 150 |

## 7. Pipeline overview

Per frame the system runs LiDAR-inertial odometry, photometric visual update against the Gaussian map, sliding-window maintenance,
optional rasterizer-gradient pose refinement (`gs/pose_refine_iterations`), GPU Gaussian optimisation (`gs/gs_iterations` iterations),
and new Gaussian insertion.

- **Global map and sliding window:** The global map is a spatial hash map of root voxels, each holding an octree with at most one Gaussian per leaf. The window and global map maintain two-way links: each global Gaussian stores its window slot index (`-1` if inactive) and each window slot points back to its octree leaf. When the window exceeds `gs/sliding_window_size`, out-of-FoV root voxels are evicted (least recently hit first) back to their octree leaves and holes are compacted from the rear before newly hit in-FoV root voxels are appended.
- **Visual update and analytical pose gradients:**
  - `gs/visual_update` (on by default) aligns the current image with the rendered Gaussian map over 3 pyramid levels by Gauss-Newton (jointly marginalising affine gain and bias) and feeds the 6-DoF pose measurement into the IESKF with covariance $C = \Lambda^{-1} + \Sigma_{\text{map}}$ and 99.9 % $\chi^2$ gating.
  - `gs/pose_refine_iterations` (off by default, e.g. `5` or `10`) refines the camera pose of each mapping step with frozen Gaussians using the **analytical camera-pose gradient $\partial \mathcal{L} / \partial \tau$ computed inside the CUDA rasterizer** (`thirdparty/lib3dgs/cuda_rasterizer/backward.cu`, following Eqs. 11–14 of the paper), regularised by the odometry pose prior.

## 8. Output

- **Topics & TF**: `/cloud_registered` (world-frame scan coloured by the image), `/aft_mapped_to_init` (odometry), TF `camera_init → aft_mapped`, `/path`, `/rgb_img`, `/gs_livo/performance` (PSNR and stage times), and `/gs_livo/points_stats` (global/window sizes). Note that `/aft_mapped_to_init` is published right after the LiDAR stage with wall-clock stamps and is not suited for trajectory evaluation.
- **Trajectory**: with `traj_save/traj_save_en: true`, `Log/traj_tum.txt` writes one TUM line `time x y z qx qy qz qw` per frame (IMU pose $T_{wi}$ after the final update of the frame, sensor timestamp).
- **Gaussian map**: with `gs/save_ply: true`, `Log/point_cloud.ply` is written on exit.
- **Rendered frames**: create `Log/rendered_image/` before starting to save each mapping step's render as `<frame>.png`.
- **Coloured scans**: with `pcd_save/pcd_save_en: true`, coloured scans are saved to `PCD/<n>.pcd` (`PCD/scan_poses.txt`) or `PCD/all_scans.pcd` (`interval: -1`).
- **`Log/`** (overwritten on each run): `nerf.txt` ($T_{cw}$ per frame), `performance.csv`, `visual_update.txt`, `pose_refined.txt` (when `gs/pose_refine_iterations > 0`), and `imu.txt`.

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `nvcc not found` or wrong CUDA version from `build.sh` | CUDA 11.8 toolkit is missing or another CUDA version is first on `PATH`. Set `CUDA_HOME=/usr/local/cuda-11.8`. |
| `No CMAKE_CUDA_COMPILER could be found` | `cmake` was called directly without `nvcc` on `PATH`. Use `./build.sh`. |
| `thirdparty/libtorch is missing` | Run `./scripts/download_libtorch.sh`. |
| Compiler killed or machine swaps during build | Too many parallel jobs for available RAM. Run `JOBS=2 ./build.sh`. |
| Wrong Python / Qt / OpenCV picked up | An active conda environment interferes with ROS. Both `build.sh` and `run.sh` automatically strip conda from `PATH`; if invoking `cmake` or `roslaunch` manually, run `conda deactivate` first. |
| `qt.qpa.xcb: could not connect to display` | No display (typical over SSH): `export DISPLAY=:0` on a desktop host, or pass `rviz:=false viewer_gui:=false`. |
| Map lags behind the bag | Machine is slower than the config requires. Reduce `gs/gs_iterations`, increase `root_voxel_size`, play slower (`rosbag play -r 0.8`), or disable RViz (`rviz:=false`). |
| `[ GS viewer ] cannot listen on 127.0.0.1:8090: Address already in use` | Another process holds port 8090: pass `viewer_port:=8091`. |

## 10. Repository layout

```
CMakeLists.txt        single build entry point
build.sh, run.sh      configure + compile, and launch
scripts/              download_libtorch.sh, eval_rtk.py
config/, launch/      sensor configurations and launch files
docs/                 overview.jpg
rqt/, plugin.xml      rqt live-view plugin (gs_livo_rqt)
web/                  viewer.html (browser live view)
ground_truth/         motion-capture ground truth of playground_1-3, eval_trajectory.py, and calibration scripts
include/, src/
  gs_livo             ROS node: sensor synchronisation and LiDAR-inertial odometry loop
  gaussian_mapper     Gaussian map: sliding window, optimisation, visual update, pose refinement
  GSVoxelOctree       global map: hash-indexed root voxels with per-voxel octrees
  gs_photometric      3-level photometric Gauss-Newton for visual update
  gs_viewer           live view HTTP render server
  voxel_map, IMU_Processing, preprocess, common_lib, utils/
                      LiDAR-inertial odometry core (FAST-LIVO2)
rviz_cfg/
thirdparty/           lib3dgs, simple-knn, tinyply, Sophus, rpg_vikit, nlohmann_json
Log/, PCD/            runtime output
```

## 11. License

- GS-LIVO's odometry and mapping source code is released under the **GNU General Public License v2.0** ([LICENSE](LICENSE)), as its LiDAR-inertial odometry core is adapted from [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2) (GPL-2.0).
- The standalone `rqt/` live-view plugin, `web/viewer.html`, and helper scripts in `scripts/` and `ground_truth/playground/` are released under BSD-3-Clause; the motion-capture ground truth data in `ground_truth/playground/` are released under CC BY 4.0.
- All bundled third-party components retain their original licences, listed in [thirdparty/README.md](thirdparty/README.md). In particular, `thirdparty/lib3dgs/` (including `cuda_rasterizer/`) and `thirdparty/simple-knn/` are governed by the **Gaussian-Splatting License**, which restricts the combined GS-LIVO software to **non-commercial research and evaluation use only**.

## 12. Citation

```bibtex
@article{hong2025gslivo,
  author  = {Hong, Sheng and Zheng, Chunran and Shen, Yishu and Li, Changze and Zhang, Fu and Qin, Tong and Shen, Shaojie},
  title   = {{GS-LIVO}: Real-Time {LiDAR}, Inertial, and Visual Multisensor Fused Odometry With {Gaussian} Mapping},
  journal = {IEEE Transactions on Robotics},
  volume  = {41},
  pages   = {4253--4268},
  year    = {2025},
  doi     = {10.1109/TRO.2025.3582809}
}
```

## 13. Acknowledgements

The LiDAR-inertial odometry core of GS-LIVO (IMU propagation, voxel map, sequential IESKF update) is adapted from
[FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2) and [FAST-LIVO](https://github.com/hku-mars/FAST-LIVO). GS-LIVO further builds on
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[gaussian-splatting-cuda](https://github.com/MrNeRF/gaussian-splatting-cuda), and
[rpg_vikit](https://github.com/uzh-rpg/rpg_vikit).

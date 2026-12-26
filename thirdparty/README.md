# Third-party code

Everything in this folder is built together with GS-LIVO by the top-level `CMakeLists.txt`.
Nothing here has to be installed system-wide.

| Folder / File | What it is | Upstream | License |
|---|---|---|---|
| `lib3dgs/` | Gaussian model, optimizer, scene handling, and differentiable rasterizer in C++/CUDA on top of libtorch (with analytical camera-pose gradient support in `cuda_rasterizer/`) | Forked in 2023 from [gaussian-splatting-cuda](https://github.com/MrNeRF/gaussian-splatting-cuda) by Janusch Patas and Inria's [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) / [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization) | Gaussian-Splatting License (`lib3dgs/LICENSE.md`, `lib3dgs/cuda_rasterizer/LICENSE.md`) — **non-commercial research and evaluation use only** |
| `lib3dgs/includes/stb_image*.h` | Single-header image I/O and resize utilities | [nothings/stb](https://github.com/nothings/stb) | MIT / Public Domain (see file headers) |
| `simple-knn/` | CUDA k-nearest-neighbour used to initialise Gaussian scales | [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn) | Gaussian-Splatting License (`simple-knn/LICENSE.md`) — **non-commercial research and evaluation use only** |
| `Sophus/` | Non-templated Sophus, commit `a621ff`, with the `so2.cpp` fix for recent compilers | [strasdat/Sophus](https://github.com/strasdat/Sophus) | MIT (see file headers) |
| `rpg_vikit/` | Camera models and vision utilities (`vikit_common`, `vikit_ros`) | [uzh-rpg/rpg_vikit](https://github.com/uzh-rpg/rpg_vikit) | GPLv3 (`rpg_vikit/LICENSE`) |
| `tinyply/` | PLY reader / writer | [ddiakopoulos/tinyply](https://github.com/ddiakopoulos/tinyply) | Public domain / BSD-2-Clause |
| `nlohmann_json/` | JSON for Modern C++ (3.11.2+ single header) | [nlohmann/json](https://github.com/nlohmann/json) | MIT (`nlohmann_json/LICENSE.MIT`) |
| `libtorch/` | Not in the repository. Downloaded by `scripts/download_libtorch.sh` | [pytorch.org](https://pytorch.org/get-started/locally/) | BSD-3-Clause |

`include/livox_ros_driver/` in the repository root holds the two generated message headers
(`CustomMsg.h`, `CustomPoint.h`) of [livox_ros_driver](https://github.com/Livox-SDK/livox_ros_driver)
(MIT License, Copyright (c) 2019 Livox), so the driver package is not needed to build or replay bags.

**Important:** Because `lib3dgs/` (including `cuda_rasterizer/`) and `simple-knn/` are linked into `gs_livo_node`
and are governed by the Gaussian-Splatting License, the combined GS-LIVO software is restricted to
**non-commercial research and evaluation use only**.

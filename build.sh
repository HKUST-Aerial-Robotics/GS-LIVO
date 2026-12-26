#!/usr/bin/env bash
# Configure and build GS-LIVO. Extra arguments go to the CMake configure step,
# e.g. ./build.sh -DLIBTORCH_DIR=/opt/libtorch
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"

ROS_SETUP="/opt/ros/${ROS_DISTRO:-noetic}/setup.bash"
if [ ! -f "$ROS_SETUP" ]; then
  echo "[build.sh] ROS setup file not found: $ROS_SETUP" >&2
  exit 1
fi
source "$ROS_SETUP"

# An active conda env puts its own Python/OpenCV/libstdc++ ahead of the system ones and breaks ROS builds.
if [ -n "${CONDA_PREFIX:-}" ] || [ -n "${CONDA_EXE:-}" ]; then
  conda_root="$(dirname "$(dirname "${CONDA_EXE:-$CONDA_PREFIX/bin/conda}")")"
  PATH="$(echo "$PATH" | tr ':' '\n' | grep -v -e "^${conda_root}" -e "^${CONDA_PREFIX:-__none__}" | paste -sd:)"
  export PATH
  echo "[build.sh] conda detected, removed it from PATH for this build"
fi

# Prefer CUDA_HOME or /usr/local/cuda-11.8 before falling back to PATH so multi-CUDA hosts pick CUDA 11.8.
for d in "${CUDA_HOME:-}" /usr/local/cuda-11.8 /usr/local/cuda; do
  if [ -n "$d" ] && [ -x "$d/bin/nvcc" ]; then
    export PATH="$d/bin:$PATH"
    break
  fi
done
if ! command -v nvcc >/dev/null 2>&1; then
  echo "[build.sh] nvcc not found. Install the CUDA 11.8 toolkit, or set CUDA_HOME=/path/to/cuda-11.8" >&2
  exit 1
fi
CUDA_REL="$(nvcc --version | grep -o 'release [0-9.]*')"
echo "[build.sh] using $(command -v nvcc) ($CUDA_REL)"
if [ "${SKIP_CUDA_CHECK:-0}" != "1" ] && [ "$CUDA_REL" != "release 11.8" ]; then
  echo "[build.sh] CUDA 11.8 is required for libtorch 2.0.1+cu118 (found $CUDA_REL). Set CUDA_HOME=/usr/local/cuda-11.8, or SKIP_CUDA_CHECK=1 to override." >&2
  exit 1
fi

if [ ! -f thirdparty/libtorch/build-version ] && [[ " $* " != *"-DLIBTORCH_DIR"* ]]; then
  echo "[build.sh] thirdparty/libtorch is missing, run ./scripts/download_libtorch.sh first" >&2
  exit 1
fi

if [ -z "${JOBS:-}" ]; then
  JOBS="$(nproc)"
  [ "$JOBS" -gt 8 ] && JOBS=8
fi

cmake -S . -B build "$@"
cmake --build build -j "$JOBS"

echo "[build.sh] done. Run with: ./run.sh <launch file>"

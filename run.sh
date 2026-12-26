#!/usr/bin/env bash
# Usage: ./run.sh [launch file] [roslaunch args]     e.g. ./run.sh gs_livo_SZB.launch rviz:=false
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# An active conda env puts its own Python/Qt ahead of the system ones and breaks rqt / ROS Python nodes.
if [ -n "${CONDA_PREFIX:-}" ] || [ -n "${CONDA_EXE:-}" ]; then
  conda_root="$(dirname "$(dirname "${CONDA_EXE:-$CONDA_PREFIX/bin/conda}")")"
  PATH="$(echo "$PATH" | tr ':' '\n' | grep -v -e "^${conda_root}" -e "^${CONDA_PREFIX:-__none__}" | paste -sd:)"
  export PATH
  echo "[run.sh] conda detected, removed it from PATH for this run"
fi

if [ ! -f build/devel/setup.bash ]; then
  echo "[run.sh] build/devel/setup.bash not found, run ./build.sh first" >&2
  exit 1
fi
source build/devel/setup.bash

LAUNCH="${1:-gs_livo_SZB.launch}"
shift || true
exec roslaunch gs_livo "$LAUNCH" "$@"

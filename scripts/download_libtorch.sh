#!/usr/bin/env bash
# Download libtorch 2.0.1 (CUDA 11.8, cxx11 ABI) into thirdparty/libtorch.
set -euo pipefail

DEST="$(dirname "$(readlink -f "$0")")/../thirdparty"
URL="https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.0.1%2Bcu118.zip"

if [ -f "$DEST/libtorch/build-version" ]; then
  echo "libtorch $(cat "$DEST/libtorch/build-version") already present in $DEST/libtorch"
  exit 0
fi

wget -c -O "$DEST/libtorch.zip" "$URL"
unzip -q "$DEST/libtorch.zip" -d "$DEST"
echo "libtorch $(cat "$DEST/libtorch/build-version") extracted to $DEST/libtorch"
echo "You can delete $DEST/libtorch.zip now."

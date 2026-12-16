#!/usr/bin/env bash
# build-engine.sh OUT_DIR — build the two-node engine (bertholomus/TensorFold, branch deepseek-v41-zig-tp2 at the
# v0.7.5 commit) plus this repo's GID patch, for the GB10 (aarch64, sm_121), inside NVIDIA's PyTorch container.
# Runs on any aarch64 Linux host with docker (a DGX Spark, or another arm64 box: the build needs no GPU).
# Writes OUT_DIR/{tensorfold-native, tf-dsv41-lanes, tf-dsv41-rank-cache, tf-dsv41-check, node_inputs.sh,
# make_token_map.py, BUILD_INFO.txt}.
set -euo pipefail
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")/.." && pwd)
ENGINE_COMMIT=e100ee8b1d806a9f516d7a01cbcbf06ae98d77e1      # = bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10 v0.7.5 ENGINE_COMMIT
ZIG=zig-aarch64-linux-0.17.0
IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
W=${WORK_DIR:-$PWD/tf-build}; mkdir -p "$W"; cd "$W"

[ -d TensorFold ] || git clone https://github.com/bertholomus/TensorFold.git
git -C TensorFold fetch -q origin deepseek-v41-zig-tp2
git -C TensorFold checkout -q "$ENGINE_COMMIT"
git -C TensorFold apply --check "$HERE/patches/0001-dsv41-TF_RDMA_GID_INDEX.diff" 2>/dev/null \
  && git -C TensorFold apply "$HERE/patches/0001-dsv41-TF_RDMA_GID_INDEX.diff" \
  || grep -q siteGid TensorFold/zig/src/families/dsv41/rdma.zig || { echo "GID patch does not apply" >&2; exit 1; }
[ -d $ZIG ] || { curl -sSfL https://ziglang.org/download/0.17.0/$ZIG.tar.xz | tar xJ; }

docker run --rm --network none --cpus "${BUILD_CPUS:-8}" --memory 24g --user "$(id -u):$(id -g)" -v "$W:/work" "$IMAGE" bash -c '
  set -e; export PATH=/work/'$ZIG':$PATH ZIG_GLOBAL_CACHE_DIR=/work/zigcache HOME=/work/home; mkdir -p $HOME
  cd /work/TensorFold
  zig build install native -Dtarget=aarch64-linux-gnu.2.28 -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121
  zig build test'
# The build runs offline (zig 0.17 + the fork vendor everything we needed). If your zig asks for a package, run the
# same docker command once without "--network none".

T=TensorFold
cp $T/zig-out/native/bin/tensorfold-native $T/zig-out/bin/tf-dsv41-lanes $T/zig-out/bin/tf-dsv41-rank-cache \
   $T/zig-out/bin/tf-dsv41-check $T/tools/dsv41-zig/inputs/node_inputs.sh $T/tools/dsv41-zig/inputs/make_token_map.py "$OUT/"
{ echo "engine $ENGINE_COMMIT + patches/0001-dsv41-TF_RDMA_GID_INDEX.diff, built $(date -u +%FT%TZ)"
  (cd "$OUT" && sha256sum tensorfold-native tf-dsv41-lanes tf-dsv41-rank-cache tf-dsv41-check node_inputs.sh make_token_map.py); } > "$OUT/BUILD_INFO.txt"
cat "$OUT/BUILD_INFO.txt"

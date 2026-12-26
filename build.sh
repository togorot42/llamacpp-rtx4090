#!/usr/bin/env bash
# build.sh [folder]: llama.cpp at the version of the patches, patched and built for an RTX 4090 (~/llama.cpp-optim by default)
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
folder=${1:-$HOME/llama.cpp-optim}
version=db5c03862e5d07b5e29f439287cf682f4a926af2 # b13713

git init -q "$folder"
cd "$folder"
git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$version"
git checkout -q FETCH_HEAD
for p in "$here"/patches/*.patch; do git apply "$p"; done
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON
cmake --build build
cp build/bin/llama-server build/bin/llama-server-p0 # name targeted by nvidia-application-profiles-rc

#!/usr/bin/env bash
# Lightweight wrapper regression; no framework compilation, fetch, or cleanup.
set -euo pipefail

test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
app_dir=$(cd -- "$test_dir/.." && pwd)
rootfs_dir=$(cd -- "$app_dir/../.." && pwd)
workspace=${XSAI_ENV_ROOT:-$(cd -- "$app_dir/../../../.." && pwd)}
scratch=$(mktemp -d "${TMPDIR:-/tmp}/xsai-wrapper-test.XXXXXX")
printf 'Test artifacts (retained): %s\n' "$scratch"

# Isolate make from caller overrides and source trees. Seed local repo copies
# while leaving canonical directories absent: implicit fallback must NOT occur.
unset MNN_SRC MNN_HOME NCNN_SRC NCNN_HOME LLAMA_CPP_SRC LLAMA_CPP_HOME
unset GGML_XSAI GGML_XSAI_FUSED_Q8 GGML_XSAI_PROJECTIONS XSAI_BLAS_PREFIX MAKEFLAGS MFLAGS MAKEOVERRIDES
unset MOBILENET_V2_ONNX_URL MOBILENET_V2_ONNX_SHA256 ONNX_FILE
unset XSAI_ENV_ROOT XS_PROJECT_ROOT RISCV_ROOTFS_HOME ROOTFS_BUILD_DIR
mkdir -p "$scratch/workspace/mk"
cp "$workspace/mk/memory.mk" "$scratch/workspace/mk/"
mkdir -p "$scratch/workspace/llvm-home/bin" "$scratch/xsai-install/lib/cmake/xsai-blas"
touch "$scratch/workspace/llvm-home/bin/clang" "$scratch/xsai-install/lib/cmake/xsai-blas/xsai-blas-config.cmake"
chmod +x "$scratch/workspace/llvm-home/bin/clang"
for app in mnn ncnn llama.cpp; do
    wrapper="$scratch/workspace/firmware/riscv-rootfs/apps/$app"
    mkdir -p "$wrapper/repo"
    cp "$rootfs_dir/apps/$app/Makefile" "$wrapper/"
    printf 'cmake_minimum_required(VERSION 3.19)\nproject("llama.cpp" C CXX)\n' > "$wrapper/repo/CMakeLists.txt"
done

expect_failure() {
    local pattern=$1
    shift
    if "$@" >"$scratch/failure.log" 2>&1; then
        echo "FAIL: expected rejection: $*" >&2
        exit 1
    fi
    if ! grep -Fq "$pattern" "$scratch/failure.log"; then
        echo "FAIL: expected diagnostic '$pattern'" >&2
        sed -n '1,100p' "$scratch/failure.log" >&2
        exit 1
    fi
}

fake_apps="$scratch/workspace/firmware/riscv-rootfs/apps"
fixture_mnn="$scratch/fixture/MNN"
fixture_ncnn="$scratch/fixture/ncnn"
mkdir -p "$fixture_mnn/source/backend/cpu/compute" "$fixture_mnn/source/backend/cpu/ame" "$fixture_ncnn"
touch "$fixture_mnn/CMakeLists.txt" \
    "$fixture_mnn/source/backend/cpu/compute/ame_xsa.c" \
    "$fixture_mnn/source/backend/cpu/compute/ame_xsa.h" \
    "$fixture_mnn/source/backend/cpu/ame/xsai_alloc.c" \
    "$fixture_mnn/source/backend/cpu/ame/xsai_alloc.h" \
    "$fixture_ncnn/CMakeLists.txt"
for goal in source-ready repo; do
    expect_failure 'set MNN_SRC=' make -s -C "$fake_apps/mnn" "$goal"
    expect_failure 'set NCNN_SRC=' make -s -C "$fake_apps/ncnn" "$goal" MNN_SRC="$fixture_mnn"
    expect_failure 'set LLAMA_CPP_SRC=' make -s -C "$fake_apps/llama.cpp" "$goal"
done

# Existing HOME aliases still work, SRC is authoritative when both are supplied.
make -s -C "$fake_apps/mnn" source-ready MNN_HOME="$fixture_mnn"
make -s -C "$fake_apps/mnn" source-ready MNN_HOME="$scratch/missing" MNN_SRC="$fixture_mnn"
make -s -C "$fake_apps/ncnn" source-ready NCNN_HOME="$fixture_ncnn" MNN_HOME="$fixture_mnn"
make -s -C "$fake_apps/ncnn" source-ready NCNN_HOME="$scratch/missing" NCNN_SRC="$fixture_ncnn" MNN_SRC="$fixture_mnn"
make -s -C "$fake_apps/llama.cpp" source-ready LLAMA_CPP_HOME=repo
make -s -C "$fake_apps/llama.cpp" source-ready LLAMA_CPP_HOME="$scratch/missing" LLAMA_CPP_SRC=repo
expect_failure 'requires the MNN' make -s -C "$fake_apps/ncnn" source-ready NCNN_SRC=repo MNN_SRC="$scratch/missing"
expect_failure 'requires the MNN' make -s -C "$fake_apps/ncnn" ame-lib NCNN_SRC=repo MNN_SRC="$scratch/missing"
expect_failure 'AME LLVM tool missing' make -s -C "$fake_apps/ncnn" ame-lib NCNN_SRC=repo MNN_SRC="$fixture_mnn" LLVM_HOME="$scratch/missing"
cp "$rootfs_dir/apps/mnn/nemu-signal.c" "$fake_apps/mnn/"
expect_failure 'RISC-V GCC not found' make -s -C "$fake_apps/mnn" "$fake_apps/mnn/build-riscv/nemu-signal" CROSS_GCC="$scratch/missing-gcc"

# Model-source checks do not invoke conversion tools or contact the network.
printf 'ONNX checksum fixture\n' > "$scratch/model.onnx"
model_hash=$(sha256sum "$scratch/model.onnx" | cut -d' ' -f1)
make -s -C "$fake_apps/mnn" model-source-ready ONNX_FILE="$scratch/model.onnx" MOBILENET_V2_ONNX_SHA256="$model_hash"
expect_failure 'MOBILENET_V2_ONNX_SHA256 is required' make -s -C "$fake_apps/mnn" model-source-ready ONNX_FILE="$scratch/model.onnx"
expect_failure 'FAILED' make -s -C "$fake_apps/mnn" model-source-ready ONNX_FILE="$scratch/model.onnx" MOBILENET_V2_ONNX_SHA256=0000000000000000000000000000000000000000000000000000000000000000
expect_failure 'supply ONNX_FILE' make -s -C "$fake_apps/mnn" model-source-ready ONNX_FILE="$scratch/absent.onnx"

# Absolute canonical default is stable even though the local repo exists.
make -s -C "$fake_apps/llama.cpp" print-config >"$scratch/config.log"
grep -Fxq "LLAMA_CPP_SRC=$scratch/workspace/software/llama.cpp" "$scratch/config.log"
grep -Fxq "GGML_XSAI=OFF" "$scratch/config.log"
grep -Fxq "GGML_XSAI_FUSED_Q8=OFF" "$scratch/config.log"
grep -Fxq "GGML_XSAI_PROJECTIONS=OFF" "$scratch/config.log"
grep -Fxq "XSAI_BLAS_PREFIX=$scratch/workspace/build/xsai-blas/linux/install" "$scratch/config.log"
grep -Fxq "XSAI_BLAS_DIR=$scratch/workspace/build/xsai-blas/linux/install/lib/cmake/xsai-blas" "$scratch/config.log"
if grep -Eq '^(MNN_SRC|XSAI_ALLOC_SRC|XSAI_ALLOC_HEADER|GGML_RV_AME)=' "$scratch/config.log"; then
    echo "FAIL: legacy allocator or AME knobs leaked into print-config" >&2
    exit 1
fi

expect_failure 'GGML_XSAI must be ON or OFF' make -s -C "$fake_apps/llama.cpp" print-config GGML_XSAI=typo
expect_failure 'lacks ggml-xsai' make -s -C "$fake_apps/llama.cpp" target-configure \
    LLAMA_CPP_SRC=repo LLVM_HOME="$scratch/workspace/llvm-home" GGML_XSAI=ON
mkdir -p "$fake_apps/llama.cpp/repo/ggml/src/ggml-xsai"
touch "$fake_apps/llama.cpp/repo/ggml/src/ggml-xsai/CMakeLists.txt"
expect_failure 'xsai-blas CMake package not found' make -s -C "$fake_apps/llama.cpp" target-configure \
    LLAMA_CPP_SRC=repo LLVM_HOME="$scratch/workspace/llvm-home" GGML_XSAI=ON

make -s -n -C "$fake_apps/llama.cpp" target-configure \
    LLAMA_CPP_SRC=repo LLVM_HOME="$workspace/llvm-home" \
    TARGET_BUILD_DIR="$scratch/target-off" >"$scratch/target-off.log"
grep -Fq -- "-DGGML_XSAI=OFF" "$scratch/target-off.log"
if grep -Fq -- "-Dxsai-blas_DIR=" "$scratch/target-off.log"; then
    echo "FAIL: CPU-only configure requested xsai-blas" >&2
    exit 1
fi

make -s -n -C "$fake_apps/llama.cpp" target-configure \
    LLAMA_CPP_SRC=repo LLVM_HOME="$workspace/llvm-home" \
    TARGET_BUILD_DIR="$scratch/target-on" GGML_XSAI=ON \
    XSAI_BLAS_PREFIX="$scratch/xsai-install" >"$scratch/target-on.log"
grep -Fq -- "-DGGML_XSAI=ON" "$scratch/target-on.log"
grep -Fq -- "-DGGML_XSAI_PROJECTIONS=OFF" "$scratch/target-on.log"
expect_failure 'must be ON or OFF' make -s -C "$fake_apps/llama.cpp" print-config GGML_XSAI_FUSED_Q8=
expect_failure 'must be ON or OFF' make -s -C "$fake_apps/llama.cpp" print-config 'GGML_XSAI_PROJECTIONS=ON OFF'
expect_failure 'requires GGML_XSAI=ON' make -s -C "$fake_apps/llama.cpp" print-config GGML_XSAI_FUSED_Q8=ON
expect_failure 'requires GGML_XSAI_FUSED_Q8=ON' make -s -C "$fake_apps/llama.cpp" print-config GGML_XSAI_PROJECTIONS=ON
project_args=(-s -C "$fake_apps/llama.cpp" target-configure LLAMA_CPP_SRC=repo LLVM_HOME="$scratch/workspace/llvm-home"
    TARGET_BUILD_DIR="$scratch/target-on" GGML_XSAI=ON GGML_XSAI_FUSED_Q8=ON GGML_XSAI_PROJECTIONS=ON
    XSAI_BLAS_PREFIX="$scratch/xsai-install" CMAKE=echo)
expect_failure 'xsai-tests requires GGML_XSAI=ON' make -s -C "$fake_apps/llama.cpp" xsai-tests
expect_failure 'lacks projections.hpp' make "${project_args[@]}"
mkdir -p "$scratch/xsai-install/include/xsai"
touch "$scratch/xsai-install/include/xsai/projections.hpp"
mkdir -p "$scratch/target-on"
printf 'GGML_XSAI_PROJECTIONS:UNINITIALIZED=ON\n' >"$scratch/target-on/CMakeCache.txt"
expect_failure 'lacks GGML_XSAI_PROJECTIONS' make "${project_args[@]}"
printf 'GGML_XSAI_PROJECTIONS:BOOL=ON\nGGML_XSAI_FUSED_Q8:BOOL=ON\n' >"$scratch/target-on/CMakeCache.txt"
make "${project_args[@]}" >"$scratch/projections.log"
grep -Fq -- "-DGGML_XSAI_FUSED_Q8=ON" "$scratch/projections.log"
grep -Fq -- "-DGGML_XSAI_PROJECTIONS=ON" "$scratch/projections.log"
grep -Fq -- "-Dxsai-blas_DIR=$scratch/xsai-install/lib/cmake/xsai-blas" "$scratch/target-on.log"

mkdir -p "$scratch/model-source"
printf 'model-v1\n' > "$scratch/model-source/test.gguf"
make -s -C "$fake_apps/llama.cpp" install-model \
    MODELS_DIR="$scratch/models" ROOTFS_BUILD_DIR="$scratch/rootfs" \
    MODEL_PRESET=stories15M MODEL_NAME=test MODEL_QUANTIZE=0 \
    MODEL_SOURCE_PATH="$scratch/model-source/test.gguf"
cmp -s "$scratch/model-source/test.gguf" "$scratch/rootfs/llama-model.gguf"
printf 'model-v2\n' > "$scratch/model-source/test.gguf"
touch -r "$scratch/rootfs/llama-model.gguf" "$scratch/model-source/test.gguf"
make -s -C "$fake_apps/llama.cpp" install-model \
    MODELS_DIR="$scratch/models" ROOTFS_BUILD_DIR="$scratch/rootfs" \
    MODEL_PRESET=stories15M MODEL_NAME=test MODEL_QUANTIZE=0 \
    MODEL_SOURCE_PATH="$scratch/model-source/test.gguf"
cmp -s "$scratch/model-source/test.gguf" "$scratch/rootfs/llama-model.gguf"

mkdir -p "$scratch/models-identical/test" "$scratch/rootfs-identical"
printf 'identical-path-model\n' > "$scratch/models-identical/test/test.gguf"
make -s -C "$fake_apps/llama.cpp" install-model \
    MODELS_DIR="$scratch/models-identical" ROOTFS_BUILD_DIR="$scratch/rootfs-identical" \
    MODEL_PRESET=custom MODEL_KIND=gguf MODEL_NAME=test MODEL_QUANTIZE=0 \
    MODEL_SOURCE_PATH="$scratch/models-identical/test/test.gguf"
cmp -s "$scratch/models-identical/test/test.gguf" "$scratch/rootfs-identical/llama-model.gguf"

printf 'alternate model\n' > "$scratch/model-source/other.gguf"
for source in test other test; do
    make -s -C "$fake_apps/llama.cpp" install-model \
        MODELS_DIR="$scratch/models" ROOTFS_BUILD_DIR="$scratch/rootfs" \
        MODEL_PRESET=custom MODEL_NAME=selected MODEL_QUANTIZE=0 \
        MODEL_SOURCE_PATH="$scratch/model-source/$source.gguf"
    cmp -s "$scratch/model-source/$source.gguf" "$scratch/rootfs/llama-model.gguf"
done

printf 'PASS: source selection, aliases, GGML_XSAI configuration and no legacy allocator hooks\n'

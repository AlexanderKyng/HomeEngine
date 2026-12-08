#!/usr/bin/env bash
# Build and run the H-2L-MUL1 vs INT8 vs FP16 EXL3 MoE kernel bench.
# Standalone nvcc build against the HomeEngine static libs (no CMake target).
set -euo pipefail
cd "$(dirname "$0")/../../.."  # repo root

nvcc -arch=sm_86 -O3 -std=c++20 -lineinfo -Iinclude \
    benchmarks/exl3_h2l_mul1/h2l_mul1_bench.cu \
    build/libhomeengine_runtime.a \
    build/libhomeengine_cpu_exl3.a \
    build/libhomeengine_safetensors.a \
    -lcublas -lcudart -Xcompiler -fopenmp \
    -o /tmp/h2l_bench

/tmp/h2l_bench --experts 256 --iters 30 \
    --out-dir benchmarks/exl3_h2l_mul1/results "$@" \
    2>&1 | tee benchmarks/exl3_h2l_mul1/results/run.log

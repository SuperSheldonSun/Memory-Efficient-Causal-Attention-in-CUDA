#!/usr/bin/env bash
# Nsight Systems：看 V1/V2 每次 3 个 kernel、V3 1 个 kernel 的 launch 情况，以及 Pythia prefill 中 attention 的占比
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

# 先编译好扩展，避免把 JIT 编译算进 timeline
python -c "import causal_attention"

nsys profile -o results/nsys_kernels --force-overwrite true --trace=cuda,nvtx python bench/bench_kernels.py --quick --output results/nsys_quick_kernels.csv
nsys profile -o results/nsys_pythia  --force-overwrite true --trace=cuda,nvtx python bench/bench_pythia.py --quick --output results/nsys_quick_pythia.csv

# 导出 kernel 和 NVTX 摘要，方便不打开 GUI 也能写报告（旧的 sqlite 会让 nsys stats 拒绝导出，先删掉再强制重新导出）
rm -f results/nsys_kernels.sqlite results/nsys_pythia.sqlite
nsys stats --force-export=true --force-overwrite=true --report cuda_gpu_kern_sum,nvtx_sum --format csv --output results/nsys_kernels_stats results/nsys_kernels.nsys-rep
nsys stats --force-export=true --force-overwrite=true --report cuda_gpu_kern_sum,nvtx_sum --format csv --output results/nsys_pythia_stats  results/nsys_pythia.nsys-rep

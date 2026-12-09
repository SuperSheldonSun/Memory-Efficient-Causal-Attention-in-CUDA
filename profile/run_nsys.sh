#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

python -c "from causal_attention import CausalAttention; CausalAttention()"

nsys profile -o results/nsys_kernels --force-overwrite true --trace=cuda,nvtx python bench/bench_kernels.py --quick --output results/nsys_quick_kernels.csv
nsys profile -o results/nsys_pythia  --force-overwrite true --trace=cuda,nvtx python bench/bench_pythia.py --quick --output results/nsys_quick_pythia.csv

rm -f results/nsys_kernels.sqlite results/nsys_pythia.sqlite
nsys stats --force-export=true --force-overwrite=true --report cuda_gpu_kern_sum,nvtx_sum --format csv --output results/nsys_kernels_stats results/nsys_kernels.nsys-rep
nsys stats --force-export=true --force-overwrite=true --report cuda_gpu_kern_sum,nvtx_sum --format csv --output results/nsys_pythia_stats  results/nsys_pythia.nsys-rep

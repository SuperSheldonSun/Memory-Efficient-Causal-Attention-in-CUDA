#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
OUTPUT="results/memory_probe.csv"
rm -f "${OUTPUT}"

python -c "from causal_attention import CausalAttention; CausalAttention()"

nvidia-smi --query-gpu=memory.used,memory.total --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

for dtype in fp32 fp16; do
  for shape in "1 8 8192" "1 8 16384" "4 16 4096" "4 16 8192"; do
    read -r batch heads length <<< "${shape}"
    for method in v1 v2 v3 explicit sdpa_math sdpa_efficient; do
      python bench/bench_kernels.py --single "${method}" --memory-only \
        --batch "${batch}" --heads "${heads}" --length "${length}" --dtype "${dtype}" --output "${OUTPUT}"
    done
  done
done
echo "wrote ${OUTPUT}"

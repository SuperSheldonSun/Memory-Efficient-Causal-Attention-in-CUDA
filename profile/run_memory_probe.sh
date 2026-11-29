#!/usr/bin/env bash
# 单独核实大 N 下的 OOM：每个 (方法, dtype, 形状) 都开一个新进程，只跑 1 次前向测峰值显存
# 这样不会受到 benchmark 循环里前面配置残留的影响；结果写到 results/memory_probe.csv
# 用法：bash profile/run_memory_probe.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
OUTPUT="results/memory_probe.csv"
rm -f "${OUTPUT}"

# 先编译好扩展
python -c "import causal_attention"

# 开始前看一下 GPU 上有没有别的进程占显存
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

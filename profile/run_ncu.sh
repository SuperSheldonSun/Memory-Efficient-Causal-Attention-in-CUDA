#!/usr/bin/env bash
# Nsight Compute：B=4, H=16, N=4096 下 V1、V2、V3 的 12 种配置和 3 个消融变体各采集一次
# 用法：bash profile/run_ncu.sh            （默认 fp32）
#       DTYPE=fp16 bash profile/run_ncu.sh
#       NCU_PREFIX='sudo -E env PATH=$PATH' bash profile/run_ncu.sh   （没有放开性能计数器权限时）
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

DTYPE="${DTYPE:-fp32}"
NCU_PREFIX="${NCU_PREFIX:-}"
SHAPE_ARGS="--batch 4 --heads 16 --length 4096 --dtype ${DTYPE}"

# 先编译好扩展，避免 ncu 期间触发 JIT 编译
python -c "import causal_attention"

V3_NAMES=""
for block_q in 8 16 32; do
  for block_k in 16 32; do
    for u_storage in shared register; do
      V3_NAMES="${V3_NAMES} v3_q${block_q}_k${block_k}_${u_storage}"
    done
  done
done
V3_NAMES="${V3_NAMES} v3_keypad0 v3_nofastpath v3_ascending"

# 报告里要用的指标，导出成 CSV 摘要给 scripts/make_figures.py
SUMMARY_METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,\
launch__registers_per_thread,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,\
launch__shared_mem_config_size,launch__shared_mem_per_block_static,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"

profile_one() {
  local name="$1"
  local launch_count="$2"
  local report="results/ncu_${name}_${DTYPE}"
  echo "=== ncu ${name} (${DTYPE}) ==="
  ${NCU_PREFIX} ncu --set full -f -k regex:attention --launch-count "${launch_count}" -o "${report}" \
    python bench/bench_kernels.py --single "${name}" --profile ${SHAPE_ARGS}
  ncu --import "${report}.ncu-rep" --csv --page raw --metrics "${SUMMARY_METRICS}" > "results/ncu_summary_${name}_${DTYPE}.csv"
}

# V1 / V2：3 个 kernel
profile_one v1 3
profile_one v2 3
# V3：1 个 kernel
for name in ${V3_NAMES}; do
  profile_one "${name}" 1
done

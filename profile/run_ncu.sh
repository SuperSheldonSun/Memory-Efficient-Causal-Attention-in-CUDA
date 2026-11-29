#!/usr/bin/env bash
# Nsight Compute：B=4, H=16, N=4096 下 V1、V2、V3 的 12 种配置和 3 个消融变体各采集一次
# 用法：bash profile/run_ncu.sh                 （默认 fp32 和 fp16 都跑）
#       DTYPES=fp32 bash profile/run_ncu.sh     （只跑一种）
# 没有性能计数器权限（ERR_NVGPUCTRPERM）时，脚本会自动改用免密 sudo；sudo 也不行就直接报错退出。
# 产物：results/ncu/ncu_<name>_<dtype>.ncu-rep（原始报告，下载到本机用 Nsight Compute 打开）
#       results/ncu_summary_<name>_<dtype>.csv（给 scripts/make_figures.py 用的摘要）
#       results/ncu/logs/*.log（每次 ncu 的完整输出）
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="${PATH}:/usr/local/cuda/bin"
mkdir -p results/ncu/logs

DTYPES="${DTYPES:-fp32 fp16}"
NCU_PREFIX="${NCU_PREFIX:-}"
SHAPE_ARGS="--batch 4 --heads 16 --length 4096"
MAX_FILE_MIB=95

# 找 ncu
if ! command -v ncu >/dev/null; then
  echo "ERROR: ncu not found in PATH (also tried /usr/local/cuda/bin)" >&2
  exit 1
fi
NCU_BINARY="$(command -v ncu)"
PYTHON_BINARY="$(command -v python)"

# 先编译好扩展，避免 ncu 期间触发 JIT 编译（sudo 下也复用同一个编译缓存）
"${PYTHON_BINARY}" -c "import causal_attention"
TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${HOME}/.cache/torch_extensions}"
export TORCH_EXTENSIONS_DIR

# 检查性能计数器权限：用一个很小的 V3 调用试采一个指标
check_permission() {
  ${NCU_PREFIX} "${NCU_BINARY}" --metrics gpu__time_duration.sum -k regex:attention --launch-count 1 \
    "${PYTHON_BINARY}" bench/bench_kernels.py --single v3 --profile --batch 1 --heads 1 --length 128 --dtype fp32 2>&1 || true
}
check_output="$(check_permission)"
if echo "${check_output}" | grep -q "ERR_NVGPUCTRPERM"; then
  if [ -z "${NCU_PREFIX}" ] && sudo -n true 2>/dev/null; then
    echo "ncu has no permission to GPU performance counters, retrying with sudo"
    NCU_PREFIX="sudo -E env PATH=${PATH} HOME=${HOME} TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR}"
    check_output="$(check_permission)"
  fi
fi
if echo "${check_output}" | grep -q "ERR_NVGPUCTRPERM"; then
  echo "${check_output}" >&2
  echo "ERROR: ncu cannot read GPU performance counters (ERR_NVGPUCTRPERM)." >&2
  echo "Fix permanently (needs reboot):" >&2
  echo "  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf" >&2
  echo "  sudo update-initramfs -u && sudo reboot" >&2
  exit 1
fi
if ! echo "${check_output}" | grep -q "gpu__time_duration.sum"; then
  echo "${check_output}" >&2
  echo "ERROR: ncu permission check did not report gpu__time_duration.sum" >&2
  exit 1
fi
echo "ncu permission ok (prefix: '${NCU_PREFIX}')"

# 要采集的名字：V1、V2、V3 的 12 种配置、3 个消融变体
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

# 采集一个配置：ncu 输出写日志；没有生成报告、出现 ==ERROR== 或没采到 kernel 都直接退出
profile_one() {
  local name="$1"
  local launch_count="$2"
  local dtype="$3"
  local report="results/ncu/ncu_${name}_${dtype}"
  local log="results/ncu/logs/ncu_${name}_${dtype}.log"
  echo "=== ncu ${name} (${dtype}) ==="
  rm -f "${report}.ncu-rep"
  ${NCU_PREFIX} "${NCU_BINARY}" --set full --import-source yes -f -k regex:attention --launch-count "${launch_count}" -o "${report}" \
    "${PYTHON_BINARY}" bench/bench_kernels.py --single "${name}" --profile ${SHAPE_ARGS} --dtype "${dtype}" > "${log}" 2>&1 || true
  if [ ! -s "${report}.ncu-rep" ] || grep -q "==ERROR==\|ERR_NVGPUCTRPERM\|No kernels were profiled" "${log}"; then
    cat "${log}" >&2
    echo "ERROR: ncu failed for ${name} (${dtype}); see ${log}" >&2
    exit 1
  fi
  if [ -n "${NCU_PREFIX}" ]; then
    sudo chown "$(id -u):$(id -g)" "${report}.ncu-rep"
  fi
  "${NCU_BINARY}" --import "${report}.ncu-rep" --csv --page raw --metrics "${SUMMARY_METRICS}" > "results/ncu_summary_${name}_${dtype}.csv"
  echo "    $(du -h "${report}.ncu-rep" | cut -f1)  ${report}.ncu-rep"
}

for dtype in ${DTYPES}; do
  # V1 / V2：3 个 kernel
  profile_one v1 3 "${dtype}"
  profile_one v2 3 "${dtype}"
  # V3：1 个 kernel
  for name in ${V3_NAMES}; do
    profile_one "${name}" 1 "${dtype}"
  done
done

# 旧版本把报告直接放在 results/ 下，挪进 results/ncu/，避免重复
for old_report in results/ncu_*.ncu-rep; do
  [ -e "${old_report}" ] && mv -f "${old_report}" results/ncu/
done

# GitHub 单文件上限 100 MiB：单个报告超过 95 MiB 就报错
for file in results/ncu/*.ncu-rep; do
  size_mib=$(( $(stat -c %s "${file}") / 1024 / 1024 ))
  if [ "${size_mib}" -ge "${MAX_FILE_MIB}" ]; then
    echo "ERROR: ${file} is ${size_mib} MiB, too large for GitHub (limit 100 MiB)" >&2
    exit 1
  fi
done

# 再打包一份方便一次性下载；压缩包太大就不保留，单个报告仍然在 results/ncu/ 里
tar -czf results/ncu_reports.tar.gz -C results ncu
archive_mib=$(( $(stat -c %s results/ncu_reports.tar.gz) / 1024 / 1024 ))
if [ "${archive_mib}" -ge "${MAX_FILE_MIB}" ]; then
  echo "WARNING: results/ncu_reports.tar.gz is ${archive_mib} MiB, removed; download results/ncu/*.ncu-rep instead"
  rm -f results/ncu_reports.tar.gz
fi
echo "ncu done: $(ls results/ncu/*.ncu-rep | wc -l) reports in results/ncu/"

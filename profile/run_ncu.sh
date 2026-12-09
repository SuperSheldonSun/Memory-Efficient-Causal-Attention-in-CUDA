#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="${PATH}:/usr/local/cuda/bin"
mkdir -p results/ncu/logs

DTYPES="${DTYPES:-fp32 fp16}"
NCU_PREFIX="${NCU_PREFIX:-}"
SHAPE_ARGS="--batch 4 --heads 16 --length 4096"
MAX_FILE_MIB=95

if ! command -v ncu >/dev/null; then
  echo "ERROR: ncu not found in PATH (also tried /usr/local/cuda/bin)" >&2
  exit 1
fi
NCU_BINARY="$(command -v ncu)"
PYTHON_BINARY="$(command -v python)"

"${PYTHON_BINARY}" -c "from causal_attention import CausalAttention; CausalAttention()"

check_permission() {
  ${NCU_PREFIX} "${NCU_BINARY}" --metrics gpu__time_duration.sum -k regex:attention --launch-count 1 \
    "${PYTHON_BINARY}" bench/bench_kernels.py --single v3 --profile --batch 1 --heads 1 --length 128 --dtype fp32 2>&1 || true
}
check_output="$(check_permission)"
if echo "${check_output}" | grep -q "ERR_NVGPUCTRPERM"; then
  if [ -z "${NCU_PREFIX}" ] && sudo -n true 2>/dev/null; then
    echo "ncu has no permission to GPU performance counters, retrying with sudo"
    NCU_PREFIX="sudo -E env PATH=${PATH} HOME=${HOME}"
    if [ -n "${TORCH_EXTENSIONS_DIR:-}" ]; then
      NCU_PREFIX="${NCU_PREFIX} TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR}"
    fi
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

V3_NAMES=""
for block_q in 8 16 32; do
  for block_k in 16 32; do
    for u_storage in shared register; do
      V3_NAMES="${V3_NAMES} v3_q${block_q}_k${block_k}_${u_storage}"
    done
  done
done
V3_NAMES="${V3_NAMES} v3_keypad0 v3_nofastpath v3_ascending"

SUMMARY_METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,\
launch__registers_per_thread,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,\
launch__shared_mem_config_size,launch__shared_mem_per_block_static,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"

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
  profile_one v1 3 "${dtype}"
  profile_one v2 3 "${dtype}"
  for name in ${V3_NAMES}; do
    profile_one "${name}" 1 "${dtype}"
  done
done

for file in results/ncu/*.ncu-rep; do
  size_mib=$(( $(stat -c %s "${file}") / 1024 / 1024 ))
  if [ "${size_mib}" -ge "${MAX_FILE_MIB}" ]; then
    echo "ERROR: ${file} is ${size_mib} MiB, too large for GitHub (limit 100 MiB)" >&2
    exit 1
  fi
done

tar -czf results/ncu_reports.tar.gz -C results ncu
archive_mib=$(( $(stat -c %s results/ncu_reports.tar.gz) / 1024 / 1024 ))
if [ "${archive_mib}" -ge "${MAX_FILE_MIB}" ]; then
  echo "WARNING: results/ncu_reports.tar.gz is ${archive_mib} MiB, removed; download results/ncu/*.ncu-rep instead"
  rm -f results/ncu_reports.tar.gz
fi
echo "ncu done: $(ls results/ncu/*.ncu-rep | wc -l) reports in results/ncu/"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
export PATH="${PATH}:/usr/local/cuda/bin"

python - <<'PYTHON'
import os
from causal_attention import CUDA_CODE_V1, CUDA_CODE_V2, CUDA_CODE_V3
os.makedirs("build/kernels", exist_ok=True)
open("build/kernels/attention_v1_naive.cu", "w").write(CUDA_CODE_V1)
open("build/kernels/attention_v2_tiled.cu", "w").write(CUDA_CODE_V2)
open("build/kernels/attention_v3_fused.cu", "w").write(CUDA_CODE_V3)
PYTHON

LOG_FILE="results/ptxas_v3.log"
CUBIN_FILE="$(mktemp --suffix=.cubin)"
NVCC_FLAGS="-cubin -arch=sm_89 -O3 -lineinfo -Xptxas=-v"
: > "${LOG_FILE}"

for dtype_name in fp32 fp16; do
  if [ "${dtype_name}" = "fp32" ]; then scalar_type="float"; else scalar_type="__half"; fi
  for module_name in attention_v1_naive attention_v2_tiled; do
    echo "=== kernel=${module_name} dtype=${dtype_name} ===" >> "${LOG_FILE}"
    nvcc ${NVCC_FLAGS} -DSCALAR_T=${scalar_type} -o "${CUBIN_FILE}" "build/kernels/${module_name}.cu" >> "${LOG_FILE}" 2>&1
  done
done

compile_v3() {
  local dtype_name="$1" block_q="$2" block_k="$3" u_in_registers="$4" key_pad="$5" fast_path="$6" reverse_schedule="$7"
  local scalar_type="float"
  if [ "${dtype_name}" = "fp16" ]; then scalar_type="__half"; fi
  echo "=== kernel=attention_v3_fused dtype=${dtype_name} block_q=${block_q} block_k=${block_k} u_in_registers=${u_in_registers} key_pad=${key_pad} fast_path=${fast_path} reverse_schedule=${reverse_schedule} ===" >> "${LOG_FILE}"
  nvcc ${NVCC_FLAGS} \
    -DSCALAR_T=${scalar_type} -DBLOCK_Q=${block_q} -DBLOCK_K=${block_k} \
    -DU_IN_REGISTERS=${u_in_registers} -DKEY_PAD=${key_pad} \
    -DFAST_PATH=${fast_path} -DREVERSE_SCHEDULE=${reverse_schedule} \
    -o "${CUBIN_FILE}" build/kernels/attention_v3_fused.cu >> "${LOG_FILE}" 2>&1
}

for dtype_name in fp32 fp16; do
  for block_q in 8 16 32; do
    for block_k in 16 32; do
      for u_in_registers in false true; do
        compile_v3 "${dtype_name}" "${block_q}" "${block_k}" "${u_in_registers}" 1 true true
      done
    done
  done
  compile_v3 "${dtype_name}" 32 32 false 0 true true
  compile_v3 "${dtype_name}" 32 32 false 1 false true
  compile_v3 "${dtype_name}" 32 32 false 1 true false
done

rm -f "${CUBIN_FILE}"
echo "wrote ${LOG_FILE}"
grep -c "Used .* registers" "${LOG_FILE}" | xargs echo "kernel instances reported:"

#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="${PATH}:/usr/local/cuda/bin"
status=0

echo "== GPU =="
if nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; then
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "L4" || echo "WARNING: GPU is not an L4"
else
  echo "FAIL: nvidia-smi"; status=1
fi

echo "== nvcc =="
if nvcc --version | tail -n 2; then
  nvcc --version | grep -q "release 12" || echo "WARNING: expected CUDA 12.x"
else
  echo "FAIL: nvcc not found"; status=1
fi

echo "== torch =="
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())" || { echo "FAIL: torch"; status=1; }
python -c "import transformers, pytest; print('transformers', transformers.__version__)" || { echo "FAIL: python packages"; status=1; }

echo "== pycuda =="
python - <<'PYTHON' || { echo "FAIL: pycuda"; status=1; }
import pycuda
import torch
import torch.nn.functional as F
from causal_attention import CausalAttention
query = torch.randn(1, 2, 33, 64, device="cuda")
key = torch.randn(1, 2, 33, 64, device="cuda")
value = torch.randn(1, 2, 33, 64, device="cuda")
output = CausalAttention().v3(query, key, value)
expected = F.scaled_dot_product_attention(query, key, value, is_causal=True)
max_error = (output - expected).abs().max().item()
print("pycuda", pycuda.VERSION_TEXT, "v3 max abs error vs sdpa", max_error)
assert max_error <= 1e-4
PYTHON

echo "== Nsight =="
for tool in ncu nsys; do
  command -v "${tool}" >/dev/null && echo "${tool}: $(command -v ${tool})" || { echo "FAIL: ${tool} not in PATH"; status=1; }
done

work_directory="$(mktemp -d)"
cat > "${work_directory}/tiny.cu" <<'CUDA'
#include <cstdio>
__global__ void tiny_kernel(float* data) { data[threadIdx.x] = threadIdx.x; }
int main() {
    float* data;
    cudaMalloc(&data, 32 * sizeof(float));
    tiny_kernel<<<1, 32>>>(data);
    cudaDeviceSynchronize();
    cudaFree(data);
    printf("tiny kernel ok\n");
    return 0;
}
CUDA
if nvcc -arch=sm_89 -o "${work_directory}/tiny" "${work_directory}/tiny.cu"; then
  ncu_output="$(ncu --metrics gpu__time_duration.sum "${work_directory}/tiny" 2>&1)"
  if echo "${ncu_output}" | grep -q "ERR_NVGPUCTRPERM"; then
    echo "FAIL: ncu has no permission to GPU performance counters (see README 1.3)"; status=1
  elif echo "${ncu_output}" | grep -q "gpu__time_duration.sum"; then
    echo "ncu permission ok"
  else
    echo "${ncu_output}"; echo "FAIL: unexpected ncu output"; status=1
  fi
else
  echo "FAIL: could not compile test kernel"; status=1
fi
rm -rf "${work_directory}"

if [ "${status}" -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED"; fi
exit "${status}"

#!/usr/bin/env bash
# 强制重新编译扩展，并把 ptxas 的寄存器 / spill / shared memory 报告写到 results/ptxas_v3.log
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

# 指向一个新的临时目录，避免命中缓存而不重新编译
export TORCH_EXTENSIONS_DIR="$(mktemp -d)"

# 用和 causal_attention.py 相同的源文件和参数，只多加 -Xptxas=-v，并打开 verbose
python - > results/ptxas_v3.log 2>&1 <<'PYTHON'
import os
from torch.utils.cpp_extension import load

source_directory = os.path.join(os.getcwd(), "csrc")
load(
    name="causal_attention_ext",
    sources=[
        os.path.join(source_directory, "attention_binding.cpp"),
        os.path.join(source_directory, "attention_cpu.cpp"),
        os.path.join(source_directory, "attention_v1_naive.cu"),
        os.path.join(source_directory, "attention_v2_tiled.cu"),
        os.path.join(source_directory, "attention_v3_fused.cu"),
    ],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_89", "-lineinfo", "-Xptxas=-v"],
    verbose=True,
)
PYTHON

rm -rf "${TORCH_EXTENSIONS_DIR}"
echo "wrote results/ptxas_v3.log"
grep -c "Used .* registers" results/ptxas_v3.log | xargs echo "kernel instances reported:"

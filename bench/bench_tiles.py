"""V3 的 6 种 tile × 2 种 U 存储扫描，以及 3 组消融（第 6.4 节）。"""

import argparse
import os
import sys

import torch

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bench_kernels import DTYPE_BY_NAME, V3_VARIANTS, base_row_for, make_inputs, make_runner  # noqa: E402
import timing  # noqa: E402

BATCH_SIZE = 4
NUM_HEADS = 16
SEQUENCE_LENGTH = 4096

# 12 组主实验 + 3 个消融变体；消融的对照组就是主实验里的 v3_q32_k32_shared
SWEEP_METHODS = [name for name in V3_VARIANTS if name.startswith("v3_q")] + ["v3_keypad0", "v3_nofastpath", "v3_ascending"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(REPOSITORY_ROOT, "results", "tiles.csv"))
    parser.add_argument("--dtypes", default="fp32,fp16")
    parser.add_argument("--length", type=int, default=SEQUENCE_LENGTH)
    arguments = parser.parse_args()

    timing.reset_csv(arguments.output)
    dtype_names = [name.strip() for name in arguments.dtypes.split(",") if name.strip()]

    for dtype_name in dtype_names:
        dtype = DTYPE_BY_NAME[dtype_name]
        query, key, value = make_inputs(BATCH_SIZE, NUM_HEADS, arguments.length, dtype)
        for method in SWEEP_METHODS:
            runner = make_runner(method, query, key, value, use_nvtx=False)
            base_row = base_row_for(method, dtype_name, BATCH_SIZE, NUM_HEADS, arguments.length)
            flush_row, noflush_row = timing.benchmark_row(runner, base_row, BATCH_SIZE, NUM_HEADS, arguments.length)
            timing.append_rows(arguments.output, [flush_row])
            timing.append_rows(timing.noflush_path(arguments.output), [noflush_row])
            print(f"{dtype_name} {method:<22} {flush_row['status']:<4} median={flush_row.get('median_ms', '')} ms", flush=True)
        del query, key, value
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

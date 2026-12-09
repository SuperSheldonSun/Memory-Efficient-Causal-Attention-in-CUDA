import argparse
import os
import statistics
import sys
import time

import torch

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from causal_attention import CausalAttention
import timing

BATCH_SIZE = 1
NUM_HEADS = 8
SEQUENCE_LENGTHS = [128, 256, 512, 1024]
GPU_VERSIONS = ["v1", "v2", "v3"]
CPU_WARMUP = 1
CPU_ITERATIONS = 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(REPOSITORY_ROOT, "results", "cpu.csv"))
    arguments = parser.parse_args()
    attention = CausalAttention()
    timing.reset_csv(arguments.output)

    for sequence_length in SEQUENCE_LENGTHS:
        generator = torch.Generator(device="cpu").manual_seed(sequence_length)
        shape = (BATCH_SIZE, NUM_HEADS, sequence_length, 64)
        query_cpu = torch.randn(shape, generator=generator)
        key_cpu = torch.randn(shape, generator=generator)
        value_cpu = torch.randn(shape, generator=generator)

        for _ in range(CPU_WARMUP):
            attention.cpu(query_cpu, key_cpu, value_cpu)
        times = []
        for _ in range(CPU_ITERATIONS):
            start_time = time.perf_counter()
            attention.cpu(query_cpu, key_cpu, value_cpu)
            times.append((time.perf_counter() - start_time) * 1000.0)
        times.sort()
        cpu_median_ms = statistics.median(times)
        rows_per_second, gflops = timing.throughput(BATCH_SIZE, NUM_HEADS, sequence_length, cpu_median_ms)
        cpu_row = {
            "version": "cpu", "dtype": "fp32", "B": BATCH_SIZE, "H": NUM_HEADS, "N": sequence_length,
            "median_ms": f"{cpu_median_ms:.4f}",
            "p10_ms": f"{timing.percentile(times, 0.1):.4f}",
            "p90_ms": f"{timing.percentile(times, 0.9):.4f}",
            "rows_per_s": f"{rows_per_second:.1f}", "gflops": f"{gflops:.2f}", "status": "ok",
        }
        timing.append_rows(arguments.output, [cpu_row])
        print(f"N={sequence_length:>5} cpu {cpu_median_ms:10.3f} ms", flush=True)

        query = query_cpu.cuda()
        key = key_cpu.cuda()
        value = value_cpu.cuda()
        for version in GPU_VERSIONS:
            version_method = getattr(attention, version)

            def run():
                return version_method(query, key, value)
            base_row = {"version": version, "dtype": "fp32", "B": BATCH_SIZE, "H": NUM_HEADS, "N": sequence_length}
            if version == "v3":
                base_row.update({"block_q": 32, "block_k": 32, "u_storage": "shared"})
            flush_row, _ = timing.benchmark_row(run, base_row, BATCH_SIZE, NUM_HEADS, sequence_length)
            timing.append_rows(arguments.output, [flush_row])
            gpu_median_ms = float(flush_row["median_ms"])
            speedup = cpu_median_ms / gpu_median_ms
            print(f"N={sequence_length:>5} {version}  {gpu_median_ms:10.4f} ms  speedup vs cpu = {speedup:8.1f}x", flush=True)
        del query, key, value


if __name__ == "__main__":
    main()

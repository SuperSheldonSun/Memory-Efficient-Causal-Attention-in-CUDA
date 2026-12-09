import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from causal_attention import CausalAttention
import timing

DTYPE_BY_NAME = {"fp32": torch.float32, "fp16": torch.float16}
SHAPES = [(1, 8), (4, 16)]
SEQUENCE_LENGTHS = [256, 512, 1024, 2048, 4096, 8192, 16384]
COMPARED_METHODS = ["v1", "v2", "v3", "explicit", "sdpa_math", "sdpa_efficient", "sdpa_flash"]
SDPA_BACKENDS = {
    "sdpa_math": SDPBackend.MATH,
    "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "sdpa_flash": SDPBackend.FLASH_ATTENTION,
}

V3_VARIANTS = {"v3": {}}
for variant_block_q in (8, 16, 32):
    for variant_block_k in (16, 32):
        for variant_u_storage in ("shared", "register"):
            variant_name = f"v3_q{variant_block_q}_k{variant_block_k}_{variant_u_storage}"
            V3_VARIANTS[variant_name] = {"block_q": variant_block_q, "block_k": variant_block_k, "u_storage": variant_u_storage}
V3_VARIANTS["v3_keypad0"] = {"key_pad": 0}
V3_VARIANTS["v3_nofastpath"] = {"fast_path": False}
V3_VARIANTS["v3_ascending"] = {"reverse_schedule": False}


def make_runner(attention, method, query, key, value, use_nvtx):
    N = query.shape[-2]

    def run_v1():
        return attention.v1(query, key, value)

    def run_v2():
        return attention.v2(query, key, value)

    def run_v3():
        return attention.v3(query, key, value, **V3_VARIANTS[method])

    def run_explicit():
        scores = torch.matmul(query, key.transpose(-1, -2)) * 0.125
        scores = scores.masked_fill(future_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights, value)

    def run_sdpa():
        with sdpa_kernel(SDPA_BACKENDS[method]):
            return F.scaled_dot_product_attention(query, key, value, is_causal=True)

    if method == "v1":
        runner = run_v1
    elif method == "v2":
        runner = run_v2
    elif method in V3_VARIANTS:
        runner = run_v3
    elif method == "explicit":
        future_mask = torch.ones(N, N, dtype=torch.bool, device="cuda").triu(1)
        runner = run_explicit
    elif method in SDPA_BACKENDS:
        if method == "sdpa_flash" and query.dtype == torch.float32:
            return None
        runner = run_sdpa
    else:
        raise ValueError("unknown method " + method)

    if not use_nvtx:
        return runner

    def run_with_nvtx():
        torch.cuda.nvtx.range_push(method)
        output = runner()
        torch.cuda.nvtx.range_pop()
        return output
    return run_with_nvtx


def make_inputs(batch_size, num_heads, sequence_length, dtype):
    shape = (batch_size, num_heads, sequence_length, 64)
    query = torch.randn(shape, device="cuda", dtype=dtype)
    key = torch.randn(shape, device="cuda", dtype=dtype)
    value = torch.randn(shape, device="cuda", dtype=dtype)
    return query, key, value


def base_row_for(method, dtype_name, batch_size, num_heads, sequence_length):
    row = {"version": method, "dtype": dtype_name, "B": batch_size, "H": num_heads, "N": sequence_length}
    if method in V3_VARIANTS:
        settings = V3_VARIANTS[method]
        row["block_q"] = settings.get("block_q", 32)
        row["block_k"] = settings.get("block_k", 32)
        row["u_storage"] = settings.get("u_storage", "shared")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(REPOSITORY_ROOT, "results", "kernels.csv"))
    parser.add_argument("--dtypes", default="fp32,fp16")
    parser.add_argument("--quick", action="store_true", help="few configs and iterations, with NVTX on, for nsys")
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--single", default=None, help="run only one method, e.g. v1, v3_q16_k32_register, v3_keypad0")
    parser.add_argument("--profile", action="store_true", help="no warmup, run once, no L2 flush, for ncu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--dtype", default="fp32", help="dtype used in --single mode")
    parser.add_argument("--memory-only", action="store_true",
                        help="with --single: run one forward in a clean process, measure peak extra memory, append to --output")
    arguments = parser.parse_args()
    attention = CausalAttention()
    use_nvtx = arguments.nvtx or arguments.quick

    if arguments.single is not None:
        dtype = DTYPE_BY_NAME[arguments.dtype]
        query, key, value = make_inputs(arguments.batch, arguments.heads, arguments.length, dtype)
        runner = make_runner(attention, arguments.single, query, key, value, use_nvtx)
        if runner is None:
            raise SystemExit(f"{arguments.single} is not available for {arguments.dtype}")
        torch.cuda.synchronize()

        if arguments.memory_only:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            B, H, N = arguments.batch, arguments.heads, arguments.length
            table_mib = 2 * B * H * N * N * 4 / (1024 * 1024)
            memory_row = {
                "version": arguments.single, "dtype": arguments.dtype, "B": B, "H": H, "N": N,
                "total_mib": f"{total_bytes / (1024 * 1024):.0f}",
                "free_mib_before": f"{free_bytes / (1024 * 1024):.0f}",
                "two_fp32_tables_mib": f"{table_mib:.0f}",
                "extra_mib": "", "status": "ok", "error": "",
            }
            try:
                memory_row["extra_mib"] = f"{timing.measure_extra_mib(runner):.2f}"
            except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                if not timing.is_out_of_memory(error):
                    raise
                memory_row["status"] = "oom"
                memory_row["error"] = str(error).strip().split("\n")[0][:200]
            memory_columns = ["version", "dtype", "B", "H", "N", "total_mib", "free_mib_before",
                              "two_fp32_tables_mib", "extra_mib", "status", "error"]
            timing.append_rows(arguments.output, [memory_row], columns=memory_columns)
            print(memory_row, flush=True)
            return

        if arguments.profile:
            output = runner()
            torch.cuda.synchronize()
            print(f"profiled {arguments.single}: output shape {tuple(output.shape)}")
            return
        base_row = base_row_for(arguments.single, arguments.dtype, arguments.batch, arguments.heads, arguments.length)
        flush_row, _ = timing.benchmark_row(runner, base_row, arguments.batch, arguments.heads, arguments.length)
        print(flush_row)
        return

    if arguments.quick:
        shapes = [(1, 8)]
        sequence_lengths = [256, 1024]
        schedule = (2, 5)
    else:
        shapes = SHAPES
        sequence_lengths = SEQUENCE_LENGTHS
        schedule = None
    timing.reset_csv(arguments.output)

    for dtype_name in arguments.dtypes.split(","):
        dtype = DTYPE_BY_NAME[dtype_name]
        for batch_size, num_heads in shapes:
            for sequence_length in sequence_lengths:
                query, key, value = make_inputs(batch_size, num_heads, sequence_length, dtype)
                for method in COMPARED_METHODS:
                    base_row = base_row_for(method, dtype_name, batch_size, num_heads, sequence_length)

                    runner = make_runner(attention, method, query, key, value, use_nvtx)
                    if runner is None:
                        flush_row = dict(base_row)
                        flush_row["status"] = "n/a"
                        noflush_row = dict(flush_row)
                    else:
                        flush_row, noflush_row = timing.benchmark_row(
                            runner, base_row, batch_size, num_heads, sequence_length, schedule=schedule)

                    runner = None
                    timing.release_after_oom()

                    timing.append_rows(arguments.output, [flush_row])
                    timing.append_rows(timing.noflush_path(arguments.output), [noflush_row])
                    print(f"{dtype_name} B={batch_size} H={num_heads} N={sequence_length:>5} {method:<15} "
                          f"{flush_row['status']:<4} median={flush_row.get('median_ms', '')} ms extra={flush_row.get('extra_mib', '')} MiB "
                          f"free_before={flush_row.get('free_mib_before', '')} MiB {flush_row.get('oom_stage', '')}",
                          flush=True)
                del query, key, value
                timing.release_after_oom()


if __name__ == "__main__":
    main()

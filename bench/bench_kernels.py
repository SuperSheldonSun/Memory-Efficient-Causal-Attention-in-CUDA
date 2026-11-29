"""GPU kernel 与 PyTorch 基线对比（第 6.3 节），也提供 ncu 用的 --single/--profile 模式。"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from causal_attention import causal_attention  # noqa: E402
import timing  # noqa: E402

DTYPE_BY_NAME = {"fp32": torch.float32, "fp16": torch.float16}
SHAPES = [(1, 8), (4, 16)]
SEQUENCE_LENGTHS = [256, 512, 1024, 2048, 4096, 8192, 16384]
COMPARED_METHODS = ["v1", "v2", "v3", "explicit", "sdpa_math", "sdpa_efficient", "sdpa_flash"]
SDPA_BACKENDS = {
    "sdpa_math": SDPBackend.MATH,
    "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "sdpa_flash": SDPBackend.FLASH_ATTENTION,
}

# V3 的所有可单独运行的配置：12 个主实例 + 3 个消融变体（ncu 和 bench_tiles 共用这些名字）
V3_VARIANTS = {"v3": {}}
for variant_block_q in (8, 16, 32):
    for variant_block_k in (16, 32):
        for variant_u_storage in ("shared", "register"):
            variant_name = f"v3_q{variant_block_q}_k{variant_block_k}_{variant_u_storage}"
            V3_VARIANTS[variant_name] = {"block_q": variant_block_q, "block_k": variant_block_k, "u_storage": variant_u_storage}
V3_VARIANTS["v3_keypad0"] = {"key_pad": 0}
V3_VARIANTS["v3_nofastpath"] = {"fast_path": False}
V3_VARIANTS["v3_ascending"] = {"reverse_schedule": False}


def make_runner(method, query, key, value, use_nvtx):
    """返回一个无参函数，每次调用执行一次前向并返回输出；不支持的组合返回 None。"""
    sequence_length = query.shape[-2]

    # 自己的三个版本（以及 V3 的各个变体）
    if method in ("v1", "v2"):
        def run_custom():
            return causal_attention(query, key, value, version=method)
        runner = run_custom
    elif method in V3_VARIANTS:
        v3_arguments = V3_VARIANTS[method]

        def run_v3():
            return causal_attention(query, key, value, version="v3", **v3_arguments)
        runner = run_v3

    # PyTorch 显式实现：mask 预先建好，不计入每次调用
    elif method == "explicit":
        future_mask = torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=query.device).triu(1)

        def run_explicit():
            scores = torch.matmul(query, key.transpose(-1, -2)) * 0.125
            scores = scores.masked_fill(future_mask, float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            return torch.matmul(weights, value)
        runner = run_explicit

    # SDPA 强制指定后端；FLASH 不支持 FP32
    elif method in SDPA_BACKENDS:
        backend = SDPA_BACKENDS[method]
        if backend == SDPBackend.FLASH_ATTENTION and query.dtype == torch.float32:
            return None

        def run_sdpa():
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(query, key, value, is_causal=True)
        runner = run_sdpa
    else:
        raise ValueError(f"unknown method {method!r}")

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
    """CSV 的配置列；v3 变体把 tile 参数也填进去。"""
    row = {"version": method, "dtype": dtype_name, "B": batch_size, "H": num_heads, "N": sequence_length}
    if method in V3_VARIANTS:
        v3_arguments = V3_VARIANTS[method]
        row["block_q"] = v3_arguments.get("block_q", 32)
        row["block_k"] = v3_arguments.get("block_k", 32)
        row["u_storage"] = v3_arguments.get("u_storage", "shared")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(REPOSITORY_ROOT, "results", "kernels.csv"))
    parser.add_argument("--dtypes", default="fp32,fp16")
    parser.add_argument("--quick", action="store_true", help="少量配置和迭代，并打开 NVTX，给 nsys 用")
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--single", default=None, help="只跑一个方法，例如 v1、v3_q16_k32_register、v3_keypad0")
    parser.add_argument("--profile", action="store_true", help="不 warmup、只运行 1 次、不冲刷 L2，给 ncu 用")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--dtype", default="fp32", help="--single 模式使用的 dtype")
    parser.add_argument("--memory-only", action="store_true",
                        help="配合 --single：在一个干净的进程里只跑 1 次前向，测峰值额外显存，结果追加到 --output")
    arguments = parser.parse_args()
    use_nvtx = arguments.nvtx or arguments.quick

    # --single：只跑一个方法；配合 --profile 时只发射一次前向（V1/V2 三个 kernel，V3 一个 kernel）
    if arguments.single is not None:
        dtype = DTYPE_BY_NAME[arguments.dtype]
        query, key, value = make_inputs(arguments.batch, arguments.heads, arguments.length, dtype)
        runner = make_runner(arguments.single, query, key, value, use_nvtx)
        if runner is None:
            raise SystemExit(f"{arguments.single} is not available for {arguments.dtype}")
        torch.cuda.synchronize()

        # --memory-only：新进程里只有 Q、K、V，直接测 1 次前向能不能放下、需要多少显存
        if arguments.memory_only:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_mib_before = free_bytes / (1024 * 1024)
            total_mib = total_bytes / (1024 * 1024)
            table_mib = 2 * arguments.batch * arguments.heads * arguments.length * arguments.length * 4 / (1024 * 1024)
            memory_row = {
                "version": arguments.single, "dtype": arguments.dtype,
                "B": arguments.batch, "H": arguments.heads, "N": arguments.length,
                "total_mib": f"{total_mib:.0f}", "free_mib_before": f"{free_mib_before:.0f}",
                "two_fp32_tables_mib": f"{table_mib:.0f}", "extra_mib": "", "status": "ok", "error": "",
            }
            try:
                extra_mib = timing.measure_extra_mib(runner)
                memory_row["extra_mib"] = f"{extra_mib:.2f}"
            except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                if not timing.is_out_of_memory(error):
                    raise
                memory_row["status"] = "oom"
                memory_row["error"] = str(error).strip().splitlines()[0][:200]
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

    # 完整对比：两种形状 × 所有 N × 所有方法 × 两种 dtype
    if arguments.quick:
        shapes = [(1, 8)]
        sequence_lengths = [256, 1024]
        schedule = (2, 5)
    else:
        shapes = SHAPES
        sequence_lengths = SEQUENCE_LENGTHS
        schedule = None
    timing.reset_csv(arguments.output)
    dtype_names = [name.strip() for name in arguments.dtypes.split(",") if name.strip()]

    for dtype_name in dtype_names:
        dtype = DTYPE_BY_NAME[dtype_name]
        for batch_size, num_heads in shapes:
            for sequence_length in sequence_lengths:
                query, key, value = make_inputs(batch_size, num_heads, sequence_length, dtype)
                for method in COMPARED_METHODS:
                    base_row = base_row_for(method, dtype_name, batch_size, num_heads, sequence_length)

                    # 不支持的组合标 n/a；其余每个配置都真的跑一次（不再因为更小 N 已经 OOM 就直接跳过）
                    runner = make_runner(method, query, key, value, use_nvtx)
                    if runner is None:
                        flush_row = dict(base_row, status="n/a")
                        noflush_row = dict(base_row, status="n/a")
                    else:
                        flush_row, noflush_row = timing.benchmark_row(
                            runner, base_row, batch_size, num_heads, sequence_length, schedule=schedule)

                    # 每个方法跑完都清掉它的闭包和缓存，下一个方法从干净的显存状态开始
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

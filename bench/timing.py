"""所有 benchmark 脚本共用的计时、显存测量和 CSV 写出（第 6.1 节的统一方法）。"""

import csv
import gc
import os

import torch

CSV_COLUMNS = [
    "version", "dtype", "B", "H", "N", "block_q", "block_k", "u_storage",
    "median_ms", "p10_ms", "p90_ms", "extra_mib", "rows_per_s", "gflops", "status",
    "free_mib_before", "oom_stage", "attempts",
]
HEAD_DIM = 64
L2_FLUSH_BYTES = 128 * 1024 * 1024


def iteration_schedule(sequence_length):
    """按 N 分档返回 (warmup, 计时次数)。"""
    if sequence_length <= 2048:
        return 50, 200
    if sequence_length <= 4096:
        return 20, 50
    return 5, 20


def percentile(sorted_values, fraction):
    """线性插值的百分位数，输入必须已排序。"""
    position = (len(sorted_values) - 1) * fraction
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    weight = position - lower_index
    return sorted_values[lower_index] * (1.0 - weight) + sorted_values[upper_index] * weight


def time_cuda(run, warmup, iterations, flush_l2):
    """预先创建 iterations 对独立 event，循环内不同步，结束后统一读取。返回 (median, p10, p90) 毫秒。"""
    # 先把缓存里空闲的大块还给驱动，再分配冲刷 buffer。
    # 否则 128 MB 的冲刷 buffer 会从上一次前向留下的 8 GiB 空闲块里切出来，
    # 那一块就只剩 7.9 GiB，下一次前向要 8 GiB 时只能重新申请，于是在明明放得下的情况下 OOM
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    flush_buffer = None
    if flush_l2:
        flush_buffer = torch.empty(L2_FLUSH_BYTES // 4, dtype=torch.float32, device="cuda")

    # warmup
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    # 每次迭代一对独立的 event，L2 冲刷放在 event 区间之外
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for iteration in range(iterations):
        if flush_buffer is not None:
            flush_buffer.fill_(float(iteration))
        start_events[iteration].record()
        run()
        end_events[iteration].record()
    torch.cuda.synchronize()

    elapsed_values = sorted(start_events[i].elapsed_time(end_events[i]) for i in range(iterations))
    del flush_buffer
    median_ms = percentile(elapsed_values, 0.5)
    p10_ms = percentile(elapsed_values, 0.1)
    p90_ms = percentile(elapsed_values, 0.9)
    return median_ms, p10_ms, p90_ms


def measure_extra_mib(run):
    """单独测一次峰值额外显存：调用前显存里只应有输入张量。"""
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_bytes = torch.cuda.memory_allocated()
    output = run()
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated() - base_bytes
    del output
    return peak_bytes / (1024 * 1024)


def is_out_of_memory(error):
    """CUDA OOM 有时以 RuntimeError（如 cuBLAS 分配失败）的形式出现。"""
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    message = str(error).lower()
    return "out of memory" in message or "alloc_failed" in message


def release_after_oom():
    """清掉上一次 OOM 的残留，避免影响后面配置的显存和计时。"""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def throughput(batch_size, num_heads, sequence_length, median_ms):
    """返回 (rows/s, 因果 GFLOP/s)。"""
    latency_seconds = median_ms / 1000.0
    rows_per_second = batch_size * num_heads * sequence_length / latency_seconds
    causal_flops = 4 * batch_size * num_heads * HEAD_DIM * sequence_length * (sequence_length + 1) / 2
    gflops = causal_flops / latency_seconds / 1e9
    return rows_per_second, gflops


def append_rows(path, rows, columns=CSV_COLUMNS):
    """把若干行追加写入 CSV，文件不存在时先写表头。"""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def reset_csv(path):
    """重新跑时先删掉旧的 CSV 和对应的 *_noflush.csv。"""
    for candidate in (path, noflush_path(path)):
        if os.path.exists(candidate):
            os.remove(candidate)


def noflush_path(path):
    """不冲刷 L2 的结果写到同名的 *_noflush.csv。"""
    root, extension = os.path.splitext(path)
    return f"{root}_noflush{extension}"


def free_device_mib():
    """当前设备上真正空闲的显存（cudaMemGetInfo），单位 MiB。"""
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return free_bytes / (1024 * 1024)


def benchmark_row(run, base_row, batch_size, num_heads, sequence_length, measure_memory=True, schedule=None):
    """对一个配置完成：显存测量 → 冲刷计时 → 不冲刷计时。返回 (冲刷行, 不冲刷行)，OOM 时 status=oom。
    schedule 为 None 时按 N 分档；--quick 模式可传入 (warmup, iterations) 覆盖。
    第一次 OOM 后会彻底清理再重试一次，两次都 OOM 才记为 oom；oom_stage 记录是在哪一步放不下。"""
    flush_row = dict(base_row)
    noflush_row = dict(base_row)
    if schedule is None:
        warmup, iterations = iteration_schedule(sequence_length)
    else:
        warmup, iterations = schedule

    # 最多尝试两次：第一次 OOM 可能是上一个配置的残留导致的
    extra_mib = float("nan")
    stage = ""
    out_of_memory = False
    attempt = 0
    for attempt in (1, 2):
        release_after_oom()
        free_mib_before = free_device_mib()
        out_of_memory = False
        stage = "memory"
        try:
            # 先测显存（此时还没有分配 L2 冲刷 buffer）
            if measure_memory:
                extra_mib = measure_extra_mib(run)
            stage = "timing_flush"
            flush_timing = time_cuda(run, warmup, iterations, flush_l2=True)
            stage = "timing_noflush"
            noflush_timing = time_cuda(run, warmup, iterations, flush_l2=False)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if not is_out_of_memory(error):
                raise
            out_of_memory = True
            first_line = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
            print(f"    OOM at stage={stage} attempt={attempt} free_before={free_mib_before:.0f} MiB: {first_line[:160]}", flush=True)
        if not out_of_memory:
            break

    # 两次都放不下：记录 oom 和出错的阶段；如果单次前向的显存已经测出来，也一并写上
    if out_of_memory:
        release_after_oom()
        for row in (flush_row, noflush_row):
            row["status"] = "oom"
            row["oom_stage"] = stage
            row["free_mib_before"] = f"{free_mib_before:.0f}"
            row["attempts"] = attempt
            if measure_memory and stage != "memory":
                row["extra_mib"] = f"{extra_mib:.2f}"
        return flush_row, noflush_row

    for row, timing in ((flush_row, flush_timing), (noflush_row, noflush_timing)):
        median_ms, p10_ms, p90_ms = timing
        rows_per_second, gflops = throughput(batch_size, num_heads, sequence_length, median_ms)
        row.update({
            "median_ms": f"{median_ms:.4f}",
            "p10_ms": f"{p10_ms:.4f}",
            "p90_ms": f"{p90_ms:.4f}",
            "extra_mib": f"{extra_mib:.2f}",
            "rows_per_s": f"{rows_per_second:.1f}",
            "gflops": f"{gflops:.2f}",
            "status": "ok",
            "free_mib_before": f"{free_mib_before:.0f}",
            "attempts": attempt,
        })
    return flush_row, noflush_row

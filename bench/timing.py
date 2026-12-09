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
    if sequence_length <= 2048:
        return 50, 200
    if sequence_length <= 4096:
        return 20, 50
    return 5, 20


def percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def time_cuda(run, warmup, iterations, flush_l2):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    flush_buffer = None
    if flush_l2:
        flush_buffer = torch.empty(L2_FLUSH_BYTES // 4, dtype=torch.float32, device="cuda")

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for iteration in range(iterations):
        if flush_buffer is not None:
            flush_buffer.fill_(float(iteration))
        start_events[iteration].record()
        run()
        end_events[iteration].record()
    torch.cuda.synchronize()

    times = []
    for i in range(iterations):
        times.append(start_events[i].elapsed_time(end_events[i]))
    times.sort()
    del flush_buffer
    return percentile(times, 0.5), percentile(times, 0.1), percentile(times, 0.9)


def measure_extra_mib(run):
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
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    message = str(error).lower()
    return "out of memory" in message or "alloc_failed" in message


def release_after_oom():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def throughput(batch_size, num_heads, sequence_length, median_ms):
    seconds = median_ms / 1000.0
    rows_per_second = batch_size * num_heads * sequence_length / seconds
    flops = 4 * batch_size * num_heads * HEAD_DIM * sequence_length * (sequence_length + 1) / 2
    return rows_per_second, flops / seconds / 1e9


def append_rows(path, rows, columns=CSV_COLUMNS):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="", extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def reset_csv(path):
    for file in [path, noflush_path(path)]:
        if os.path.exists(file):
            os.remove(file)


def noflush_path(path):
    return path.replace(".csv", "_noflush.csv")


def free_device_mib():
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return free_bytes / (1024 * 1024)


def benchmark_row(run, base_row, batch_size, num_heads, sequence_length, measure_memory=True, schedule=None):
    flush_row = dict(base_row)
    noflush_row = dict(base_row)
    if schedule is None:
        warmup, iterations = iteration_schedule(sequence_length)
    else:
        warmup, iterations = schedule

    extra_mib = float("nan")
    success = False
    for attempt in [1, 2]:
        release_after_oom()
        free_mib_before = free_device_mib()
        stage = "memory"
        try:
            if measure_memory:
                extra_mib = measure_extra_mib(run)
            stage = "timing_flush"
            flush_timing = time_cuda(run, warmup, iterations, flush_l2=True)
            stage = "timing_noflush"
            noflush_timing = time_cuda(run, warmup, iterations, flush_l2=False)
            success = True
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if not is_out_of_memory(error):
                raise
            message = str(error).strip().split("\n")[0]
            print(f"    OOM at stage={stage} attempt={attempt} free_before={free_mib_before:.0f} MiB: {message[:160]}", flush=True)

    if not success:
        release_after_oom()
        for row in [flush_row, noflush_row]:
            row["status"] = "oom"
            row["oom_stage"] = stage
            row["free_mib_before"] = f"{free_mib_before:.0f}"
            row["attempts"] = attempt
            if measure_memory and stage != "memory":
                row["extra_mib"] = f"{extra_mib:.2f}"
        return flush_row, noflush_row

    for row, timing in [(flush_row, flush_timing), (noflush_row, noflush_timing)]:
        median_ms, p10_ms, p90_ms = timing
        rows_per_second, gflops = throughput(batch_size, num_heads, sequence_length, median_ms)
        row["median_ms"] = f"{median_ms:.4f}"
        row["p10_ms"] = f"{p10_ms:.4f}"
        row["p90_ms"] = f"{p90_ms:.4f}"
        row["extra_mib"] = f"{extra_mib:.2f}"
        row["rows_per_s"] = f"{rows_per_second:.1f}"
        row["gflops"] = f"{gflops:.2f}"
        row["status"] = "ok"
        row["free_mib_before"] = f"{free_mib_before:.0f}"
        row["attempts"] = attempt
    return flush_row, noflush_row

"""Pythia prefill 端到端计时（第 8 节）：整体 prefill 时间，以及自定义 attention 的纯 kernel 时间和 wrapper 开销。"""

import argparse
import gc
import os
import statistics
import sys

import torch

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPOSITORY_ROOT, "pythia"))

import timing  # noqa: E402
from pythia_integration import DTYPE_BY_NAME, MODEL_IDS, TIMING_STATE, load_model, register_custom_attention  # noqa: E402

IMPLEMENTATIONS = ["eager", "sdpa", "custom_causal_v1", "custom_causal_v2", "custom_causal_v3"]
BATCH_SIZES = [1, 4]
SEQUENCE_LENGTHS = [128, 512, 1024, 2048]
CSV_COLUMNS = [
    "model", "dtype", "implementation", "B", "N",
    "median_ms", "p10_ms", "p90_ms", "kernel_ms", "wrapper_ms", "other_ms", "extra_mib", "status",
]


def add_nvtx_hooks(model):
    """在每一层 attention 模块前后打 NVTX 范围，给 nsys 看 attention 占比。"""
    handles = []
    for layer_index, layer in enumerate(model.gpt_neox.layers):
        def push_range(module, inputs, layer_number=layer_index):
            torch.cuda.nvtx.range_push(f"attention_layer_{layer_number}")

        def pop_range(module, inputs, outputs):
            torch.cuda.nvtx.range_pop()
        handles.append(layer.attention.register_forward_pre_hook(push_range))
        handles.append(layer.attention.register_forward_hook(pop_range))
    return handles


def measure_layer_split(run, num_layers, warmup, iterations):
    """打开逐层打点：每层 4 个预先分配的 event，层内不同步；整个前向结束后同步一次再累加。"""
    TIMING_STATE["events"] = [torch.cuda.Event(enable_timing=True) for _ in range(num_layers * 4)]
    TIMING_STATE["enabled"] = True
    kernel_totals = []
    wrapper_totals = []
    try:
        for iteration in range(warmup + iterations):
            TIMING_STATE["call_index"] = 0
            output = run()
            torch.cuda.synchronize()
            del output
            if iteration < warmup:
                continue
            if TIMING_STATE["call_index"] != num_layers:
                raise RuntimeError(f"expected {num_layers} attention calls, got {TIMING_STATE['call_index']}")
            kernel_ms = 0.0
            wrapper_ms = 0.0
            events = TIMING_STATE["events"]
            for layer_index in range(num_layers):
                entry_event = events[layer_index * 4]
                kernel_start_event = events[layer_index * 4 + 1]
                kernel_end_event = events[layer_index * 4 + 2]
                exit_event = events[layer_index * 4 + 3]
                kernel_ms += kernel_start_event.elapsed_time(kernel_end_event)
                wrapper_ms += entry_event.elapsed_time(kernel_start_event)
                wrapper_ms += kernel_end_event.elapsed_time(exit_event)
            kernel_totals.append(kernel_ms)
            wrapper_totals.append(wrapper_ms)
    finally:
        TIMING_STATE["enabled"] = False
        TIMING_STATE["events"] = []
    return statistics.median(kernel_totals), statistics.median(wrapper_totals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(REPOSITORY_ROOT, "results", "pythia_latency.csv"))
    parser.add_argument("--models", default="pythia-70m,pythia-410m")
    parser.add_argument("--dtypes", default="fp16,fp32")
    parser.add_argument("--quick", action="store_true", help="少量配置和迭代，并打开 NVTX，给 nsys 用")
    arguments = parser.parse_args()

    register_custom_attention()
    # 计时脚本里 mask 只检查一次，避免 .all() 引入的同步算进每层开销
    TIMING_STATE["mask_check"] = "once"

    if arguments.quick:
        model_names = ["pythia-70m"]
        dtype_names = ["fp16"]
        batch_sizes = [1]
        sequence_lengths = [512]
        schedule = (2, 5)
    else:
        model_names = [name.strip() for name in arguments.models.split(",") if name.strip()]
        dtype_names = [name.strip() for name in arguments.dtypes.split(",") if name.strip()]
        batch_sizes = BATCH_SIZES
        sequence_lengths = SEQUENCE_LENGTHS
        schedule = None
    if os.path.exists(arguments.output):
        os.remove(arguments.output)

    for model_name in model_names:
        model_id = MODEL_IDS[model_name]
        for dtype_name in dtype_names:
            dtype = DTYPE_BY_NAME[dtype_name]
            for implementation in IMPLEMENTATIONS:
                model = load_model(model_id, dtype, implementation)
                num_layers = len(model.gpt_neox.layers)
                vocabulary_size = model.config.vocab_size
                nvtx_handles = add_nvtx_hooks(model) if arguments.quick else []

                for batch_size in batch_sizes:
                    for sequence_length in sequence_lengths:
                        generator = torch.Generator(device="cpu").manual_seed(batch_size * 100000 + sequence_length)
                        input_ids = torch.randint(0, vocabulary_size, (batch_size, sequence_length), generator=generator).cuda()

                        def run():
                            if arguments.quick:
                                torch.cuda.nvtx.range_push(f"prefill_{implementation}")
                            with torch.no_grad():
                                output = model(input_ids, use_cache=False)
                            if arguments.quick:
                                torch.cuda.nvtx.range_pop()
                            return output

                        row = {"model": model_name, "dtype": dtype_name, "implementation": implementation, "B": batch_size, "N": sequence_length}
                        if schedule is None:
                            warmup, iterations = timing.iteration_schedule(sequence_length)
                        else:
                            warmup, iterations = schedule

                        out_of_memory = False
                        try:
                            # 跑法 1：关闭逐层打点，只用外层 event 测整体 prefill；峰值显存单独测一次
                            TIMING_STATE["enabled"] = False
                            extra_mib = timing.measure_extra_mib(run)
                            median_ms, p10_ms, p90_ms = timing.time_cuda(run, warmup, iterations, flush_l2=True)
                            row.update({
                                "median_ms": f"{median_ms:.4f}", "p10_ms": f"{p10_ms:.4f}", "p90_ms": f"{p90_ms:.4f}",
                                "extra_mib": f"{extra_mib:.2f}", "status": "ok",
                            })

                            # 跑法 2：只对自定义实现打开逐层打点，拆出纯 kernel 时间和 wrapper 开销
                            if implementation.startswith("custom_causal_"):
                                kernel_ms, wrapper_ms = measure_layer_split(run, num_layers, warmup, iterations)
                                other_ms = median_ms - kernel_ms - wrapper_ms
                                row.update({"kernel_ms": f"{kernel_ms:.4f}", "wrapper_ms": f"{wrapper_ms:.4f}", "other_ms": f"{other_ms:.4f}"})
                        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                            if not timing.is_out_of_memory(error):
                                raise
                            out_of_memory = True
                        if out_of_memory:
                            timing.release_after_oom()
                            row["status"] = "oom"

                        timing.append_rows(arguments.output, [row], columns=CSV_COLUMNS)
                        print(f"{model_name} {dtype_name} {implementation:<17} B={batch_size} N={sequence_length:>4} "
                              f"{row['status']:<4} total={row.get('median_ms', '')} ms kernel={row.get('kernel_ms', '')} "
                              f"wrapper={row.get('wrapper_ms', '')}", flush=True)
                        del input_ids

                for handle in nvtx_handles:
                    handle.remove()
                del model
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

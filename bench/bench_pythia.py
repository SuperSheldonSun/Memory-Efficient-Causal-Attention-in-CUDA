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

import timing
from pythia_integration import DTYPE_BY_NAME, MODEL_IDS, TIMING_STATE, load_model, register_custom_attention

IMPLEMENTATIONS = ["eager", "sdpa", "custom_causal_v1", "custom_causal_v2", "custom_causal_v3"]
BATCH_SIZES = [1, 4]
SEQUENCE_LENGTHS = [128, 512, 1024, 2048]
CSV_COLUMNS = [
    "model", "dtype", "implementation", "B", "N",
    "median_ms", "p10_ms", "p90_ms", "kernel_ms", "wrapper_ms", "other_ms", "extra_mib", "status",
]


def add_nvtx_hooks(model):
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
    TIMING_STATE["events"] = []
    for _ in range(num_layers * 4):
        TIMING_STATE["events"].append(torch.cuda.Event(enable_timing=True))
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
            for layer in range(num_layers):
                enter = events[layer * 4]
                kernel_start = events[layer * 4 + 1]
                kernel_end = events[layer * 4 + 2]
                leave = events[layer * 4 + 3]
                kernel_ms += kernel_start.elapsed_time(kernel_end)
                wrapper_ms += enter.elapsed_time(kernel_start) + kernel_end.elapsed_time(leave)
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
    parser.add_argument("--quick", action="store_true", help="few configs and iterations, with NVTX on, for nsys")
    arguments = parser.parse_args()

    register_custom_attention()
    TIMING_STATE["mask_check"] = "once"

    if arguments.quick:
        model_names = ["pythia-70m"]
        dtype_names = ["fp16"]
        batch_sizes = [1]
        sequence_lengths = [512]
        schedule = (2, 5)
    else:
        model_names = arguments.models.split(",")
        dtype_names = arguments.dtypes.split(",")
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
                nvtx_handles = []
                if arguments.quick:
                    nvtx_handles = add_nvtx_hooks(model)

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

                        try:
                            TIMING_STATE["enabled"] = False
                            extra_mib = timing.measure_extra_mib(run)
                            median_ms, p10_ms, p90_ms = timing.time_cuda(run, warmup, iterations, flush_l2=True)
                            row["median_ms"] = f"{median_ms:.4f}"
                            row["p10_ms"] = f"{p10_ms:.4f}"
                            row["p90_ms"] = f"{p90_ms:.4f}"
                            row["extra_mib"] = f"{extra_mib:.2f}"
                            row["status"] = "ok"

                            if implementation.startswith("custom_causal_"):
                                kernel_ms, wrapper_ms = measure_layer_split(run, num_layers, warmup, iterations)
                                other_ms = median_ms - kernel_ms - wrapper_ms
                                row["kernel_ms"] = f"{kernel_ms:.4f}"
                                row["wrapper_ms"] = f"{wrapper_ms:.4f}"
                                row["other_ms"] = f"{other_ms:.4f}"
                        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                            if not timing.is_out_of_memory(error):
                                raise
                            row["status"] = "oom"
                        if row["status"] == "oom":
                            timing.release_after_oom()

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

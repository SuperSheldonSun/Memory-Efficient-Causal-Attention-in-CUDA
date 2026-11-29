import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
figures_dir = os.path.join(os.path.dirname(__file__), "figures")

# 图 6：Nsight Compute 每个阶段的时长和 DRAM 流量（V1 / V2 / V3，FP32，B=4 H=16 N=4096）
unit_to_mib = {"Tbyte": 1024 * 1024, "Gbyte": 1024, "Mbyte": 1, "Kbyte": 1 / 1024, "byte": 1 / (1024 * 1024)}
stage_rows = []
for version_name in ["v1", "v2", "v3_q32_k32_shared"]:
    file_path = os.path.join(results_dir, "ncu_summary_" + version_name + "_fp32.csv")
    with open(file_path) as f:
        all_rows = list(csv.reader(f))
    header = all_rows[0]
    units = all_rows[1]
    for row in all_rows[2:]:
        values = dict(zip(header, row))
        value_units = dict(zip(header, units))
        kernel_name = values["Kernel Name"]
        if "scores" in kernel_name:
            stage = "scores"
        elif "softmax" in kernel_name:
            stage = "softmax"
        elif "output" in kernel_name:
            stage = "output"
        else:
            stage = "fused"
        read_mib = float(values["dram__bytes_read.sum"]) * unit_to_mib[value_units["dram__bytes_read.sum"]]
        write_mib = float(values["dram__bytes_write.sum"]) * unit_to_mib[value_units["dram__bytes_write.sum"]]
        time_ms = float(values["gpu__time_duration.sum"])
        if value_units["gpu__time_duration.sum"] == "us":
            time_ms = time_ms / 1000
        short_name = version_name.split("_")[0].upper()
        stage_rows.append((short_name, stage, time_ms, (read_mib + write_mib) / 1024))

stage_colors = {"scores": "#4C72B0", "softmax": "#DD8452", "output": "#55A868", "fused": "#8172B2"}
versions = ["V1", "V2", "V3"]
figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for axis_index, (metric_index, ylabel) in enumerate([(2, "kernel time under ncu (ms)"), (3, "DRAM traffic (GiB)")]):
    axis = axes[axis_index]
    bottoms = [0.0, 0.0, 0.0]
    used_labels = set()
    for row in stage_rows:
        position = versions.index(row[0])
        label = row[1] if row[1] not in used_labels else None
        used_labels.add(row[1])
        axis.bar(position, row[metric_index], bottom=bottoms[position], color=stage_colors[row[1]], label=label, width=0.6)
        bottoms[position] = bottoms[position] + row[metric_index]
    for position in range(3):
        axis.text(position, bottoms[position], "%.1f" % bottoms[position], ha="center", va="bottom", fontsize=8)
    axis.set_xticks(range(3))
    axis.set_xticklabels(versions)
    axis.set_ylabel(ylabel)
    axis.set_ylim(0, max(bottoms) * 1.15)
    axis.grid(axis="y", alpha=0.3)
axes[1].legend(fontsize=7, loc="upper right")
figure.tight_layout()
figure.savefig(os.path.join(figures_dir, "fig6_ncu_stages_fp32.png"), dpi=200)
plt.close(figure)

# 图 7：pythia-410m 在 B=1 下的 prefill 时间拆分（FP16 和 FP32）
latency = pd.read_csv(os.path.join(results_dir, "pythia_latency.csv"))
latency = latency[(latency["model"] == "pythia-410m") & (latency["B"] == 1)]
implementations = ["eager", "sdpa", "custom_causal_v1", "custom_causal_v2", "custom_causal_v3"]
short_names = ["eager", "sdpa", "v1", "v2", "v3"]
sequence_lengths = [512, 1024, 2048]
figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
for axis_index, dtype in enumerate(["fp16", "fp32"]):
    axis = axes[axis_index]
    tick_positions = []
    tick_labels = []
    position = 0
    for sequence_length in sequence_lengths:
        for implementation, short_name in zip(implementations, short_names):
            selected = latency[(latency["dtype"] == dtype) & (latency["N"] == sequence_length) & (latency["implementation"] == implementation)]
            row = selected.iloc[0]
            if implementation in ["eager", "sdpa"]:
                axis.bar(position, row["median_ms"], color="#BBBBBB", width=0.8)
            else:
                kernel_ms = row["kernel_ms"]
                wrapper_ms = row["wrapper_ms"]
                other_ms = row["median_ms"] - kernel_ms - wrapper_ms
                axis.bar(position, kernel_ms, color="#4C72B0", width=0.8)
                axis.bar(position, wrapper_ms, bottom=kernel_ms, color="#DD8452", width=0.8)
                axis.bar(position, other_ms, bottom=kernel_ms + wrapper_ms, color="#BBBBBB", width=0.8)
            tick_positions.append(position)
            tick_labels.append(short_name)
            position = position + 1
        axis.text(position - 3, axis.get_ylim()[1] * 0.0, "", fontsize=7)
        position = position + 1
    axis.set_xticks(tick_positions)
    axis.set_xticklabels(tick_labels, rotation=90, fontsize=7)
    axis.set_title("pythia-410m, " + dtype + ", B=1  (N = 512 | 1024 | 2048)", fontsize=8)
    axis.set_ylabel("prefill time (ms)")
    axis.grid(axis="y", alpha=0.3)
axes[0].bar(0, 0, color="#4C72B0", label="attention kernel")
axes[0].bar(0, 0, color="#DD8452", label="wrapper")
axes[0].bar(0, 0, color="#BBBBBB", label="rest of model / total")
axes[0].legend(fontsize=7, loc="upper left")
figure.tight_layout()
figure.savefig(os.path.join(figures_dir, "fig7_pythia410m_breakdown.png"), dpi=200)
plt.close(figure)

print("done")

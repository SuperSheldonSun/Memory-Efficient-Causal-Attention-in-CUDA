"""从 results/*.csv（以及 ncu 摘要和 ptxas 日志）画报告用的 5 类图，输出到 report/figures/。缺数据的图会跳过。"""

import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIRECTORY = os.path.join(REPOSITORY_ROOT, "results")
FIGURE_DIRECTORY = os.path.join(REPOSITORY_ROOT, "report", "figures")
METHOD_ORDER = ["v1", "v2", "v3", "explicit", "sdpa_math", "sdpa_efficient", "sdpa_flash"]
TILE_ROWS = [8, 16, 32]
TILE_COLUMNS = [(16, "shared"), (16, "register"), (32, "shared"), (32, "register")]


def read_csv_if_exists(name):
    path = os.path.join(RESULTS_DIRECTORY, name)
    if not os.path.exists(path):
        print(f"skip: {path} not found")
        return None
    return pd.read_csv(path)


def save_figure(figure, name):
    os.makedirs(FIGURE_DIRECTORY, exist_ok=True)
    path = os.path.join(FIGURE_DIRECTORY, name)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(f"wrote {path}")


def read_ncu_summary(name, dtype_name):
    """读取 run_ncu.sh 导出的 raw CSV 摘要，返回 {指标名: 数值}（多个 kernel 时求和）；不存在返回 None。"""
    path = os.path.join(RESULTS_DIRECTORY, f"ncu_summary_{name}_{dtype_name}.csv")
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path)
    # ncu 的 raw CSV 第二行是单位
    if len(frame) > 0 and pd.isna(pd.to_numeric(frame.iloc[0].get("ID", np.nan), errors="coerce")):
        frame = frame.iloc[1:]
    metrics = {}
    for column in frame.columns:
        numeric_values = pd.to_numeric(frame[column].astype(str).str.replace(",", ""), errors="coerce")
        if numeric_values.notna().all() and len(numeric_values) > 0:
            metrics[column] = float(numeric_values.sum()) if len(numeric_values) > 1 else float(numeric_values.iloc[0])
    return metrics


def read_ptxas_registers():
    """从 ptxas_v3.log 解析每个 V3 实例的寄存器数，键为 (dtype, block_q, block_k, u_in_registers, key_pad, fast_path, reverse)。"""
    path = os.path.join(RESULTS_DIRECTORY, "ptxas_v3.log")
    if not os.path.exists(path):
        return {}
    pattern = re.compile(r"attention_v3_fused_kernelI(f|6__half)Li(\d+)ELi(\d+)ELb([01])ELi(\d+)ELb([01])ELb([01])E")
    registers = {}
    current_key = None
    with open(path) as handle:
        for line in handle:
            match = pattern.search(line)
            if match and "Compiling entry function" in line:
                dtype_name = "fp32" if match.group(1) == "f" else "fp16"
                current_key = (dtype_name, int(match.group(2)), int(match.group(3)), match.group(4) == "1",
                               int(match.group(5)), match.group(6) == "1", match.group(7) == "1")
                continue
            register_match = re.search(r"Used (\d+) registers", line)
            if register_match and current_key is not None:
                registers[current_key] = int(register_match.group(1))
                current_key = None
    return registers


# 图 1：额外显存 vs N（实测 + 理论 N×N 表大小，标出 OOM）
def figure_memory(kernels):
    for dtype_name in sorted(kernels["dtype"].unique()):
        subset = kernels[kernels["dtype"] == dtype_name]
        shapes = subset[["B", "H"]].drop_duplicates().values.tolist()
        figure, axes = plt.subplots(1, len(shapes), figsize=(6.5 * len(shapes), 5), squeeze=False)
        for axis, (batch_size, num_heads) in zip(axes[0], shapes):
            shape_rows = subset[(subset["B"] == batch_size) & (subset["H"] == num_heads)]
            sequence_lengths = np.array(sorted(shape_rows["N"].unique()), dtype=float)
            theoretical_mib = 2 * batch_size * num_heads * sequence_lengths ** 2 * 4 / 2 ** 20
            axis.plot(sequence_lengths, theoretical_mib, "k--", label="theory: 2 FP32 N×N tables")
            top_value = theoretical_mib.max()
            for method_index, method in enumerate(METHOD_ORDER):
                method_rows = shape_rows[shape_rows["version"] == method].sort_values("N")
                ok_rows = method_rows[method_rows["status"] == "ok"]
                oom_rows = method_rows[method_rows["status"] == "oom"]
                if len(ok_rows) == 0 and len(oom_rows) == 0:
                    continue
                line = axis.plot(ok_rows["N"], ok_rows["extra_mib"], marker="o", label=method)[0]
                # 每个方法的 OOM 标记放在不同高度，避免互相盖住
                if len(oom_rows) > 0:
                    marker_height = top_value * (1.6 ** method_index)
                    axis.scatter(oom_rows["N"], [marker_height] * len(oom_rows), marker="x", s=80, color=line.get_color())
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
            axis.set_xlabel("N")
            axis.set_ylabel("extra memory (MiB)")
            axis.set_title(f"{dtype_name}, B={batch_size}, H={num_heads}  (x = OOM)")
            axis.grid(True, which="both", alpha=0.3)
            axis.legend(fontsize=8)
        save_figure(figure, f"fig1_memory_vs_n_{dtype_name}.png")


# 图 2：延迟 vs N（FP32、FP16 各一张）
def figure_latency(kernels):
    for dtype_name in sorted(kernels["dtype"].unique()):
        subset = kernels[(kernels["dtype"] == dtype_name) & (kernels["status"] == "ok")]
        shapes = subset[["B", "H"]].drop_duplicates().values.tolist()
        if not shapes:
            continue
        figure, axes = plt.subplots(1, len(shapes), figsize=(6.5 * len(shapes), 5), squeeze=False)
        for axis, (batch_size, num_heads) in zip(axes[0], shapes):
            shape_rows = subset[(subset["B"] == batch_size) & (subset["H"] == num_heads)]
            for method in METHOD_ORDER:
                method_rows = shape_rows[shape_rows["version"] == method].sort_values("N")
                if len(method_rows) == 0:
                    continue
                axis.errorbar(method_rows["N"], method_rows["median_ms"],
                              yerr=[method_rows["median_ms"] - method_rows["p10_ms"], method_rows["p90_ms"] - method_rows["median_ms"]],
                              marker="o", capsize=2, label=method)
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
            axis.set_xlabel("N")
            axis.set_ylabel("latency (ms, median, L2 flushed)")
            axis.set_title(f"{dtype_name}, B={batch_size}, H={num_heads}")
            axis.grid(True, which="both", alpha=0.3)
            axis.legend(fontsize=8)
        save_figure(figure, f"fig2_latency_vs_n_{dtype_name}.png")


# 图 3：tile 扫描热力图（延迟、寄存器数、occupancy）
def figure_tiles(tiles):
    registers = read_ptxas_registers()
    for dtype_name in sorted(tiles["dtype"].unique()):
        latency_grid = np.full((len(TILE_ROWS), len(TILE_COLUMNS)), np.nan)
        register_grid = np.full_like(latency_grid, np.nan)
        occupancy_grid = np.full_like(latency_grid, np.nan)
        for row_index, block_q in enumerate(TILE_ROWS):
            for column_index, (block_k, u_storage) in enumerate(TILE_COLUMNS):
                name = f"v3_q{block_q}_k{block_k}_{u_storage}"
                match = tiles[(tiles["version"] == name) & (tiles["dtype"] == dtype_name) & (tiles["status"] == "ok")]
                if len(match) > 0:
                    latency_grid[row_index, column_index] = float(match["median_ms"].iloc[0])
                ncu_metrics = read_ncu_summary(name, dtype_name)
                if ncu_metrics:
                    register_grid[row_index, column_index] = ncu_metrics.get("launch__registers_per_thread", np.nan)
                    occupancy_grid[row_index, column_index] = ncu_metrics.get("sm__warps_active.avg.pct_of_peak_sustained_active", np.nan)
                if np.isnan(register_grid[row_index, column_index]):
                    key = (dtype_name, block_q, block_k, u_storage == "register", 1, True, True)
                    register_grid[row_index, column_index] = registers.get(key, np.nan)

        panels = [("latency (ms)", latency_grid, "viridis_r"), ("registers / thread", register_grid, "magma"),
                  ("achieved occupancy (%)", occupancy_grid, "viridis")]
        figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        for axis, (title, grid, colormap) in zip(axes, panels):
            image = axis.imshow(grid, cmap=colormap, aspect="auto")
            axis.set_xticks(range(len(TILE_COLUMNS)))
            axis.set_xticklabels([f"K{block_k}\n{u_storage}" for block_k, u_storage in TILE_COLUMNS])
            axis.set_yticks(range(len(TILE_ROWS)))
            axis.set_yticklabels([f"Q{block_q}" for block_q in TILE_ROWS])
            axis.set_title(f"{title} — {dtype_name}")
            for row_index in range(len(TILE_ROWS)):
                for column_index in range(len(TILE_COLUMNS)):
                    cell = grid[row_index, column_index]
                    text = "n/a" if np.isnan(cell) else f"{cell:.3g}"
                    axis.text(column_index, row_index, text, ha="center", va="center", color="white", fontsize=9)
            figure.colorbar(image, ax=axis)
        save_figure(figure, f"fig3_tile_heatmap_{dtype_name}.png")


# 图 4：三组 V3 消融
def figure_ablations(tiles):
    baseline_name = "v3_q32_k32_shared"
    ablations = [("key_pad", "v3_keypad0", "key_pad=0", "key_pad=1"),
                 ("fast_path", "v3_nofastpath", "fast_path off", "fast_path on"),
                 ("reverse_schedule", "v3_ascending", "ascending", "reverse")]
    for dtype_name in sorted(tiles["dtype"].unique()):
        subset = tiles[(tiles["dtype"] == dtype_name) & (tiles["status"] == "ok")]
        figure, axes = plt.subplots(1, 4, figsize=(18, 4.5))

        # key_pad：bank conflict 数量和 wavefront 数（来自 ncu）
        baseline_metrics = read_ncu_summary(baseline_name, dtype_name)
        keypad_metrics = read_ncu_summary("v3_keypad0", dtype_name)
        conflict_metric = "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
        wavefront_metric = "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"
        if baseline_metrics and keypad_metrics:
            labels = ["key_pad=0", "key_pad=1"]
            positions = np.arange(2)
            conflicts = [keypad_metrics.get(conflict_metric, np.nan), baseline_metrics.get(conflict_metric, np.nan)]
            wavefronts = [keypad_metrics.get(wavefront_metric, np.nan), baseline_metrics.get(wavefront_metric, np.nan)]
            axes[0].bar(positions - 0.2, conflicts, width=0.4, label="bank conflicts (ld)")
            axes[0].bar(positions + 0.2, wavefronts, width=0.4, label="shared ld wavefronts")
            axes[0].set_xticks(positions)
            axes[0].set_xticklabels(labels)
            axes[0].set_yscale("log")
            axes[0].legend(fontsize=8)
        else:
            axes[0].text(0.5, 0.5, "ncu summary missing", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title(f"key_pad: shared-memory loads — {dtype_name}")

        # 三组延迟对比
        baseline_rows = subset[subset["version"] == baseline_name]
        for axis, (switch_name, variant_name, variant_label, baseline_label) in zip(axes[1:], ablations):
            variant_rows = subset[subset["version"] == variant_name]
            if len(baseline_rows) == 0 or len(variant_rows) == 0:
                axis.text(0.5, 0.5, "data missing", ha="center", va="center", transform=axis.transAxes)
                axis.set_title(f"{switch_name} — {dtype_name}")
                continue
            medians = [float(variant_rows["median_ms"].iloc[0]), float(baseline_rows["median_ms"].iloc[0])]
            lower_errors = [medians[0] - float(variant_rows["p10_ms"].iloc[0]), medians[1] - float(baseline_rows["p10_ms"].iloc[0])]
            upper_errors = [float(variant_rows["p90_ms"].iloc[0]) - medians[0], float(baseline_rows["p90_ms"].iloc[0]) - medians[1]]
            axis.bar([variant_label, baseline_label], medians, yerr=[lower_errors, upper_errors], capsize=4, color=["tab:gray", "tab:blue"])
            for position, median in enumerate(medians):
                axis.text(position, median, f"{median:.3f}", ha="center", va="bottom", fontsize=9)
            axis.set_ylabel("latency (ms)")
            axis.set_title(f"{switch_name} — {dtype_name}")
        save_figure(figure, f"fig4_ablations_{dtype_name}.png")


# 图 5：Pythia prefill 时间拆分（堆叠柱状图）
def figure_pythia(pythia):
    pythia = pythia[pythia["status"] == "ok"]
    groups = pythia[["model", "dtype", "B"]].drop_duplicates().values.tolist()
    if not groups:
        return
    figure, axes = plt.subplots(len(groups), 1, figsize=(16, 4.2 * len(groups)), squeeze=False)
    for axis, (model_name, dtype_name, batch_size) in zip(axes[:, 0], groups):
        group_rows = pythia[(pythia["model"] == model_name) & (pythia["dtype"] == dtype_name) & (pythia["B"] == batch_size)]
        labels = []
        kernel_values = []
        wrapper_values = []
        other_values = []
        for sequence_length in sorted(group_rows["N"].unique()):
            for implementation in ["eager", "sdpa", "custom_causal_v1", "custom_causal_v2", "custom_causal_v3"]:
                match = group_rows[(group_rows["N"] == sequence_length) & (group_rows["implementation"] == implementation)]
                if len(match) == 0:
                    continue
                total_ms = float(match["median_ms"].iloc[0])
                short_name = implementation.replace("custom_causal_", "")
                labels.append(f"{short_name}\nN={sequence_length}")
                if implementation.startswith("custom_causal_") and not pd.isna(match["kernel_ms"].iloc[0]):
                    kernel_values.append(float(match["kernel_ms"].iloc[0]))
                    wrapper_values.append(float(match["wrapper_ms"].iloc[0]))
                    other_values.append(max(total_ms - kernel_values[-1] - wrapper_values[-1], 0.0))
                else:
                    kernel_values.append(0.0)
                    wrapper_values.append(0.0)
                    other_values.append(total_ms)
        positions = np.arange(len(labels))
        axis.bar(positions, kernel_values, label="attention kernel")
        axis.bar(positions, wrapper_values, bottom=kernel_values, label="wrapper (contiguous / transpose / checks)")
        bottoms = np.array(kernel_values) + np.array(wrapper_values)
        axis.bar(positions, other_values, bottom=bottoms, label="rest of model (eager/sdpa: total)")
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=7)
        axis.set_ylabel("prefill time (ms)")
        axis.set_title(f"{model_name}, {dtype_name}, B={batch_size}")
        axis.legend(fontsize=8)
    save_figure(figure, "fig5_pythia_breakdown.png")


def main():
    kernels = read_csv_if_exists("kernels.csv")
    if kernels is not None:
        figure_memory(kernels)
        figure_latency(kernels)
    tiles = read_csv_if_exists("tiles.csv")
    if tiles is not None:
        figure_tiles(tiles)
        figure_ablations(tiles)
    pythia = read_csv_if_exists("pythia_latency.csv")
    if pythia is not None:
        figure_pythia(pythia)
    summary_files = glob.glob(os.path.join(RESULTS_DIRECTORY, "ncu_summary_*.csv"))
    print(f"found {len(summary_files)} ncu summary files")


if __name__ == "__main__":
    main()

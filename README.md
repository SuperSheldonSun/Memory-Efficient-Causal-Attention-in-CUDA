# Memory-Efficient Causal Attention in CUDA

EECS E4750 Fall 2026 · Project BBBB · Yibo Sun (ys4140)

在一张 NVIDIA L4 上实现因果自注意力（causal self-attention）的前向计算，共三个 CUDA 版本：naive、tiled、fused。目标是在数学结果不变的前提下，去掉 N×N 的分数表和权重表，降低 prefill 阶段的临时显存占用。最后把它接入 Pythia 模型，做端到端验证。

本文件是项目的**完整实现规格**：要写哪些文件、每个 kernel 怎么做、怎么测、怎么跑 benchmark、怎么 profile、最后交付什么。实现时逐条对照即可。

## 当前状态（2026-11-29，NVIDIA L4）

全部实现、测试、benchmark 和 profiling 都已完成，结果在 `results/` 和 `report/figures/` 下，可以开始写报告。

- 正确性：`pytest -q tests/` 共 624 项全部通过（`results/pytest.log`）。
- 自检：`bash scripts/check_results.sh` 输出 `ALL CHECKS PASSED`。

### 主要结果

`B=4, H=16, N=4096`（`results/kernels.csv`，L2 冲刷后的中位数）：

| 方法 | FP32 延迟 (ms) | FP32 额外显存 (MiB) | FP16 延迟 (ms) | FP16 额外显存 (MiB) |
|---|---|---|---|---|
| V1 naive | 279.2 | 8256 | 276.6 | 8224 |
| V2 tiled | 95.6 | 8256 | 93.7 | 8224 |
| V3 fused | 66.3 | 64 | 62.6 | 32 |
| PyTorch 显式实现 | 191.6 | 8256 | 92.3 | 4128 |
| SDPA math | 197.1 | 9344 | 225.3 | 9536 |
| SDPA efficient | 21.5 | 64 | 4.6 | 32 |
| SDPA flash | n/a | n/a | 2.7 | 33 |

`B=1, H=8, N=16384`：V1、V2 都能跑（额外显存 16416 MiB，等于两张 FP32 N×N 表），V3 只要 32 MiB。`B=4, H=16` 下 N≥8192 时 V1、V2 和显式实现需要 32 GiB 以上，真实 OOM。

其他结果：

- tile 扫描（`results/tiles.csv`）：最快的是 `block_q=32, block_k=32, u_storage=register`，FP32 62.6 ms，FP16 59.9 ms。
- `key_pad=1` 把 shared memory 读的 bank conflict 从约 7×10⁹ 降到约 2×10⁵，延迟从 107.4 ms 降到 65.5 ms（FP32）。`fast_path` 和 `reverse_schedule` 的影响都在 1% 以内。
- CPU 单线程（`results/cpu.csv`）：N=1024 时 423 ms，V3 为 0.66 ms。
- Pythia 精度（`results/pythia_accuracy.csv`）：FP32 下三个版本的 perplexity 相对差都在 3×10⁻⁵ 以内，top-1 一致率 100%。FP16 下 pythia-410m 的相对差为 0.036%；pythia-70m 约 1%，误差集中在激活值很大的第 3–5 层，三个版本之间的差距也是同一量级，属于该模型在 FP16 下的数值不稳定。
- Pythia prefill（`results/pythia_latency.csv`）：pythia-410m、FP16、B=1、N=2048 时，eager 212 ms，sdpa 52 ms，V1 439 ms，V2 186 ms，V3 145 ms。

### 结果文件在哪里

| 内容 | 位置 |
|---|---|
| 各 benchmark 的 CSV 和日志 | `results/*.csv`、`results/*.log` |
| 大 N 显存核实（每个配置单独进程） | `results/memory_probe.csv` |
| Nsight Compute 原始报告（FP32、FP16 各 17 份） | `results/ncu/*.ncu-rep`，打包版 `results/ncu_reports.tar.gz` |
| Nsight Compute 摘要（画图用） | `results/ncu_summary_<name>_<dtype>.csv` |
| Nsight Systems 原始报告和摘要 | `results/nsys_*.nsys-rep`、`results/nsys_*_stats_*.csv` |
| 报告用的图 | `report/figures/fig1`–`fig5` |

`.ncu-rep` 和 `.nsys-rep` 下载到本机后，可以直接用 Nsight Compute / Nsight Systems 打开分析（报告里带了源码，能看到逐行指标）。

### 在 VM 上完整复现

建议在 `tmux` 里跑，断线后用 `tmux attach -t rerun` 回来。

```bash
tmux new -s rerun
cd ~/cuda-attention-gcp
source ~/.venvs/cuda-attention/bin/activate
export TORCH_CUDA_ARCH_LIST=8.9
export PATH="$PATH:/usr/local/cuda/bin"

bash scripts/check_env.sh
pytest -q tests/ 2>&1 | tee results/pytest.log
python bench/bench_cpu.py
python bench/bench_kernels.py 2>&1 | tee results/bench_kernels.log
python bench/bench_tiles.py
bash profile/run_memory_probe.sh 2>&1 | tee results/memory_probe.log
python pythia/pythia_integration.py 2>&1 | tee results/pythia_accuracy.log
python bench/bench_pythia.py
bash scripts/dump_ptxas.sh
bash profile/run_nsys.sh
bash profile/run_ncu.sh 2>&1 | tee results/ncu_run.log
python scripts/make_figures.py
bash scripts/check_results.sh
```

### 踩过的坑

- **GPU 驱动突然失效**（`nvidia-smi` 报 couldn't communicate with the NVIDIA driver，pytest 全部 skipped）：系统自动升级了内核，驱动 560.35.03 在新内核 `6.8.0-1074-gcp` 上编译不过。解决办法是切回 `6.8.0-1070-gcp` 启动，并锁住内核包。注意 GCP 镜像里 `/etc/default/grub.d/50-cloudimg-settings.cfg` 会覆盖 `GRUB_DEFAULT`，两个文件都要改：
  ```bash
  sudo sed -i 's/^GRUB_DEFAULT=.*/GRUB_DEFAULT="Advanced options for Ubuntu>Ubuntu, with Linux 6.8.0-1070-gcp"/' /etc/default/grub /etc/default/grub.d/*.cfg
  sudo update-grub && sudo reboot
  sudo apt-mark hold linux-image-gcp linux-headers-gcp linux-gcp
  ```
- **ncu 没有权限**（`ERR_NVGPUCTRPERM`）：`run_ncu.sh` 会自动改用免密 sudo，不需要手动处理。
- **大 N 的假 OOM**：L2 冲刷 buffer 曾经从缓存的 8 GiB 空闲块里切出来，导致明明放得下也 OOM。现在 `timing.time_cuda` 分配冲刷 buffer 前会先 `empty_cache()`。
- **FP16 下 eager 的 perplexity 是 NaN**：transformers 的 eager 用 FP16 算 QKᵀ 会溢出。精度比较改用 `reference_fp32`（见第 8 节）。
- **`nsys stats` 不覆盖旧文件**：脚本里已经加了 `--force-export=true --force-overwrite=true`。

---

## 0. 固定的范围和约定

| 项目 | 取值 |
|---|---|
| 运算 | `O = softmax(Q Kᵀ · scale + M) V`，`M` 屏蔽未来位置（key j > query i） |
| scale | `1/sqrt(64) = 0.125`（Pythia 的 scaling 也是这个值，接入时用 assert 检查） |
| 形状 | Q、K、V、O 都是 `[B, H, N, 64]`，contiguous，在同一张 CUDA 设备上 |
| head_dim | 固定 D = 64（kernel 里写成编译期常量） |
| 精度 | FP32 输入输出；FP16 输入输出 + FP32 累加。中间的 S/P 表一律用 FP32 |
| 不做 | backward、dropout、padding mask、KV-cache decoding、GQA/MQA、其他 head_dim |
| 硬件 | 1× NVIDIA L4（Ada，sm_89，24 GB），GCP `g2-standard-4` |

所有 kernel 的输出语义都必须与 `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)` 一致。

---

## 1. GCP 环境

### 1.1 配额与机器

1. 在 IAM & Admin → Quotas 里确认 `GPUS_ALL_REGIONS` ≥ 1，以及目标区域的 `NVIDIA_L4_GPUS` ≥ 1（新项目默认是 0，需要申请）。
2. 查有 L4 的区域：
   ```bash
   gcloud compute accelerator-types list --filter="name=nvidia-l4"
   ```
3. 查 Deep Learning VM 镜像族，选一个带 CUDA 12.x 的：
   ```bash
   gcloud compute images list --project=deeplearning-platform-release --filter="family~cu12" --format="value(family)" | sort -u
   ```
4. 创建 VM（G2 机型会自动带一张 L4，不需要再写 `--accelerator`）：
   ```bash
   gcloud compute instances create cuda-attn \
     --zone=<有 L4 的 zone> \
     --machine-type=g2-standard-4 \
     --image-project=deeplearning-platform-release \
     --image-family=<上一步选的镜像族> \
     --boot-disk-size=100GB \
     --maintenance-policy=TERMINATE \
     --provisioning-model=SPOT \
     --metadata=install-nvidia-driver=True
   ```
   抢不到 Spot 就换 zone，或者去掉 `--provisioning-model=SPOT` 用按需实例。Spot 会被回收，所以**每次跑完结果都要 `git push`**。

### 1.2 开发环境

```bash
nvidia-smi                      # 确认看到 L4
nvcc --version                  # 确认 CUDA 12.x
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
pip install transformers==<锁定一个版本> pytest pandas matplotlib
```

本机（Mac）通过 VS Code Remote-SSH 连 VM 写代码。编译、测试、profile 都在 VM 上跑。

### 1.3 Nsight 权限（GCP VM 有 root，可以解决）

`ncu` 需要访问 GPU 性能计数器。二选一：

- 临时：用 sudo 跑：`sudo -E env "PATH=$PATH" ncu ...`
- 永久：
  ```bash
  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
  sudo update-initramfs -u && sudo reboot
  ```

`profile/run_ncu.sh` 开始前会先试采一个指标：遇到 `ERR_NVGPUCTRPERM` 时自动改用免密 `sudo`（GCP VM 默认可以），sudo 也不行就打印上面的永久方案并退出，不会再出现"脚本跑完了但没有报告"的情况。

如果 `ncu` 和 `nsys` 不在 PATH 里，先到 `/usr/local/cuda/bin` 下找；找不到就从 NVIDIA 的 apt 源安装 `nsight-compute` 和 `nsight-systems`。

`scripts/check_env.sh` 会依次检查 GPU、nvcc、torch、ncu 权限（对一个最小 kernel 跑 `ncu --metrics gpu__time_duration.sum`），开机后先跑它。

---

## 2. 目录结构

```
cuda/
├── README.md
├── requirements.txt               # 锁定 transformers 等 Python 依赖版本
├── csrc/
│   ├── attention_binding.cpp      # pybind11 绑定：forward_v1 / v2 / v3 / forward_cpu
│   ├── attention_common.cuh       # 三个 CUDA 版本共用：FP16/FP32 转换、warp_max / warp_sum
│   ├── attention_cpu.cpp          # 单线程 C++ 参考实现
│   ├── attention_v1_naive.cu      # V1：三个独立 kernel，全局内存存 S、P
│   ├── attention_v2_tiled.cu      # V2：三个阶段都用 shared memory tiling
│   └── attention_v3_fused.cu      # V3：融合 kernel + online softmax
├── causal_attention.py            # JIT 编译扩展 + Python 入口函数
├── tests/
│   └── test_correctness.py        # pytest 正确性测试
├── bench/
│   ├── timing.py                  # 6.1 节的统一计时、显存测量、OOM 清理和 CSV 写出
│   ├── bench_cpu.py               # CPU 串行计时
│   ├── bench_kernels.py           # GPU kernel 和 PyTorch 基线对比
│   ├── bench_tiles.py             # V3 的 6 种 tile × 2 种 U 存储方式
│   └── bench_pythia.py            # Pythia prefill 端到端计时
├── pythia/
│   └── pythia_integration.py      # 注册自定义 attention，比较层输出和 logits
├── profile/
│   ├── run_nsys.sh
│   ├── run_ncu.sh                 # 原始报告在 results/ncu/，另有 results/ncu_reports.tar.gz
│   └── run_memory_probe.sh        # 每个配置单独开进程核实大 N 的 OOM
├── scripts/
│   ├── check_env.sh
│   ├── check_results.sh           # push 前检查 ncu 报告、图片、Pythia 精度和大 N 显存结果
│   ├── dump_ptxas.sh              # 强制重新编译，生成 results/ptxas_v3.log
│   └── make_figures.py            # 从 results/*.csv 画报告用的图
├── results/                       # 所有 csv、log、.nsys-rep、.ncu-rep（push 到 git，大文件用 git lfs 或只留摘要）
└── report/                        # 最终报告
```

### 代码风格（所有文件都遵守）

- 按逻辑从上到下平铺，不要拆一堆小函数或小类；只有 kernel 本身和必要的 device 辅助函数（`warp_max`、`warp_sum`）单独写。
- 变量名写全称，如 `query_tile_start`、`running_max`、`running_sum`，不用 `qs`、`rm` 这类缩写。
- 少用一行流和隐式广播，复杂公式拆成中间变量（分子、分母分开写）。
- 注释只写在每个逻辑段落开头，一句中文说明这一段在做什么。

---

## 3. Python 接口

`causal_attention.py` 用下面的参数做 JIT 编译：

```python
torch.utils.cpp_extension.load(
    name="causal_attention_ext",
    sources=[...],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-arch=sm_89", "-lineinfo"],
)
```

`extra_cflags=["-O3"]` 必须写：`attention_cpu.cpp` 是纯 C++ 文件，`extra_cuda_cflags` 不会传给宿主编译器。如果 CPU 基线按未优化的方式编译，GPU 对 CPU 的加速比会被夸大。

**ptxas 报告单独生成**：`load()` 默认 `verbose=False`，而且命中缓存时不会重新编译，所以不能指望编译时顺带拿到 ptxas 输出。`scripts/dump_ptxas.sh` 专门做这件事：把 `TORCH_EXTENSIONS_DIR` 指向一个新的临时目录以强制重新编译，在 `extra_cuda_cflags` 里加上 `-Xptxas=-v`，用 `verbose=True` 调用一次 `load()`，把 stdout 和 stderr 一起重定向到 `results/ptxas_v3.log`（`> results/ptxas_v3.log 2>&1`）。日志里记录每个 kernel 实例的寄存器数、spill 字节数和 shared memory 用量。

对外的入口函数：

```python
causal_attention(
    query, key, value,
    version="v3", block_q=32, block_k=32, u_storage="shared",
    key_pad=1, fast_path=True, reverse_schedule=True,
)
```

- `version`：`"v1"`、`"v2"`、`"v3"`、`"cpu"`
- `block_q ∈ {8, 16, 32}`，`block_k ∈ {16, 32}`，`u_storage ∈ {"shared", "register"}`，这三个参数只对 v3 生效
- 消融开关 `key_pad`、`fast_path`、`reverse_schedule` 也只对 v3 生效，默认值就是主路径。**只在默认配置 `(32, 32, "shared")` 上**额外实例化三个消融变体：`key_pad=0`、`fast_path=False`、`reverse_schedule=False`，每个变体只改一个开关。其他 tile 配置如果传入非默认的消融参数，直接 `raise ValueError`。这样做是为了避免模板实例数量随参数组合暴涨，拖慢编译
- 输入检查：`dim == 4`、最后一维是 64、三个张量形状和 dtype 一致、`is_contiguous()`、dtype 是 float32 或 float16、都在 CUDA 上（cpu 版本则都在 CPU 上）。不满足就直接 `raise ValueError`
- 返回与输入同 dtype、同形状的 O

C++ 侧用 `AT_DISPATCH_FLOATING_TYPES_AND_HALF` 分发 FP32 和 FP16。V3 再用 `if/else` 分发到 12 个主模板实例和 3 个消融实例，每种 dtype 15 个，一共 30 个。

---

## 4. 各版本实现规格

记号：一个 (b, h) 组合叫一个 head，所有 kernel 都把 `B×H` 个 head 当作互相独立的问题。`row = query 位置 i`，`col = key 位置 j`，可见条件是 `j <= i`。

### 4.0 CPU 参考实现 `attention_cpu.cpp`

- 单线程、三重循环：对每个 head、每个 query i：先算 `j = 0..i` 的分数，求最大值，再求 `exp` 之和，最后加权求和 V。
- 输入 FP32 或 FP16，内部用 `double` 累加，输出转回输入 dtype。
- 有两个用途：一是正确性参考（测试里再用 PyTorch float64 显式实现交叉验证）；二是作为 CPU 计时基线。

### 4.1 V1：naive，三个独立 kernel

在 C++ wrapper 里用 `torch::empty` 分配两张 FP32 表：`scores [B,H,N,N]` 和 `probs [B,H,N,N]`。这样它们会被 PyTorch 的显存统计记录到，这两张表正是要展示的显存开销。

1. **scores kernel**：`grid = (ceil(N/16), ceil(N/16), B*H)`，`block = (16, 16)`，每个线程算一个 `(i, j)`：
   - `j = blockIdx.x * 16 + threadIdx.x`（列，key）
   - `i = blockIdx.y * 16 + threadIdx.y`（行，query）
   - `head = blockIdx.z`

   让 `threadIdx.x` 对应 j，写 `scores[head][i][j]` 时就是沿最内层维度连续写，可以合并访存。`j <= i` 时写 `dot(Q[i], K[j]) * scale`，否则写 `-INFINITY`。直接从全局内存读 Q、K，不做任何复用。
2. **softmax kernel**：`grid = (N, B*H)`，`block = 256`，每个 block 负责一行。先做 block 内归约求行最大值，再求 `sum(exp(s - max))`，最后写 `probs[i][j] = exp(s - max) / sum`（被屏蔽的位置写 0）。用 shared memory 做归约。
3. **output kernel**：`grid = (ceil(N*64/256), B*H)`，`block = 256`。线程映射：
   - `thread_index = blockIdx.x * 256 + threadIdx.x`
   - `i = thread_index / 64`，`d = thread_index % 64`；`i >= N` 时直接 return

   每个线程循环 `j = 0..i`，累加 `probs[i][j] * V[j][d]`。同一个 warp 的 32 个线程处理同一行 i 的 32 个连续维度，所以读 `probs[i][j]` 是广播，读 `V[j][d]` 和写 `O[i][d]` 都是合并访存。

三个 kernel 依次 launch，中间不需要同步，同一个 stream 已经保证了执行顺序。

### 4.2 V2：tiled，三个阶段都做 shared memory 复用

仍然分配 `scores` 和 `probs` 两张全局表，和 V1 的区别只在于每个阶段的数据复用：

约定：V2 的 `scores` 和 `probs` **上三角（j > i）都不写，保持未初始化**。下游 kernel 只读 `j <= i` 的部分，或者在读入时显式置 0。

1. **scores kernel**：`grid = (ceil(N/32), ceil(N/32), B*H)`，`block = (32, 8)`，tile 大小 32×32。线程映射写死，不能反：
   - `threadIdx.x`（0..31）对应 tile 内的列 `local_j`（key）
   - `threadIdx.y`（0..7）负责 4 行：`local_i = threadIdx.y + r * 8`，`r = 0..3`（query）

   把 `Q[32][64]` 和 `K[32][64+1]` 载入 shared memory（K 多出的 1 列用来避免 bank conflict），在 shared memory 里算点积。只有在这个映射下 padding 才起作用：一个 warp 读同一个 `Q[local_i][d]` 是广播，读 `K[local_j][d]` 的跨度是 65 个 float，正好落在 32 个不同的 bank 上；写 `scores[i][j]` 也是合并访存。如果把 x、y 写反，就会出现 32 路 bank conflict 和非合并写。**完全位于对角线上方的 tile（`key_tile_start > query_tile_end`）直接 return**，既不读 Q、K，也不写 scores。
2. **softmax kernel**：`grid = (ceil(N/8), B*H)`，`block = 256`，即 8 个 warp，每个 warp 负责一行。用 `__shfl_xor_sync` 做 warp 内的 max 和 sum 归约，每个 lane 以跨度 32 遍历本行的 `0..i`。本 kernel 只读写 `j = 0..i`，`probs` 的上三角保持未初始化，由下游的 output kernel 负责屏蔽。
3. **output kernel**：`grid = (ceil(N/32), B*H)`，`block = (32, 8)`。每个线程算 4 行（`threadIdx.y + r * 8`）× 2 个维度（`d = threadIdx.x` 和 `d + 32`），这样读 `V[k][d]` 和写 `O[i][d]` 都是合并访存。K 方向按 32 一块循环，只循环到 `key_tile_start <= query_tile_end` 为止。每一块把 `probs[32][32]` 和 `V[32][64]` 载入 shared memory 后累加。**载入 probs 时必须做因果和越界清零**，否则对角线上的 tile 会把上三角里的未初始化数据（可能是 NaN）乘进结果：
   ```cpp
   float prob_value = 0.0f;
   if (global_i < N && global_j < N && global_j <= global_i) {
       prob_value = probs[probs_offset];
   }
   probs_tile[r][c] = prob_value;
   ```
   注意这里要用"选择"而不是"乘以 0"，因为 `NaN * 0` 仍然是 NaN。

**Tail 处理**：N 不是 32 的倍数时，越界的 Q、K、V 在载入 shared memory 时填 0，越界的分数和输出不写回。

### 4.3 V3：fused，online softmax（核心）

模板参数：`template <typename scalar_t, int BLOCK_Q, int BLOCK_K, bool U_IN_REGISTERS, int KEY_PAD, bool FAST_PATH, bool REVERSE_SCHEDULE>`。主实验是 6 种 tile × 2 种 U 存储 = 12 个实例（后三个参数取默认值 1、true、true）；另外在 `(32, 32, shared)` 上实例化 3 个消融变体（见第 3 节）。每种 dtype 15 个，一共 30 个。

**Grid 和 block**

- `grid = (ceil(N / BLOCK_Q), B * H)`，`blockIdx.x` 决定本 block 负责的 query tile（映射方式见下面的"逆序调度"），`blockIdx.y` 决定是哪个 head。
- 每个 block 128 个线程，即 4 个 warp。
- warp w 依次负责本 tile 内的第 `w, w+4, w+8, ...` 行，所以每个 warp 负责 `BLOCK_Q / 4` 行。同一时刻一个 warp 的 32 个 lane 处理同一行，所以"跳过这一行"的分支对整个 warp 是一致的，不会造成 warp 内分叉。
- 算分数时，只有 `lane < BLOCK_K` 的 lane 计算点积；`lane >= BLOCK_K` 的 lane 显式设 `score = -INFINITY`、`prob = 0.0f`。**进入 online softmax 更新后，32 个 lane 必须全部参与满掩码（`0xffffffff`）的 32-lane `warp_max` 和 `warp_sum`**，不能只对 16 个 lane 做 shuffle。原因是 `BLOCK_K = 16` 时，lane 16–31 在累加输出阶段要负责第 16–31 维和第 48–63 维，它们必须拿到与 lane 0–15 完全相同的 `new_max`、`rescale_factor` 和 `new_sum`。
- 累加输出时 lane j 负责输出的第 j 维和第 j+32 维。

**逆序调度（处理因果注意力的负载不均）**

因果注意力下，第 0 个 query tile 只需要循环 1 个 K tile，最后一个 query tile 要循环大约 N / BLOCK_K 个。GPU 通常按 blockIdx 从小到大派发 block（硬件不保证这个顺序，但实际基本如此）。如果按升序派发，最重的 block 最后才开始跑，SM 会在尾部空等。逆序派发让重的 block 先占满 SM，轻的 block 最后填补空隙：

```cpp
int query_tile_index = REVERSE_SCHEDULE ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
int query_tile_start = query_tile_index * BLOCK_Q;
```

改动只有一行，作为消融实验在报告里给出升序和逆序的延迟对比。

**存储布局**

`running_max` 和 `running_sum` **在两种模式下都放在寄存器里**：每个 lane 持有 `float running_max[BLOCK_Q/4]` 和 `float running_sum[BLOCK_Q/4]`，同一个 warp 内各 lane 的值相同。原因有两个：一是如果放在 shared memory 里，同一个 warp 的 32 个 lane 会同时写同一个地址，必须加 `lane == 0` 判断和额外同步；二是这样 `u_storage` 消融实验就只改变 U（`output_accumulator`）一个变量，对比更干净。

Shared memory（统一用 FP32）：

| 名称 | 形状 | 说明 |
|---|---|---|
| `query_tile` | `[BLOCK_Q][64]` | 整个 kernel 期间只载入一次 |
| `key_tile` | `[BLOCK_K][64 + KEY_PAD]` | `KEY_PAD` 默认是 1，用来消除 bank conflict；做消融实验时设成 0 |
| `value_tile` | `[BLOCK_K][64]` | |
| `prob_buffer` | `[4][BLOCK_K]` | 每个 warp 一行，存当前行的 p |
| `output_accumulator` | `[BLOCK_Q][64]` | 只在 `U_IN_REGISTERS = false` 时真正占用空间 |

`U_IN_REGISTERS = true` 时，U 改为每个 lane 持有 `float output_accumulator[BLOCK_Q/4][2]`。寄存器数组的下标必须是编译期常量，循环用 `#pragma unroll`，否则这些数组会被放进 local memory。

为了确保 register 模式下 shared memory 里的 U 不占空间，不要先声明 `[BLOCK_Q][64]` 再依赖 `if constexpr` 让编译器去掉它，而是在编译期直接把尺寸缩到 1：

```cpp
constexpr int SHARED_OUTPUT_ROWS = U_IN_REGISTERS ? 1 : BLOCK_Q;
constexpr int SHARED_OUTPUT_DIMS = U_IN_REGISTERS ? 1 : 64;
__shared__ float output_accumulator[SHARED_OUTPUT_ROWS][SHARED_OUTPUT_DIMS];
```

**Shared memory 用量和 carveout**

`BLOCK_Q = BLOCK_K = 32`、`KEY_PAD = 1` 时：

| 模式 | 每个 block 的静态 shared memory |
|---|---|
| shared（U 在 shared memory） | 33,408 B（32.625 KB） |
| register（U 在寄存器） | 25,220 B（约 24.6 KB，包含尺寸缩到 [1][1] 后剩下的 4 字节） |

两种模式都小于单个 block 48 KB 的静态上限，不需要申请动态 shared memory。

在 kernel 第一次 launch 之前，对每个实例调用一次：

```cpp
cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
```

请求把 L4（sm_89）每个 SM 的 L1/shared 划分到最大的 100 KB。这只是一个提示，驱动可以不采纳。计算每个 SM 能驻留几个 block 时，要算上 **sm_8x 每个 block 额外保留的 1 KB 系统 shared memory**。下表是只考虑 shared memory 限制时的结果（每个 block 4 个 warp，每个 SM 最多 48 个 warp）：

| 模式 | 每个 SM 64 KB | 每个 SM 100 KB |
|---|---|---|
| shared | 1 个 block（理论 occupancy 8.3%） | 2 个 block（16.7%） |
| register | 2 个 block（16.7%） | 3 个 block（25%） |

寄存器用量也可能进一步限制驻留数。以 ncu 报告里 Launch Statistics 和 Occupancy 两节的 "Shared Memory Configuration Size"、"Block Limit Shared Mem"、"Block Limit Registers" 为准，并把它们写进报告。

**算法流程**

```
query_tile_index = REVERSE_SCHEDULE ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x
query_tile_start = query_tile_index * BLOCK_Q
query_tile_end   = min(query_tile_start + BLOCK_Q, N) - 1

// 载入 Q tile，初始化状态
128 个线程合并读取 Q[query_tile_start .. +BLOCK_Q) 写入 query_tile（越界行填 0，FP16 在这里转成 FP32）
running_max = -inf, running_sum = 0, output_accumulator = 0
__syncthreads()

// 沿 key 方向循环，只到对角线为止
last_key_tile = query_tile_end / BLOCK_K
for key_tile_index = 0 .. last_key_tile:
    key_tile_start = key_tile_index * BLOCK_K

    // 载入 K、V tile
    128 个线程合并读取 K、V 写入 key_tile、value_tile（越界行填 0）
    __syncthreads()

    // 每个 warp 处理自己负责的行
    for 本 warp 负责的每一行 local_row:
        i = query_tile_start + local_row
        if i >= N: continue                       // tail 行：跳过计算，但后面的 __syncthreads 必须照常执行
        if key_tile_start > i: continue           // 这一块对本行完全不可见，状态保持不变

        // 分数（lane >= BLOCK_K 的 lane 固定为 -inf）
        j = key_tile_start + lane
        if lane < BLOCK_K and j <= i and j < N:
            score = dot(query_tile[local_row], key_tile[lane]) * scale
        else:
            score = -inf

        // online softmax 更新（32 个 lane 全部参与满掩码归约）
        tile_max = warp_max(score)
        new_max  = max(old_max, tile_max)
        if old_max == -inf: rescale_factor = 0     // 显式处理，避免 exp(-inf - (-inf)) = NaN
        else:               rescale_factor = exp(old_max - new_max)
        if score == -inf:   prob = 0
        else:               prob = exp(score - new_max)
        new_sum = rescale_factor * old_sum + warp_sum(prob)

        // 写 p，然后累加 U
        prob_buffer[warp][lane] = prob（只有 lane < BLOCK_K 时写）
        __syncwarp()
        for d in (lane, lane + 32):
            weighted_value = 0
            for k in 0 .. BLOCK_K-1:
                weighted_value += prob_buffer[warp][k] * value_tile[k][d]
            output_accumulator[local_row][d] = rescale_factor * output_accumulator[local_row][d] + weighted_value
        running_max = new_max, running_sum = new_sum
        __syncwarp()                               // 下一行要覆盖 prob_buffer

    __syncthreads()                                // 所有线程都必须到达，然后才能覆盖 K/V tile

// 归一化并写回
对每个有效行 i：O[i][d] = output_accumulator[local_row][d] / running_sum，转成 scalar_t 后写回全局内存
```

**必须满足的不变量**

- 所有 `__syncthreads()` 都不能放在依赖线程号或行号的分支里面。
- 每个有效行至少能看到 key 0，所以最后的 `running_sum > 0`，不会出现除以 0。
- 完全位于对角线以下的 tile 不需要 mask，由 `FAST_PATH` 开关控制的"整块可见"快速路径处理。条件是 `key_tile_start + BLOCK_K - 1 <= query_tile_start`。这时对任意有效行 i（`query_tile_start <= i < N`）和任意 `lane < BLOCK_K`，都有 `j <= key_tile_start + BLOCK_K - 1 <= query_tile_start <= i < N`，所以 `j <= i` 和 `j < N` 都自动成立，快速路径里两个判断都可以省掉。`BLOCK_K = 32` 时快速路径完全没有分支；`BLOCK_K = 16` 时仍然需要 `lane < BLOCK_K` 这一个判断。`fast_path=False` 作为消融对照。

### 4.4 FP16

- 三个版本都支持 FP16 输入输出。
- 载入时用 `__half2float` 转成 FP32，所有计算和 S/P 表都用 FP32，写回时用 `__float2half_rn`。
- 不使用 tensor core（WMMA/MMA）。这一点在报告里明确说明，用来解释 V3 和 SDPA FLASH 之间的速度差距。

---

## 5. 正确性测试 `tests/test_correctness.py`

参考答案：用 float64 的 PyTorch 显式实现（`matmul → 加 mask → softmax → matmul`），FP16 输入要先转成 float64 再算。

| 编号 | 测试内容 | 通过标准 |
|---|---|---|
| T1 | proposal 第 11 页的手算例子：N=4、Q=K=0，V 的前两维是 (1,0)、(0,1)、(1,1)、(2,0)，其余 62 维填 0 | 前两维输出等于 (1,0)、(½,½)、(⅔,⅔)、(1,½) |
| T2 | 随机形状：B∈{1,2}，H∈{1,8}，N∈{1,2,15,16,17,31,32,33,63,64,65,127,128,129,1000,1024}，输入为 `randn` | FP32：最大绝对误差 ≤ 1e-4；FP16：≤ 1e-2 |
| T3 | V3 的全部 6 种 tile × 2 种 U 存储，以及 3 个消融变体（`key_pad=0`、`fast_path=False`、`reverse_schedule=False`），在 N∈{1,17,33,129,1000} 上运行；另外检查在非默认 tile 上传入消融参数会抛出 `ValueError` | 同 T2 |
| T4 | 因果性：随机选一个位置 t，修改 Q、K、V 在 t 处的值 | 第 `0..t-1` 行输出**逐位相同**（`torch.equal`） |
| T5 | 极端分数：Q 乘以 100；以及所有分数相等的情况 | 没有 NaN 或 Inf，误差满足 T2 的标准 |
| T6 | 与 `F.scaled_dot_product_attention(is_causal=True)` 对比 | 满足 T2 的标准 |
| T7 | CPU C++ 实现与 float64 参考实现对比 | ≤ 1e-6（FP32） |
| T8 | 非法输入：非 contiguous、D≠64、dtype 不支持、形状不一致 | 抛出 `ValueError` |

运行方式：`pytest -q tests/`。全部通过之后才开始 benchmark。

---

## 6. Benchmark

### 6.1 计时方法（所有脚本统一）

- warmup 和计时次数按 N 分档（N 很大时单次 SIMT kernel 可能要 0.5–1 秒，固定 250 次会让一个配置跑好几分钟，Spot 实例容易被回收）：

  | N | warmup | 计时次数 |
  |---|---|---|
  | ≤ 2048 | 50 | 200 |
  | 4096 | 20 | 50 |
  | ≥ 8192 | 5 | 20 |

- 计时：**预先创建 `iters` 对独立的** `torch.cuda.Event(enable_timing=True)`。循环中每次迭代先做 L2 冲刷，再对本次的那一对 event 分别在 kernel 前后 `record()`。循环中不做同步，循环结束后统一 `torch.cuda.synchronize()`，再逐对读取 `elapsed_time`。不要反复复用同一对 event，否则前面的时间戳会被覆盖。
- 报告中位数、p10、p90。
- L2 冲刷：L4 的 L2 是 48 MB，小 N 时数据全在 L2 里，结果会偏乐观。每次计时前往一个 128 MB 的 buffer 写一次（这次写在 event 区间之外，不计入时间）。冲刷和不冲刷的结果都记下来，报告里以冲刷后的为准。
- 峰值显存：**单独测一次，不和计时循环或 L2 冲刷 buffer 混在一起**。顺序是：显存里只保留 Q、K、V（L2 冲刷 buffer 先删掉）→ `torch.cuda.empty_cache()` → `torch.cuda.reset_peak_memory_stats()` → 记录 `base = torch.cuda.memory_allocated()` → 执行 1 次前向 → 读取 `torch.cuda.max_memory_allocated() - base` → `del output`。这个差值就是"额外显存"，包括输出 O 和所有中间表。
- 吞吐：`row_throughput = B * H * N / latency_seconds`（rows/s）；另外按因果 FLOPs `4 * B * H * D * N * (N + 1) / 2` 算出 GFLOP/s。
- 每次运行都写入 `results/*.csv`，列为：`version, dtype, B, H, N, block_q, block_k, u_storage, median_ms, p10_ms, p90_ms, extra_mib, rows_per_s, gflops, status`（status 为 ok 或 oom）。

### 6.2 `bench_cpu.py`

单线程 C++ 实现，B=1、H=8，N∈{128, 256, 512, 1024}，FP32。同样的形状也跑一遍 V1、V2、V3，用来计算 GPU 相对 CPU 的加速比。

### 6.3 `bench_kernels.py`

- 形状：`(B=1, H=8)` 和 `(B=4, H=16)`；N∈{256, 512, 1024, 2048, 4096, 8192, 16384}。
- 对比对象：
  - V1、V2、V3（默认配置 32×32，shared 模式）
  - PyTorch 显式实现（`matmul + masked_fill + softmax + matmul`）
  - SDPA，用 `torch.nn.attention.sdpa_kernel` 分别强制 `MATH`、`EFFICIENT_ATTENTION`、`FLASH_ATTENTION` 三个后端（FLASH 只支持 FP16，FP32 那一行标为 n/a）
- FP32 和 FP16 都要跑。
- 遇到 OOM 时用 `try/except torch.cuda.OutOfMemoryError` 捕获，记为 `status=oom`。在 except 分支里把本配置的输出和中间张量设为 `None` 或 `del` 掉，并删除异常对象本身（异常对象会通过 traceback 继续持有那些张量），然后调用 `gc.collect()`、`torch.cuda.empty_cache()`、`torch.cuda.reset_peak_memory_stats()`，再进入下一个配置。这样上一次 OOM 的残留不会影响后面配置的显存和计时。第一次 OOM 后会彻底清理再重试一次，两次都失败才记为 oom，并在 CSV 里记下 `free_mib_before`（开始前 cudaMemGetInfo 的空闲显存）和 `oom_stage`（在测显存还是计时阶段放不下）。不再因为更小的 N 已经 OOM 就直接跳过更大的 N。`profile/run_memory_probe.sh` 会对每个配置单独开一个进程只跑 1 次前向，用来核实 OOM 是否真实。目标是展示 V1、V2 和显式实现在大 N 下 OOM，而 V3 仍然能运行。

### 6.4 `bench_tiles.py`

固定 `B=4, H=16, N=4096`，FP32 和 FP16 各跑一次，扫描 `block_q ∈ {8,16,32} × block_k ∈ {16,32} × u_storage ∈ {shared, register}`，一共 12 组。另外在默认配置 `(32, 32, shared)` 上跑三组消融，每组只改一个开关：`key_pad` 0 和 1、`fast_path` 关和开、`reverse_schedule` 关和开。

### 6.5 理论显存对照表（报告里用）

两张 FP32 的 N×N 表的大小 = `2 × B × H × N² × 4` 字节。把实测的 `extra_mib` 和这个理论值放在同一张图上。

---

## 7. Profiling

### 7.1 Nsight Systems `profile/run_nsys.sh`

```bash
nsys profile -o results/nsys_kernels --trace=cuda,nvtx python bench/bench_kernels.py --quick
nsys profile -o results/nsys_pythia  --trace=cuda,nvtx python bench/bench_pythia.py --quick
```

- 在 Python 侧用 `torch.cuda.nvtx.range_push/pop` 标出 v1、v2、v3 以及 Pythia 每一层的 attention。
- 需要看的内容：V1、V2 每次调用 launch 3 个 kernel，V3 只 launch 1 个；launch 间隔；有没有多余的同步；Pythia prefill 中 attention 占总时间的比例。

### 7.2 Nsight Compute `profile/run_ncu.sh`

对 `B=4, H=16, N=4096` 的 V1、V2、V3、V3 的 12 种配置以及 3 个消融变体，各采集一次。

`ncu --set full` 会把每个被捕获的 kernel 重放几十遍来采集全部计数器。如果脚本内部还在做 warmup 和 200 次计时，ncu 会运行好几个小时。所以 `bench_kernels.py` 要提供 `--profile` 模式：不做 warmup、只运行 1 次、不做 L2 冲刷。这样 V1、V2 每次运行只发射 3 个 kernel，V3 只发射 1 个。保险起见，ncu 命令里再加上 `--launch-count` 限制：

```bash
# V1 / V2：3 个 kernel
ncu --set full -k regex:attention --launch-count 3 -o results/ncu/ncu_<name>_<dtype> python bench/bench_kernels.py --single <name> --profile --dtype <dtype>
# V3：1 个 kernel
ncu --set full -k regex:attention --launch-count 1 -o results/ncu/ncu_<name>_<dtype> python bench/bench_kernels.py --single <name> --profile --dtype <dtype>
```

kernel 函数名统一以 `attention_` 开头，这样上面的 `-k regex:attention` 才能匹配到。

报告里要用到的指标：

| 关注点 | 指标 |
|---|---|
| 时长 | `gpu__time_duration.sum` |
| 显存流量 | `dram__bytes_read.sum`、`dram__bytes_write.sum` |
| L2 | `lts__t_bytes.sum` |
| Occupancy | `sm__warps_active.avg.pct_of_peak_sustained_active`，以及理论 occupancy |
| 寄存器/spill | `launch__registers_per_thread`，再结合 `-Xptxas -v` 的 spill 字节数 |
| Shared memory bank conflict | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`，配合 `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`（实际 wavefront 数，和理想值对比），用于 `KEY_PAD` 0 和 1 的对比 |
| Occupancy 上限来源 | Occupancy 一节的 Block Limit Shared Mem / Block Limit Registers，以及 Launch Statistics 一节的 Shared Memory Configuration Size（用来确认 carveout 请求有没有生效） |
| Stall 原因 | Warp State Statistics 一节 |

实际直接运行 `bash profile/run_ncu.sh` 即可（默认 FP32 和 FP16 都采集，`DTYPES=fp32` 只采集一种）。把 `results/ncu/*.ncu-rep`（或 `results/ncu_reports.tar.gz`）拷回本机，用 Nsight Compute GUI 打开分析、截图放进报告。

---

## 8. Pythia 集成 `pythia/pythia_integration.py`

**模型**：`EleutherAI/pythia-70m`（8 头）和 `EleutherAI/pythia-410m`（16 头）。两者 head_dim 都是 64，最大上下文 2048。

**接入方式**：使用 transformers 的 `AttentionInterface` 注册自定义 attention 函数，加载模型时指定 `attn_implementation="custom_causal_v3"`（同样注册 v1、v2）。函数签名以锁定版本的 transformers 源码为准，大致是：

```python
def custom_causal_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    # query/key/value: [B, H, N, 64]，已经应用过 rotary embedding
    # 检查：scaling == 0.125，dropout == 0，attention_mask 只表示因果关系、没有 padding（见下文）

    # 输入转成连续内存（这一步计入 wrapper 开销）
    if not query.is_contiguous():
        query = query.contiguous()
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()

    # 调用 causal_attention(...)，结果 transpose 成 [B, N, H, 64] 后 contiguous
    return attention_output, None
```

**输入要先转成连续内存**：第 3 节规定非 contiguous 输入会直接 `raise ValueError`。但在 `GPTNeoXAttention` 里，QKV 经过切分和 `transpose` 之后，value（有时 query、key 也是）通常是非连续的视图。所以 wrapper 入口要先调用 `.contiguous()`，这一步的耗时计入 `bench_pythia.py` 的"wrapper 开销"。报告里可以讨论这部分 layout 转换开销占多少。

**`attention_mask` 的检查不要写成 `assert attention_mask is None`**。不同版本的 transformers 在没有 padding 的 prefill 中，可能传 `None`，也可能传一个 4D 的因果 mask `[B, 1, N, N]`。浮点 mask 中可见位置为 0、屏蔽位置为很大的负数；布尔 mask 中 True 表示可见。正确的检查逻辑：

- `attention_mask is None`：直接通过；
- 否则先确认它是 4D，最后两维是 `[N, N]`，然后：
  - 下三角（含对角线）全部可见：浮点 mask 全为 0，布尔 mask 全为 True。这说明没有 padding；
  - 上三角全部被屏蔽：浮点 mask 都 ≤ 一个很大的负数阈值（例如 `-1e4`），布尔 mask 全为 False。这说明它确实是标准因果 mask，和 kernel 的语义一致。
- 两条都满足才调用自定义 kernel，否则 `raise ValueError`。这个检查只在验证脚本里做全量检查；在计时脚本里只检查一次（第一层），避免把它算进每层的开销。

开始之前先读一遍锁定版本里 `GPTNeoXAttention.forward` 的源码，确认三点：传进来的张量布局、`attention_mask` 的形式、返回值需要的形状。

**限制**：batch 内所有序列等长，不带 padding。

**验证项**：

1. 层输出：用 forward hook 记录每一层 attention 模块的输出，与参考实现 `attn_implementation="reference_fp32"` 对比，报告每一层的最大绝对误差。参考实现的公式和 transformers 的 eager 一样，但 Q、K、V 先升到 FP32 再算：transformers 4.51.3 的 eager 在 FP16 下直接用 FP16 做 QKᵀ，Pythia 的部分层分数会溢出成 inf，softmax 后变成 NaN（之前 FP16 的 eager perplexity 是 NaN 就是这个原因）。eager 的 perplexity 仍然记录为 `perplexity_eager_transformers`，只作说明，不作为参考；参考结果里出现 NaN/Inf 时脚本直接报错退出。
2. Logits：最大绝对误差；每个位置 top-1 token 的一致率（目标为 100%，FP16 下允许个别位置因为 logit 接近而不一致，需要说明）。
3. Perplexity：用一段固定的文本（直接写在脚本里，约 2000 个 token）计算 perplexity，与参考实现的差值应 < 0.1%。
4. FP32 和 FP16 都要做。

**`bench_pythia.py` 计时**：B∈{1,4}，N∈{128,512,1024,2048}，比较 eager、sdpa 和 custom v1/v2/v3。用**两种分开的跑法**：

1. **整体 prefill 时间**：关闭所有逐层打点，干净地运行 `model(input_ids)`，只用外层的一对 CUDA event 测端到端延迟。warmup 和计时次数按 6.1 节的规则。
2. **纯 kernel 时间和 wrapper 开销**：打开逐层打点。在注册的函数里使用一组**预先分配好**的 event，分别在 wrapper 入口、kernel 前、kernel 后、wrapper 出口异步 `record()`（每层 4 个，Pythia-410M 有 24 层，一次前向一共 96 个）。**层内绝不调用 `torch.cuda.synchronize()`**，否则会打断 CPU 和 GPU 之间的流水线，测出来的时间会严重失真。等整个 `model(input_ids)` 返回后统一同步一次，再把所有层的 `kernel 前→kernel 后` 累加为纯 kernel 时间，把 `入口→kernel 前` 和 `kernel 后→出口` 累加为 wrapper 开销（包括 contiguous、transpose、参数检查）。

同时按 6.1 节的方法，单独测一次整体 prefill 的峰值显存。

---

## 9. 最终交付清单

- [x] `csrc/` 下的 4 个实现 + binding，`python -c "import causal_attention"` 能完成编译
- [x] `pytest -q tests/` 全部通过，输出保存到 `results/pytest.log`
- [x] `results/` 中有：`cpu.csv`、`kernels.csv`、`tiles.csv`、`pythia_accuracy.csv`、`pythia_latency.csv`、`ptxas_v3.log`，以及 nsys 和 ncu 报告（或其摘要截图）
- [x] `scripts/make_figures.py` 生成以下图表：
  1. 额外显存 vs N（对数坐标，包含实测值和理论值，标出 OOM 点）
  2. 延迟 vs N（FP32、FP16 各一张）
  3. tile 扫描热力图（延迟、寄存器数、occupancy）
  4. 三组 V3 消融：`key_pad`（bank conflict 数量、wavefront 数和延迟）、`fast_path`（延迟）、`reverse_schedule`（延迟）
  5. Pythia prefill 时间拆分（堆叠柱状图）
- [ ] 报告：动机、算法、并行化设计、正确性、性能和显存结果、profiling 分析、局限性（未使用 tensor core、只支持 D=64、只做前向）
- [x] Git 历史至少 5 次有意义的 commit，大致对应：CPU 参考和测试 → V1 → V2 → V3 → FP16 + 调参 + profiling → Pythia + 报告

## 10. 预期结论（写报告时用实测数据验证或推翻）

- V3 的额外显存只有 O 本身，与 N 成线性关系；V1、V2 和显式实现的额外显存与 N² 成正比，在大 N 时会 OOM。
- V2 相比 V1 的提升来自 Q/K 和 P/V 的复用，以及跳过对角线上方的 tile；V3 相比 V2 的提升来自去掉 N×N 表的读写和两次 launch。
- V3 在 FP16 下仍然会明显慢于 SDPA 的 FLASH 后端，因为 V3 没有使用 tensor core，这一点要在报告中如实说明。

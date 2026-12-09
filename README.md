# Memory-Efficient Causal Attention in CUDA

**Yibo Sun · Columbia University · EECS E4750 (Heterogeneous Computing) · Fall 2026**

I implemented three CUDA versions of causal self-attention and benchmarked them on an NVIDIA L4. The fused kernel processes keys and values in tiles and uses online softmax to avoid writing the full attention score and probability matrices to device memory.

At batch size 4, 16 heads, and 4,096 tokens per sequence in FP32, fusion cut peak extra GPU memory by **99.2% (8,256 MiB to 64 MiB)** and sped up the forward pass by **4.18× (281.67 ms to 67.37 ms)** versus the naive CUDA baseline. The fused kernel ran at **16,384 tokens** with the same batch size and head count. Both unfused kernels ran out of memory at 8,192 tokens. [Benchmark results](results/kernels.csv) · [Isolated memory measurements](results/memory_probe.csv)

## Kernel design

| Version | Implementation | CUDA launches | Extra global memory |
| --- | --- | ---: | --- |
| V1 · Naive | Computes scores, applies masked softmax, and multiplies by the values. | 3 | FP32 scores and probabilities plus the output, quadratic in sequence length |
| V2 · Tiled | Reuses data in shared memory for both matrix multiplications and skips tiles that only contain future keys. | 3 | Same allocations as V1 |
| V3 · Fused | Keeps a running maximum, softmax denominator, and weighted output for each query row while streaming over visible key and value tiles. | 1 | Output only, linear in sequence length |

The kernels accept contiguous `[batch, heads, sequence, 64]` CUDA tensors in FP32 or FP16, with FP32 accumulation. PyCUDA compiles the kernels and passes PyTorch tensor pointers directly in the shared primary CUDA context. The API covers full-sequence causal forward attention with unpadded inputs. [CUDA implementation](causal_attention.py)

V3 follows FlashAttention's tiling and online softmax approach. This implementation uses SIMT arithmetic and performs quadratic work in sequence length. [FlashAttention paper](https://arxiv.org/abs/2205.14135)

## Benchmarks on one NVIDIA L4

FP32 with batch size 4, 16 heads, 4,096 tokens per sequence, and head dimension 64. Latency is the median CUDA-event time with the L2 flush outside the timed interval. Peak extra memory is measured separately above the already allocated Q, K, and V tensors and includes the output.

| Implementation | Median latency | Peak extra GPU memory |
| --- | ---: | ---: |
| V1 · Naive CUDA | 281.67 ms | 8,256 MiB |
| V2 · Tiled CUDA | 83.92 ms | 8,256 MiB |
| **V3 · Fused CUDA** | **67.37 ms** | **64 MiB** |
| PyTorch SDPA · Efficient backend | 21.88 ms | 64 MiB |

At the same shape in FP16, V3 took **63.51 ms** and PyTorch SDPA's FlashAttention backend took **2.85 ms**. I also profiled 12 tile and accumulator placement configurations, plus ablations for shared-memory padding, the fast path for fully visible tiles, and block scheduling. [Kernel benchmarks](results/kernels.csv) · [Tile and ablation results](results/tiles.csv) · [Nsight Compute reports](results/ncu/) · [Nsight Systems kernel trace](results/nsys_kernels.nsys-rep)

## Correctness and Pythia integration

- **624 tests passed on the L4.** The suite compares the CUDA kernels against a float64 PyTorch reference and also tests causality, tile boundaries, large scores, and agreement with PyTorch SDPA. [Test suite](tests/test_correctness.py) · [Saved test log](results/pytest.log)
- I registered the kernels through Hugging Face Transformers' `AttentionInterface` and ran prefill experiments on **Pythia-70M and Pythia-410M**. On the fixed evaluation text, V3 matched the FP32 reference's top-1 token at every position in FP32. In FP16, top-1 agreement was 94.75% and 99.30%, respectively, and relative perplexity differed by less than 0.1% for both models. [Integration code](pythia/pythia_integration.py) · [Accuracy results](results/pythia_accuracy.csv) · [Prefill latency](results/pythia_latency.csv)

## Run locally on a CUDA machine

The benchmark environment used an NVIDIA L4 (`sm_89`), CUDA 12.6, Python 3.10, and CUDA-enabled PyTorch 2.8. Install PyTorch before installing the repository requirements, and make sure `nvcc` is on your `PATH`. Run the commands below from the repository root.

~~~bash
python -m pip install -r requirements.txt
python -m pytest -q tests/
python bench/bench_kernels.py --single v3 --dtype fp32 --batch 4 --heads 16 --length 4096
~~~

Example API call using FP16 tensors on `cuda:0` and the default CUDA stream.

~~~python
import torch
from causal_attention import CausalAttention

attention = CausalAttention()
shape = (1, 8, 1024, 64)
q, k, v = (torch.randn(shape, device="cuda:0", dtype=torch.float16) for _ in range(3))
output = attention.v3(q, k, v)
~~~

For a full benchmark run, use the commands below from a fresh checkout. Pythia needs access to the model weights on Hugging Face. The memory probe writes to `results/`.

~~~bash
python bench/bench_cpu.py --output build/repro/cpu.csv
python bench/bench_kernels.py --output build/repro/kernels.csv
python bench/bench_tiles.py --output build/repro/tiles.csv
bash profile/run_memory_probe.sh
python pythia/pythia_integration.py --output build/repro/pythia_accuracy.csv
python bench/bench_pythia.py --output build/repro/pythia_latency.csv
~~~

To reproduce the profiler captures, install Nsight Systems and Nsight Compute, then run `bash profile/run_nsys.sh` and `bash profile/run_ncu.sh`. Nsight Compute requires access to the GPU performance counters. The scripts write reports to `results/`. [Profiling scripts](profile/)

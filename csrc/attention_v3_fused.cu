// V3：融合 kernel + online softmax，不分配任何 N×N 中间表，额外显存只有输出 O
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "attention_common.cuh"

using namespace causal_attention;

constexpr int V3_THREADS = 128;
constexpr int V3_WARPS = 4;

template <typename scalar_t, int BLOCK_Q, int BLOCK_K, bool U_IN_REGISTERS, int KEY_PAD, bool FAST_PATH, bool REVERSE_SCHEDULE>
__global__ void __launch_bounds__(V3_THREADS) attention_v3_fused_kernel(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ key,
    const scalar_t* __restrict__ value,
    scalar_t* __restrict__ output,
    int sequence_length,
    float scale) {
    static_assert(BLOCK_Q % V3_WARPS == 0, "BLOCK_Q must be a multiple of 4");
    static_assert(BLOCK_K == 16 || BLOCK_K == 32, "BLOCK_K must be 16 or 32");
    constexpr int ROWS_PER_WARP = BLOCK_Q / V3_WARPS;

    // shared memory 统一用 FP32；register 模式下 U 的 shared 数组在编译期缩到 [1][1]
    constexpr int SHARED_OUTPUT_ROWS = U_IN_REGISTERS ? 1 : BLOCK_Q;
    constexpr int SHARED_OUTPUT_DIMS = U_IN_REGISTERS ? 1 : HEAD_DIM;
    __shared__ float query_tile[BLOCK_Q][HEAD_DIM];
    __shared__ float key_tile[BLOCK_K][HEAD_DIM + KEY_PAD];
    __shared__ float value_tile[BLOCK_K][HEAD_DIM];
    __shared__ float prob_buffer[V3_WARPS][BLOCK_K];
    __shared__ float output_accumulator_shared[SHARED_OUTPUT_ROWS][SHARED_OUTPUT_DIMS];

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int head = blockIdx.y;
    int64_t head_offset = static_cast<int64_t>(head) * sequence_length * HEAD_DIM;

    // 逆序调度：让最重的 query tile 最先被派发
    int query_tile_index = REVERSE_SCHEDULE ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    int query_tile_start = query_tile_index * BLOCK_Q;
    int query_tile_end = min(query_tile_start + BLOCK_Q, sequence_length) - 1;

    // running_max、running_sum 在两种模式下都放在寄存器里，同一个 warp 内各 lane 的值相同
    float running_max[ROWS_PER_WARP];
    float running_sum[ROWS_PER_WARP];
    float output_accumulator_register[ROWS_PER_WARP][2];
#pragma unroll
    for (int row_step = 0; row_step < ROWS_PER_WARP; ++row_step) {
        running_max[row_step] = -INFINITY;
        running_sum[row_step] = 0.0f;
        output_accumulator_register[row_step][0] = 0.0f;
        output_accumulator_register[row_step][1] = 0.0f;
    }

    // 载入 Q tile（整个 kernel 只载入一次，越界行填 0，FP16 在这里转成 FP32）；shared 模式下顺便把 U 清零
    for (int element = threadIdx.x; element < BLOCK_Q * HEAD_DIM; element += V3_THREADS) {
        int tile_row = element / HEAD_DIM;
        int tile_column = element % HEAD_DIM;
        int global_row = query_tile_start + tile_row;
        float query_element = 0.0f;
        if (global_row < sequence_length) {
            query_element = load_as_float(query[head_offset + static_cast<int64_t>(global_row) * HEAD_DIM + tile_column]);
        }
        query_tile[tile_row][tile_column] = query_element;
        if constexpr (!U_IN_REGISTERS) {
            output_accumulator_shared[tile_row][tile_column] = 0.0f;
        }
    }
    __syncthreads();

    // 沿 key 方向循环，只到对角线所在的 tile 为止
    int last_key_tile = query_tile_end / BLOCK_K;
    for (int key_tile_index = 0; key_tile_index <= last_key_tile; ++key_tile_index) {
        int key_tile_start = key_tile_index * BLOCK_K;

        // 合并读取 K、V tile，越界行填 0
        for (int element = threadIdx.x; element < BLOCK_K * HEAD_DIM; element += V3_THREADS) {
            int tile_row = element / HEAD_DIM;
            int tile_column = element % HEAD_DIM;
            int global_row = key_tile_start + tile_row;
            float key_element = 0.0f;
            float value_element = 0.0f;
            if (global_row < sequence_length) {
                int64_t global_offset = head_offset + static_cast<int64_t>(global_row) * HEAD_DIM + tile_column;
                key_element = load_as_float(key[global_offset]);
                value_element = load_as_float(value[global_offset]);
            }
            key_tile[tile_row][tile_column] = key_element;
            value_tile[tile_row][tile_column] = value_element;
        }
        __syncthreads();

        // 整块可见的快速路径条件：本 K tile 的最后一列不超过本 query tile 的第一行
        bool whole_tile_visible = FAST_PATH && (key_tile_start + BLOCK_K - 1 <= query_tile_start);

        // 每个 warp 处理自己负责的行：第 warp, warp+4, warp+8, ... 行，分支对整个 warp 一致
#pragma unroll
        for (int row_step = 0; row_step < ROWS_PER_WARP; ++row_step) {
            int local_row = warp + row_step * V3_WARPS;
            int query_index = query_tile_start + local_row;
            if (query_index >= sequence_length) {
                continue;
            }
            if (key_tile_start > query_index) {
                continue;
            }

            // 分数：lane >= BLOCK_K 的 lane 固定为 -inf
            int key_index = key_tile_start + lane;
            bool lane_is_visible;
            if (whole_tile_visible) {
                lane_is_visible = (BLOCK_K == 32) || (lane < BLOCK_K);
            } else {
                lane_is_visible = (lane < BLOCK_K) && (key_index <= query_index) && (key_index < sequence_length);
            }
            float score = -INFINITY;
            if (lane_is_visible) {
                float dot_product = 0.0f;
#pragma unroll 16
                for (int d = 0; d < HEAD_DIM; ++d) {
                    dot_product += query_tile[local_row][d] * key_tile[lane][d];
                }
                score = dot_product * scale;
            }

            // online softmax 更新：32 个 lane 全部参与满掩码归约
            float old_max = running_max[row_step];
            float old_sum = running_sum[row_step];
            float tile_max = warp_max(score);
            float new_max = fmaxf(old_max, tile_max);
            float rescale_factor;
            if (old_max == -INFINITY) {
                rescale_factor = 0.0f;
            } else {
                rescale_factor = expf(old_max - new_max);
            }
            float prob;
            if (score == -INFINITY) {
                prob = 0.0f;
            } else {
                prob = expf(score - new_max);
            }
            float tile_sum = warp_sum(prob);
            float new_sum = rescale_factor * old_sum + tile_sum;

            // 写 p 到本 warp 的缓冲行，然后累加 U：lane 负责第 lane 维和第 lane+32 维
            if (lane < BLOCK_K) {
                prob_buffer[warp][lane] = prob;
            }
            __syncwarp();
#pragma unroll
            for (int half_index = 0; half_index < 2; ++half_index) {
                int d = lane + half_index * 32;
                float weighted_value = 0.0f;
#pragma unroll
                for (int k = 0; k < BLOCK_K; ++k) {
                    weighted_value += prob_buffer[warp][k] * value_tile[k][d];
                }
                if constexpr (U_IN_REGISTERS) {
                    float previous = output_accumulator_register[row_step][half_index];
                    output_accumulator_register[row_step][half_index] = rescale_factor * previous + weighted_value;
                } else {
                    float previous = output_accumulator_shared[local_row][d];
                    output_accumulator_shared[local_row][d] = rescale_factor * previous + weighted_value;
                }
            }
            running_max[row_step] = new_max;
            running_sum[row_step] = new_sum;
            // 下一行要覆盖 prob_buffer
            __syncwarp();
        }

        // 所有线程都必须到达，然后才能覆盖 K/V tile
        __syncthreads();
    }

    // 归一化并写回：每个 warp 只读自己负责的行，不需要额外同步
#pragma unroll
    for (int row_step = 0; row_step < ROWS_PER_WARP; ++row_step) {
        int local_row = warp + row_step * V3_WARPS;
        int query_index = query_tile_start + local_row;
        if (query_index >= sequence_length) {
            continue;
        }
        int64_t output_offset = head_offset + static_cast<int64_t>(query_index) * HEAD_DIM;
        float denominator = running_sum[row_step];
#pragma unroll
        for (int half_index = 0; half_index < 2; ++half_index) {
            int d = lane + half_index * 32;
            float numerator;
            if constexpr (U_IN_REGISTERS) {
                numerator = output_accumulator_register[row_step][half_index];
            } else {
                numerator = output_accumulator_shared[local_row][d];
            }
            store_from_float(&output[output_offset + d], numerator / denominator);
        }
    }
}

// 每个模板实例第一次 launch 前设置一次 carveout，然后 launch
template <typename kernel_t, int BLOCK_Q, int BLOCK_K, bool U_IN_REGISTERS, int KEY_PAD, bool FAST_PATH, bool REVERSE_SCHEDULE>
void launch_attention_v3(
    const kernel_t* query_data,
    const kernel_t* key_data,
    const kernel_t* value_data,
    kernel_t* output_data,
    int sequence_length,
    int total_heads,
    cudaStream_t stream) {
    auto kernel = attention_v3_fused_kernel<kernel_t, BLOCK_Q, BLOCK_K, U_IN_REGISTERS, KEY_PAD, FAST_PATH, REVERSE_SCHEDULE>;

    // 请求把每个 SM 的 L1/shared 划分到最大值（只是提示，驱动可以不采纳）
    static bool carveout_requested = false;
    if (!carveout_requested) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        carveout_requested = true;
    }

    dim3 grid((sequence_length + BLOCK_Q - 1) / BLOCK_Q, total_heads);
    kernel<<<grid, V3_THREADS, 0, stream>>>(query_data, key_data, value_data, output_data, sequence_length, 0.125f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 用 if/else 分发到 12 个主实例和 3 个消融实例
template <typename kernel_t>
void dispatch_attention_v3(
    const kernel_t* query_data,
    const kernel_t* key_data,
    const kernel_t* value_data,
    kernel_t* output_data,
    int sequence_length,
    int total_heads,
    cudaStream_t stream,
    int block_q,
    int block_k,
    bool u_in_registers,
    int key_pad,
    bool fast_path,
    bool reverse_schedule) {
    bool is_default_ablation = (key_pad == 1) && fast_path && reverse_schedule;

    // 消融变体只在 (32, 32, shared) 上实例化，每个变体只改一个开关
    if (!is_default_ablation) {
        TORCH_CHECK(block_q == 32 && block_k == 32 && !u_in_registers,
                    "ablation switches are only instantiated for block_q=32, block_k=32, u_storage=shared");
        int changed_switches = (key_pad != 1 ? 1 : 0) + (!fast_path ? 1 : 0) + (!reverse_schedule ? 1 : 0);
        TORCH_CHECK(changed_switches == 1, "exactly one ablation switch may differ from the default");
        if (key_pad == 0) {
            launch_attention_v3<kernel_t, 32, 32, false, 0, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
        } else if (!fast_path) {
            launch_attention_v3<kernel_t, 32, 32, false, 1, false, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
        } else {
            launch_attention_v3<kernel_t, 32, 32, false, 1, true, false>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
        }
        return;
    }

    // 主实验：6 种 tile × 2 种 U 存储
    if (block_q == 8 && block_k == 16 && !u_in_registers) {
        launch_attention_v3<kernel_t, 8, 16, false, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 8 && block_k == 16 && u_in_registers) {
        launch_attention_v3<kernel_t, 8, 16, true, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 8 && block_k == 32 && !u_in_registers) {
        launch_attention_v3<kernel_t, 8, 32, false, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 8 && block_k == 32 && u_in_registers) {
        launch_attention_v3<kernel_t, 8, 32, true, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 16 && block_k == 16 && !u_in_registers) {
        launch_attention_v3<kernel_t, 16, 16, false, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 16 && block_k == 16 && u_in_registers) {
        launch_attention_v3<kernel_t, 16, 16, true, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 16 && block_k == 32 && !u_in_registers) {
        launch_attention_v3<kernel_t, 16, 32, false, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 16 && block_k == 32 && u_in_registers) {
        launch_attention_v3<kernel_t, 16, 32, true, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 32 && block_k == 16 && !u_in_registers) {
        launch_attention_v3<kernel_t, 32, 16, false, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 32 && block_k == 16 && u_in_registers) {
        launch_attention_v3<kernel_t, 32, 16, true, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 32 && block_k == 32 && !u_in_registers) {
        launch_attention_v3<kernel_t, 32, 32, false, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else if (block_q == 32 && block_k == 32 && u_in_registers) {
        launch_attention_v3<kernel_t, 32, 32, true, 1, true, true>(query_data, key_data, value_data, output_data, sequence_length, total_heads, stream);
    } else {
        TORCH_CHECK(false, "unsupported v3 tile configuration: block_q=", block_q, ", block_k=", block_k);
    }
}

torch::Tensor attention_forward_v3(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    int64_t block_q,
    int64_t block_k,
    bool u_in_registers,
    int64_t key_pad,
    bool fast_path,
    bool reverse_schedule) {
    // 基本检查（完整的参数检查在 Python 入口里做）
    TORCH_CHECK(query.is_cuda() && key.is_cuda() && value.is_cuda(), "v3 expects CUDA tensors");
    TORCH_CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(query.dim() == 4 && query.size(3) == HEAD_DIM, "expected [B, H, N, 64]");
    TORCH_CHECK(query.scalar_type() == torch::kFloat32 || query.scalar_type() == torch::kFloat16, "only float32 and float16 are supported");
    const at::cuda::OptionalCUDAGuard device_guard(device_of(query));

    const int sequence_length = static_cast<int>(query.size(2));
    const int total_heads = static_cast<int>(query.size(0) * query.size(1));

    // 只分配输出 O，没有任何 N×N 表
    torch::Tensor output = torch::empty_like(query);
    if (sequence_length == 0 || total_heads == 0) {
        return output;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(query.scalar_type(), "attention_forward_v3", [&] {
        using kernel_t = kernel_type_t<scalar_t>;
        dispatch_attention_v3<kernel_t>(
            reinterpret_cast<const kernel_t*>(query.data_ptr<scalar_t>()),
            reinterpret_cast<const kernel_t*>(key.data_ptr<scalar_t>()),
            reinterpret_cast<const kernel_t*>(value.data_ptr<scalar_t>()),
            reinterpret_cast<kernel_t*>(output.data_ptr<scalar_t>()),
            sequence_length,
            total_heads,
            stream,
            static_cast<int>(block_q),
            static_cast<int>(block_k),
            u_in_registers,
            static_cast<int>(key_pad),
            fast_path,
            reverse_schedule);
    });

    return output;
}

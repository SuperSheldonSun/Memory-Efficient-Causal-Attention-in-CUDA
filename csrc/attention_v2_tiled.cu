// V2：tiled 实现，仍然使用 scores 和 probs 两张全局表，但三个阶段都用 shared memory 复用数据
// 约定：scores 和 probs 的上三角（j > i）都不写，保持未初始化，下游只读 j <= i 的部分
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "attention_common.cuh"

using namespace causal_attention;

constexpr int V2_TILE = 32;
constexpr int V2_ROWS_PER_THREAD = 4;

// scores kernel：block = (32, 8)，threadIdx.x 对应 key 列，threadIdx.y 负责 4 行 query
template <typename scalar_t>
__global__ void attention_v2_scores_kernel(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ key,
    float* __restrict__ scores,
    int sequence_length,
    float scale) {
    __shared__ float query_tile[V2_TILE][HEAD_DIM];
    __shared__ float key_tile[V2_TILE][HEAD_DIM + 1];

    int key_tile_start = blockIdx.x * V2_TILE;
    int query_tile_start = blockIdx.y * V2_TILE;
    int query_tile_end = min(query_tile_start + V2_TILE, sequence_length) - 1;
    int head = blockIdx.z;

    // 完全位于对角线上方的 tile 直接返回（整个 block 一起返回，不影响后面的 __syncthreads）
    if (key_tile_start > query_tile_end) {
        return;
    }

    int64_t head_offset = static_cast<int64_t>(head) * sequence_length * HEAD_DIM;
    int linear_thread = threadIdx.y * V2_TILE + threadIdx.x;
    constexpr int THREADS = V2_TILE * 8;

    // 合并读取 Q tile 和 K tile 到 shared memory，越界行填 0
    for (int element = linear_thread; element < V2_TILE * HEAD_DIM; element += THREADS) {
        int tile_row = element / HEAD_DIM;
        int tile_column = element % HEAD_DIM;

        int global_query_row = query_tile_start + tile_row;
        float query_element = 0.0f;
        if (global_query_row < sequence_length) {
            query_element = load_as_float(query[head_offset + static_cast<int64_t>(global_query_row) * HEAD_DIM + tile_column]);
        }
        query_tile[tile_row][tile_column] = query_element;

        int global_key_row = key_tile_start + tile_row;
        float key_element = 0.0f;
        if (global_key_row < sequence_length) {
            key_element = load_as_float(key[head_offset + static_cast<int64_t>(global_key_row) * HEAD_DIM + tile_column]);
        }
        key_tile[tile_row][tile_column] = key_element;
    }
    __syncthreads();

    // 每个线程算 4 个分数：读 Q 是广播，读 K 跨度 65 个 float，落在 32 个不同的 bank 上
    int local_key = threadIdx.x;
    int global_key = key_tile_start + local_key;
    for (int row_step = 0; row_step < V2_ROWS_PER_THREAD; ++row_step) {
        int local_query = threadIdx.y + row_step * 8;
        int global_query = query_tile_start + local_query;

        float dot_product = 0.0f;
#pragma unroll 16
        for (int d = 0; d < HEAD_DIM; ++d) {
            dot_product += query_tile[local_query][d] * key_tile[local_key][d];
        }

        if (global_query < sequence_length && global_key < sequence_length && global_key <= global_query) {
            int64_t score_offset = (static_cast<int64_t>(head) * sequence_length + global_query) * sequence_length + global_key;
            scores[score_offset] = dot_product * scale;
        }
    }
}

// softmax kernel：block = 256 = 8 个 warp，每个 warp 负责一行，只读写 j = 0..i
__global__ void attention_v2_softmax_kernel(
    const float* __restrict__ scores,
    float* __restrict__ probs,
    int sequence_length) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int query_index = blockIdx.x * 8 + warp;
    int head = blockIdx.y;
    if (query_index >= sequence_length) {
        return;
    }

    int64_t row_offset = (static_cast<int64_t>(head) * sequence_length + query_index) * sequence_length;
    const float* score_row = scores + row_offset;
    float* prob_row = probs + row_offset;

    // 求行最大值
    float local_max = -INFINITY;
    for (int key_index = lane; key_index <= query_index; key_index += 32) {
        local_max = fmaxf(local_max, score_row[key_index]);
    }
    float row_max = warp_max(local_max);

    // 求 exp(s - max) 之和
    float local_sum = 0.0f;
    for (int key_index = lane; key_index <= query_index; key_index += 32) {
        local_sum += expf(score_row[key_index] - row_max);
    }
    float row_sum = warp_sum(local_sum);

    // 写出可见部分的概率
    for (int key_index = lane; key_index <= query_index; key_index += 32) {
        float numerator = expf(score_row[key_index] - row_max);
        prob_row[key_index] = numerator / row_sum;
    }
}

// output kernel：block = (32, 8)，每个线程算 4 行 × 2 个维度（d 和 d + 32）
template <typename scalar_t>
__global__ void attention_v2_output_kernel(
    const float* __restrict__ probs,
    const scalar_t* __restrict__ value,
    scalar_t* __restrict__ output,
    int sequence_length) {
    __shared__ float probs_tile[V2_TILE][V2_TILE];
    __shared__ float value_tile[V2_TILE][HEAD_DIM];

    int query_tile_start = blockIdx.x * V2_TILE;
    int query_tile_end = min(query_tile_start + V2_TILE, sequence_length) - 1;
    int head = blockIdx.y;
    int64_t head_offset = static_cast<int64_t>(head) * sequence_length * HEAD_DIM;
    int linear_thread = threadIdx.y * V2_TILE + threadIdx.x;
    constexpr int THREADS = V2_TILE * 8;

    float accumulator[V2_ROWS_PER_THREAD][2];
#pragma unroll
    for (int row_step = 0; row_step < V2_ROWS_PER_THREAD; ++row_step) {
        accumulator[row_step][0] = 0.0f;
        accumulator[row_step][1] = 0.0f;
    }

    // 沿 key 方向按 32 一块循环，只到对角线所在的 tile 为止
    int last_key_tile = query_tile_end / V2_TILE;
    for (int key_tile_index = 0; key_tile_index <= last_key_tile; ++key_tile_index) {
        int key_tile_start = key_tile_index * V2_TILE;

        // 载入 probs tile：必须做因果和越界清零，用"选择"而不是"乘以 0"，避免未初始化的 NaN 进入结果
        for (int element = linear_thread; element < V2_TILE * V2_TILE; element += THREADS) {
            int tile_row = element / V2_TILE;
            int tile_column = element % V2_TILE;
            int global_i = query_tile_start + tile_row;
            int global_j = key_tile_start + tile_column;
            float prob_value = 0.0f;
            if (global_i < sequence_length && global_j < sequence_length && global_j <= global_i) {
                int64_t probs_offset = (static_cast<int64_t>(head) * sequence_length + global_i) * sequence_length + global_j;
                prob_value = probs[probs_offset];
            }
            probs_tile[tile_row][tile_column] = prob_value;
        }

        // 载入 V tile，越界行填 0
        for (int element = linear_thread; element < V2_TILE * HEAD_DIM; element += THREADS) {
            int tile_row = element / HEAD_DIM;
            int tile_column = element % HEAD_DIM;
            int global_row = key_tile_start + tile_row;
            float value_element = 0.0f;
            if (global_row < sequence_length) {
                value_element = load_as_float(value[head_offset + static_cast<int64_t>(global_row) * HEAD_DIM + tile_column]);
            }
            value_tile[tile_row][tile_column] = value_element;
        }
        __syncthreads();

        // 在 shared memory 里累加 P × V
#pragma unroll
        for (int row_step = 0; row_step < V2_ROWS_PER_THREAD; ++row_step) {
            int local_query = threadIdx.y + row_step * 8;
#pragma unroll 8
            for (int k = 0; k < V2_TILE; ++k) {
                float probability = probs_tile[local_query][k];
                accumulator[row_step][0] += probability * value_tile[k][threadIdx.x];
                accumulator[row_step][1] += probability * value_tile[k][threadIdx.x + 32];
            }
        }
        __syncthreads();
    }

    // 写回有效行
#pragma unroll
    for (int row_step = 0; row_step < V2_ROWS_PER_THREAD; ++row_step) {
        int global_query = query_tile_start + threadIdx.y + row_step * 8;
        if (global_query < sequence_length) {
            int64_t output_offset = head_offset + static_cast<int64_t>(global_query) * HEAD_DIM;
            store_from_float(&output[output_offset + threadIdx.x], accumulator[row_step][0]);
            store_from_float(&output[output_offset + threadIdx.x + 32], accumulator[row_step][1]);
        }
    }
}

torch::Tensor attention_forward_v2(torch::Tensor query, torch::Tensor key, torch::Tensor value) {
    // 基本检查（完整的参数检查在 Python 入口里做）
    TORCH_CHECK(query.is_cuda() && key.is_cuda() && value.is_cuda(), "v2 expects CUDA tensors");
    TORCH_CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(query.dim() == 4 && query.size(3) == HEAD_DIM, "expected [B, H, N, 64]");
    TORCH_CHECK(query.scalar_type() == torch::kFloat32 || query.scalar_type() == torch::kFloat16, "only float32 and float16 are supported");
    const at::cuda::OptionalCUDAGuard device_guard(device_of(query));

    const int64_t batch_size = query.size(0);
    const int64_t num_heads = query.size(1);
    const int sequence_length = static_cast<int>(query.size(2));
    const int total_heads = static_cast<int>(batch_size * num_heads);
    const float scale = 0.125f;

    // 两张 FP32 表，上三角不初始化
    auto table_options = query.options().dtype(torch::kFloat32);
    torch::Tensor scores = torch::empty({batch_size, num_heads, sequence_length, sequence_length}, table_options);
    torch::Tensor probs = torch::empty({batch_size, num_heads, sequence_length, sequence_length}, table_options);
    torch::Tensor output = torch::empty_like(query);
    if (sequence_length == 0 || total_heads == 0) {
        return output;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int tile_count = (sequence_length + V2_TILE - 1) / V2_TILE;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(query.scalar_type(), "attention_forward_v2", [&] {
        using kernel_t = kernel_type_t<scalar_t>;
        const kernel_t* query_data = reinterpret_cast<const kernel_t*>(query.data_ptr<scalar_t>());
        const kernel_t* key_data = reinterpret_cast<const kernel_t*>(key.data_ptr<scalar_t>());
        const kernel_t* value_data = reinterpret_cast<const kernel_t*>(value.data_ptr<scalar_t>());
        kernel_t* output_data = reinterpret_cast<kernel_t*>(output.data_ptr<scalar_t>());

        dim3 scores_grid(tile_count, tile_count, total_heads);
        dim3 scores_block(V2_TILE, 8);
        attention_v2_scores_kernel<kernel_t><<<scores_grid, scores_block, 0, stream>>>(
            query_data, key_data, scores.data_ptr<float>(), sequence_length, scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dim3 softmax_grid((sequence_length + 7) / 8, total_heads);
        attention_v2_softmax_kernel<<<softmax_grid, 256, 0, stream>>>(
            scores.data_ptr<float>(), probs.data_ptr<float>(), sequence_length);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dim3 output_grid(tile_count, total_heads);
        dim3 output_block(V2_TILE, 8);
        attention_v2_output_kernel<kernel_t><<<output_grid, output_block, 0, stream>>>(
            probs.data_ptr<float>(), value_data, output_data, sequence_length);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    return output;
}

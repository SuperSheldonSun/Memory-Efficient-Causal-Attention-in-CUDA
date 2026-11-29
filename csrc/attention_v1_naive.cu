// V1：naive 实现，三个独立 kernel，scores 和 probs 两张 N×N 表都放在全局内存
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "attention_common.cuh"

using namespace causal_attention;

// scores kernel：每个线程算一个 (i, j)，threadIdx.x 对应 key，保证写 scores 时合并访存
template <typename scalar_t>
__global__ void attention_v1_scores_kernel(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ key,
    float* __restrict__ scores,
    int sequence_length,
    float scale) {
    int key_index = blockIdx.x * 16 + threadIdx.x;
    int query_index = blockIdx.y * 16 + threadIdx.y;
    int head = blockIdx.z;
    if (query_index >= sequence_length || key_index >= sequence_length) {
        return;
    }

    int64_t head_offset = static_cast<int64_t>(head) * sequence_length * HEAD_DIM;
    int64_t score_offset = (static_cast<int64_t>(head) * sequence_length + query_index) * sequence_length + key_index;

    // 未来位置直接写 -inf
    if (key_index > query_index) {
        scores[score_offset] = -INFINITY;
        return;
    }

    // 直接从全局内存读 Q、K 做点积，不做任何复用
    const scalar_t* query_row = query + head_offset + static_cast<int64_t>(query_index) * HEAD_DIM;
    const scalar_t* key_row = key + head_offset + static_cast<int64_t>(key_index) * HEAD_DIM;
    float dot_product = 0.0f;
    for (int d = 0; d < HEAD_DIM; ++d) {
        dot_product += load_as_float(query_row[d]) * load_as_float(key_row[d]);
    }
    scores[score_offset] = dot_product * scale;
}

// softmax kernel：每个 block 负责一行，用 shared memory 做 block 内归约
__global__ void attention_v1_softmax_kernel(
    const float* __restrict__ scores,
    float* __restrict__ probs,
    int sequence_length) {
    constexpr int THREADS = 256;
    __shared__ float reduction_buffer[THREADS];

    int query_index = blockIdx.x;
    int head = blockIdx.y;
    int64_t row_offset = (static_cast<int64_t>(head) * sequence_length + query_index) * sequence_length;
    const float* score_row = scores + row_offset;
    float* prob_row = probs + row_offset;

    // 第一步：求行最大值
    float local_max = -INFINITY;
    for (int key_index = threadIdx.x; key_index < sequence_length; key_index += THREADS) {
        local_max = fmaxf(local_max, score_row[key_index]);
    }
    reduction_buffer[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            reduction_buffer[threadIdx.x] = fmaxf(reduction_buffer[threadIdx.x], reduction_buffer[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    float row_max = reduction_buffer[0];
    __syncthreads();

    // 第二步：求 exp(s - max) 之和
    float local_sum = 0.0f;
    for (int key_index = threadIdx.x; key_index <= query_index; key_index += THREADS) {
        local_sum += expf(score_row[key_index] - row_max);
    }
    reduction_buffer[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            reduction_buffer[threadIdx.x] = reduction_buffer[threadIdx.x] + reduction_buffer[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float row_sum = reduction_buffer[0];

    // 第三步：写出整行概率，被屏蔽的位置写 0
    for (int key_index = threadIdx.x; key_index < sequence_length; key_index += THREADS) {
        float probability = 0.0f;
        if (key_index <= query_index) {
            float numerator = expf(score_row[key_index] - row_max);
            probability = numerator / row_sum;
        }
        prob_row[key_index] = probability;
    }
}

// output kernel：每个线程负责一个 (i, d)，同一个 warp 处理同一行的 32 个连续维度
template <typename scalar_t>
__global__ void attention_v1_output_kernel(
    const float* __restrict__ probs,
    const scalar_t* __restrict__ value,
    scalar_t* __restrict__ output,
    int sequence_length) {
    int64_t thread_index = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int query_index = static_cast<int>(thread_index / HEAD_DIM);
    int d = static_cast<int>(thread_index % HEAD_DIM);
    int head = blockIdx.y;
    if (query_index >= sequence_length) {
        return;
    }

    int64_t head_offset = static_cast<int64_t>(head) * sequence_length * HEAD_DIM;
    const float* prob_row = probs + (static_cast<int64_t>(head) * sequence_length + query_index) * sequence_length;

    // 沿 j = 0..i 累加 probs[i][j] * V[j][d]
    float accumulator = 0.0f;
    for (int key_index = 0; key_index <= query_index; ++key_index) {
        float probability = prob_row[key_index];
        float value_element = load_as_float(value[head_offset + static_cast<int64_t>(key_index) * HEAD_DIM + d]);
        accumulator += probability * value_element;
    }
    store_from_float(&output[head_offset + static_cast<int64_t>(query_index) * HEAD_DIM + d], accumulator);
}

torch::Tensor attention_forward_v1(torch::Tensor query, torch::Tensor key, torch::Tensor value) {
    // 基本检查（完整的参数检查在 Python 入口里做）
    TORCH_CHECK(query.is_cuda() && key.is_cuda() && value.is_cuda(), "v1 expects CUDA tensors");
    TORCH_CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(query.dim() == 4 && query.size(3) == HEAD_DIM, "expected [B, H, N, 64]");
    TORCH_CHECK(query.scalar_type() == torch::kFloat32 || query.scalar_type() == torch::kFloat16, "only float32 and float16 are supported");
    const at::cuda::OptionalCUDAGuard device_guard(device_of(query));

    const int64_t batch_size = query.size(0);
    const int64_t num_heads = query.size(1);
    const int sequence_length = static_cast<int>(query.size(2));
    const int total_heads = static_cast<int>(batch_size * num_heads);
    const float scale = 0.125f;

    // 用 torch::empty 分配两张 FP32 表，这样 PyTorch 的显存统计能记录到它们
    auto table_options = query.options().dtype(torch::kFloat32);
    torch::Tensor scores = torch::empty({batch_size, num_heads, sequence_length, sequence_length}, table_options);
    torch::Tensor probs = torch::empty({batch_size, num_heads, sequence_length, sequence_length}, table_options);
    torch::Tensor output = torch::empty_like(query);
    if (sequence_length == 0 || total_heads == 0) {
        return output;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(query.scalar_type(), "attention_forward_v1", [&] {
        using kernel_t = kernel_type_t<scalar_t>;
        const kernel_t* query_data = reinterpret_cast<const kernel_t*>(query.data_ptr<scalar_t>());
        const kernel_t* key_data = reinterpret_cast<const kernel_t*>(key.data_ptr<scalar_t>());
        const kernel_t* value_data = reinterpret_cast<const kernel_t*>(value.data_ptr<scalar_t>());
        kernel_t* output_data = reinterpret_cast<kernel_t*>(output.data_ptr<scalar_t>());

        // 三个 kernel 依次 launch，同一个 stream 保证执行顺序
        dim3 scores_grid((sequence_length + 15) / 16, (sequence_length + 15) / 16, total_heads);
        dim3 scores_block(16, 16);
        attention_v1_scores_kernel<kernel_t><<<scores_grid, scores_block, 0, stream>>>(
            query_data, key_data, scores.data_ptr<float>(), sequence_length, scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        dim3 softmax_grid(sequence_length, total_heads);
        attention_v1_softmax_kernel<<<softmax_grid, 256, 0, stream>>>(
            scores.data_ptr<float>(), probs.data_ptr<float>(), sequence_length);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        int64_t output_threads = static_cast<int64_t>(sequence_length) * HEAD_DIM;
        dim3 output_grid(static_cast<unsigned int>((output_threads + 255) / 256), total_heads);
        attention_v1_output_kernel<kernel_t><<<output_grid, 256, 0, stream>>>(
            probs.data_ptr<float>(), value_data, output_data, sequence_length);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    return output;
}

import os
import numpy as np
import torch
import pycuda.autoprimaryctx
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

CUDA_CODE_V1 = r"""
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

typedef SCALAR_T scalar_t;

#define HEAD_DIM 64

// ==================== V1 device function: load_as_float ====================
__device__ float load_as_float(float value) {
    return value;
}

__device__ float load_as_float(__half value) {
    return __half2float(value);
}

// ==================== V1 device function: store_from_float ====================
__device__ void store_from_float(float* address, float value) {
    *address = value;
}

__device__ void store_from_float(__half* address, float value) {
    *address = __float2half_rn(value);
}

// ==================== V1 kernel, step 1: scores ====================
extern "C" __global__ void attention_v1_scores_kernel(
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

    int64_t head_offset = (int64_t)head * sequence_length * HEAD_DIM;
    int64_t score_offset = ((int64_t)head * sequence_length + query_index) * sequence_length + key_index;

    if (key_index > query_index) {
        scores[score_offset] = -INFINITY;
        return;
    }

    const scalar_t* query_row = query + head_offset + (int64_t)query_index * HEAD_DIM;
    const scalar_t* key_row = key + head_offset + (int64_t)key_index * HEAD_DIM;
    float dot_product = 0.0f;
    for (int d = 0; d < HEAD_DIM; d++) {
        dot_product += load_as_float(query_row[d]) * load_as_float(key_row[d]);
    }
    scores[score_offset] = dot_product * scale;
}

// ==================== V1 kernel, step 2: softmax ====================
extern "C" __global__ void attention_v1_softmax_kernel(
    const float* __restrict__ scores,
    float* __restrict__ probs,
    int sequence_length) {
#define THREADS 256
    __shared__ float reduction_buffer[THREADS];

    int query_index = blockIdx.x;
    int head = blockIdx.y;
    int64_t row_offset = ((int64_t)head * sequence_length + query_index) * sequence_length;
    const float* score_row = scores + row_offset;
    float* prob_row = probs + row_offset;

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

    for (int key_index = threadIdx.x; key_index < sequence_length; key_index += THREADS) {
        float probability = 0.0f;
        if (key_index <= query_index) {
            float numerator = expf(score_row[key_index] - row_max);
            probability = numerator / row_sum;
        }
        prob_row[key_index] = probability;
    }
}

// ==================== V1 kernel, step 3: output ====================
extern "C" __global__ void attention_v1_output_kernel(
    const float* __restrict__ probs,
    const scalar_t* __restrict__ value,
    scalar_t* __restrict__ output,
    int sequence_length) {
    int64_t thread_index = (int64_t)blockIdx.x * 256 + threadIdx.x;
    int query_index = (int)(thread_index / HEAD_DIM);
    int d = (int)(thread_index % HEAD_DIM);
    int head = blockIdx.y;
    if (query_index >= sequence_length) {
        return;
    }

    int64_t head_offset = (int64_t)head * sequence_length * HEAD_DIM;
    const float* prob_row = probs + ((int64_t)head * sequence_length + query_index) * sequence_length;

    float accumulator = 0.0f;
    for (int key_index = 0; key_index <= query_index; ++key_index) {
        float probability = prob_row[key_index];
        float value_element = load_as_float(value[head_offset + (int64_t)key_index * HEAD_DIM + d]);
        accumulator += probability * value_element;
    }
    store_from_float(&output[head_offset + (int64_t)query_index * HEAD_DIM + d], accumulator);
}
"""

CUDA_CODE_V2 = r"""
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

typedef SCALAR_T scalar_t;

#define HEAD_DIM 64

// ==================== V2 device function: load_as_float ====================
__device__ float load_as_float(float value) {
    return value;
}

__device__ float load_as_float(__half value) {
    return __half2float(value);
}

// ==================== V2 device function: store_from_float ====================
__device__ void store_from_float(float* address, float value) {
    *address = value;
}

__device__ void store_from_float(__half* address, float value) {
    *address = __float2half_rn(value);
}

// ==================== V2 device function: warp_max ====================
__device__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_value = __shfl_xor_sync(0xffffffff, value, offset);
        value = fmaxf(value, other_value);
    }
    return value;
}

// ==================== V2 device function: warp_sum ====================
__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_value = __shfl_xor_sync(0xffffffff, value, offset);
        value = value + other_value;
    }
    return value;
}

#define V2_TILE 32
#define V2_ROWS_PER_THREAD 4
#define THREADS (V2_TILE * 8)

// ==================== V2 kernel, step 1: scores (tiled) ====================
extern "C" __global__ void attention_v2_scores_kernel(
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

    if (key_tile_start > query_tile_end) {
        return;
    }

    int64_t head_offset = (int64_t)head * sequence_length * HEAD_DIM;
    int linear_thread = threadIdx.y * V2_TILE + threadIdx.x;

    for (int element = linear_thread; element < V2_TILE * HEAD_DIM; element += THREADS) {
        int tile_row = element / HEAD_DIM;
        int tile_column = element % HEAD_DIM;

        int global_query_row = query_tile_start + tile_row;
        float query_element = 0.0f;
        if (global_query_row < sequence_length) {
            query_element = load_as_float(query[head_offset + (int64_t)global_query_row * HEAD_DIM + tile_column]);
        }
        query_tile[tile_row][tile_column] = query_element;

        int global_key_row = key_tile_start + tile_row;
        float key_element = 0.0f;
        if (global_key_row < sequence_length) {
            key_element = load_as_float(key[head_offset + (int64_t)global_key_row * HEAD_DIM + tile_column]);
        }
        key_tile[tile_row][tile_column] = key_element;
    }
    __syncthreads();

    int local_key = threadIdx.x;
    int global_key = key_tile_start + local_key;
    for (int row_step = 0; row_step < V2_ROWS_PER_THREAD; ++row_step) {
        int local_query = threadIdx.y + row_step * 8;
        int global_query = query_tile_start + local_query;

        float dot_product = 0.0f;
        for (int d = 0; d < HEAD_DIM; d++) {
            dot_product += query_tile[local_query][d] * key_tile[local_key][d];
        }

        if (global_query < sequence_length && global_key < sequence_length && global_key <= global_query) {
            int64_t score_offset = ((int64_t)head * sequence_length + global_query) * sequence_length + global_key;
            scores[score_offset] = dot_product * scale;
        }
    }
}

// ==================== V2 kernel, step 2: softmax (warp per row) ====================
extern "C" __global__ void attention_v2_softmax_kernel(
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

    int64_t row_offset = ((int64_t)head * sequence_length + query_index) * sequence_length;
    const float* score_row = scores + row_offset;
    float* prob_row = probs + row_offset;

    float local_max = -INFINITY;
    for (int key_index = lane; key_index <= query_index; key_index += 32) {
        local_max = fmaxf(local_max, score_row[key_index]);
    }
    float row_max = warp_max(local_max);

    float local_sum = 0.0f;
    for (int key_index = lane; key_index <= query_index; key_index += 32) {
        local_sum += expf(score_row[key_index] - row_max);
    }
    float row_sum = warp_sum(local_sum);

    for (int key_index = lane; key_index <= query_index; key_index += 32) {
        float numerator = expf(score_row[key_index] - row_max);
        prob_row[key_index] = numerator / row_sum;
    }
}

// ==================== V2 kernel, step 3: output (tiled) ====================
extern "C" __global__ void attention_v2_output_kernel(
    const float* __restrict__ probs,
    const scalar_t* __restrict__ value,
    scalar_t* __restrict__ output,
    int sequence_length) {
    __shared__ float probs_tile[V2_TILE][V2_TILE];
    __shared__ float value_tile[V2_TILE][HEAD_DIM];

    int query_tile_start = blockIdx.x * V2_TILE;
    int query_tile_end = min(query_tile_start + V2_TILE, sequence_length) - 1;
    int head = blockIdx.y;
    int64_t head_offset = (int64_t)head * sequence_length * HEAD_DIM;
    int linear_thread = threadIdx.y * V2_TILE + threadIdx.x;

    float accumulator[V2_ROWS_PER_THREAD][2];
#pragma unroll
    for (int row_step = 0; row_step < V2_ROWS_PER_THREAD; ++row_step) {
        accumulator[row_step][0] = 0.0f;
        accumulator[row_step][1] = 0.0f;
    }

    int last_key_tile = query_tile_end / V2_TILE;
    for (int key_tile_index = 0; key_tile_index <= last_key_tile; ++key_tile_index) {
        int key_tile_start = key_tile_index * V2_TILE;

        for (int element = linear_thread; element < V2_TILE * V2_TILE; element += THREADS) {
            int tile_row = element / V2_TILE;
            int tile_column = element % V2_TILE;
            int global_i = query_tile_start + tile_row;
            int global_j = key_tile_start + tile_column;
            float prob_value = 0.0f;
            if (global_i < sequence_length && global_j < sequence_length && global_j <= global_i) {
                int64_t probs_offset = ((int64_t)head * sequence_length + global_i) * sequence_length + global_j;
                prob_value = probs[probs_offset];
            }
            probs_tile[tile_row][tile_column] = prob_value;
        }

        for (int element = linear_thread; element < V2_TILE * HEAD_DIM; element += THREADS) {
            int tile_row = element / HEAD_DIM;
            int tile_column = element % HEAD_DIM;
            int global_row = key_tile_start + tile_row;
            float value_element = 0.0f;
            if (global_row < sequence_length) {
                value_element = load_as_float(value[head_offset + (int64_t)global_row * HEAD_DIM + tile_column]);
            }
            value_tile[tile_row][tile_column] = value_element;
        }
        __syncthreads();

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

#pragma unroll
    for (int row_step = 0; row_step < V2_ROWS_PER_THREAD; ++row_step) {
        int global_query = query_tile_start + threadIdx.y + row_step * 8;
        if (global_query < sequence_length) {
            int64_t output_offset = head_offset + (int64_t)global_query * HEAD_DIM;
            store_from_float(&output[output_offset + threadIdx.x], accumulator[row_step][0]);
            store_from_float(&output[output_offset + threadIdx.x + 32], accumulator[row_step][1]);
        }
    }
}
"""

CUDA_CODE_V3 = r"""
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

typedef SCALAR_T scalar_t;

#define HEAD_DIM 64

// ==================== V3 device function: load_as_float ====================
__device__ float load_as_float(float value) {
    return value;
}

__device__ float load_as_float(__half value) {
    return __half2float(value);
}

// ==================== V3 device function: store_from_float ====================
__device__ void store_from_float(float* address, float value) {
    *address = value;
}

__device__ void store_from_float(__half* address, float value) {
    *address = __float2half_rn(value);
}

// ==================== V3 device function: warp_max ====================
__device__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_value = __shfl_xor_sync(0xffffffff, value, offset);
        value = fmaxf(value, other_value);
    }
    return value;
}

// ==================== V3 device function: warp_sum ====================
__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_value = __shfl_xor_sync(0xffffffff, value, offset);
        value = value + other_value;
    }
    return value;
}

#define V3_THREADS 128
#define V3_WARPS 4

// ==================== V3 kernel: fused (online softmax) ====================
extern "C" __global__ void attention_v3_fused_kernel(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ key,
    const scalar_t* __restrict__ value,
    scalar_t* __restrict__ output,
    int sequence_length,
    float scale) {
#define ROWS_PER_WARP (BLOCK_Q / V3_WARPS)

#define SHARED_OUTPUT_ROWS (U_IN_REGISTERS ? 1 : BLOCK_Q)
#define SHARED_OUTPUT_DIMS (U_IN_REGISTERS ? 1 : HEAD_DIM)
    __shared__ float query_tile[BLOCK_Q][HEAD_DIM];
    __shared__ float key_tile[BLOCK_K][HEAD_DIM + KEY_PAD];
    __shared__ float value_tile[BLOCK_K][HEAD_DIM];
    __shared__ float prob_buffer[V3_WARPS][BLOCK_K];
    __shared__ float output_accumulator_shared[SHARED_OUTPUT_ROWS][SHARED_OUTPUT_DIMS];

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int head = blockIdx.y;
    int64_t head_offset = (int64_t)head * sequence_length * HEAD_DIM;

    int query_tile_index = REVERSE_SCHEDULE ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
    int query_tile_start = query_tile_index * BLOCK_Q;
    int query_tile_end = min(query_tile_start + BLOCK_Q, sequence_length) - 1;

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

    for (int element = threadIdx.x; element < BLOCK_Q * HEAD_DIM; element += V3_THREADS) {
        int tile_row = element / HEAD_DIM;
        int tile_column = element % HEAD_DIM;
        int global_row = query_tile_start + tile_row;
        float query_element = 0.0f;
        if (global_row < sequence_length) {
            query_element = load_as_float(query[head_offset + (int64_t)global_row * HEAD_DIM + tile_column]);
        }
        query_tile[tile_row][tile_column] = query_element;
        if (!U_IN_REGISTERS) {
            output_accumulator_shared[tile_row][tile_column] = 0.0f;
        }
    }
    __syncthreads();

    int last_key_tile = query_tile_end / BLOCK_K;
    for (int key_tile_index = 0; key_tile_index <= last_key_tile; ++key_tile_index) {
        int key_tile_start = key_tile_index * BLOCK_K;

        for (int element = threadIdx.x; element < BLOCK_K * HEAD_DIM; element += V3_THREADS) {
            int tile_row = element / HEAD_DIM;
            int tile_column = element % HEAD_DIM;
            int global_row = key_tile_start + tile_row;
            float key_element = 0.0f;
            float value_element = 0.0f;
            if (global_row < sequence_length) {
                int64_t global_offset = head_offset + (int64_t)global_row * HEAD_DIM + tile_column;
                key_element = load_as_float(key[global_offset]);
                value_element = load_as_float(value[global_offset]);
            }
            key_tile[tile_row][tile_column] = key_element;
            value_tile[tile_row][tile_column] = value_element;
        }
        __syncthreads();

        bool whole_tile_visible = FAST_PATH && (key_tile_start + BLOCK_K - 1 <= query_tile_start);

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
                for (int d = 0; d < HEAD_DIM; d++) {
                    dot_product += query_tile[local_row][d] * key_tile[lane][d];
                }
                score = dot_product * scale;
            }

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
                if (U_IN_REGISTERS) {
                    float previous = output_accumulator_register[row_step][half_index];
                    output_accumulator_register[row_step][half_index] = rescale_factor * previous + weighted_value;
                } else {
                    float previous = output_accumulator_shared[local_row][d];
                    output_accumulator_shared[local_row][d] = rescale_factor * previous + weighted_value;
                }
            }
            running_max[row_step] = new_max;
            running_sum[row_step] = new_sum;
            __syncwarp();
        }

        __syncthreads();
    }

#pragma unroll
    for (int row_step = 0; row_step < ROWS_PER_WARP; ++row_step) {
        int local_row = warp + row_step * V3_WARPS;
        int query_index = query_tile_start + local_row;
        if (query_index >= sequence_length) {
            continue;
        }
        int64_t output_offset = head_offset + (int64_t)query_index * HEAD_DIM;
        float denominator = running_sum[row_step];
#pragma unroll
        for (int half_index = 0; half_index < 2; ++half_index) {
            int d = lane + half_index * 32;
            float numerator;
            if (U_IN_REGISTERS) {
                numerator = output_accumulator_register[row_step][half_index];
            } else {
                numerator = output_accumulator_shared[local_row][d];
            }
            store_from_float(&output[output_offset + d], numerator / denominator);
        }
    }
}
"""

V3_CONFIGS = []
for block_q in [8, 16, 32]:
    for block_k in [16, 32]:
        for u_in_registers in [False, True]:
            V3_CONFIGS.append((block_q, block_k, u_in_registers, 1, True, True))
V3_CONFIGS.append((32, 32, False, 0, True, True))
V3_CONFIGS.append((32, 32, False, 1, False, True))
V3_CONFIGS.append((32, 32, False, 1, True, False))


class CausalAttention:
    def __init__(self):
        self.compile_v1()
        self.compile_v2()
        self.compile_v3()

    def compile_v1(self):
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "kernels")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "attention_v1_naive.cu")
        with open(path, "w") as f:
            f.write(CUDA_CODE_V1)
        source = '#line 1 "' + path + '"\n' + CUDA_CODE_V1
        self.v1_kernels = {}
        for dtype, scalar_type in [(torch.float32, "float"), (torch.float16, "__half")]:
            mod = SourceModule(source, options=["-O3", "-lineinfo", "-DSCALAR_T=" + scalar_type],
                               arch="sm_89", no_extern_c=True)
            self.v1_kernels[dtype] = (mod.get_function("attention_v1_scores_kernel"),
                                      mod.get_function("attention_v1_softmax_kernel"),
                                      mod.get_function("attention_v1_output_kernel"))

    def compile_v2(self):
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "kernels")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "attention_v2_tiled.cu")
        with open(path, "w") as f:
            f.write(CUDA_CODE_V2)
        source = '#line 1 "' + path + '"\n' + CUDA_CODE_V2
        self.v2_kernels = {}
        for dtype, scalar_type in [(torch.float32, "float"), (torch.float16, "__half")]:
            mod = SourceModule(source, options=["-O3", "-lineinfo", "-DSCALAR_T=" + scalar_type],
                               arch="sm_89", no_extern_c=True)
            self.v2_kernels[dtype] = (mod.get_function("attention_v2_scores_kernel"),
                                      mod.get_function("attention_v2_softmax_kernel"),
                                      mod.get_function("attention_v2_output_kernel"))

    def compile_v3(self):
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "kernels")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "attention_v3_fused.cu")
        with open(path, "w") as f:
            f.write(CUDA_CODE_V3)
        source = '#line 1 "' + path + '"\n' + CUDA_CODE_V3
        self.v3_kernels = {}
        for dtype, scalar_type in [(torch.float32, "float"), (torch.float16, "__half")]:
            for config in V3_CONFIGS:
                block_q, block_k, u_in_registers, key_pad, fast_path, reverse_schedule = config
                options = [
                    "-O3", "-lineinfo",
                    "-DSCALAR_T=" + scalar_type,
                    "-DBLOCK_Q=%d" % block_q,
                    "-DBLOCK_K=%d" % block_k,
                    "-DU_IN_REGISTERS=%d" % u_in_registers,
                    "-DKEY_PAD=%d" % key_pad,
                    "-DFAST_PATH=%d" % fast_path,
                    "-DREVERSE_SCHEDULE=%d" % reverse_schedule,
                ]
                mod = SourceModule(source, options=options, arch="sm_89", no_extern_c=True)
                kernel = mod.get_function("attention_v3_fused_kernel")
                kernel.set_attribute(cuda.function_attribute.PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
                self.v3_kernels[(dtype,) + config] = kernel

    def cpu(self, query, key, value):
        for x in [query, key, value]:
            if x.dim() != 4 or x.shape[-1] != 64:
                raise ValueError("inputs must have shape [B, H, N, 64]")
            if x.dtype != torch.float32 and x.dtype != torch.float16:
                raise ValueError("inputs must be float32 or float16")
            if not x.is_contiguous():
                raise ValueError("inputs must be contiguous")
            if x.shape != query.shape or x.dtype != query.dtype:
                raise ValueError("query, key and value must have the same shape and dtype")
            if x.device != torch.device("cpu"):
                raise ValueError("inputs must be on cpu")
        B, H, N, D = query.shape
        scale = 0.125

        q = query.double().numpy().reshape(B * H, N, D)
        k = key.double().numpy().reshape(B * H, N, D)
        v = value.double().numpy().reshape(B * H, N, D)
        out = np.zeros((B * H, N, D))

        for head in range(B * H):
            for i in range(N):
                scores = (k[head, 0:i + 1] * q[head, i]).sum(axis=1) * scale
                weights = np.exp(scores - scores.max())
                weights = weights / weights.sum()
                out[head, i] = (v[head, 0:i + 1] * weights.reshape(i + 1, 1)).sum(axis=0)

        out = out.astype(np.float32).reshape(B, H, N, D)
        return torch.from_numpy(out).to(query.dtype)

    def v1(self, query, key, value):
        for x in [query, key, value]:
            if x.dim() != 4 or x.shape[-1] != 64:
                raise ValueError("inputs must have shape [B, H, N, 64]")
            if x.dtype != torch.float32 and x.dtype != torch.float16:
                raise ValueError("inputs must be float32 or float16")
            if not x.is_contiguous():
                raise ValueError("inputs must be contiguous")
            if x.shape != query.shape or x.dtype != query.dtype:
                raise ValueError("query, key and value must have the same shape and dtype")
            if x.device != torch.device("cuda:0"):
                raise ValueError("inputs must be on cuda:0")
        B, H, N, D = query.shape
        scale = 0.125

        scores = torch.empty((B, H, N, N), dtype=torch.float32, device="cuda")
        probs = torch.empty((B, H, N, N), dtype=torch.float32, device="cuda")
        output = torch.empty_like(query)

        scores_kernel, softmax_kernel, output_kernel = self.v1_kernels[query.dtype]
        tiles = (N + 15) // 16
        scores_kernel(np.uintp(query.data_ptr()), np.uintp(key.data_ptr()), np.uintp(scores.data_ptr()),
                      np.int32(N), np.float32(scale),
                      block=(16, 16, 1), grid=(tiles, tiles, B * H))
        softmax_kernel(np.uintp(scores.data_ptr()), np.uintp(probs.data_ptr()), np.int32(N),
                       block=(256, 1, 1), grid=(N, B * H, 1))
        output_kernel(np.uintp(probs.data_ptr()), np.uintp(value.data_ptr()), np.uintp(output.data_ptr()), np.int32(N),
                      block=(256, 1, 1), grid=((N * D + 255) // 256, B * H, 1))
        return output

    def v2(self, query, key, value):
        for x in [query, key, value]:
            if x.dim() != 4 or x.shape[-1] != 64:
                raise ValueError("inputs must have shape [B, H, N, 64]")
            if x.dtype != torch.float32 and x.dtype != torch.float16:
                raise ValueError("inputs must be float32 or float16")
            if not x.is_contiguous():
                raise ValueError("inputs must be contiguous")
            if x.shape != query.shape or x.dtype != query.dtype:
                raise ValueError("query, key and value must have the same shape and dtype")
            if x.device != torch.device("cuda:0"):
                raise ValueError("inputs must be on cuda:0")
        B, H, N, D = query.shape
        scale = 0.125

        scores = torch.empty((B, H, N, N), dtype=torch.float32, device="cuda")
        probs = torch.empty((B, H, N, N), dtype=torch.float32, device="cuda")
        output = torch.empty_like(query)

        scores_kernel, softmax_kernel, output_kernel = self.v2_kernels[query.dtype]
        tiles = (N + 31) // 32
        scores_kernel(np.uintp(query.data_ptr()), np.uintp(key.data_ptr()), np.uintp(scores.data_ptr()),
                      np.int32(N), np.float32(scale),
                      block=(32, 8, 1), grid=(tiles, tiles, B * H))
        softmax_kernel(np.uintp(scores.data_ptr()), np.uintp(probs.data_ptr()), np.int32(N),
                       block=(256, 1, 1), grid=((N + 7) // 8, B * H, 1))
        output_kernel(np.uintp(probs.data_ptr()), np.uintp(value.data_ptr()), np.uintp(output.data_ptr()), np.int32(N),
                      block=(32, 8, 1), grid=(tiles, B * H, 1))
        return output

    def v3(self, query, key, value, block_q=32, block_k=32, u_storage="shared", key_pad=1, fast_path=True, reverse_schedule=True):
        for x in [query, key, value]:
            if x.dim() != 4 or x.shape[-1] != 64:
                raise ValueError("inputs must have shape [B, H, N, 64]")
            if x.dtype != torch.float32 and x.dtype != torch.float16:
                raise ValueError("inputs must be float32 or float16")
            if not x.is_contiguous():
                raise ValueError("inputs must be contiguous")
            if x.shape != query.shape or x.dtype != query.dtype:
                raise ValueError("query, key and value must have the same shape and dtype")
            if x.device != torch.device("cuda:0"):
                raise ValueError("inputs must be on cuda:0")
        B, H, N, D = query.shape
        scale = 0.125
        if u_storage != "shared" and u_storage != "register":
            raise ValueError("u_storage must be 'shared' or 'register'")
        config = (block_q, block_k, u_storage == "register", key_pad, fast_path, reverse_schedule)
        if config not in V3_CONFIGS:
            raise ValueError("this V3 config is not compiled, see V3_CONFIGS")

        output = torch.empty_like(query)
        kernel = self.v3_kernels[(query.dtype,) + config]
        kernel(np.uintp(query.data_ptr()), np.uintp(key.data_ptr()), np.uintp(value.data_ptr()), np.uintp(output.data_ptr()),
               np.int32(N), np.float32(scale),
               block=(128, 1, 1), grid=((N + block_q - 1) // block_q, B * H, 1))
        return output

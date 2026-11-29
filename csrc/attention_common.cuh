// 三个 CUDA 版本共用的类型转换和 warp 归约辅助函数
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <type_traits>

#include <ATen/ATen.h>

namespace causal_attention {

// head_dim 固定为 64，写成编译期常量
constexpr int HEAD_DIM = 64;

// 把 PyTorch 的 at::Half 映射成 CUDA 的 __half，float 保持不变
template <typename scalar_t>
using kernel_type_t = typename std::conditional<std::is_same<scalar_t, at::Half>::value, __half, float>::type;

// 从输入类型读成 FP32
__device__ __forceinline__ float load_as_float(float value) {
    return value;
}

__device__ __forceinline__ float load_as_float(__half value) {
    return __half2float(value);
}

// 将 64 项分到四个 FP32 累加器，缩短每条累加链以减小舍入误差
template <typename scalar_t>
__device__ __forceinline__ float attention_dot_product(const scalar_t* query, const scalar_t* key) {
    static_assert(HEAD_DIM % 4 == 0, "HEAD_DIM must be divisible by four");
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
#pragma unroll 4
    for (int d = 0; d < HEAD_DIM; d += 4) {
        sum0 = fmaf(load_as_float(query[d]), load_as_float(key[d]), sum0);
        sum1 = fmaf(load_as_float(query[d + 1]), load_as_float(key[d + 1]), sum1);
        sum2 = fmaf(load_as_float(query[d + 2]), load_as_float(key[d + 2]), sum2);
        sum3 = fmaf(load_as_float(query[d + 3]), load_as_float(key[d + 3]), sum3);
    }
    return (sum0 + sum1) + (sum2 + sum3);
}

// 把 FP32 结果写回输出类型
__device__ __forceinline__ void store_from_float(float* address, float value) {
    *address = value;
}

__device__ __forceinline__ void store_from_float(__half* address, float value) {
    *address = __float2half_rn(value);
}

// 32 个 lane 全部参与的满掩码最大值归约，结果广播到每个 lane
__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_value = __shfl_xor_sync(0xffffffff, value, offset);
        value = fmaxf(value, other_value);
    }
    return value;
}

// 32 个 lane 全部参与的满掩码求和归约，结果广播到每个 lane
__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_value = __shfl_xor_sync(0xffffffff, value, offset);
        value = value + other_value;
    }
    return value;
}

}  // namespace causal_attention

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

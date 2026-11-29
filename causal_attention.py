"""JIT 编译 CUDA 扩展，并提供对外的 causal_attention 入口函数。"""

import os

import torch
from torch.utils.cpp_extension import load

# JIT 编译：CPU 文件需要单独的 -O3，否则 CPU 基线会被按未优化方式编译，夸大加速比
REPOSITORY_ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIRECTORY = os.path.join(REPOSITORY_ROOT, "csrc")
SOURCE_FILES = [
    os.path.join(SOURCE_DIRECTORY, "attention_binding.cpp"),
    os.path.join(SOURCE_DIRECTORY, "attention_cpu.cpp"),
    os.path.join(SOURCE_DIRECTORY, "attention_v1_naive.cu"),
    os.path.join(SOURCE_DIRECTORY, "attention_v2_tiled.cu"),
    os.path.join(SOURCE_DIRECTORY, "attention_v3_fused.cu"),
]
EXTRA_CFLAGS = ["-O3"]
EXTRA_CUDA_CFLAGS = ["-O3", "-arch=sm_89", "-lineinfo"]

extension = load(
    name="causal_attention_ext",
    sources=SOURCE_FILES,
    extra_cflags=EXTRA_CFLAGS,
    extra_cuda_cflags=EXTRA_CUDA_CFLAGS,
)

SUPPORTED_VERSIONS = ("v1", "v2", "v3", "cpu")
SUPPORTED_BLOCK_Q = (8, 16, 32)
SUPPORTED_BLOCK_K = (16, 32)
SUPPORTED_U_STORAGE = ("shared", "register")
SUPPORTED_DTYPES = (torch.float32, torch.float16)


def causal_attention(
    query,
    key,
    value,
    version="v3",
    block_q=32,
    block_k=32,
    u_storage="shared",
    key_pad=1,
    fast_path=True,
    reverse_schedule=True,
):
    """计算 softmax(Q Kᵀ · 0.125 + causal_mask) V，输入输出都是 [B, H, N, 64]。"""

    # 检查 version 和张量本身
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"version must be one of {SUPPORTED_VERSIONS}, got {version!r}")
    tensors = {"query": query, "key": key, "value": value}
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")
        if tensor.dim() != 4:
            raise ValueError(f"{name} must be 4-D [B, H, N, 64], got {tensor.dim()}-D")
        if tensor.shape[-1] != 64:
            raise ValueError(f"{name} last dimension must be 64, got {tensor.shape[-1]}")
        if tensor.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"{name} dtype must be float32 or float16, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError(f"query/key/value shapes differ: {tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError(f"query/key/value dtypes differ: {query.dtype}, {key.dtype}, {value.dtype}")

    # 检查设备：cpu 版本要求都在 CPU 上，其余版本要求都在同一张 CUDA 设备上
    if version == "cpu":
        if query.device.type != "cpu" or key.device.type != "cpu" or value.device.type != "cpu":
            raise ValueError("version 'cpu' expects CPU tensors")
    else:
        if not (query.is_cuda and key.is_cuda and value.is_cuda):
            raise ValueError(f"version {version!r} expects CUDA tensors")
        if query.device != key.device or query.device != value.device:
            raise ValueError("query/key/value must be on the same CUDA device")

    # 检查 v3 的 tile 参数和消融开关
    if block_q not in SUPPORTED_BLOCK_Q:
        raise ValueError(f"block_q must be one of {SUPPORTED_BLOCK_Q}, got {block_q}")
    if block_k not in SUPPORTED_BLOCK_K:
        raise ValueError(f"block_k must be one of {SUPPORTED_BLOCK_K}, got {block_k}")
    if u_storage not in SUPPORTED_U_STORAGE:
        raise ValueError(f"u_storage must be one of {SUPPORTED_U_STORAGE}, got {u_storage!r}")
    if key_pad not in (0, 1):
        raise ValueError(f"key_pad must be 0 or 1, got {key_pad}")
    if not isinstance(fast_path, bool) or not isinstance(reverse_schedule, bool):
        raise ValueError("fast_path and reverse_schedule must be bool")
    changed_switches = int(key_pad != 1) + int(not fast_path) + int(not reverse_schedule)
    if changed_switches > 0:
        is_default_tile = block_q == 32 and block_k == 32 and u_storage == "shared"
        if not is_default_tile:
            raise ValueError("ablation switches are only available for block_q=32, block_k=32, u_storage='shared'")
        if changed_switches > 1:
            raise ValueError("only one ablation switch may differ from its default at a time")

    # 分发到对应的实现
    if version == "cpu":
        return extension.forward_cpu(query, key, value)
    if version == "v1":
        return extension.forward_v1(query, key, value)
    if version == "v2":
        return extension.forward_v2(query, key, value)
    u_in_registers = u_storage == "register"
    return extension.forward_v3(query, key, value, block_q, block_k, u_in_registers, key_pad, fast_path, reverse_schedule)

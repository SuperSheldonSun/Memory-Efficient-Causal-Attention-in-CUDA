"""正确性测试 T1–T8：参考答案是 float64 的 PyTorch 显式实现。"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

if torch.cuda.is_available():
    from causal_attention import causal_attention

DEVICE = "cuda"
GPU_VERSIONS = ["v1", "v2", "v3"]
DTYPES = [torch.float32, torch.float16]
TOLERANCE = {torch.float32: 1e-4, torch.float16: 1e-2}
TILE_CONFIGS = [(block_q, block_k, u_storage) for block_q in (8, 16, 32) for block_k in (16, 32) for u_storage in ("shared", "register")]
ABLATION_CONFIGS = [
    {"key_pad": 0},
    {"fast_path": False},
    {"reverse_schedule": False},
]


def reference_attention(query, key, value):
    """float64 显式实现：matmul → 加 mask → softmax → matmul。"""
    query_double = query.double()
    key_double = key.double()
    value_double = value.double()
    sequence_length = query.shape[-2]
    scores = torch.matmul(query_double, key_double.transpose(-1, -2)) * 0.125
    future_mask = torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=query.device).triu(1)
    scores = scores.masked_fill(future_mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, value_double)


def random_inputs(batch_size, num_heads, sequence_length, dtype, device=DEVICE, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (batch_size, num_heads, sequence_length, 64)
    query = torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
    key = torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
    value = torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
    return query, key, value


def max_abs_error(output, expected):
    return (output.double() - expected.double()).abs().max().item()


# T1：proposal 第 11 页的手算例子
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("version", GPU_VERSIONS + ["cpu"])
def test_t1_hand_example(version, dtype):
    device = "cpu" if version == "cpu" else DEVICE
    query = torch.zeros(1, 1, 4, 64, dtype=dtype, device=device)
    key = torch.zeros(1, 1, 4, 64, dtype=dtype, device=device)
    value = torch.zeros(1, 1, 4, 64, dtype=dtype, device=device)
    value[0, 0, :, 0] = torch.tensor([1.0, 0.0, 1.0, 2.0], dtype=dtype)
    value[0, 0, :, 1] = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=dtype)

    output = causal_attention(query, key, value, version=version)

    expected_first_two = torch.tensor([[1.0, 0.0], [0.5, 0.5], [2.0 / 3.0, 2.0 / 3.0], [1.0, 0.5]], dtype=torch.float64)
    assert max_abs_error(output[0, 0, :, :2].cpu(), expected_first_two) <= TOLERANCE[dtype]
    assert max_abs_error(output[0, 0, :, 2:].cpu(), torch.zeros(4, 62)) <= TOLERANCE[dtype]


# T2：随机形状
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sequence_length", [1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 1024])
@pytest.mark.parametrize("num_heads", [1, 8])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("version", GPU_VERSIONS)
def test_t2_random_shapes(version, batch_size, num_heads, sequence_length, dtype):
    query, key, value = random_inputs(batch_size, num_heads, sequence_length, dtype)
    output = causal_attention(query, key, value, version=version)
    assert output.shape == query.shape
    assert output.dtype == query.dtype
    assert max_abs_error(output, reference_attention(query, key, value)) <= TOLERANCE[dtype]


# T3：V3 的全部 tile × U 存储，以及 3 个消融变体
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sequence_length", [1, 17, 33, 129, 1000])
@pytest.mark.parametrize("tile_config", TILE_CONFIGS, ids=lambda config: f"q{config[0]}_k{config[1]}_{config[2]}")
def test_t3_v3_tiles(tile_config, sequence_length, dtype):
    block_q, block_k, u_storage = tile_config
    query, key, value = random_inputs(2, 8, sequence_length, dtype, seed=sequence_length)
    output = causal_attention(query, key, value, version="v3", block_q=block_q, block_k=block_k, u_storage=u_storage)
    assert max_abs_error(output, reference_attention(query, key, value)) <= TOLERANCE[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sequence_length", [1, 17, 33, 129, 1000])
@pytest.mark.parametrize("ablation", ABLATION_CONFIGS, ids=lambda ablation: "_".join(f"{k}={v}" for k, v in ablation.items()))
def test_t3_v3_ablations(ablation, sequence_length, dtype):
    query, key, value = random_inputs(2, 8, sequence_length, dtype, seed=sequence_length + 1)
    output = causal_attention(query, key, value, version="v3", block_q=32, block_k=32, u_storage="shared", **ablation)
    assert max_abs_error(output, reference_attention(query, key, value)) <= TOLERANCE[dtype]


@pytest.mark.parametrize("ablation", ABLATION_CONFIGS, ids=lambda ablation: "_".join(f"{k}={v}" for k, v in ablation.items()))
def test_t3_ablation_on_non_default_tile_raises(ablation):
    query, key, value = random_inputs(1, 1, 16, torch.float32)
    with pytest.raises(ValueError):
        causal_attention(query, key, value, version="v3", block_q=16, block_k=32, u_storage="shared", **ablation)
    with pytest.raises(ValueError):
        causal_attention(query, key, value, version="v3", block_q=32, block_k=32, u_storage="register", **ablation)


# T4：因果性，修改位置 t 不影响 0..t-1 行，要求逐位相同
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("version", GPU_VERSIONS + ["cpu"])
def test_t4_causality(version, dtype):
    device = "cpu" if version == "cpu" else DEVICE
    sequence_length = 129 if version == "cpu" else 1000
    query, key, value = random_inputs(2, 4, sequence_length, dtype, device=device, seed=4)
    generator = torch.Generator(device="cpu").manual_seed(44)
    position = int(torch.randint(1, sequence_length, (1,), generator=generator).item())

    output_before = causal_attention(query, key, value, version=version)
    modified_query = query.clone()
    modified_key = key.clone()
    modified_value = value.clone()
    modified_query[:, :, position] = torch.randn(modified_query[:, :, position].shape, generator=generator).to(device=device, dtype=dtype)
    modified_key[:, :, position] = torch.randn(modified_key[:, :, position].shape, generator=generator).to(device=device, dtype=dtype)
    modified_value[:, :, position] = torch.randn(modified_value[:, :, position].shape, generator=generator).to(device=device, dtype=dtype)
    output_after = causal_attention(modified_query, modified_key, modified_value, version=version)

    assert torch.equal(output_before[:, :, :position], output_after[:, :, :position])


@pytest.mark.parametrize("tile_config", TILE_CONFIGS, ids=lambda config: f"q{config[0]}_k{config[1]}_{config[2]}")
def test_t4_causality_v3_tiles(tile_config):
    block_q, block_k, u_storage = tile_config
    query, key, value = random_inputs(1, 4, 257, torch.float32, seed=5)
    position = 100
    output_before = causal_attention(query, key, value, version="v3", block_q=block_q, block_k=block_k, u_storage=u_storage)
    modified_key = key.clone()
    modified_value = value.clone()
    modified_key[:, :, position] = 3.0
    modified_value[:, :, position] = -7.0
    output_after = causal_attention(query, modified_key, modified_value, version="v3", block_q=block_q, block_k=block_k, u_storage=u_storage)
    assert torch.equal(output_before[:, :, :position], output_after[:, :, :position])


# T5：极端分数
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sequence_length", [33, 1000])
@pytest.mark.parametrize("version", GPU_VERSIONS)
def test_t5_large_scores(version, sequence_length, dtype):
    query, key, value = random_inputs(1, 8, sequence_length, torch.float32, seed=6)
    query = (query * 100.0).to(dtype)
    key = key.to(dtype)
    value = value.to(dtype)
    output = causal_attention(query, key, value, version=version)
    assert torch.isfinite(output).all()
    assert max_abs_error(output, reference_attention(query, key, value)) <= TOLERANCE[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sequence_length", [33, 1000])
@pytest.mark.parametrize("version", GPU_VERSIONS)
def test_t5_equal_scores(version, sequence_length, dtype):
    _, _, value = random_inputs(1, 8, sequence_length, dtype, seed=7)
    query = torch.zeros_like(value)
    key = torch.zeros_like(value)
    output = causal_attention(query, key, value, version=version)
    assert torch.isfinite(output).all()
    assert max_abs_error(output, reference_attention(query, key, value)) <= TOLERANCE[dtype]


# T6：与 SDPA 对比
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sequence_length", [1, 17, 128, 1000])
@pytest.mark.parametrize("version", GPU_VERSIONS)
def test_t6_matches_sdpa(version, sequence_length, dtype):
    query, key, value = random_inputs(2, 8, sequence_length, dtype, seed=8)
    output = causal_attention(query, key, value, version=version)
    expected = F.scaled_dot_product_attention(query, key, value, is_causal=True)
    assert max_abs_error(output, expected) <= TOLERANCE[dtype]


# T7：CPU C++ 实现与 float64 参考实现对比
@pytest.mark.parametrize("sequence_length", [1, 17, 64, 129, 257])
def test_t7_cpu_reference(sequence_length):
    query, key, value = random_inputs(2, 3, sequence_length, torch.float32, device="cpu", seed=9)
    output = causal_attention(query, key, value, version="cpu")
    assert max_abs_error(output, reference_attention(query, key, value)) <= 1e-6


def test_t7_cpu_reference_fp16():
    query, key, value = random_inputs(1, 2, 65, torch.float16, device="cpu", seed=10)
    output = causal_attention(query, key, value, version="cpu")
    assert output.dtype == torch.float16
    assert max_abs_error(output, reference_attention(query, key, value)) <= 1e-2


# T8：非法输入
@pytest.mark.parametrize("version", GPU_VERSIONS + ["cpu"])
def test_t8_invalid_inputs(version):
    device = "cpu" if version == "cpu" else DEVICE
    query, key, value = random_inputs(1, 2, 16, torch.float32, device=device)

    # 非 contiguous
    non_contiguous = torch.randn(1, 16, 2, 64, device=device).transpose(1, 2)
    assert not non_contiguous.is_contiguous()
    with pytest.raises(ValueError):
        causal_attention(non_contiguous, key, value, version=version)

    # D ≠ 64
    small_head = torch.randn(1, 2, 16, 32, device=device)
    with pytest.raises(ValueError):
        causal_attention(small_head, small_head, small_head, version=version)

    # dtype 不支持
    for bad_dtype in (torch.float64, torch.bfloat16, torch.int32):
        bad_query = query.to(bad_dtype)
        with pytest.raises(ValueError):
            causal_attention(bad_query, key.to(bad_dtype), value.to(bad_dtype), version=version)

    # dtype 不一致
    with pytest.raises(ValueError):
        causal_attention(query, key.half(), value, version=version)

    # 形状不一致
    longer_key = torch.randn(1, 2, 17, 64, device=device)
    with pytest.raises(ValueError):
        causal_attention(query, longer_key, value, version=version)

    # 维度数不对
    with pytest.raises(ValueError):
        causal_attention(query[0], key[0], value[0], version=version)

    # 设备不对
    other_device = DEVICE if version == "cpu" else "cpu"
    with pytest.raises(ValueError):
        causal_attention(query.to(other_device), key.to(other_device), value.to(other_device), version=version)


def test_t8_invalid_arguments():
    query, key, value = random_inputs(1, 2, 16, torch.float32)
    with pytest.raises(ValueError):
        causal_attention(query, key, value, version="v4")
    with pytest.raises(ValueError):
        causal_attention(query, key, value, version="v3", block_q=64)
    with pytest.raises(ValueError):
        causal_attention(query, key, value, version="v3", block_k=8)
    with pytest.raises(ValueError):
        causal_attention(query, key, value, version="v3", u_storage="global")
    with pytest.raises(ValueError):
        causal_attention(query, key, value, version="v3", key_pad=0, fast_path=False)

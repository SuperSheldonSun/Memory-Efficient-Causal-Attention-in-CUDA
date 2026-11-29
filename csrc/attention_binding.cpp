// pybind11 绑定：forward_v1 / forward_v2 / forward_v3 / forward_cpu
#include <torch/extension.h>

torch::Tensor attention_forward_cpu(torch::Tensor query, torch::Tensor key, torch::Tensor value);
torch::Tensor attention_forward_v1(torch::Tensor query, torch::Tensor key, torch::Tensor value);
torch::Tensor attention_forward_v2(torch::Tensor query, torch::Tensor key, torch::Tensor value);
torch::Tensor attention_forward_v3(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    int64_t block_q,
    int64_t block_k,
    bool u_in_registers,
    int64_t key_pad,
    bool fast_path,
    bool reverse_schedule);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward_cpu", &attention_forward_cpu, "causal attention, single-thread C++ reference");
    module.def("forward_v1", &attention_forward_v1, "causal attention V1: naive, three kernels");
    module.def("forward_v2", &attention_forward_v2, "causal attention V2: tiled, three kernels");
    module.def(
        "forward_v3",
        &attention_forward_v3,
        "causal attention V3: fused kernel with online softmax",
        pybind11::arg("query"),
        pybind11::arg("key"),
        pybind11::arg("value"),
        pybind11::arg("block_q"),
        pybind11::arg("block_k"),
        pybind11::arg("u_in_registers"),
        pybind11::arg("key_pad"),
        pybind11::arg("fast_path"),
        pybind11::arg("reverse_schedule"));
}

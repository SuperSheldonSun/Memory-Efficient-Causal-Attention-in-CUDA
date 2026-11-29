// 单线程 C++ 参考实现：用 double 累加，既做正确性参考，也做 CPU 计时基线
#include <torch/extension.h>

#include <cmath>
#include <limits>
#include <vector>

torch::Tensor attention_forward_cpu(torch::Tensor query, torch::Tensor key, torch::Tensor value) {
    // 基本检查（完整的参数检查在 Python 入口里做）
    TORCH_CHECK(query.device().is_cpu() && key.device().is_cpu() && value.device().is_cpu(), "cpu version expects CPU tensors");
    TORCH_CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(query.dim() == 4 && query.size(3) == 64, "expected [B, H, N, 64]");

    const int64_t batch_size = query.size(0);
    const int64_t num_heads = query.size(1);
    const int64_t sequence_length = query.size(2);
    constexpr int64_t head_dim = 64;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

    torch::Tensor output = torch::empty_like(query);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(query.scalar_type(), "attention_forward_cpu", [&] {
        const scalar_t* query_data = query.data_ptr<scalar_t>();
        const scalar_t* key_data = key.data_ptr<scalar_t>();
        const scalar_t* value_data = value.data_ptr<scalar_t>();
        scalar_t* output_data = output.data_ptr<scalar_t>();

        std::vector<double> row_weights(sequence_length);
        std::vector<double> output_row(head_dim);

        const int64_t total_heads = batch_size * num_heads;
        for (int64_t head = 0; head < total_heads; ++head) {
            const int64_t head_offset = head * sequence_length * head_dim;

            for (int64_t query_index = 0; query_index < sequence_length; ++query_index) {
                const scalar_t* query_row = query_data + head_offset + query_index * head_dim;

                // 计算可见位置 j = 0..i 的分数，同时求最大值
                double row_max = -std::numeric_limits<double>::infinity();
                for (int64_t key_index = 0; key_index <= query_index; ++key_index) {
                    const scalar_t* key_row = key_data + head_offset + key_index * head_dim;
                    double dot_product = 0.0;
                    for (int64_t d = 0; d < head_dim; ++d) {
                        double query_element = static_cast<double>(static_cast<float>(query_row[d]));
                        double key_element = static_cast<double>(static_cast<float>(key_row[d]));
                        dot_product += query_element * key_element;
                    }
                    double score = dot_product * scale;
                    row_weights[key_index] = score;
                    if (score > row_max) {
                        row_max = score;
                    }
                }

                // 求 exp(s - max) 之和
                double row_sum = 0.0;
                for (int64_t key_index = 0; key_index <= query_index; ++key_index) {
                    double shifted_exponent = std::exp(row_weights[key_index] - row_max);
                    row_weights[key_index] = shifted_exponent;
                    row_sum += shifted_exponent;
                }

                // 加权求和 V
                for (int64_t d = 0; d < head_dim; ++d) {
                    output_row[d] = 0.0;
                }
                for (int64_t key_index = 0; key_index <= query_index; ++key_index) {
                    double probability = row_weights[key_index] / row_sum;
                    const scalar_t* value_row = value_data + head_offset + key_index * head_dim;
                    for (int64_t d = 0; d < head_dim; ++d) {
                        double value_element = static_cast<double>(static_cast<float>(value_row[d]));
                        output_row[d] += probability * value_element;
                    }
                }

                // 转回输入 dtype 写出
                scalar_t* output_destination = output_data + head_offset + query_index * head_dim;
                for (int64_t d = 0; d < head_dim; ++d) {
                    output_destination[d] = static_cast<scalar_t>(static_cast<float>(output_row[d]));
                }
            }
        }
    });

    return output;
}

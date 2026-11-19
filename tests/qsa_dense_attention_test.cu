#include "homeengine/qsa_attention.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

float value_at(int kv_head, int pos, int dim) {
    return 0.25f * static_cast<float>(kv_head) +
           0.001f * static_cast<float>(pos) +
           0.00001f * static_cast<float>(dim);
}

}  // namespace

int main() {
    try {
        constexpr int batch = 1;
        constexpr int seq = 1;
        constexpr int past = 2052;
        constexpr int max_seq = 2055;
        constexpr int q_heads = 24;
        constexpr int kv_heads = 4;
        constexpr int head_dim = 256;
        constexpr int visible = past + seq;

        std::vector<__nv_bfloat16> q(q_heads * head_dim, __float2bfloat16(0.5f));
        std::vector<__nv_bfloat16> gate(q_heads * head_dim);
        std::vector<__nv_bfloat16> k(static_cast<std::size_t>(batch) * max_seq * kv_heads * head_dim,
                                      __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> v(k.size());
        std::vector<std::uint8_t> valid(max_seq, 1);
        for (int p = 0; p < max_seq; ++p) {
            valid[p] = (p % 5 != 0) ? 1 : 0;
            for (int h = 0; h < kv_heads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    const std::size_t offset = (static_cast<std::size_t>(p) * kv_heads + h) * head_dim + d;
                    v[offset] = __float2bfloat16((p >= visible) ? 50.0f : value_at(h, p, d));
                }
            }
        }
        // Give future cache entries extreme values so the causal boundary is observable.
        valid[past + 1] = 1;
        valid[past + 2] = 1;
        for (int h = 0; h < q_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                gate[static_cast<std::size_t>(h) * head_dim + d] =
                    __float2bfloat16((static_cast<float>(h) - 12.0f) * 0.1f + static_cast<float>(d) / 1024.0f);
            }
        }

        DeviceBuffer<__nv_bfloat16> d_q(q.size()), d_gate(gate.size()), d_k(k.size()), d_v(v.size()),
            d_out(q.size());
        DeviceBuffer<std::uint8_t> d_valid(valid.size());
        check(cudaMemcpy(d_q.get(), q.data(), q.size() * sizeof(q[0]), cudaMemcpyHostToDevice), "copy q");
        check(cudaMemcpy(d_gate.get(), gate.data(), gate.size() * sizeof(gate[0]), cudaMemcpyHostToDevice), "copy gate");
        check(cudaMemcpy(d_k.get(), k.data(), k.size() * sizeof(k[0]), cudaMemcpyHostToDevice), "copy k");
        check(cudaMemcpy(d_v.get(), v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice), "copy v");
        check(cudaMemcpy(d_valid.get(), valid.data(), valid.size(), cudaMemcpyHostToDevice), "copy valid mask");

        homeengine::runtime::launch_dense_causal_gqa_forward(
            d_q.get(), d_gate.get(), d_k.get(), d_v.get(), d_valid.get(), d_out.get(),
            batch, seq, past, max_seq, q_heads, kv_heads, head_dim, nullptr);
        check(cudaDeviceSynchronize(), "dense GQA synchronize");

        std::vector<__nv_bfloat16> output(q.size());
        check(cudaMemcpy(output.data(), d_out.get(), output.size() * sizeof(output[0]), cudaMemcpyDeviceToHost),
              "copy output");

        float max_abs = 0.0f;
        for (int h = 0; h < q_heads; ++h) {
            const int kv_head = h / (q_heads / kv_heads);
            int valid_count = 0;
            for (int p = 0; p < visible; ++p) valid_count += valid[p] != 0;
            for (int d = 0; d < head_dim; ++d) {
                float expected_attention = 0.0f;
                for (int p = 0; p < visible; ++p) {
                    if (valid[p] != 0) {
                        const std::size_t offset = (static_cast<std::size_t>(p) * kv_heads + kv_head) * head_dim + d;
                        expected_attention += __bfloat162float(v[offset]);
                    }
                }
                expected_attention /= static_cast<float>(valid_count);
                const float attention_bf16 = __bfloat162float(__float2bfloat16(expected_attention));
                const float gate_f = __bfloat162float(gate[static_cast<std::size_t>(h) * head_dim + d]);
                const float sigmoid_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + std::exp(-gate_f))));
                const float expected = __bfloat162float(__float2bfloat16(attention_bf16 * sigmoid_bf16));
                const float actual = __bfloat162float(output[static_cast<std::size_t>(h) * head_dim + d]);
                max_abs = std::max(max_abs, std::abs(expected - actual));
            }
        }

        if (max_abs > 0.01f) {
            throw std::runtime_error("dense GQA output mismatch: max_abs=" + std::to_string(max_abs));
        }
        std::cout << "QSA_DENSE_ATTENTION_TEST_STATUS: PASS max_abs=" << max_abs
                  << " past_len=" << past << " q_heads=" << q_heads << " kv_heads=" << kv_heads << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QSA_DENSE_ATTENTION_TEST_STATUS: FAIL " << e.what() << '\n';
        return 1;
    }
}

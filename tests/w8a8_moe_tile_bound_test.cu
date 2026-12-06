#include "homeengine/exl3_kernel.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
class DeviceArray {
public:
    explicit DeviceArray(std::size_t count) : count_(count) {
        check(cudaMalloc(&data_, count_ * sizeof(T)), "cudaMalloc");
    }
    ~DeviceArray() { (void)cudaFree(data_); }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return count_; }

    void upload(const std::vector<T>& values) {
        if (values.size() != count_) {
            throw std::invalid_argument("upload size mismatch: expected " + std::to_string(count_) +
                                        ", got " + std::to_string(values.size()));
        }
        check(cudaMemcpy(data_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }

    std::vector<T> download() const {
        std::vector<T> values(count_);
        check(cudaMemcpy(values.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        return values;
    }

private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

struct ProjectionStorage {
    ProjectionStorage(int k, int n)
        : weights(static_cast<std::size_t>(k) * n), scales(n), suh(k), svh(n), k(k), n(n) {}

    DeviceArray<std::int8_t> weights;
    DeviceArray<float> scales;
    DeviceArray<__half> suh;
    DeviceArray<__half> svh;
    int k;
    int n;

    homeengine::cuda::Exl3W8A8GpuPtrs ptrs() const {
        return {weights.data(), scales.data(), suh.data(), svh.data(), k, n};
    }
};

}  // namespace

int main() {
    try {
        constexpr int kNumTokens = 33;
        constexpr int kTopK = 1;
        constexpr int kNumExperts = 1;
        constexpr int kHidden = 2048;
        constexpr int kInter = 128;
        constexpr int kPairs = kNumTokens * kTopK;
        constexpr std::uint16_t kPoisonBf16 = 0x4228;  // 42.0

        check(cudaSetDevice(0), "cudaSetDevice");

        ProjectionStorage gate(kHidden, kInter);
        ProjectionStorage up(kHidden, kInter);
        ProjectionStorage down(kInter, kHidden);
        for (ProjectionStorage* proj : {&gate, &up, &down}) {
            proj->weights.upload(std::vector<std::int8_t>(proj->weights.size(), 1));
            const std::vector<float> scales(proj->n, 1.0F);
            const std::vector<__half> suh(proj->k, __float2half(1.0F));
            const std::vector<__half> svh(proj->n, __float2half(1.0F));
            proj->scales.upload(scales);
            proj->suh.upload(suh);
            proj->svh.upload(svh);
        }

        DeviceArray<homeengine::cuda::Exl3W8A8GpuExpertPtrs> expert_table(1);
        expert_table.upload({{gate.ptrs(), up.ptrs(), down.ptrs()}});

        DeviceArray<std::int32_t> topk_ids(kPairs);
        topk_ids.upload(std::vector<std::int32_t>(kPairs, 0));
        DeviceArray<float> topk_weights(kPairs);
        topk_weights.upload(std::vector<float>(kPairs, 1.0F));

        DeviceArray<int> exp_counts(kNumExperts), exp_offsets(kNumExperts), num_tiles(1);
        DeviceArray<int> sorted_pairs(kPairs);
        DeviceArray<homeengine::cuda::Exl3MoeTile> tiles(kPairs);
        DeviceArray<std::uint16_t> transformed(kPairs * kHidden), gate_out(kPairs * kInter);
        DeviceArray<std::uint16_t> up_out(kPairs * kInter), mid(kPairs * kInter), pair_out(kPairs * kHidden);
        DeviceArray<std::int8_t> activation_i8(kPairs * kHidden);
        DeviceArray<float> activation_scales(kPairs);
        DeviceArray<std::uint16_t> input(kNumTokens * kHidden), output(kNumTokens * kHidden);
        input.upload(std::vector<std::uint16_t>(kNumTokens * kHidden, 0x3f80));  // BF16 1.0

        const std::vector<std::uint16_t> poison(kPairs * kHidden, kPoisonBf16);
        const std::vector<std::uint16_t> poison_inter(kPairs * kInter, kPoisonBf16);
        transformed.upload(poison);
        gate_out.upload(poison_inter);
        up_out.upload(poison_inter);
        mid.upload(poison_inter);
        pair_out.upload(poison);
        output.upload(std::vector<std::uint16_t>(kNumTokens * kHidden, kPoisonBf16));

        const homeengine::cuda::Exl3W8A8MoeScratch scratch{
            exp_counts.data(), exp_offsets.data(), sorted_pairs.data(), tiles.data(), num_tiles.data(),
            transformed.data(), activation_i8.data(), activation_scales.data(), gate_out.data(),
            up_out.data(), mid.data(), pair_out.data()};
        homeengine::cuda::exl3_w8a8_moe_forward(
            input.data(), expert_table.data(), topk_ids.data(), topk_weights.data(), scratch,
            output.data(), kNumTokens, kTopK, kNumExperts, kHidden, kInter, nullptr);
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        const auto actual_tiles = num_tiles.download();
        if (actual_tiles[0] != 3) throw std::runtime_error("expected 3 route tiles for 33 pairs");
        const auto result = output.download();
        for (int token = 0; token < kNumTokens; ++token) {
            bool wrote_nonzero = false;
            for (int col = 0; col < kHidden; ++col) {
                const auto index = static_cast<std::size_t>(token) * kHidden + col;
                if (result[index] == kPoisonBf16) {
                    throw std::runtime_error("expert output was not written for token " + std::to_string(token));
                }
                wrote_nonzero = wrote_nonzero || result[index] != 0;
            }
            if (!wrote_nonzero) throw std::runtime_error("expert output is zero for token " + std::to_string(token));
        }

        std::cout << "W8A8_MOE_TILE_BOUND_TEST_STATUS: PASS (pairs=" << kPairs
                  << ", tiles=" << actual_tiles[0] << ")\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_MOE_TILE_BOUND_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}

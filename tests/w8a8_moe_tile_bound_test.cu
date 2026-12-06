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
        if (values.size() != count_) throw std::invalid_argument("upload size mismatch");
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
    DeviceArray<std::int8_t> weights{128 * 128};
    DeviceArray<float> scales{128};
    DeviceArray<__half> suh{128};
    DeviceArray<__half> svh{128};

    homeengine::cuda::Exl3W8A8GpuPtrs ptrs() const {
        return {weights.data(), scales.data(), suh.data(), svh.data(), 128, 128};
    }
};

}  // namespace

int main() {
    try {
        constexpr int kNumTokens = 33;
        constexpr int kTopK = 1;
        constexpr int kNumExperts = 1;
        constexpr int kHidden = 128;
        constexpr int kInter = 128;
        constexpr int kPairs = kNumTokens * kTopK;
        constexpr std::uint16_t kPoisonBf16 = 0x4228;  // 42.0

        check(cudaSetDevice(0), "cudaSetDevice");

        ProjectionStorage gate;
        ProjectionStorage up;
        ProjectionStorage down;
        for (ProjectionStorage* proj : {&gate, &up, &down}) {
            check(cudaMemset(proj->weights.data(), 0, proj->weights.size() * sizeof(std::int8_t)), "zero weights");
            const std::vector<float> scales(kHidden, 1.0F);
            const std::vector<__half> had_scales(kHidden, __float2half(1.0F));
            proj->scales.upload(scales);
            proj->suh.upload(had_scales);
            proj->svh.upload(had_scales);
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
        transformed.upload(poison);
        gate_out.upload(poison);
        up_out.upload(poison);
        mid.upload(poison);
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
            for (int col = 0; col < kHidden; ++col) {
                const auto index = static_cast<std::size_t>(token) * kHidden + col;
                if (result[index] != 0) {
                    throw std::runtime_error("zero expert output was not written for token " + std::to_string(token));
                }
            }
        }

        std::cout << "W8A8_MOE_TILE_BOUND_TEST_STATUS: PASS (pairs=" << kPairs
                  << ", tiles=" << actual_tiles[0] << ")\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_MOE_TILE_BOUND_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}

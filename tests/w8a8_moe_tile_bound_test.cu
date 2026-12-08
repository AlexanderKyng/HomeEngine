#include "homeengine/exl3_kernel.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

void test_m1_multi_expert_duplicate_routes() {
    constexpr int kNumExperts = 2;
    constexpr int kBatchTokens = 3;
    constexpr int kM1TopK = 3;
    constexpr int kPairs = 3;
    constexpr int kHidden = 128;
    constexpr int kInter = 128;
    constexpr std::uint16_t kPoisonBf16 = 0x4228;

    ProjectionStorage gate0(kHidden, kInter), up0(kHidden, kInter), down0(kInter, kHidden);
    ProjectionStorage gate1(kHidden, kInter), up1(kHidden, kInter), down1(kInter, kHidden);
    const auto initialize = [](ProjectionStorage& proj, int expert, int projection) {
        std::vector<std::int8_t> weights(proj.weights.size());
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const int value = static_cast<int>((i * 13 + i / 7 + expert * 17 + projection * 5) % 31) - 15;
            weights[i] = static_cast<std::int8_t>(value);
        }
        std::vector<float> scales(proj.n);
        std::vector<__half> suh(proj.k), svh(proj.n);
        for (int i = 0; i < proj.n; ++i) {
            scales[i] = 0.25F + static_cast<float>((i + expert + projection) % 5) * 0.125F;
            svh[i] = __float2half(0.5F + static_cast<float>((i + expert + projection) % 3) * 0.25F);
        }
        for (int i = 0; i < proj.k; ++i) {
            suh[i] = __float2half(0.75F + static_cast<float>((i + expert + projection) % 3) * 0.125F);
        }
        proj.weights.upload(weights);
        proj.scales.upload(scales);
        proj.suh.upload(suh);
        proj.svh.upload(svh);
    };
    initialize(gate0, 0, 0);
    initialize(up0, 0, 1);
    initialize(down0, 0, 2);
    initialize(gate1, 1, 0);
    initialize(up1, 1, 1);
    initialize(down1, 1, 2);

    DeviceArray<homeengine::cuda::Exl3W8A8GpuExpertPtrs> expert_table(kNumExperts);
    expert_table.upload({{gate0.ptrs(), up0.ptrs(), down0.ptrs()},
                         {gate1.ptrs(), up1.ptrs(), down1.ptrs()}});
    DeviceArray<std::int32_t> topk_ids(kPairs);
    topk_ids.upload({0, 1, 0});
    DeviceArray<float> topk_weights(kPairs);
    topk_weights.upload({1.0F, 1.0F, 1.0F});

    DeviceArray<int> exp_counts(kNumExperts), exp_offsets(kNumExperts), num_tiles(1);
    DeviceArray<int> sorted_pairs(kPairs);
    DeviceArray<homeengine::cuda::Exl3MoeTile> tiles(kPairs);
    DeviceArray<std::uint16_t> transformed(kPairs * kHidden), gate_out(kPairs * kInter);
    DeviceArray<std::uint16_t> up_out(kPairs * kInter), mid(kPairs * kInter), pair_out(kPairs * kHidden);
    DeviceArray<std::int8_t> activation_i8(kPairs * kHidden);
    DeviceArray<float> activation_scales(kPairs);
    DeviceArray<std::uint16_t> input(kPairs * kHidden), output(kPairs * kHidden);

    std::vector<std::uint16_t> input_rows(kPairs * kHidden);
    for (int token = 0; token < kBatchTokens; ++token) {
        for (int col = 0; col < kHidden; ++col) {
            input_rows[static_cast<std::size_t>(token) * kHidden + col] =
                static_cast<std::uint16_t>(col % 2 == 0 ? 0x3f80 : 0xbf00);
        }
    }
    input.upload(input_rows);

    const std::vector<std::uint16_t> poison(kPairs * kHidden, kPoisonBf16);
    const std::vector<std::uint16_t> poison_inter(kPairs * kInter, kPoisonBf16);
    const homeengine::cuda::Exl3W8A8MoeScratch scratch{
        exp_counts.data(), exp_offsets.data(), sorted_pairs.data(), tiles.data(), num_tiles.data(),
        transformed.data(), activation_i8.data(), activation_scales.data(), gate_out.data(),
        up_out.data(), mid.data(), pair_out.data()};

    output.upload(poison);
    transformed.upload(poison);
    gate_out.upload(poison_inter);
    up_out.upload(poison_inter);
    mid.upload(poison_inter);
    pair_out.upload(poison);
    activation_scales.upload(std::vector<float>(kPairs, -1.0F));
    homeengine::cuda::exl3_w8a8_moe_forward(
        input.data(), expert_table.data(), topk_ids.data(), topk_weights.data(), scratch,
        output.data(), kBatchTokens, 1, kNumExperts, kHidden, kInter, nullptr);
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize for batched multi-expert reference");
    const auto expected_pairs = pair_out.download();

    output.upload(poison);
    transformed.upload(poison);
    gate_out.upload(poison_inter);
    up_out.upload(poison_inter);
    mid.upload(poison_inter);
    pair_out.upload(poison);
    activation_scales.upload(std::vector<float>(kPairs, -1.0F));
    topk_weights.upload({0.25F, 0.5F, 0.25F});
    homeengine::cuda::exl3_w8a8_moe_forward(
        input.data(), expert_table.data(), topk_ids.data(), topk_weights.data(), scratch,
        output.data(), 1, kM1TopK, kNumExperts, kHidden, kInter, nullptr);
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize for M=1 duplicate routes");

    const auto actual_tiles = num_tiles.download();
    if (actual_tiles[0] != kPairs) throw std::runtime_error("expected one direct route tile per M=1 pair");
    const auto actual_sorted = sorted_pairs.download();
    const auto actual_route_tiles = tiles.download();
    for (int pair = 0; pair < kPairs; ++pair) {
        if (actual_sorted[pair] != pair || actual_route_tiles[pair].exp_id != (pair == 1 ? 1 : 0) ||
            actual_route_tiles[pair].sorted_start != pair || actual_route_tiles[pair].len != 1) {
            throw std::runtime_error("M=1 direct route tile does not preserve pair ordering and expert IDs");
        }
    }
    const auto actual_pairs = pair_out.download();
    for (int pair = 0; pair < kPairs; ++pair) {
        for (int col = 0; col < kHidden; ++col) {
            const auto index = static_cast<std::size_t>(pair) * kHidden + col;
            if (actual_pairs[index] != expected_pairs[index]) {
                throw std::runtime_error("M=1 multi-expert DP4A differs from batched IMMA at pair " +
                                         std::to_string(pair) + ", column " + std::to_string(col));
            }
        }
    }
    const auto weighted_output = output.download();
    const auto bf16_to_float = [](std::uint16_t value) {
        const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
        float result = 0.0F;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    };
    for (int col = 0; col < kHidden; ++col) {
        const auto pair_value = [&](int pair) {
            const auto index = static_cast<std::size_t>(pair) * kHidden + col;
            return bf16_to_float(expected_pairs[index]);
        };
        const float expected = 0.25F * pair_value(0) + 0.5F * pair_value(1) + 0.25F * pair_value(2);
        const float actual = bf16_to_float(weighted_output[col]);
        const float tolerance = std::max(0.01F, std::abs(expected) * 0.005F);
        if (std::abs(actual - expected) > tolerance) {
            throw std::runtime_error("M=1 weighted output mismatch at column " + std::to_string(col));
        }
    }
    for (std::size_t index = kHidden; index < weighted_output.size(); ++index) {
        if (weighted_output[index] != kPoisonBf16) {
            throw std::runtime_error("M=1 weighted reduce overwrote an unused output row");
        }
    }
}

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
            std::vector<std::int8_t> weights(proj->weights.size());
            for (std::size_t i = 0; i < weights.size(); ++i) {
                const int value = static_cast<int>((i * 13 + i / 7) % 31) - 15;
                weights[i] = static_cast<std::int8_t>(value);
            }
            proj->weights.upload(weights);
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
        const auto route_tiles = tiles.download();
        if (actual_tiles[0] < 1) throw std::runtime_error("expected at least 1 route tile for 33 pairs");
        int covered_pairs = 0;
        for (int t = 0; t < actual_tiles[0]; ++t) {
            covered_pairs += route_tiles[static_cast<std::size_t>(t)].len;
        }
        if (covered_pairs != kPairs) {
            throw std::runtime_error("route tiles covered " + std::to_string(covered_pairs) +
                                     " pairs, expected " + std::to_string(kPairs));
        }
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

        output.upload(std::vector<std::uint16_t>(kNumTokens * kHidden, kPoisonBf16));
        homeengine::cuda::exl3_w8a8_moe_forward(
            input.data(), expert_table.data(), topk_ids.data(), topk_weights.data(), scratch,
            output.data(), 1, kTopK, kNumExperts, kHidden, kInter, nullptr);
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize after M=1 DP4A");
        const auto single_row = output.download();
        for (int col = 0; col < kHidden; ++col) {
            if (single_row[col] != result[col]) {
                throw std::runtime_error("M=1 DP4A differs from batched IMMA at column " + std::to_string(col));
            }
        }

        std::cout << "W8A8_MOE_TILE_BOUND_TEST_STATUS: PASS (pairs=" << kPairs
                  << ", tiles=" << actual_tiles[0] << ", M=1 DP4A parity=PASS)\n";
        test_m1_multi_expert_duplicate_routes();
        std::cout << "W8A8_MOE_M1_MULTI_EXPERT_STATUS: PASS (experts=2, duplicates=2, sorted offset=2)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_MOE_TILE_BOUND_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}

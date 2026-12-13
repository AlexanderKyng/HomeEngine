// The router gate must give a row the same logits whatever the launch width, because
// expert selection is a discrete read of those logits: a row that picks a different expert
// when it rides in a wider batch changes the model, not just the rounding. The gate is
// also checked against a float64 reference so invariance cannot be satisfied by being
// consistently wrong.
//
// The legacy cuBLASLt path is measured next to it, without assertions: it picks its tile
// from M, so its reduction tree moves with the batch and it is the reason the router has a
// width-invariant path at all. What it costs per logit is reported here rather than
// asserted, since it is cuBLASLt's choice and not a property of this code.

#include "homeengine/ops.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using homeengine::cuda::kRouterGateMaxRows;

constexpr int kExperts = 256;
constexpr int kHidden = 2048;
constexpr int kTopK = 8;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::fprintf(stderr, "MOE_ROUTER_WIDTH_INVARIANCE_TEST_STATUS: FAIL\n");
        std::exit(1);
    }
}

// Fixed sequence: the test must not depend on the platform RNG.
struct Rng {
    std::uint64_t state = 0x9e3779b97f4a7c15ull;
    float next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<float>((state >> 40) & 0xFFFFFFu) / static_cast<float>(1 << 24) - 0.5f;
    }
    float gauss() { return (next() + next() + next() + next()) * 1.7320508f; }
};

std::uint16_t to_bf16_bits(float value) {
    const __nv_bfloat16 converted = __float2bfloat16_rn(value);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &converted, sizeof(bits));
    return bits;
}

float from_bf16_bits(std::uint16_t bits) {
    __nv_bfloat16 value;
    std::memcpy(&value, &bits, sizeof(bits));
    return __bfloat162float(value);
}

}  // namespace

int main() {
    static_assert(kRouterGateMaxRows == 8, "this test sweeps widths 1..8");

    Rng rng;
    std::vector<std::uint16_t> host_a(static_cast<std::size_t>(kRouterGateMaxRows) * kHidden);
    std::vector<std::uint16_t> host_w(static_cast<std::size_t>(kExperts) * kHidden);
    for (auto& value : host_a) value = to_bf16_bits(rng.gauss());
    // Gate weights are small in the real checkpoint (mean |w| ~ 0.02); the shape of the
    // distribution matters only for which experts are near a tie, not for invariance.
    for (auto& value : host_w) value = to_bf16_bits(rng.gauss() * 0.03f);

    void* dev_a = nullptr;
    void* dev_w = nullptr;
    float* dev_out = nullptr;
    std::int32_t* dev_ids = nullptr;
    float* dev_weights_f32 = nullptr;
    void* dev_weights_bf16 = nullptr;
    const std::size_t rows = kRouterGateMaxRows;
    check(cudaMalloc(&dev_a, host_a.size() * sizeof(std::uint16_t)), "a");
    check(cudaMalloc(&dev_w, host_w.size() * sizeof(std::uint16_t)), "w");
    check(cudaMalloc(&dev_out, rows * kExperts * sizeof(float)), "out");
    check(cudaMalloc(&dev_ids, rows * kTopK * sizeof(std::int32_t)), "ids");
    check(cudaMalloc(&dev_weights_f32, rows * kTopK * sizeof(float)), "weights");
    check(cudaMalloc(&dev_weights_bf16, rows * kTopK * sizeof(std::uint16_t)), "weights bf16");
    check(cudaMemcpy(dev_a, host_a.data(), host_a.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice), "copy a");
    check(cudaMemcpy(dev_w, host_w.data(), host_w.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice), "copy w");

    // Reference: the same dot products in float64, so the kernel is judged on values and
    // not only on repeating itself.
    std::vector<double> reference(rows * kExperts, 0.0);
    for (int r = 0; r < kRouterGateMaxRows; ++r) {
        for (int e = 0; e < kExperts; ++e) {
            double sum = 0.0;
            for (int k = 0; k < kHidden; ++k) {
                sum += static_cast<double>(from_bf16_bits(host_a[static_cast<std::size_t>(r) * kHidden + k])) *
                       static_cast<double>(from_bf16_bits(host_w[static_cast<std::size_t>(e) * kHidden + k]));
            }
            reference[static_cast<std::size_t>(r) * kExperts + e] = sum;
        }
    }

    // Width 1 first: every row computed alone, with the same kernel the engine launches.
    // It is the shape every wider launch has to reproduce.
    std::vector<float> alone(rows * kExperts);
    for (int r = 0; r < kRouterGateMaxRows; ++r) {
        check(cudaMemset(dev_out, 0, rows * kExperts * sizeof(float)), "zero");
        homeengine::cuda::moe_router_gate_f32(
            static_cast<const char*>(dev_a) + static_cast<std::size_t>(r) * kHidden * sizeof(std::uint16_t),
            dev_w, dev_out, 1, kExperts, kHidden, nullptr);
        check(cudaDeviceSynchronize(), "sync");
        check(cudaMemcpy(alone.data() + static_cast<std::size_t>(r) * kExperts, dev_out,
                         kExperts * sizeof(float), cudaMemcpyDeviceToHost),
              "copy width 1");
    }

    double reference_error = 0.0, reference_norm = 0.0;
    for (int r = 0; r < kRouterGateMaxRows; ++r) {
        for (int e = 0; e < kExperts; ++e) {
            const std::size_t idx = static_cast<std::size_t>(r) * kExperts + e;
            reference_error = std::max(reference_error, std::fabs(static_cast<double>(alone[idx]) - reference[idx]));
            reference_norm = std::max(reference_norm, std::fabs(reference[idx]));
        }
    }
    std::printf("float64 reference: worst |dlogit| %.3e on |logit| up to %.3f\n",
                reference_error, reference_norm);
    // FP32 accumulation of 2048 exact products: the floor is a few ULP of the result.
    require(reference_error <= 1e-4 * std::max(1.0, reference_norm),
            "gate logits track the float64 reference");

    // Invariance: every row, every width up to the cap, bit for bit.
    int compared_rows = 0;
    for (int width = 2; width <= kRouterGateMaxRows; ++width) {
        check(cudaMemset(dev_out, 0, rows * kExperts * sizeof(float)), "zero");
        homeengine::cuda::moe_router_gate_f32(dev_a, dev_w, dev_out, width, kExperts, kHidden, nullptr);
        check(cudaDeviceSynchronize(), "sync");
        std::vector<float> batched(static_cast<std::size_t>(width) * kExperts);
        check(cudaMemcpy(batched.data(), dev_out, batched.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy batched");
        float worst = 0.0f;
        for (int r = 0; r < width; ++r) {
            for (int e = 0; e < kExperts; ++e) {
                const float got = batched[static_cast<std::size_t>(r) * kExperts + e];
                const float want = alone[static_cast<std::size_t>(r) * kExperts + e];
                worst = std::max(worst, std::fabs(got - want));
                ++compared_rows;
            }
        }
        std::printf("width %d vs width 1: %d logits, worst |dlogit| %.3e\n", width, width * kExperts,
                    static_cast<double>(worst));
        require(worst == 0.0f, "gate logits are identical at every width");
    }

    // The same through the top-k, which is what actually names the experts. Each row is
    // compared against what it selected on its own, so a difference is the batch and not a
    // different row.
    auto topk_rows = [&](const float* logits, int width, std::vector<std::int32_t>& ids,
                         std::vector<float>& weights) {
        check(cudaMemcpy(dev_out, logits, static_cast<std::size_t>(width) * kExperts * sizeof(float),
                         cudaMemcpyHostToDevice), "stage logits");
        homeengine::cuda::moe_router_topk_softmax_f32(dev_out, dev_ids, dev_weights_f32,
                                                      dev_weights_bf16, width, kExperts, kTopK, true,
                                                      nullptr);
        check(cudaDeviceSynchronize(), "sync");
        ids.resize(static_cast<std::size_t>(width) * kTopK);
        weights.resize(ids.size());
        check(cudaMemcpy(ids.data(), dev_ids, ids.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
              "ids");
        check(cudaMemcpy(weights.data(), dev_weights_f32, weights.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "weights");
    };
    std::vector<std::int32_t> ids_alone;
    std::vector<float> weights_alone;
    for (int r = 0; r < kRouterGateMaxRows; ++r) {
        std::vector<std::int32_t> ids;
        std::vector<float> weights;
        topk_rows(alone.data() + static_cast<std::size_t>(r) * kExperts, 1, ids, weights);
        if (r == 0) {
            std::printf("row 0 selects on its own:");
            for (int k = 0; k < kTopK; ++k) std::printf(" %d", ids[static_cast<std::size_t>(k)]);
            std::printf("\n");
        }
        ids_alone.insert(ids_alone.end(), ids.begin(), ids.end());
        weights_alone.insert(weights_alone.end(), weights.begin(), weights.end());
    }

    for (int width = 2; width <= kRouterGateMaxRows; ++width) {
        std::vector<std::int32_t> ids;
        std::vector<float> weights;
        topk_rows(alone.data(), width, ids, weights);
        int id_differences = 0;
        int weight_differences = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] != ids_alone[i]) ++id_differences;
            if (weights[i] != weights_alone[i]) ++weight_differences;
        }
        std::printf("width %d expert selection: %d id differences, %d weight differences\n", width,
                    id_differences, weight_differences);
        require(id_differences == 0 && weight_differences == 0,
                "expert selection is identical at every width");
    }

    // Informational for widths >= 2, but a hard requirement at width 1: the single-row path
    // used to be the bespoke GEMV of `linear_to_f32`, and the new kernel keeps its tree, so
    // no already-qualified single-sequence result may move. Widths >= 2 change because
    // cuBLASLt retunes per M, which is the defect this kernel exists to remove.
    homeengine::cuda::CublasBf16Gemm gemm(0, 32ull * 1024 * 1024);
    std::vector<float> legacy_one(kExperts);
    for (int width = 1; width <= kRouterGateMaxRows; ++width) {
        check(cudaMemset(dev_out, 0, rows * kExperts * sizeof(float)), "zero");
        if (width == 1) {
            bool identical = true;
            for (int r = 0; r < kRouterGateMaxRows; ++r) {
                gemm.linear_to_f32(
                    static_cast<const char*>(dev_a) + static_cast<std::size_t>(r) * kHidden * sizeof(std::uint16_t),
                    dev_w, dev_out, 1, kExperts, kHidden, nullptr);
                check(cudaDeviceSynchronize(), "sync");
                check(cudaMemcpy(legacy_one.data(), dev_out, kExperts * sizeof(float),
                                 cudaMemcpyDeviceToHost), "copy legacy one");
                for (int e = 0; e < kExperts; ++e) {
                    if (legacy_one[e] != alone[static_cast<std::size_t>(r) * kExperts + e]) identical = false;
                }
            }
            std::printf("width 1 reproduces the single-row GEMV: %s\n", identical ? "bit-identical" : "DIFFERS");
            require(identical, "a width-1 launch keeps the single-row numerics");
            continue;
        }
        check(cudaMemset(dev_out, 0, rows * kExperts * sizeof(float)), "zero");
        gemm.linear_to_f32(dev_a, dev_w, dev_out, width, kExperts, kHidden, nullptr);
        check(cudaDeviceSynchronize(), "sync");
        std::vector<float> legacy(static_cast<std::size_t>(width) * kExperts);
        check(cudaMemcpy(legacy.data(), dev_out, legacy.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "copy legacy");
        double worst = 0.0;
        int differing_rows = 0;
        for (int r = 0; r < width; ++r) {
            double row_worst = 0.0;
            for (int e = 0; e < kExperts; ++e) {
                row_worst = std::max(row_worst, std::fabs(
                    static_cast<double>(legacy[static_cast<std::size_t>(r) * kExperts + e]) -
                    alone[static_cast<std::size_t>(r) * kExperts + e]));
            }
            if (row_worst != 0.0) ++differing_rows;
            worst = std::max(worst, row_worst);
        }
        std::printf("legacy cuBLASLt gate, width %d vs the invariant path: %d/%d rows differ, "
                    "worst |dlogit| %.3e\n", width, differing_rows, width, worst);
    }

    // A width above the cap must be refused rather than silently truncate a row.
    bool refused = false;
    try {
        homeengine::cuda::moe_router_gate_f32(dev_a, dev_w, dev_out, kRouterGateMaxRows + 1,
                                              kExperts, kHidden, nullptr);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "widths above the cap are rejected");

    check(cudaFree(dev_a), "free");
    check(cudaFree(dev_w), "free");
    check(cudaFree(dev_out), "free");
    check(cudaFree(dev_ids), "free");
    check(cudaFree(dev_weights_f32), "free");
    check(cudaFree(dev_weights_bf16), "free");
    std::printf("MOE_ROUTER_WIDTH_INVARIANCE_TEST_STATUS: PASS\n");
    return 0;
}

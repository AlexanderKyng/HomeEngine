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

// One token's 256 router logits, recorded from the campaign that failed (LIN-79, case 4K_w4,
// row 1, step 17, layer 16). Random logits do not reach this case: at this row the two top-k
// authors' softmax normalisers differ by one float32 ULP, which puts one normalised weight on a
// bf16 rounding boundary and moves it by a whole bf16 step. It is kept as bits so the value the
// divergence was measured on cannot drift with a decimal rendering.
static const std::uint32_t kBoundaryLogitsBits[kExperts] = {
    0xc0bc0777u, 0xc0ae66f6u, 0xc0b1062au, 0xc0b7fb82u, 0xc0b5b347u, 0xc0da80ccu,
    0xc0b0bf63u, 0xc09dba47u, 0xc0ad52fau, 0xc0bad0d4u, 0xc09e6f04u, 0xc0aaf60au,
    0xc0b0918eu, 0xc09d3bfau, 0xc0a5976au, 0xc08c3d02u, 0xc0a0bdbau, 0xc0a77594u,
    0xc0ae449eu, 0xc0ce764fu, 0xc0d19f7du, 0xc0dccdcfu, 0xc0abcef6u, 0xc0a1e858u,
    0xc0a65974u, 0xc09f2b9au, 0xc0a539b4u, 0xc0c3806du, 0xc0b39b04u, 0xc0b163e0u,
    0xc0aed0f4u, 0xc0aa3054u, 0xc0b2cba2u, 0xc0c3d8abu, 0xc0ac40e6u, 0xc0970b14u,
    0xc096d1c2u, 0xc0bda24du, 0xc0bc840du, 0xc09e487au, 0xc0ab3f23u, 0xc09f30a8u,
    0xc0a5e969u, 0xc0d4f410u, 0xc08d30deu, 0xc0b92b8fu, 0xc0a3ab85u, 0xc0b9ed0eu,
    0xc0a514f2u, 0xc0b312f2u, 0xc0ac6c12u, 0xc0accb59u, 0xc0ac8164u, 0xc0a63d2cu,
    0xc0e81ab2u, 0xc0aabfc4u, 0xc0a6cc48u, 0xc09cdc4au, 0xc0a5402eu, 0xc0cd86eeu,
    0xc0af10dau, 0xc0d27218u, 0xc0a52418u, 0xc0a66d89u, 0xc0d70908u, 0xc0ac0116u,
    0xc0ce064au, 0xc09f9228u, 0xc0afd9b6u, 0xc0a0896eu, 0xc0aa626cu, 0xc0a6f6f7u,
    0xc0b096ebu, 0xc0aa6914u, 0xc0b2cc00u, 0xc0bafbddu, 0xc09e772fu, 0xc0c156e8u,
    0xc09e4a26u, 0xc0b1bdb6u, 0xc0af0ec8u, 0xc0aeff56u, 0xc0a5f32fu, 0xc09d047fu,
    0xc0c3100eu, 0xc0a6bd5cu, 0xc0b26064u, 0xc0af95d6u, 0xc0bb196eu, 0xc0aa1a86u,
    0xc09e1954u, 0xc0b1044cu, 0xc0add0d5u, 0xc0b0154eu, 0xc0b386beu, 0xc0a02316u,
    0xc0adb655u, 0xc0ba8a44u, 0xc0d1969cu, 0xc0975052u, 0xc0d6c58fu, 0xc0c7fcd4u,
    0xc0a3dbfeu, 0xc0c5a01au, 0xc0abafccu, 0xc098ed99u, 0xc0b23429u, 0xc0a842c4u,
    0xc0aa0735u, 0xc0b70db3u, 0xc0bb1aaau, 0xc09e2c74u, 0xc0c4e944u, 0xc0ceb01cu,
    0xc0a25eacu, 0xc0a4a752u, 0xc0ac1fceu, 0xc0a5a86du, 0xc0a69e34u, 0xc09fdee3u,
    0xc0bfab1au, 0xc0ac1b74u, 0xc0c63647u, 0xc0969afeu, 0xc0a6d904u, 0xc09e5b68u,
    0xc0b0b1bcu, 0xc09ffc74u, 0xc088c3f5u, 0xc0a9a4b8u, 0xc0ce3935u, 0xc09ee8efu,
    0xc0a84a45u, 0xc0a8762fu, 0xc0af0d5cu, 0xc0989fb0u, 0xc0c64c67u, 0xc09ca379u,
    0xc0a9dfb9u, 0xc0a20bddu, 0xc0a8c812u, 0xc0aaea8du, 0xc08ffe76u, 0xc0b0873eu,
    0xc0bc2723u, 0xc0b457f9u, 0xc0a86534u, 0xc0c36d95u, 0xc0a2c04eu, 0xc0bdac0au,
    0xc0bc285au, 0xc099db68u, 0xc0a4bcfcu, 0xc0c01072u, 0xc0ae01d1u, 0xc0c36f9bu,
    0xc0bae874u, 0xc0e581feu, 0xc090d930u, 0xc0ad51eau, 0xc0afbff4u, 0xc092066eu,
    0xc0b31cb0u, 0xc0da670au, 0xc0a8da84u, 0xc0a212d8u, 0xc0a0ddb4u, 0xc0bcf05cu,
    0xc0c50dd4u, 0xc0a3f29au, 0xc0a1809eu, 0xc0ac7840u, 0xc09d56afu, 0xc09a1a42u,
    0xc08f097cu, 0xc0ab30f2u, 0xc08b903du, 0xc099ae17u, 0xc0b3a9bau, 0xc0a6b70fu,
    0xc0d76476u, 0xc0ab01c4u, 0xc0a11050u, 0xc0b26d67u, 0xc0be3c3eu, 0xc0a64b3eu,
    0xc0aa9868u, 0xc0a2f270u, 0xc0accef6u, 0xc0af8690u, 0xc0a05788u, 0xc0a24a74u,
    0xc0a0495fu, 0xc09cd8fau, 0xc0cecd62u, 0xc0b69f82u, 0xc0ad7a2cu, 0xc0a24d50u,
    0xc09892eeu, 0xc0cfa51eu, 0xc0ab1346u, 0xc0d370ffu, 0xc0a74412u, 0xc0b74812u,
    0xc0a86c8au, 0xc0a9aa29u, 0xc09a8fceu, 0xc0a22ca5u, 0xc0d90a32u, 0xc0ba17c6u,
    0xc0aff4dau, 0xc0a812b6u, 0xc0a67328u, 0xc0a7b09fu, 0xc0984689u, 0xc0b3f780u,
    0xc0afc754u, 0xc0b2d89cu, 0xc0af5c58u, 0xc0aaf1deu, 0xc0aa3d16u, 0xc09a54ecu,
    0xc0b0dd84u, 0xc0a13079u, 0xc0aba3a5u, 0xc0ab8ce7u, 0xc0ae31d0u, 0xc0aa456cu,
    0xc0af4abau, 0xc0ad7665u, 0xc0bd2f00u, 0xc0bf5713u, 0xc0aab674u, 0xc0a9498au,
    0xc0ae6e0au, 0xc0b06feeu, 0xc0aff44au, 0xc0b926b6u, 0xc0a546afu, 0xc099080au,
    0xc0af2edcu, 0xc0a195cau, 0xc0b36f9du, 0xc0c08d6eu, 0xc0abd97au, 0xc0a5e40cu,
    0xc0b66529u, 0xc0a204dau, 0xc0a1646au, 0xc0b0cffcu, 0xc0ae5699u, 0xc0a640d4u,
    0xc0a6e995u, 0xc0a75f1eu, 0xc0bc58c2u, 0xc0b963a2u,
};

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

    // The same through one recorded row, where the normalisers disagree by a ULP. Width 1 is the
    // reference: it is the arithmetic every mono result was qualified on, so the wider launches
    // have to reproduce it, not the other way round.
    {
        std::vector<float> boundary(kRouterGateMaxRows * kExperts);
        for (int r = 0; r < kRouterGateMaxRows; ++r) {
            for (int e = 0; e < kExperts; ++e) {
                const std::uint32_t bits_value = kBoundaryLogitsBits[e];
                float value = 0.0f;
                std::memcpy(&value, &bits_value, sizeof(value));
                boundary[static_cast<std::size_t>(r) * kExperts + e] = value;
            }
        }
        std::vector<std::int32_t> ids_ref;
        std::vector<float> weights_ref;
        topk_rows(boundary.data(), 1, ids_ref, weights_ref);
        for (int width = 2; width <= kRouterGateMaxRows; ++width) {
            std::vector<std::int32_t> ids;
            std::vector<float> weights;
            topk_rows(boundary.data(), width, ids, weights);
            int id_differences = 0;
            int weight_differences = 0;
            for (int r = 0; r < width; ++r) {
                for (int k = 0; k < kTopK; ++k) {
                    const std::size_t i = static_cast<std::size_t>(r) * kTopK + static_cast<std::size_t>(k);
                    if (ids[i] != ids_ref[static_cast<std::size_t>(k)]) ++id_differences;
                    if (weights[i] != weights_ref[static_cast<std::size_t>(k)]) ++weight_differences;
                }
            }
            std::printf("recorded row, width %d: %d id differences, %d weight differences\n", width,
                        id_differences, weight_differences);
            require(id_differences == 0 && weight_differences == 0,
                    "the recorded row selects and weights its experts identically at every width");
        }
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

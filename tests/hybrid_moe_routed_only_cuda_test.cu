#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/exl3_kernel.hpp"
#include "homeengine/hybrid_moe.hpp"
#include "homeengine/moe_ep_aggregation_reference.hpp"
#include "homeengine/moe_ep_placement.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/tensor.hpp"
#include "homeengine/w4a16_expert.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using homeengine::cuda::CublasBf16Gemm;
using homeengine::cuda::CudaStream;
using homeengine::cuda::DeviceBufferPool;
using homeengine::cuda::DeviceTensor;
using homeengine::cuda::Exl3GpuExpertPtrs;
using homeengine::cuda::Exl3MoeTile;
using homeengine::cuda::PinnedHostBuffer;
using homeengine::cuda::cuda_check;
using homeengine::runtime::HybridMoeExecutor;
using homeengine::runtime::HybridMoeRankProperties;
using homeengine::runtime::MoeAggregationInputs;
using homeengine::runtime::MoeAggregationPrecision;
using homeengine::runtime::MoeEpPlacementPlan;
using homeengine::runtime::OwnedGpuExl3Expert;
using homeengine::runtime::OwnedGpuExl3Projection;
using homeengine::runtime::SharedExpertExecParams;
using homeengine::runtime::TokenRoutingPlan;
using homeengine::runtime::bf16_to_float;
using homeengine::runtime::compare_vectors;
using homeengine::runtime::evaluate_moe_ep2;
using homeengine::runtime::float_to_bf16_rne;
using homeengine::runtime::kInvalidLocalExpertId;

constexpr int kLocalExperts = 128;
constexpr int kGlobalExperts = 256;
constexpr int kTopK = 8;
constexpr int kHiddenDim = 2048;
constexpr int kInterDim = 512;
constexpr int kMaxTokens = 32;
constexpr int kExl3Bpw = 6;
constexpr int kTileU16 = 16 * kExl3Bpw;  // 96 uint16 words per 16x16 tile

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

std::uint16_t f32_to_fp16_bits(float v) noexcept {
    const __half h = __float2half_rn(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float fp16_bits_to_f32(std::uint16_t bits) noexcept {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

bool is_bf16_finite(std::uint16_t bits) noexcept {
    return (bits & 0x7F80u) != 0x7F80u;
}

std::vector<double> bf16_bits_to_f64_vec(const std::vector<std::uint16_t>& src) {
    std::vector<double> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (!is_bf16_finite(src[i])) {
            throw std::runtime_error("Non-finite BF16 output detected at index " + std::to_string(i));
        }
        out[i] = static_cast<double>(bf16_to_float(src[i]));
    }
    return out;
}

int bf16_ulp_distance(std::uint16_t a, std::uint16_t b) noexcept {
    if (a == b) {
        return 0;
    }
    const auto to_ordered = [](std::uint16_t bits) -> std::int32_t {
        const std::int32_t s = static_cast<std::int16_t>(bits);
        return (s < 0) ? (static_cast<std::int32_t>(0x8000) - static_cast<std::int32_t>(bits))
                       : static_cast<std::int32_t>(bits);
    };
    return std::abs(to_ordered(a) - to_ordered(b));
}

void verify_no_nan_or_inf(const std::vector<std::uint16_t>& buf, const std::string& label) {
    for (std::size_t i = 0; i < buf.size(); ++i) {
        if (!is_bf16_finite(buf[i])) {
            std::ostringstream oss;
            oss << label << ": non-finite BF16 bits=0x" << std::hex << buf[i]
                << std::dec << " at index " << i;
            throw std::runtime_error(oss.str());
        }
    }
}

void verify_exact_pos_zero_rows(const std::vector<std::uint16_t>& buf,
                                int num_tokens,
                                const std::vector<int>& zero_local_rows,
                                const std::string& label) {
    for (int tok : zero_local_rows) {
        require(tok >= 0 && tok < num_tokens, label + ": invalid zero_local_row index");
        const std::size_t base = static_cast<std::size_t>(tok) * kHiddenDim;
        for (int col = 0; col < kHiddenDim; ++col) {
            const std::uint16_t bits = buf[base + static_cast<std::size_t>(col)];
            if (bits != 0x0000u) {
                std::ostringstream oss;
                oss << label << ": zero-local token " << tok << " col " << col
                    << " expected exact BF16 +0.0 (0x0000), got 0x"
                    << std::hex << bits << std::dec;
                throw std::runtime_error(oss.str());
            }
        }
    }
}

std::vector<std::uint16_t> make_poison_buffer(std::size_t elems) {
    std::vector<std::uint16_t> poison(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        // Alternate BF16 QNaN (0x7FC0) and non-zero finite value 42.0 (0x4228)
        // so both NaN propagation and stale-buffer retention are caught immediately.
        poison[i] = (i & 1u) ? 0x4228u : 0x7FC0u;
    }
    return poison;
}

struct HostExl3Projection {
    std::vector<std::uint16_t> trellis;
    std::vector<std::uint16_t> suh;
    std::vector<std::uint16_t> svh;
    int k = 0;
    int n = 0;
    int k2 = 0;
};

struct HostExl3Expert {
    HostExl3Projection gate;
    HostExl3Projection up;
    HostExl3Projection down;
};

HostExl3Projection make_synthetic_exl3_proj(int expert_id,
                                            int proj_id,
                                            int k,
                                            int n,
                                            float suh_mag,
                                            float svh_mag) {
    HostExl3Projection p;
    p.k = k;
    p.n = n;
    p.k2 = homeengine::cuda::exl3_k2_from_tile_width(kTileU16);
    require(p.k2 == 12, "Expected k2 == 12 for 6-bpw mul1 EXL3");

    const std::size_t num_tiles =
        static_cast<std::size_t>(k / 16) * static_cast<std::size_t>(n / 16);
    p.trellis.resize(num_tiles * kTileU16);
    p.suh.resize(static_cast<std::size_t>(k));
    p.svh.resize(static_cast<std::size_t>(n));

    std::uint64_t seed = 0x51A7BEEFULL ^
                         (static_cast<std::uint64_t>(expert_id + 1) * 0x9E3779B97F4A7C15ULL) ^
                         (static_cast<std::uint64_t>(proj_id + 17) * 0xBF58476D1CE4E5B9ULL);
    for (std::size_t i = 0; i < p.trellis.size(); ++i) {
        p.trellis[i] = static_cast<std::uint16_t>(splitmix64(seed) & 0xFFFFu);
    }
    for (int i = 0; i < k; ++i) {
        const std::uint64_t r = splitmix64(seed);
        const float sign = (r & 1u) ? -1.0f : 1.0f;
        const float jitter = 0.75f + 0.5f * static_cast<float>((r >> 1) & 0xFFu) / 255.0f;
        p.suh[static_cast<std::size_t>(i)] = f32_to_fp16_bits(sign * suh_mag * jitter);
    }
    for (int i = 0; i < n; ++i) {
        const std::uint64_t r = splitmix64(seed);
        const float sign = (r & 1u) ? -1.0f : 1.0f;
        const float jitter = 0.75f + 0.5f * static_cast<float>((r >> 1) & 0xFFu) / 255.0f;
        p.svh[static_cast<std::size_t>(i)] = f32_to_fp16_bits(sign * svh_mag * jitter);
    }
    return p;
}

OwnedGpuExl3Projection upload_exl3_proj(const HostExl3Projection& host,
                                        DeviceBufferPool& weight_pool,
                                        cudaStream_t stream) {
    OwnedGpuExl3Projection gpu;
    gpu.k = host.k;
    gpu.n = host.n;
    gpu.k2 = host.k2;
    gpu.trellis = DeviceTensor::allocate(
        weight_pool,
        homeengine::safetensors::DType::I16,
        {host.k / 16, host.n / 16, kTileU16});
    gpu.suh = DeviceTensor::allocate(weight_pool, homeengine::safetensors::DType::F16, {host.k});
    gpu.svh = DeviceTensor::allocate(weight_pool, homeengine::safetensors::DType::F16, {host.n});
    gpu.trellis.copy_from_host(
        host.trellis.data(), host.trellis.size() * sizeof(std::uint16_t), stream);
    gpu.suh.copy_from_host(host.suh.data(), host.suh.size() * sizeof(std::uint16_t), stream);
    gpu.svh.copy_from_host(host.svh.data(), host.svh.size() * sizeof(std::uint16_t), stream);
    return gpu;
}

// Standalone scalar H_128 orthogonal Walsh-Hadamard transform.
void had128_scalar(double* v) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) {
        v[i] *= inv_sqrt128;
    }
}

// Independent scalar EXL3 mul1 6-bpw decoder matching ExLlamaV3 codebook.cuh.
std::vector<float> decode_exl3_mul1_6bpw_kn(const HostExl3Projection& proj) {
    constexpr float kInv = 0.00676727294921875f;
    constexpr float kBias = -10.3828125f;
    constexpr int n_u32 = 8 * kExl3Bpw;  // 48

    const int K = proj.k;
    const int N = proj.n;
    const int tiles_k = K / 16;
    const int tiles_n = N / 16;
    std::vector<float> w_kn(static_cast<std::size_t>(K) * N, 0.0f);

    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            const std::uint32_t* tp = reinterpret_cast<const std::uint32_t*>(
                proj.trellis.data() + static_cast<std::size_t>(tk * tiles_n + tn) * kTileU16);
            for (int blk = 0; blk < 16; ++blk) {
                const int g = blk >> 1;
                const int h = blk & 1;
                const int k2_0 = h * 2;
                float decoded16[16];
                for (int j = 0; j < 16; ++j) {
                    const int t_off = blk * 16 + j;
                    const int b0 = (t_off + 257) * kExl3Bpw - 16;
                    const int b1 = b0 + 16;
                    const int i0 = (b0 >> 5) % n_u32;
                    const int i1 = ((b1 - 1) >> 5) % n_u32;
                    const int s0 = (((b1 - 1) >> 5) + 1) * 32 - b1;
                    const std::uint32_t w16 =
                        ((tp[i0] << (32 - s0)) | (tp[i1] >> s0)) & 0xFFFFu;
                    const std::uint32_t prod = w16 * homeengine::cuda::kExl3Mul1Constant;
                    const int byte_sum = static_cast<int>(
                        ((prod >> 0) & 0xFFu) + ((prod >> 8) & 0xFFu) +
                        ((prod >> 16) & 0xFFu) + ((prod >> 24) & 0xFFu));
                    decoded16[j] = static_cast<float>(byte_sum + 1024) * kInv + kBias;
                }
                auto put = [&](int k2, int col, float v0, float v1) {
                    w_kn[static_cast<std::size_t>(tk * 16 + k2 * 2 + 0) * N + (tn * 16 + col)] = v0;
                    w_kn[static_cast<std::size_t>(tk * 16 + k2 * 2 + 1) * N + (tn * 16 + col)] = v1;
                };
                put(k2_0 + 0, g,     decoded16[0],  decoded16[1]);
                put(k2_0 + 4, g,     decoded16[2],  decoded16[3]);
                put(k2_0 + 0, g + 8, decoded16[4],  decoded16[5]);
                put(k2_0 + 4, g + 8, decoded16[6],  decoded16[7]);
                put(k2_0 + 1, g,     decoded16[8],  decoded16[9]);
                put(k2_0 + 5, g,     decoded16[10], decoded16[11]);
                put(k2_0 + 1, g + 8, decoded16[12], decoded16[13]);
                put(k2_0 + 5, g + 8, decoded16[14], decoded16[15]);
            }
        }
    }
    return w_kn;
}

struct DecodedExpertCache {
    struct Entry {
        std::vector<float> gate_kn;
        std::vector<float> up_kn;
        std::vector<float> down_kn;
    };
    const std::vector<HostExl3Expert>* experts = nullptr;
    std::unordered_map<int, Entry> cache;

    const Entry& get(int expert_id) {
        auto it = cache.find(expert_id);
        if (it != cache.end()) {
            return it->second;
        }
        Entry e;
        e.gate_kn = decode_exl3_mul1_6bpw_kn((*experts)[static_cast<std::size_t>(expert_id)].gate);
        e.up_kn = decode_exl3_mul1_6bpw_kn((*experts)[static_cast<std::size_t>(expert_id)].up);
        e.down_kn = decode_exl3_mul1_6bpw_kn((*experts)[static_cast<std::size_t>(expert_id)].down);
        return cache.emplace(expert_id, std::move(e)).first->second;
    }
};

std::vector<double> cpu_exl3_linear_single_row(const double* x_row,
                                               const HostExl3Projection& proj,
                                               const std::vector<float>& w_kn,
                                               bool round_a_had_to_fp16,
                                               bool round_out_to_bf16) {
    const int K = proj.k;
    const int N = proj.n;
    std::vector<double> a_had(static_cast<std::size_t>(K));
    for (int c = 0; c < K / 128; ++c) {
        double buf[128];
        for (int i = 0; i < 128; ++i) {
            const int idx = c * 128 + i;
            buf[i] = x_row[idx] * static_cast<double>(fp16_bits_to_f32(proj.suh[idx]));
        }
        had128_scalar(buf);
        for (int i = 0; i < 128; ++i) {
            double val = buf[i];
            if (round_a_had_to_fp16) {
                val = static_cast<double>(fp16_bits_to_f32(f32_to_fp16_bits(static_cast<float>(val))));
            }
            a_had[static_cast<std::size_t>(c * 128 + i)] = val;
        }
    }

    std::vector<double> gemm(static_cast<std::size_t>(N), 0.0);
    for (int col = 0; col < N; ++col) {
        double acc = 0.0;
        for (int kk = 0; kk < K; ++kk) {
            acc += a_had[static_cast<std::size_t>(kk)] *
                   static_cast<double>(w_kn[static_cast<std::size_t>(kk) * N + col]);
        }
        gemm[static_cast<std::size_t>(col)] = acc;
    }

    std::vector<double> out(static_cast<std::size_t>(N));
    for (int c = 0; c < N / 128; ++c) {
        double buf[128];
        for (int i = 0; i < 128; ++i) {
            buf[i] = gemm[static_cast<std::size_t>(c * 128 + i)];
        }
        had128_scalar(buf);
        for (int i = 0; i < 128; ++i) {
            const int idx = c * 128 + i;
            double v = buf[i] * static_cast<double>(fp16_bits_to_f32(proj.svh[idx]));
            if (round_out_to_bf16) {
                v = static_cast<double>(homeengine::runtime::round_to_bf16_f32(static_cast<float>(v)));
            }
            out[static_cast<std::size_t>(idx)] = v;
        }
    }
    return out;
}

struct CpuExpertPairOutputs {
    std::vector<float> bf16_staged;  // [num_tokens * topk * hidden_dim]
    std::vector<float> fp64_exact;   // [num_tokens * topk * hidden_dim]
};

CpuExpertPairOutputs compute_cpu_expert_pair_outputs(
    const std::vector<std::uint16_t>& input_bf16,
    const std::vector<std::int32_t>& global_topk_ids,
    int num_tokens,
    const MoeEpPlacementPlan& plan,
    DecodedExpertCache& decoded_cache) {
    CpuExpertPairOutputs res;
    const std::size_t total = static_cast<std::size_t>(num_tokens) * kTopK * kHiddenDim;
    res.bf16_staged.assign(total, 0.0f);
    res.fp64_exact.assign(total, 0.0f);

    std::vector<double> x_row(kHiddenDim);
    for (int tok = 0; tok < num_tokens; ++tok) {
        for (int col = 0; col < kHiddenDim; ++col) {
            x_row[static_cast<std::size_t>(col)] = static_cast<double>(
                bf16_to_float(input_bf16[static_cast<std::size_t>(tok) * kHiddenDim + col]));
        }
        for (int slot = 0; slot < kTopK; ++slot) {
            const int p = tok * kTopK + slot;
            const std::int32_t gid = global_topk_ids[static_cast<std::size_t>(p)];
            if (plan.owner_rank(gid) != 0) {
                continue;
            }
            const std::int32_t lid = plan.local_expert_id(gid);
            const auto& exp_host = (*decoded_cache.experts)[static_cast<std::size_t>(lid)];
            const auto& exp_dec = decoded_cache.get(lid);

            // Staged BF16/FP16 path matching CUDA kernel numerical boundaries.
            const auto g_b = cpu_exl3_linear_single_row(
                x_row.data(), exp_host.gate, exp_dec.gate_kn, true, true);
            const auto u_b = cpu_exl3_linear_single_row(
                x_row.data(), exp_host.up, exp_dec.up_kn, true, true);
            std::vector<double> mid_b(kInterDim);
            for (int i = 0; i < kInterDim; ++i) {
                const double g = g_b[static_cast<std::size_t>(i)];
                const double u = u_b[static_cast<std::size_t>(i)];
                const double silu_g = g / (1.0 + std::exp(-g));
                mid_b[static_cast<std::size_t>(i)] = static_cast<double>(
                    homeengine::runtime::round_to_bf16_f32(static_cast<float>(silu_g * u)));
            }
            const auto d_b = cpu_exl3_linear_single_row(
                mid_b.data(), exp_host.down, exp_dec.down_kn, true, true);

            // Exact FP64 path without intermediate FP16/BF16 rounding.
            const auto g_e = cpu_exl3_linear_single_row(
                x_row.data(), exp_host.gate, exp_dec.gate_kn, false, false);
            const auto u_e = cpu_exl3_linear_single_row(
                x_row.data(), exp_host.up, exp_dec.up_kn, false, false);
            std::vector<double> mid_e(kInterDim);
            for (int i = 0; i < kInterDim; ++i) {
                const double g = g_e[static_cast<std::size_t>(i)];
                const double u = u_e[static_cast<std::size_t>(i)];
                const double silu_g = g / (1.0 + std::exp(-g));
                mid_e[static_cast<std::size_t>(i)] = silu_g * u;
            }
            const auto d_e = cpu_exl3_linear_single_row(
                mid_e.data(), exp_host.down, exp_dec.down_kn, false, false);

            const std::size_t dst_base = static_cast<std::size_t>(p) * kHiddenDim;
            for (int col = 0; col < kHiddenDim; ++col) {
                res.bf16_staged[dst_base + static_cast<std::size_t>(col)] =
                    static_cast<float>(d_b[static_cast<std::size_t>(col)]);
                res.fp64_exact[dst_base + static_cast<std::size_t>(col)] =
                    static_cast<float>(d_e[static_cast<std::size_t>(col)]);
            }
        }
    }
    return res;
}

struct SharedExpertHostWeights {
    std::vector<std::uint16_t> gate_w;         // [inter_dim, hidden_dim] BF16
    std::vector<std::uint16_t> up_w;           // [inter_dim, hidden_dim] BF16
    std::vector<std::uint16_t> down_w;         // [hidden_dim, inter_dim] BF16
    std::vector<std::uint16_t> expert_gate_w;  // [1, hidden_dim] BF16
};

SharedExpertHostWeights make_shared_expert_weights() {
    SharedExpertHostWeights w;
    w.gate_w.resize(static_cast<std::size_t>(kInterDim) * kHiddenDim);
    w.up_w.resize(static_cast<std::size_t>(kInterDim) * kHiddenDim);
    w.down_w.resize(static_cast<std::size_t>(kHiddenDim) * kInterDim);
    w.expert_gate_w.resize(kHiddenDim);

    std::uint64_t seed = 0xD15EA5E123456789ULL;
    auto fill = [&](std::vector<std::uint16_t>& vec, float scale) {
        for (std::size_t i = 0; i < vec.size(); ++i) {
            const std::uint64_t r = splitmix64(seed);
            const float u = static_cast<float>(static_cast<std::int64_t>(r & 0xFFFFu) - 32768) / 32768.0f;
            vec[i] = float_to_bf16_rne(u * scale);
        }
    };
    fill(w.gate_w, 0.14f);
    fill(w.up_w, 0.14f);
    fill(w.down_w, 0.18f);
    // Positive correlated expert_gate_w so sigmoid(logit) is cleanly > 0.7 for positive inputs.
    for (int col = 0; col < kHiddenDim; ++col) {
        const float bias = (col % 8 == 0) ? 0.18f : 0.03f;
        w.expert_gate_w[static_cast<std::size_t>(col)] = float_to_bf16_rne(bias);
    }
    return w;
}

struct SharedCpuOutputs {
    std::vector<float> shared_out;    // [num_tokens * hidden_dim]
    std::vector<float> gate_logits;   // [num_tokens]
};

SharedCpuOutputs compute_cpu_shared_expert(const std::vector<std::uint16_t>& input_bf16,
                                           int num_tokens,
                                           const SharedExpertHostWeights& w) {
    SharedCpuOutputs out;
    out.shared_out.resize(static_cast<std::size_t>(num_tokens) * kHiddenDim);
    out.gate_logits.resize(static_cast<std::size_t>(num_tokens));

    auto matmul_nt_bf16 = [](const std::uint16_t* a,
                             const std::uint16_t* b_nk,
                             int m,
                             int n,
                             int k) {
        std::vector<double> c(static_cast<std::size_t>(m) * n, 0.0);
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                double acc = 0.0;
                for (int kk = 0; kk < k; ++kk) {
                    acc += static_cast<double>(bf16_to_float(a[static_cast<std::size_t>(row) * k + kk])) *
                           static_cast<double>(bf16_to_float(b_nk[static_cast<std::size_t>(col) * k + kk]));
                }
                c[static_cast<std::size_t>(row) * n + col] = static_cast<double>(
                    homeengine::runtime::round_to_bf16_f32(static_cast<float>(acc)));
            }
        }
        return c;
    };

    const auto gate = matmul_nt_bf16(input_bf16.data(), w.gate_w.data(), num_tokens, kInterDim, kHiddenDim);
    const auto up = matmul_nt_bf16(input_bf16.data(), w.up_w.data(), num_tokens, kInterDim, kHiddenDim);
    std::vector<std::uint16_t> mid_bf16(static_cast<std::size_t>(num_tokens) * kInterDim);
    for (std::size_t i = 0; i < mid_bf16.size(); ++i) {
        const double g = gate[i];
        const double u = up[i];
        const double silu_g = g / (1.0 + std::exp(-g));
        mid_bf16[i] = float_to_bf16_rne(static_cast<float>(silu_g * u));
    }
    const auto down = matmul_nt_bf16(mid_bf16.data(), w.down_w.data(), num_tokens, kHiddenDim, kInterDim);
    const auto logits = matmul_nt_bf16(input_bf16.data(), w.expert_gate_w.data(), num_tokens, 1, kHiddenDim);

    for (std::size_t i = 0; i < down.size(); ++i) {
        out.shared_out[i] = static_cast<float>(down[i]);
    }
    for (int t = 0; t < num_tokens; ++t) {
        out.gate_logits[static_cast<std::size_t>(t)] = static_cast<float>(logits[static_cast<std::size_t>(t)]);
    }
    return out;
}

std::vector<std::uint16_t> make_input_bf16(int num_tokens, std::uint64_t seed) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(num_tokens) * kHiddenDim);
    for (int tok = 0; tok < num_tokens; ++tok) {
        for (int col = 0; col < kHiddenDim; ++col) {
            const std::uint64_t r = splitmix64(seed);
            const float centered = static_cast<float>(static_cast<std::int64_t>(r & 0xFFFFu) - 32768) / 32768.0f;
            // Positive bias on %8 columns triggers positive shared gate logits.
            const float val = 0.65f * centered + ((col % 8 == 0) ? 0.35f : 0.0f);
            x[static_cast<std::size_t>(tok) * kHiddenDim + col] = float_to_bf16_rne(val);
        }
    }
    return x;
}

struct ScenarioRouting {
    std::vector<std::int32_t> global_topk_ids;
    std::vector<float> finite_weights;
    std::vector<std::int32_t> local_topk_ids;
    std::vector<float> gpu_weights_with_sentinels;
    std::vector<int> zero_local_rows;
};

ScenarioRouting build_routing(const MoeEpPlacementPlan& plan,
                              int num_tokens,
                              const std::vector<std::array<std::int32_t, kTopK>>& rows) {
    require(static_cast<int>(rows.size()) == num_tokens, "build_routing row count mismatch");
    ScenarioRouting r;
    r.global_topk_ids.resize(static_cast<std::size_t>(num_tokens) * kTopK);
    r.finite_weights.resize(static_cast<std::size_t>(num_tokens) * kTopK);

    for (int tok = 0; tok < num_tokens; ++tok) {
        float sum = 0.0f;
        std::array<float, kTopK> raw{};
        for (int k = 0; k < kTopK; ++k) {
            raw[static_cast<std::size_t>(k)] = static_cast<float>((k + 1) + ((tok + k) % 3));
            sum += raw[static_cast<std::size_t>(k)];
        }
        for (int k = 0; k < kTopK; ++k) {
            const std::size_t idx = static_cast<std::size_t>(tok) * kTopK + k;
            r.global_topk_ids[idx] = rows[static_cast<std::size_t>(tok)][static_cast<std::size_t>(k)];
            r.finite_weights[idx] = homeengine::runtime::round_to_bf16_f32(raw[static_cast<std::size_t>(k)] / sum);
        }
    }

    const std::vector<TokenRoutingPlan> batch =
        plan.plan_batch_routing(r.global_topk_ids, r.finite_weights, num_tokens);
    r.local_topk_ids.resize(static_cast<std::size_t>(num_tokens) * kTopK);
    r.gpu_weights_with_sentinels = r.finite_weights;

    static constexpr std::array<float, 4> kSentinelWeights = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        1.0e30f,
    };

    for (int tok = 0; tok < num_tokens; ++tok) {
        const auto& tp = batch[static_cast<std::size_t>(tok)];
        if (tp.active_counts[0] == 0) {
            r.zero_local_rows.push_back(tok);
        }
        for (int k = 0; k < kTopK; ++k) {
            const std::size_t idx = static_cast<std::size_t>(tok) * kTopK + k;
            const std::int32_t lid = tp.rank_local_topk_ids[0][static_cast<std::size_t>(k)];
            r.local_topk_ids[idx] = lid;
            if (lid == kInvalidLocalExpertId) {
                r.gpu_weights_with_sentinels[idx] =
                    kSentinelWeights[(static_cast<std::size_t>(tok) + k) % kSentinelWeights.size()];
            }
        }
    }
    return r;
}

void print_diff_summary(const std::string& label,
                        const homeengine::runtime::NumericalDiffMetrics& m) {
    std::cout << "  " << label
              << ": cos=" << std::setprecision(7) << m.cosine_similarity
              << " rmse=" << std::setprecision(5) << m.rmse
              << " max_abs=" << m.max_abs_error
              << " max_rel=" << m.max_rel_error
              << " worst_idx=" << m.worst_index << "\n";
}

struct TestContext {
    int device = 0;
    MoeEpPlacementPlan plan;
    HybridMoeRankProperties rank0_props;
    std::vector<HostExl3Expert> host_experts;
    DecodedExpertCache decoded_cache;
    SharedExpertHostWeights shared_host;

    DeviceBufferPool weight_pool;
    DeviceBufferPool scratch_pool;
    CublasBf16Gemm gemm;
    HybridMoeExecutor moe;

    DeviceTensor d_shared_gate_w;
    DeviceTensor d_shared_up_w;
    DeviceTensor d_shared_down_w;
    DeviceTensor d_shared_expert_gate_w;

    DeviceTensor d_in;
    DeviceTensor d_ids;
    DeviceTensor d_wts;
    DeviceTensor d_routed_out;
    DeviceTensor d_full_out;
    DeviceTensor d_recon_out;
    DeviceTensor d_full_out_after;

    DeviceTensor d_shared_gate_buf;
    DeviceTensor d_shared_up_buf;
    DeviceTensor d_shared_mid_buf;
    DeviceTensor d_shared_out_buf;
    DeviceTensor d_shared_logit_buf;
};

std::vector<std::size_t> build_weight_pool_caps() {
    std::vector<std::size_t> caps;
    const std::size_t gu_trellis = static_cast<std::size_t>(kHiddenDim / 16) * (kInterDim / 16) * kTileU16 * sizeof(std::uint16_t);
    const std::size_t dn_trellis = static_cast<std::size_t>(kInterDim / 16) * (kHiddenDim / 16) * kTileU16 * sizeof(std::uint16_t);
    const std::size_t h_f16 = static_cast<std::size_t>(kHiddenDim) * sizeof(std::uint16_t);
    const std::size_t i_f16 = static_cast<std::size_t>(kInterDim) * sizeof(std::uint16_t);
    caps.reserve(static_cast<std::size_t>(kLocalExperts) * 9 + 4);
    for (int e = 0; e < kLocalExperts; ++e) {
        caps.push_back(gu_trellis);
        caps.push_back(h_f16);
        caps.push_back(i_f16);
        caps.push_back(gu_trellis);
        caps.push_back(h_f16);
        caps.push_back(i_f16);
        caps.push_back(dn_trellis);
        caps.push_back(i_f16);
        caps.push_back(h_f16);
    }
    // Shared BF16 weights
    caps.push_back(static_cast<std::size_t>(kInterDim) * kHiddenDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kInterDim) * kHiddenDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kHiddenDim) * kInterDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kHiddenDim) * sizeof(std::uint16_t));
    return caps;
}

std::vector<std::size_t> build_scratch_pool_caps() {
    const std::size_t pairs = static_cast<std::size_t>(kMaxTokens) * kTopK;
    std::vector<std::size_t> caps;
    // HybridMoeExecutor constructor (15 tensors)
    caps.push_back(static_cast<std::size_t>(kLocalExperts) * sizeof(std::uint8_t));
    caps.push_back(static_cast<std::size_t>(kLocalExperts) * sizeof(std::int32_t));
    caps.push_back(static_cast<std::size_t>(kLocalExperts) * sizeof(homeengine::cuda::W4A16ExpertPtrs));
    caps.push_back(static_cast<std::size_t>(kLocalExperts) * sizeof(homeengine::cuda::Bf16ExpertPtrs));
    caps.push_back(pairs * sizeof(std::int32_t));
    caps.push_back(pairs * sizeof(std::int32_t));
    caps.push_back(pairs * kInterDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(float));
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kInterDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kInterDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kInterDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * sizeof(std::uint16_t));
    // HybridMoeExecutor::finalize() GPU EXL3 scratch (10 tensors)
    caps.push_back(static_cast<std::size_t>(kLocalExperts) * sizeof(Exl3GpuExpertPtrs));
    caps.push_back(static_cast<std::size_t>(kLocalExperts) * sizeof(std::int32_t));
    caps.push_back(static_cast<std::size_t>(kLocalExperts) * sizeof(std::int32_t));
    caps.push_back(pairs * sizeof(std::int32_t));
    caps.push_back(pairs * sizeof(Exl3MoeTile));
    caps.push_back(sizeof(std::int32_t));
    caps.push_back(2 * pairs * kHiddenDim * sizeof(std::uint16_t));
    caps.push_back(pairs * kInterDim * sizeof(std::uint16_t));
    caps.push_back(pairs * kInterDim * sizeof(std::uint16_t));
    caps.push_back(pairs * kHiddenDim * sizeof(std::uint16_t));
    // Caller test tensors (12 tensors)
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));  // d_in
    caps.push_back(pairs * sizeof(std::int32_t));                                             // d_ids
    caps.push_back(pairs * sizeof(float));                                                    // d_wts
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));  // d_routed_out
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));  // d_full_out
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));  // d_recon_out
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));  // d_full_out_after
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kInterDim * sizeof(std::uint16_t));   // d_shared_gate_buf
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kInterDim * sizeof(std::uint16_t));   // d_shared_up_buf
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kInterDim * sizeof(std::uint16_t));   // d_shared_mid_buf
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * kHiddenDim * sizeof(std::uint16_t));  // d_shared_out_buf
    caps.push_back(static_cast<std::size_t>(kMaxTokens) * sizeof(std::uint16_t));               // d_shared_logit_buf
    return caps;
}

void run_gpu_shared_expert(CublasBf16Gemm& gemm,
                           const DeviceTensor& d_in,
                           const SharedExpertExecParams& sp,
                           DeviceTensor& d_gate,
                           DeviceTensor& d_up,
                           DeviceTensor& d_mid,
                           DeviceTensor& d_out,
                           DeviceTensor& d_logit,
                           int num_tokens,
                           cudaStream_t stream) {
    gemm.linear(d_in.data(), sp.bf16_gate_w, d_gate.data(), num_tokens, kInterDim, kHiddenDim, stream);
    gemm.linear(d_in.data(), sp.bf16_up_w, d_up.data(), num_tokens, kInterDim, kHiddenDim, stream);
    homeengine::cuda::swiglu_bf16_raw(
        d_gate.data(), d_up.data(), d_mid.data(), num_tokens * kInterDim, stream);
    gemm.linear(d_mid.data(), sp.bf16_down_w, d_out.data(), num_tokens, kHiddenDim, kInterDim, stream);
    gemm.linear(d_in.data(), sp.bf16_expert_gate_w, d_logit.data(), num_tokens, 1, kHiddenDim, stream);
}

struct ScenarioResult {
    std::vector<std::uint16_t> routed_out;
    std::vector<std::uint16_t> full_out;
};

ScenarioResult run_and_verify_scenario(TestContext& ctx,
                                       const std::string& name,
                                       int num_tokens,
                                       const std::vector<std::uint16_t>& input_bf16,
                                       const ScenarioRouting& routing,
                                       bool verify_cpu_ref,
                                       bool verify_shared_recon,
                                       CudaStream& stream) {
    std::cout << "[Scenario] " << name << " (num_tokens=" << num_tokens
              << ", zero_local_rows=" << routing.zero_local_rows.size() << ")\n";
    const std::size_t hidden_elems = static_cast<std::size_t>(num_tokens) * kHiddenDim;
    const std::size_t hidden_bytes = hidden_elems * sizeof(std::uint16_t);
    const std::size_t pair_count = static_cast<std::size_t>(num_tokens) * kTopK;

    const std::vector<std::uint16_t> poison = make_poison_buffer(hidden_elems);

    ctx.d_in.copy_from_host(input_bf16.data(), hidden_bytes, stream.get());
    ctx.d_ids.copy_from_host(
        routing.local_topk_ids.data(), pair_count * sizeof(std::int32_t), stream.get());
    ctx.d_wts.copy_from_host(
        routing.gpu_weights_with_sentinels.data(), pair_count * sizeof(float), stream.get());

    // Pre-poison routed output buffer to prove complete overwrite.
    ctx.d_routed_out.copy_from_host(poison.data(), hidden_bytes, stream.get());

    ctx.moe.forward_routed_only(
        ctx.d_in.data(),
        ctx.d_ids.data_as<std::int32_t>(),
        ctx.d_wts.data_as<float>(),
        ctx.d_routed_out.data(),
        num_tokens,
        stream.get());

    std::vector<std::uint16_t> routed_host(hidden_elems);
    ctx.d_routed_out.copy_to_host(routed_host.data(), hidden_bytes, stream.get());
    stream.synchronize();

    verify_no_nan_or_inf(routed_host, name + " routed_only");
    verify_exact_pos_zero_rows(routed_host, num_tokens, routing.zero_local_rows, name + " routed_only");

    ScenarioResult result;
    result.routed_out = routed_host;

    if (verify_cpu_ref) {
        const CpuExpertPairOutputs cpu_pairs = compute_cpu_expert_pair_outputs(
            input_bf16, routing.global_topk_ids, num_tokens, ctx.plan, ctx.decoded_cache);
        const std::vector<float> zero_shared(hidden_elems, 0.0f);
        const std::vector<float> zero_logits(static_cast<std::size_t>(num_tokens), 0.0f);

        const MoeAggregationInputs agg_bf16{
            num_tokens,
            kHiddenDim,
            routing.global_topk_ids,
            routing.finite_weights,
            cpu_pairs.bf16_staged,
            zero_shared,
            zero_logits,
        };
        const MoeAggregationInputs agg_fp64{
            num_tokens,
            kHiddenDim,
            routing.global_topk_ids,
            routing.finite_weights,
            cpu_pairs.fp64_exact,
            zero_shared,
            zero_logits,
        };

        const auto ep2_bf16_ref =
            evaluate_moe_ep2(ctx.plan, agg_bf16, MoeAggregationPrecision::HomeEngineBf16Kernel);
        const auto ep2_fp64_ref =
            evaluate_moe_ep2(ctx.plan, agg_fp64, MoeAggregationPrecision::Fp64Exact);

        const std::vector<double> gpu_routed_f64 = bf16_bits_to_f64_vec(routed_host);
        const auto m_vs_bf16_ref =
            compare_vectors(gpu_routed_f64, ep2_bf16_ref.rank_routed_partials[0]);
        const auto m_vs_fp64_ref =
            compare_vectors(gpu_routed_f64, ep2_fp64_ref.rank_routed_partials[0]);
        const auto m_rounding_diff =
            compare_vectors(ep2_bf16_ref.rank_routed_partials[0], ep2_fp64_ref.rank_routed_partials[0]);

        print_diff_summary("GPU routed_only vs CPU BF16-staged ref", m_vs_bf16_ref);
        print_diff_summary("GPU routed_only vs CPU FP64-exact ref", m_vs_fp64_ref);
        print_diff_summary("BF16 rounding delta (CPU BF16-staged vs FP64-exact)", m_rounding_diff);

        const bool has_any_local = static_cast<int>(routing.zero_local_rows.size()) < num_tokens;
        if (has_any_local) {
            require(m_vs_bf16_ref.cosine_similarity >= 0.998,
                    name + ": cosine vs CPU BF16-staged ref below 0.998");
            require(m_vs_fp64_ref.cosine_similarity >= 0.997,
                    name + ": cosine vs CPU FP64-exact ref below 0.997");
        }
        // Justified BF16 tolerance: FP16 a_had + EXL3 MMA + BF16 SwiGLU + weighted sum over <=8 experts.
        require(m_vs_bf16_ref.rmse <= 2.5e-2 && m_vs_bf16_ref.max_abs_error <= 1.5e-1,
                name + ": GPU routed_only diverges beyond BF16 tolerance vs CPU BF16-staged ref");
        require(m_vs_fp64_ref.rmse <= 3.0e-2 && m_vs_fp64_ref.max_abs_error <= 2.0e-1,
                name + ": GPU routed_only diverges beyond BF16 tolerance vs CPU FP64-exact ref");
    }

    if (verify_shared_recon) {
        SharedExpertExecParams sp;
        sp.use_exl3 = false;
        sp.bf16_gate_w = ctx.d_shared_gate_w.data();
        sp.bf16_up_w = ctx.d_shared_up_w.data();
        sp.bf16_down_w = ctx.d_shared_down_w.data();
        sp.bf16_expert_gate_w = ctx.d_shared_expert_gate_w.data();

        ctx.d_full_out.copy_from_host(poison.data(), hidden_bytes, stream.get());
        ctx.moe.forward(
            ctx.gemm,
            ctx.d_in.data(),
            ctx.d_ids.data_as<std::int32_t>(),
            ctx.d_wts.data_as<float>(),
            sp,
            ctx.d_full_out.data(),
            num_tokens,
            stream.get());

        // Independent GPU reconstruction: routed_only + standalone shared_once -> combine_moe_outputs_bf16.
        ctx.d_recon_out.copy_from_host(poison.data(), hidden_bytes, stream.get());
        run_gpu_shared_expert(
            ctx.gemm,
            ctx.d_in,
            sp,
            ctx.d_shared_gate_buf,
            ctx.d_shared_up_buf,
            ctx.d_shared_mid_buf,
            ctx.d_shared_out_buf,
            ctx.d_shared_logit_buf,
            num_tokens,
            stream.get());
        homeengine::cuda::combine_moe_outputs_bf16(
            ctx.d_routed_out.data(),
            nullptr,
            ctx.d_shared_out_buf.data(),
            ctx.d_shared_logit_buf.data(),
            ctx.d_recon_out.data(),
            num_tokens,
            kHiddenDim,
            false,
            stream.get());

        std::vector<std::uint16_t> full_host(hidden_elems);
        std::vector<std::uint16_t> recon_gpu_host(hidden_elems);
        ctx.d_full_out.copy_to_host(full_host.data(), hidden_bytes, stream.get());
        ctx.d_recon_out.copy_to_host(recon_gpu_host.data(), hidden_bytes, stream.get());
        stream.synchronize();

        verify_no_nan_or_inf(full_host, name + " forward()");
        verify_no_nan_or_inf(recon_gpu_host, name + " gpu recon");
        result.full_out = full_host;

        int max_ulp = 0;
        std::size_t mismatch_ulps = 0;
        for (std::size_t i = 0; i < hidden_elems; ++i) {
            const int ulp = bf16_ulp_distance(full_host[i], recon_gpu_host[i]);
            max_ulp = std::max(max_ulp, ulp);
            if (ulp > 0) {
                ++mismatch_ulps;
            }
        }
        std::cout << "  GPU recon (routed_only + shared_once) vs forward(): max_ulp="
                  << max_ulp << " diff_elems=" << mismatch_ulps << "/" << hidden_elems << "\n";
        require(max_ulp <= 1, name + ": GPU routed_only + shared_once differs from forward() by > 1 BF16 ULP");

        // Independent CPU shared-expert reconstruction against HybridMoeExecutor::forward().
        const SharedCpuOutputs shared_cpu = compute_cpu_shared_expert(input_bf16, num_tokens, ctx.shared_host);
        const std::vector<double> routed_f64 = bf16_bits_to_f64_vec(routed_host);
        const std::vector<double> full_f64 = bf16_bits_to_f64_vec(full_host);
        std::vector<double> recon_cpu_f64(hidden_elems);
        for (int tok = 0; tok < num_tokens; ++tok) {
            const float g_bf16 = homeengine::runtime::round_to_bf16_f32(
                shared_cpu.gate_logits[static_cast<std::size_t>(tok)]);
            const float sig = 1.0f / (1.0f + std::exp(-g_bf16));
            require(sig > 0.55f, name + ": shared gate sigmoid should be meaningfully positive");
            for (int col = 0; col < kHiddenDim; ++col) {
                const std::size_t idx = static_cast<std::size_t>(tok) * kHiddenDim + col;
                const float s_out = homeengine::runtime::round_to_bf16_f32(shared_cpu.shared_out[idx]);
                const float s_gated = homeengine::runtime::round_to_bf16_f32(sig * s_out);
                const float combined = homeengine::runtime::round_to_bf16_f32(
                    static_cast<float>(routed_f64[idx]) + s_gated);
                recon_cpu_f64[idx] = static_cast<double>(combined);
            }
        }
        const auto m_cpu_recon = compare_vectors(full_f64, recon_cpu_f64);
        print_diff_summary("forward() vs (routed_only_gpu + shared_once_cpu)", m_cpu_recon);
        require(m_cpu_recon.cosine_similarity >= 0.999 &&
                    m_cpu_recon.rmse <= 2.0e-2 && m_cpu_recon.max_abs_error <= 1.2e-1,
                name + ": forward() diverges from routed_only_gpu + shared_once_cpu");

        // Verify shared expert is clearly distinguishable and strictly excluded from forward_routed_only().
        const auto m_sep = compare_vectors(routed_f64, full_f64);
        std::cout << "  Shared-expert separation (routed_only vs forward): max_abs="
                  << m_sep.max_abs_error << " rmse=" << m_sep.rmse << "\n";
        require(m_sep.max_abs_error > 0.1 && m_sep.rmse > 0.01,
                name + ": shared expert contribution is too small to distinguish routed_only vs forward()");

        // On zero-local rows, forward() must equal gated shared_once while routed_only is +0.0.
        for (int tok : routing.zero_local_rows) {
            const std::size_t row_off = static_cast<std::size_t>(tok) * kHiddenDim;
            double row_max_abs = 0.0;
            for (int col = 0; col < kHiddenDim; ++col) {
                const std::size_t idx = row_off + static_cast<std::size_t>(col);
                require(routed_host[idx] == 0x0000u, "zero-local row not +0.0 in routed_only");
                row_max_abs = std::max(row_max_abs, std::abs(full_f64[idx] - recon_cpu_f64[idx]));
            }
            require(row_max_abs <= 1.2e-1,
                    name + ": zero-local row in forward() does not match shared_once");
        }
    }

    return result;
}

int run_all(int device) {
    int device_count = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&device_count);
    if (count_err != cudaSuccess || device_count <= 0) {
        throw std::runtime_error(
            std::string("No CUDA GPU available for hybrid_moe_routed_only_cuda: ") +
            (count_err != cudaSuccess ? cudaGetErrorString(count_err) : "deviceCount == 0"));
    }
    if (device < 0 || device >= device_count) {
        throw std::runtime_error("Requested CUDA device " + std::to_string(device) +
                                 " out of range [0, " + std::to_string(device_count) + ")");
    }
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    if (prop.major < 8) {
        throw std::runtime_error("Requires SM80+ GPU (RTX 3090 SM86 target), found sm_" +
                                 std::to_string(prop.major) + std::to_string(prop.minor));
    }
    cuda_check(cudaSetDevice(device), "cudaSetDevice");

    std::cout << "Device " << device << ": " << prop.name
              << " (sm_" << prop.major << prop.minor << ", "
              << (prop.totalGlobalMem / (1024ull * 1024ull)) << " MiB VRAM)\n";

    const MoeEpPlacementPlan plan = MoeEpPlacementPlan::for_qwen36_35b_a3b();
    const HybridMoeRankProperties props = plan.hybrid_moe_properties(0);
    require(props.local_num_experts == kLocalExperts &&
                props.global_num_experts == kGlobalExperts &&
                props.topk == kTopK &&
                props.hidden_size == kHiddenDim &&
                props.inter_dim == kInterDim,
            "Qwen3.6-35B-A3B EP=2 rank properties mismatch expected target configuration");

    std::vector<HostExl3Expert> host_experts(kLocalExperts);
    for (int e = 0; e < kLocalExperts; ++e) {
        host_experts[static_cast<std::size_t>(e)].gate =
            make_synthetic_exl3_proj(e, 0, kHiddenDim, kInterDim, 0.25f, 0.125f);
        host_experts[static_cast<std::size_t>(e)].up =
            make_synthetic_exl3_proj(e, 1, kHiddenDim, kInterDim, 0.25f, 0.125f);
        host_experts[static_cast<std::size_t>(e)].down =
            make_synthetic_exl3_proj(e, 2, kInterDim, kHiddenDim, 0.25f, 0.25f);
    }

    DeviceBufferPool weight_pool(device, build_weight_pool_caps());
    DeviceBufferPool scratch_pool(device, build_scratch_pool_caps());
    CublasBf16Gemm gemm(device, 8ull * 1024 * 1024);
    HybridMoeExecutor moe(device, kLocalExperts, kTopK, kHiddenDim, kInterDim, kMaxTokens,
                          weight_pool, scratch_pool);
    require(!moe.is_finalized() && !moe.supports_routed_only(),
            "Executor must not report finalized/routed-only before finalize()");

    CudaStream stream(device);
    for (int e = 0; e < kLocalExperts; ++e) {
        OwnedGpuExl3Expert ge;
        ge.gate = upload_exl3_proj(host_experts[static_cast<std::size_t>(e)].gate, weight_pool, stream.get());
        ge.up = upload_exl3_proj(host_experts[static_cast<std::size_t>(e)].up, weight_pool, stream.get());
        ge.down = upload_exl3_proj(host_experts[static_cast<std::size_t>(e)].down, weight_pool, stream.get());
        moe.set_gpu_exl3_expert(e, std::move(ge));
    }
    moe.finalize();
    stream.synchronize();

    require(moe.is_finalized() && moe.has_gpu_exl3_experts() &&
                !moe.has_cpu_experts() && moe.supports_routed_only(),
            "Executor post-finalize state invalid for forward_routed_only()");

    SharedExpertHostWeights shared_host = make_shared_expert_weights();
    auto d_shared_gate_w = DeviceTensor::allocate(
        weight_pool, homeengine::safetensors::DType::BF16, {kInterDim, kHiddenDim});
    auto d_shared_up_w = DeviceTensor::allocate(
        weight_pool, homeengine::safetensors::DType::BF16, {kInterDim, kHiddenDim});
    auto d_shared_down_w = DeviceTensor::allocate(
        weight_pool, homeengine::safetensors::DType::BF16, {kHiddenDim, kInterDim});
    auto d_shared_expert_gate_w = DeviceTensor::allocate(
        weight_pool, homeengine::safetensors::DType::BF16, {1, kHiddenDim});
    d_shared_gate_w.copy_from_host(
        shared_host.gate_w.data(), shared_host.gate_w.size() * sizeof(std::uint16_t), stream.get());
    d_shared_up_w.copy_from_host(
        shared_host.up_w.data(), shared_host.up_w.size() * sizeof(std::uint16_t), stream.get());
    d_shared_down_w.copy_from_host(
        shared_host.down_w.data(), shared_host.down_w.size() * sizeof(std::uint16_t), stream.get());
    d_shared_expert_gate_w.copy_from_host(
        shared_host.expert_gate_w.data(),
        shared_host.expert_gate_w.size() * sizeof(std::uint16_t),
        stream.get());
    stream.synchronize();

    auto d_in = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kHiddenDim});
    auto d_ids = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::I32, {kMaxTokens, kTopK});
    auto d_wts = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::F32, {kMaxTokens, kTopK});
    auto d_routed_out = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kHiddenDim});
    auto d_full_out = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kHiddenDim});
    auto d_recon_out = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kHiddenDim});
    auto d_full_out_after = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kHiddenDim});
    auto d_shared_gate_buf = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kInterDim});
    auto d_shared_up_buf = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kInterDim});
    auto d_shared_mid_buf = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kInterDim});
    auto d_shared_out_buf = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, kHiddenDim});
    auto d_shared_logit_buf = DeviceTensor::allocate(scratch_pool, homeengine::safetensors::DType::BF16, {kMaxTokens, 1});

    TestContext ctx{
        device,
        plan,
        props,
        std::move(host_experts),
        DecodedExpertCache{nullptr, {}},
        std::move(shared_host),
        std::move(weight_pool),
        std::move(scratch_pool),
        std::move(gemm),
        std::move(moe),
        std::move(d_shared_gate_w),
        std::move(d_shared_up_w),
        std::move(d_shared_down_w),
        std::move(d_shared_expert_gate_w),
        std::move(d_in),
        std::move(d_ids),
        std::move(d_wts),
        std::move(d_routed_out),
        std::move(d_full_out),
        std::move(d_recon_out),
        std::move(d_full_out_after),
        std::move(d_shared_gate_buf),
        std::move(d_shared_up_buf),
        std::move(d_shared_mid_buf),
        std::move(d_shared_out_buf),
        std::move(d_shared_logit_buf),
    };
    ctx.decoded_cache.experts = &ctx.host_experts;

    // Scenario A: num_tokens = 1 across 8/0, 0/8, 4/4, and asymmetric splits (1/7 with expert 127, 7/1).
    const auto x_t1 = make_input_bf16(1, 0x1001ULL);
    const auto r_t1_8_0 = build_routing(ctx.plan, 1, {{0, 1, 2, 3, 4, 5, 6, 127}});
    const auto r_t1_0_8 = build_routing(ctx.plan, 1, {{128, 129, 130, 131, 132, 133, 134, 255}});
    const auto r_t1_4_4 = build_routing(ctx.plan, 1, {{0, 127, 11, 42, 128, 150, 200, 255}});
    const auto r_t1_1_7 = build_routing(ctx.plan, 1, {{127, 128, 129, 130, 131, 132, 133, 255}});
    const auto r_t1_7_1 = build_routing(ctx.plan, 1, {{0, 5, 10, 15, 20, 25, 127, 255}});

    const auto res_t1_8_0 = run_and_verify_scenario(
        ctx, "A1_t1_8_0", 1, x_t1, r_t1_8_0, true, true, stream);
    const auto res_t1_0_8 = run_and_verify_scenario(
        ctx, "A2_t1_0_8_all_inactive", 1, x_t1, r_t1_0_8, true, true, stream);
    (void)res_t1_0_8;
    (void)run_and_verify_scenario(ctx, "A3_t1_4_4", 1, x_t1, r_t1_4_4, true, true, stream);
    (void)run_and_verify_scenario(ctx, "A4_t1_1_7_id127", 1, x_t1, r_t1_1_7, true, false, stream);
    (void)run_and_verify_scenario(ctx, "A5_t1_7_1", 1, x_t1, r_t1_7_1, true, false, stream);

    // Scenario B: num_tokens = 16 mixed batch (8/0, 0/8, 4/4, and asymmetric splits + boundary IDs 0, 127).
    const auto x_t16 = make_input_bf16(16, 0x2016ULL);
    const std::vector<std::array<std::int32_t, kTopK>> rows_t16 = {
        {0, 1, 2, 3, 4, 5, 6, 127},              // 8/0
        {128, 129, 130, 131, 132, 133, 134, 255},// 0/8
        {0, 127, 8, 9, 128, 140, 200, 255},      // 4/4
        {127, 128, 135, 145, 155, 165, 175, 255},// 1/7 (only local 127)
        {0, 12, 128, 132, 142, 152, 162, 172},   // 2/6
        {0, 3, 127, 129, 139, 149, 159, 169},    // 3/5
        {1, 2, 3, 4, 5, 128, 130, 132},          // 5/3
        {0, 7, 14, 21, 28, 127, 190, 255},       // 6/2
        {128, 130, 140, 150, 160, 170, 180, 190},// 0/8
        {2, 6, 10, 14, 18, 22, 26, 30},          // 8/0
        {7, 13, 19, 127, 131, 141, 151, 161},    // 4/4
        {0, 131, 141, 151, 161, 171, 181, 191},  // 1/7 (only local 0)
        {10, 20, 30, 40, 50, 60, 127, 240},      // 7/1
        {15, 31, 127, 133, 143, 153, 163, 173},  // 3/5
        {4, 12, 24, 36, 48, 128, 200, 250},      // 5/3
        {129, 139, 149, 159, 169, 179, 189, 199},// 0/8
    };
    const auto r_t16 = build_routing(ctx.plan, 16, rows_t16);
    const auto res_t16 = run_and_verify_scenario(
        ctx, "B_t16_mixed", 16, x_t16, r_t16, true, true, stream);

    // Scenario C: num_tokens = 32 with >16 tokens routed to local expert 0 and local expert 127 (multi-tile).
    const auto x_t32 = make_input_bf16(32, 0x3032ULL);
    std::vector<std::array<std::int32_t, kTopK>> rows_t32(32);
    for (int t = 0; t < 32; ++t) {
        if (t == 5 || t == 17 || t == 29) {
            rows_t32[static_cast<std::size_t>(t)] = {128, 130, 132, 134, 136, 138, 140, 255};  // 0/8
        } else if (t < 20) {
            // Forces >= 19 rows on expert 0 and >= 19 rows on expert 127 (>16-row tile boundary).
            const std::int32_t b = static_cast<std::int32_t>((t % 10) + 1);
            if (t % 3 == 0) {
                rows_t32[static_cast<std::size_t>(t)] = {0, 127, b, b + 16, b + 32, b + 48, b + 64, b + 80};  // 8/0
            } else {
                rows_t32[static_cast<std::size_t>(t)] = {0, 127, b, b + 16, 128, 140, 160, 255};  // 4/4
            }
        } else {
            const std::int32_t b = static_cast<std::int32_t>((t % 8) + 2);
            rows_t32[static_cast<std::size_t>(t)] = {0, 127, b, 128, 145, 165, 185, 255};  // 3/5
        }
    }
    const auto r_t32 = build_routing(ctx.plan, 32, rows_t32);
    (void)run_and_verify_scenario(
        ctx, "C_t32_multitile", 32, x_t32, r_t32, true, true, stream);

    // Scenario D: Scratch reuse across consecutive calls + forward() non-regression + num_tokens == 0 no-op.
    std::cout << "[Scenario] D_scratch_reuse_and_forward_non_regression\n";
    // D1: Re-run t1_0_8 -> t16 -> t1_8_0 on the same executor & scratch.
    (void)run_and_verify_scenario(ctx, "D1_reuse_t1_0_8", 1, x_t1, r_t1_0_8, false, false, stream);
    const auto res_t16_reuse = run_and_verify_scenario(
        ctx, "D2_reuse_t16", 16, x_t16, r_t16, false, false, stream);
    require(res_t16_reuse.routed_out == res_t16.routed_out,
            "D2_reuse_t16 output differs from initial Scenario B run");
    const auto res_t1_reuse = run_and_verify_scenario(
        ctx, "D3_reuse_t1_8_0", 1, x_t1, r_t1_8_0, false, false, stream);
    require(res_t1_reuse.routed_out == res_t1_8_0.routed_out,
            "D3_reuse_t1_8_0 output differs from initial Scenario A1 run");

    // D4: Verify forward() before and after forward_routed_only() is bitwise unchanged.
    {
        SharedExpertExecParams sp;
        sp.use_exl3 = false;
        sp.bf16_gate_w = ctx.d_shared_gate_w.data();
        sp.bf16_up_w = ctx.d_shared_up_w.data();
        sp.bf16_down_w = ctx.d_shared_down_w.data();
        sp.bf16_expert_gate_w = ctx.d_shared_expert_gate_w.data();

        const std::size_t elems = 16ull * kHiddenDim;
        const std::size_t bytes = elems * sizeof(std::uint16_t);
        ctx.d_in.copy_from_host(x_t16.data(), bytes, stream.get());
        ctx.d_ids.copy_from_host(r_t16.local_topk_ids.data(), 16ull * kTopK * sizeof(std::int32_t), stream.get());
        ctx.d_wts.copy_from_host(r_t16.gpu_weights_with_sentinels.data(), 16ull * kTopK * sizeof(float), stream.get());
        ctx.d_full_out_after.copy_from_host(make_poison_buffer(elems).data(), bytes, stream.get());

        ctx.moe.forward(
            ctx.gemm,
            ctx.d_in.data(),
            ctx.d_ids.data_as<std::int32_t>(),
            ctx.d_wts.data_as<float>(),
            sp,
            ctx.d_full_out_after.data(),
            16,
            stream.get());
        std::vector<std::uint16_t> full_after(elems);
        ctx.d_full_out_after.copy_to_host(full_after.data(), bytes, stream.get());
        stream.synchronize();
        require(full_after == res_t16.full_out,
                "HybridMoeExecutor::forward() output changed after forward_routed_only() calls");
    }

    // D5: num_tokens == 0 no-op must leave output sentinel untouched and not increment routed_only_calls.
    {
        const auto stats_before = ctx.moe.stats();
        const std::vector<std::uint16_t> sentinel = make_poison_buffer(kHiddenDim);
        ctx.d_routed_out.copy_from_host(sentinel.data(), kHiddenDim * sizeof(std::uint16_t), stream.get());
        ctx.moe.forward_routed_only(
            nullptr, nullptr, nullptr, ctx.d_routed_out.data(), 0, stream.get());
        std::vector<std::uint16_t> after_zero(kHiddenDim);
        ctx.d_routed_out.copy_to_host(after_zero.data(), kHiddenDim * sizeof(std::uint16_t), stream.get());
        stream.synchronize();
        require(after_zero == sentinel, "num_tokens == 0 overwrote routed_output_bf16");
        const auto stats_after = ctx.moe.stats();
        require(stats_after.routed_only_calls == stats_before.routed_only_calls &&
                    stats_after.forward_calls == stats_before.forward_calls &&
                    stats_after.cpu_routed_slots == 0,
                "num_tokens == 0 modified execution stats unexpectedly");
    }

    // Scenario E: Asynchronous CUDA stream ordering without intermediate host sync.
    std::cout << "[Scenario] E_cuda_stream_ordering\n";
    {
        const std::size_t elems1 = 16ull * kHiddenDim;
        const std::size_t bytes1 = elems1 * sizeof(std::uint16_t);
        const std::size_t elems2 = 1ull * kHiddenDim;
        const std::size_t bytes2 = elems2 * sizeof(std::uint16_t);

        PinnedHostBuffer pin_in1(bytes1);
        PinnedHostBuffer pin_ids1(16ull * kTopK * sizeof(std::int32_t));
        PinnedHostBuffer pin_wts1(16ull * kTopK * sizeof(float));
        PinnedHostBuffer pin_poison1(bytes1);
        PinnedHostBuffer pin_out1(bytes1);

        PinnedHostBuffer pin_in2(bytes2);
        PinnedHostBuffer pin_ids2(1ull * kTopK * sizeof(std::int32_t));
        PinnedHostBuffer pin_wts2(1ull * kTopK * sizeof(float));
        PinnedHostBuffer pin_poison2(bytes2);
        PinnedHostBuffer pin_out2(bytes2);

        std::memcpy(pin_in1.data(), x_t16.data(), bytes1);
        std::memcpy(pin_ids1.data(), r_t16.local_topk_ids.data(), 16ull * kTopK * sizeof(std::int32_t));
        std::memcpy(pin_wts1.data(), r_t16.gpu_weights_with_sentinels.data(), 16ull * kTopK * sizeof(float));
        const auto p1 = make_poison_buffer(elems1);
        std::memcpy(pin_poison1.data(), p1.data(), bytes1);

        std::memcpy(pin_in2.data(), x_t1.data(), bytes2);
        std::memcpy(pin_ids2.data(), r_t1_8_0.local_topk_ids.data(), 1ull * kTopK * sizeof(std::int32_t));
        std::memcpy(pin_wts2.data(), r_t1_8_0.gpu_weights_with_sentinels.data(), 1ull * kTopK * sizeof(float));
        const auto p2 = make_poison_buffer(elems2);
        std::memcpy(pin_poison2.data(), p2.data(), bytes2);

        // Chain batch 1 (16 tokens) -> D2H -> batch 2 (1 token) -> D2H on one stream without host sync.
        ctx.d_in.copy_from_host(pin_in1.data(), bytes1, stream.get());
        ctx.d_ids.copy_from_host(pin_ids1.data(), 16ull * kTopK * sizeof(std::int32_t), stream.get());
        ctx.d_wts.copy_from_host(pin_wts1.data(), 16ull * kTopK * sizeof(float), stream.get());
        ctx.d_routed_out.copy_from_host(pin_poison1.data(), bytes1, stream.get());
        ctx.moe.forward_routed_only(
            ctx.d_in.data(), ctx.d_ids.data_as<std::int32_t>(), ctx.d_wts.data_as<float>(),
            ctx.d_routed_out.data(), 16, stream.get());
        ctx.d_routed_out.copy_to_host(pin_out1.data(), bytes1, stream.get());

        ctx.d_in.copy_from_host(pin_in2.data(), bytes2, stream.get());
        ctx.d_ids.copy_from_host(pin_ids2.data(), 1ull * kTopK * sizeof(std::int32_t), stream.get());
        ctx.d_wts.copy_from_host(pin_wts2.data(), 1ull * kTopK * sizeof(float), stream.get());
        ctx.d_routed_out.copy_from_host(pin_poison2.data(), bytes2, stream.get());
        ctx.moe.forward_routed_only(
            ctx.d_in.data(), ctx.d_ids.data_as<std::int32_t>(), ctx.d_wts.data_as<float>(),
            ctx.d_routed_out.data(), 1, stream.get());
        ctx.d_routed_out.copy_to_host(pin_out2.data(), bytes2, stream.get());

        stream.synchronize();

        std::vector<std::uint16_t> out1(elems1);
        std::vector<std::uint16_t> out2(elems2);
        std::memcpy(out1.data(), pin_out1.data(), bytes1);
        std::memcpy(out2.data(), pin_out2.data(), bytes2);

        require(out1 == res_t16.routed_out,
                "E_cuda_stream_ordering: chained batch 1 (16 tokens) mismatched reference");
        require(out2 == res_t1_8_0.routed_out,
                "E_cuda_stream_ordering: chained batch 2 (1 token) mismatched reference");
    }

    const auto final_stats = ctx.moe.stats();
    std::cout << "Stats: forward_calls=" << final_stats.forward_calls
              << " routed_only_calls=" << final_stats.routed_only_calls
              << " gpu_routed_slots=" << final_stats.gpu_routed_slots
              << " cpu_routed_slots=" << final_stats.cpu_routed_slots << "\n";
    require(final_stats.routed_only_calls == 12 &&
                final_stats.forward_calls == 18 &&
                final_stats.cpu_routed_slots == 0 &&
                final_stats.gpu_compressed_bytes > 0,
            "Unexpected final MoeExecutionStats counters");

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int device = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--device" && i + 1 < argc) {
                device = std::stoi(argv[++i]);
            } else if (arg == "--help") {
                std::cout << "Usage: hybrid_moe_routed_only_cuda_test [--device N]\n";
                return 0;
            } else {
                throw std::invalid_argument("Unknown argument: " + arg);
            }
        }
        const int rc = run_all(device);
        if (rc == 0) {
            std::cout << "HYBRID_MOE_ROUTED_ONLY_CUDA_TEST_STATUS: PASS\n";
        }
        return rc;
    } catch (const std::exception& ex) {
        std::cerr << "HYBRID_MOE_ROUTED_ONLY_CUDA_TEST_STATUS: FAIL: " << ex.what() << "\n";
        return 1;
    }
}

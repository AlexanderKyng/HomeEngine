// A GDN decode step must give a row the same output and the same recurrent state whatever
// the batch width, because a decode step is the one shape where the same row is recomputed
// under a different launch width depending only on how many sequences happen to be resident.
// Until `qwen38_gdn_decode_rows` existed it did not: `m == 1` went through a dedicated trio
// (`bf16_gemv_ab_pair_m1_kernel`, `gdn_causal_conv1d_silu_m1_kernel`,
// `gdn86_delta_rule_bv8_m1_kernel`) while every wider batch projected a and b with cuBLASLt
// and reduced the delta rule's 128 state rows over 8 lanes of 16 instead of 4 lanes of 32.
// Two different reduction trees, chosen from M, is what moved a row by ~1e-7 when another
// row joined the launch.
//
// Three properties are checked, and they are different failures:
//   * continuity -- the width-1 step is bit-identical to the frozen trio it replaced, so an
//     existing mono reference stays valid and the fix cannot be hiding in a mono change;
//   * invariance -- every row of a width-w step is bit-identical, raw bits, to that same row
//     stepped on its own, for every w in 2..kGdnDecodeMaxRows, on the BF16 output, the BF16
//     a/b gates, the BF16 conv history and the FP32 [128, 128] recurrent state;
//   * exactness -- the row is the GDN recurrence, not merely a consistent mistake: the state
//     and the output are measured against a float64 replay built from the same operands.
//
// Rows carry distinct data on purpose. Replicated rows would let a row-indexing bug pass as
// invariance, since every row would then be wrong in the same way.

#include "homeengine/qwen38_flash_next_layer.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using homeengine::runtime::GdnDecodeRowsSpec;
using homeengine::runtime::kGdnDecodeMaxRows;
using homeengine::runtime::qwen38_gdn_decode_rows;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAILED: %s\n", what);
        std::fprintf(stderr, "GDN_DECODE_WIDTH_INVARIANCE_TEST_STATUS: FAIL\n");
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

struct Dev {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    explicit Dev(std::size_t size) : bytes(size) {
        check(cudaMalloc(&ptr, size), "cudaMalloc");
    }
    ~Dev() { if (ptr) cudaFree(ptr); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    float* f32() { return static_cast<float*>(ptr); }
    __nv_bfloat16* bf16() { return static_cast<__nv_bfloat16*>(ptr); }
};

// ---- The pre-fix single-row trio, frozen verbatim from bcf2c2f ----------------------
// Kept because the continuity leg is the only thing that can prove the mono row did not
// move while the wide rows were being made to match it.

__global__ __launch_bounds__(256)
void frozen_gdn_causal_conv1d_silu_m1_kernel(const __nv_bfloat16* __restrict__ mixed_qkv,
                                             const __nv_bfloat16* __restrict__ conv_weight,
                                             __nv_bfloat16* __restrict__ conv_state,
                                             __nv_bfloat16* __restrict__ out_q,
                                             __nv_bfloat16* __restrict__ out_k,
                                             __nv_bfloat16* __restrict__ out_v,
                                             int conv_dim,
                                             int key_dim,
                                             int value_dim) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const uint2 w_u2 = *reinterpret_cast<const uint2*>(conv_weight + static_cast<std::size_t>(c) * 4);
    const uint2 s_u2 = *reinterpret_cast<const uint2*>(conv_state + static_cast<std::size_t>(c) * 4);
    const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_u2);
    const auto* s2 = reinterpret_cast<const __nv_bfloat162*>(&s_u2);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float2 sf0 = __bfloat1622float2(s2[0]);
    const float2 sf1 = __bfloat1622float2(s2[1]);

    const float h0 = sf0.y;
    const float h1 = sf1.x;
    const float h2 = sf1.y;
    const float h3 = __bfloat162float(mixed_qkv[c]);

    const float conv_acc = wf0.x * h0 + wf0.y * h1 + wf1.x * h2 + wf1.y * h3;
    const float conv_bf = __bfloat162float(__float2bfloat16(conv_acc));
    const float act = conv_bf / (1.0f + expf(-conv_bf));
    const __nv_bfloat16 out_val = __float2bfloat16(act);

    if (c < key_dim) {
        out_q[c] = out_val;
    } else if (c < 2 * key_dim) {
        out_k[c - key_dim] = out_val;
    } else {
        out_v[c - 2 * key_dim] = out_val;
    }

    uint2 out_s_u2;
    auto* os2 = reinterpret_cast<__nv_bfloat162*>(&out_s_u2);
    os2[0] = __floats2bfloat162_rn(h0, h1);
    os2[1] = __floats2bfloat162_rn(h2, h3);
    *reinterpret_cast<uint2*>(conv_state + static_cast<std::size_t>(c) * 4) = out_s_u2;
}

__global__ __launch_bounds__(256)
void frozen_bf16_gemv_ab_pair_m1_kernel(const __nv_bfloat16* __restrict__ a,
                                        const __nv_bfloat16* __restrict__ wb_nk,
                                        const __nv_bfloat16* __restrict__ wa_nk,
                                        __nv_bfloat16* __restrict__ out_b,
                                        __nv_bfloat16* __restrict__ out_a,
                                        int n,
                                        int k) {
    const int blk = static_cast<int>(blockIdx.x);
    const bool is_a = (blk >= n);
    const int col = is_a ? (blk - n) : blk;
    const __nv_bfloat16* w_nk = is_a ? wa_nk : wb_nk;
    __nv_bfloat16* out = is_a ? out_a : out_b;

    const int tid = static_cast<int>(threadIdx.x);
    const int k8 = k >> 3;
    const auto* a8 = reinterpret_cast<const uint4*>(a);
    const auto* w8 = reinterpret_cast<const uint4*>(w_nk + static_cast<std::size_t>(col) * k);
    float sum = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        const uint4 av = a8[i];
        const uint4 wv = __ldg(&w8[i]);
        const auto* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(a2[j]);
            const float2 wf = __bfloat1622float2(w2[j]);
            sum = fmaf(af.x, wf.x, sum);
            sum = fmaf(af.y, wf.y, sum);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    __shared__ float warp_sums[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        float total = (lane_id < 8) ? warp_sums[lane_id] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane_id == 0) {
            out[col] = __float2bfloat16_rn(total);
        }
    }
}

__global__ __launch_bounds__(128)
void frozen_gdn86_delta_rule_bv8_m1_kernel(const __nv_bfloat16* __restrict__ q_bf16,
                                           const __nv_bfloat16* __restrict__ k_bf16,
                                           const __nv_bfloat16* __restrict__ v_bf16,
                                           const __nv_bfloat16* __restrict__ in_b,
                                           const __nv_bfloat16* __restrict__ in_a,
                                           const __nv_bfloat16* __restrict__ dt_bias,
                                           const __nv_bfloat16* __restrict__ a_log,
                                           float* __restrict__ recurrent_state,
                                           __nv_bfloat16* __restrict__ out_bf16,
                                           int num_k_heads,
                                           int num_v_heads) {
    const int d_blk = static_cast<int>(blockIdx.x);  // 0..15
    const int v_head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r_warp = lane >> 3;  // 0..3 rows in parallel
    const int d_lane = lane & 7;   // 0..7 contiguous d (32B coalesced sector)
    const int d_base = d_blk * 8;
    const int d = d_base + d_lane;

    const int repeat_factor = num_v_heads / num_k_heads;
    const int k_head = v_head / repeat_factor;

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_v[8];
    __shared__ float sh_beta;
    __shared__ float sh_decay;
    __shared__ float sh_kv[4][8];
    __shared__ float sh_delta[8];
    __shared__ float sh_out[4][8];

    if (warp_id == 0) {
        const std::size_t qk_base = static_cast<std::size_t>(k_head) * 128 + lane * 4;
        float q_vals[4];
        float k_vals[4];
        float q2 = 0.0f;
        float k2 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float qv = __bfloat162float(q_bf16[qk_base + c]);
            const float kv = __bfloat162float(k_bf16[qk_base + c]);
            q_vals[c] = qv;
            k_vals[c] = kv;
            q2 += qv * qv;
            k2 += kv * kv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        const float inv_q = rsqrtf(q2 + 1e-6f) * rsqrtf(128.0f);
        const float inv_k = rsqrtf(k2 + 1e-6f);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int r = lane * 4 + c;
            sh_q[r] = q_vals[c] * inv_q;
            sh_k[r] = k_vals[c] * inv_k;
        }
        if (lane < 8) {
            sh_v[lane] = __bfloat162float(v_bf16[static_cast<std::size_t>(v_head) * 128 + d_base + lane]);
        }
        if (lane == 0) {
            const float b_f = __bfloat162float(in_b[v_head]);
            sh_beta = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_f))));
            const float a_f = __bfloat162float(in_a[v_head]);
            const float dt_b = __bfloat162float(dt_bias[v_head]);
            const float x = a_f + dt_b;
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            sh_decay = expf(-expf(__bfloat162float(a_log[v_head])) * sp);
        }
    }
    __syncthreads();

    const float decay_t = sh_decay;
    float* state_head = recurrent_state + static_cast<std::size_t>(v_head) * (128ULL * 128ULL);

    float s[8];
    float kv_part = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 16 + warp_id * 4 + r_warp;
        const float sv = state_head[static_cast<std::size_t>(row) * 128 + d] * decay_t;
        s[it] = sv;
        kv_part += sv * sh_k[row];
    }
    kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 8);
    kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 16);
    if (r_warp == 0) {
        sh_kv[warp_id][d_lane] = kv_part;
    }
    __syncthreads();

    if (warp_id == 0 && r_warp == 0) {
        const float kv_tot =
            sh_kv[0][d_lane] + sh_kv[1][d_lane] + sh_kv[2][d_lane] + sh_kv[3][d_lane];
        sh_delta[d_lane] = (sh_v[d_lane] - kv_tot) * sh_beta;
    }
    __syncthreads();

    const float delta_d = sh_delta[d_lane];
    float out_part = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int row = it * 16 + warp_id * 4 + r_warp;
        const float s_new = s[it] + sh_k[row] * delta_d;
        state_head[static_cast<std::size_t>(row) * 128 + d] = s_new;
        out_part += s_new * sh_q[row];
    }
    out_part += __shfl_xor_sync(0xffffffffu, out_part, 8);
    out_part += __shfl_xor_sync(0xffffffffu, out_part, 16);
    if (r_warp == 0) {
        sh_out[warp_id][d_lane] = out_part;
    }
    __syncthreads();

    if (warp_id == 0 && r_warp == 0) {
        const float out_tot =
            sh_out[0][d_lane] + sh_out[1][d_lane] + sh_out[2][d_lane] + sh_out[3][d_lane];
        out_bf16[static_cast<std::size_t>(v_head) * 128 + d] = __float2bfloat16(out_tot);
    }
}

// The pre-fix dispatch for one row, in the order the layer ran it.
void run_frozen_single_row(const GdnDecodeRowsSpec& s, int key_dim, int value_dim) {
    const int conv_dim = 2 * key_dim + value_dim;
    frozen_bf16_gemv_ab_pair_m1_kernel<<<s.num_v_heads * 2, 256, 0, s.stream>>>(
        static_cast<const __nv_bfloat16*>(s.branch_in_bf16),
        static_cast<const __nv_bfloat16*>(s.in_proj_b_w),
        static_cast<const __nv_bfloat16*>(s.in_proj_a_w),
        static_cast<__nv_bfloat16*>(s.out_b_bf16),
        static_cast<__nv_bfloat16*>(s.out_a_bf16),
        s.num_v_heads, s.hidden);
    check(cudaGetLastError(), "frozen gemv");
    frozen_gdn_causal_conv1d_silu_m1_kernel<<<(conv_dim + 255) / 256, 256, 0, s.stream>>>(
        static_cast<const __nv_bfloat16*>(s.mixed_qkv_bf16),
        static_cast<const __nv_bfloat16*>(s.conv1d_w),
        static_cast<__nv_bfloat16*>(s.conv_state_bf16),
        static_cast<__nv_bfloat16*>(s.q_bf16),
        static_cast<__nv_bfloat16*>(s.k_bf16),
        static_cast<__nv_bfloat16*>(s.v_bf16),
        conv_dim, key_dim, value_dim);
    check(cudaGetLastError(), "frozen conv1d");
    frozen_gdn86_delta_rule_bv8_m1_kernel<<<dim3(16, s.num_v_heads), 128, 0, s.stream>>>(
        static_cast<const __nv_bfloat16*>(s.q_bf16),
        static_cast<const __nv_bfloat16*>(s.k_bf16),
        static_cast<const __nv_bfloat16*>(s.v_bf16),
        static_cast<const __nv_bfloat16*>(s.out_b_bf16),
        static_cast<const __nv_bfloat16*>(s.out_a_bf16),
        static_cast<const __nv_bfloat16*>(s.dt_bias_bf16),
        static_cast<const __nv_bfloat16*>(s.a_log_bf16),
        s.recurrent_state_f32,
        static_cast<__nv_bfloat16*>(s.out_bf16),
        s.num_k_heads, s.num_v_heads);
    check(cudaGetLastError(), "frozen delta rule");
}

struct Diff {
    int differing = 0;
    int at = -1;
    std::uint32_t got = 0;
    std::uint32_t want = 0;
};

Diff compare_bits(const void* got, const void* want, std::size_t count, std::size_t elem_bytes) {
    Diff d;
    const auto* g = static_cast<const std::uint8_t*>(got);
    const auto* w = static_cast<const std::uint8_t*>(want);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t off = i * elem_bytes;
        if (std::memcmp(g + off, w + off, elem_bytes) != 0) {
            ++d.differing;
            if (d.at < 0) {
                d.at = static_cast<int>(i);
                if (elem_bytes == 2) {
                    std::uint16_t a = 0, b = 0;
                    std::memcpy(&a, g + off, 2);
                    std::memcpy(&b, w + off, 2);
                    d.got = a;
                    d.want = b;
                } else {
                    std::memcpy(&d.got, g + off, 4);
                    std::memcpy(&d.want, w + off, 4);
                }
            }
        }
    }
    return d;
}

template <typename T>
void to_device(T* dst, const std::vector<T>& src, std::size_t count, std::size_t offset = 0) {
    check(cudaMemcpy(dst + offset, src.data(), count * sizeof(T), cudaMemcpyHostToDevice),
          "upload");
}

template <typename T>
std::vector<T> from_device(const T* src, std::size_t count) {
    std::vector<T> dst(count);
    check(cudaMemcpy(dst.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return dst;
}

// One BF16 ulp of a value: the format carries 7 explicit mantissa bits, so consecutive
// values are 2^(exponent - 7) apart. A relative bound would be degenerate here -- when the
// 128-term dot cancels, the sum is tiny and its ulp is tiny while the FP32 accumulator's
// error floor is set by the partial magnitudes, not by the final value.
double bf16_ulp(double value) {
    if (value == 0.0) return std::ldexp(1.0, -133);
    return std::ldexp(1.0, std::ilogb(std::fabs(value)) - 7);
}

}  // namespace

int main() {
    int device = 0;
    check(cudaGetDevice(&device), "getDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "getDeviceProperties");

    // The production shape: Qwen4-35B-A3B at TP=2 -> 8 k-heads, 16 v-heads, hidden 2048.
    constexpr int kHidden = 2048;
    constexpr int kKHeads = 8;
    constexpr int kVHeads = 16;
    constexpr int kHeadDim = 128;
    constexpr int kRows = kGdnDecodeMaxRows;
    const int key_dim = kKHeads * kHeadDim;
    const int value_dim = kVHeads * kHeadDim;
    const int conv_dim = 2 * key_dim + value_dim;
    const int repeat = kVHeads / kKHeads;
    constexpr std::size_t kStateStride = 128ull * 128ull;

    std::printf("gdn_decode_width_invariance device=%s sm_%d%d maxRows=%d hidden=%d k_heads=%d "
                "v_heads=%d conv_dim=%d\n",
                prop.name, prop.major, prop.minor, kGdnDecodeMaxRows, kHidden, kKHeads, kVHeads,
                conv_dim);

    // ---- host fixtures ------------------------------------------------------------
    Rng rng;
    std::vector<__nv_bfloat16> h_in(static_cast<std::size_t>(kRows) * kHidden);
    for (auto& v : h_in) v = __float2bfloat16_rn(0.5f * rng.gauss());
    std::vector<__nv_bfloat16> h_wb(static_cast<std::size_t>(kVHeads) * kHidden);
    std::vector<__nv_bfloat16> h_wa(h_wb.size());
    for (auto& v : h_wb) v = __float2bfloat16_rn(0.05f * rng.gauss());
    for (auto& v : h_wa) v = __float2bfloat16_rn(0.05f * rng.gauss());
    std::vector<__nv_bfloat16> h_qkv(static_cast<std::size_t>(kRows) * conv_dim);
    for (auto& v : h_qkv) v = __float2bfloat16_rn(0.7f * rng.gauss());
    std::vector<__nv_bfloat16> h_conv_w(static_cast<std::size_t>(conv_dim) * 4);
    for (auto& v : h_conv_w) v = __float2bfloat16_rn(0.6f * rng.gauss() + 0.4f);
    std::vector<__nv_bfloat16> h_dt_bias(kVHeads), h_a_log(kVHeads);
    for (auto& v : h_dt_bias) v = __float2bfloat16_rn(0.3f * rng.gauss());
    for (auto& v : h_a_log) v = __float2bfloat16_rn(0.5f * rng.gauss());

    // Distinct warm conv history and recurrent state per row, so a row that reads a
    // neighbour's slab cannot pass unnoticed.
    std::vector<__nv_bfloat16> h_conv0(static_cast<std::size_t>(kRows) * conv_dim * 4);
    for (auto& v : h_conv0) v = __float2bfloat16_rn(0.4f * rng.gauss());
    std::vector<float> h_state0(static_cast<std::size_t>(kRows) * kVHeads * kStateStride);
    for (auto& v : h_state0) v = 0.3f * rng.gauss();

    // ---- device buffers -----------------------------------------------------------
    Dev d_in(static_cast<std::size_t>(kRows) * kHidden * sizeof(__nv_bfloat16));
    Dev d_wb(h_wb.size() * sizeof(__nv_bfloat16));
    Dev d_wa(h_wa.size() * sizeof(__nv_bfloat16));
    Dev d_b(static_cast<std::size_t>(kRows) * kVHeads * sizeof(__nv_bfloat16));
    Dev d_a(static_cast<std::size_t>(kRows) * kVHeads * sizeof(__nv_bfloat16));
    Dev d_qkv(static_cast<std::size_t>(kRows) * conv_dim * sizeof(__nv_bfloat16));
    Dev d_conv_w(h_conv_w.size() * sizeof(__nv_bfloat16));
    Dev d_conv(static_cast<std::size_t>(kRows) * conv_dim * 4 * sizeof(__nv_bfloat16));
    Dev d_q(static_cast<std::size_t>(kRows) * key_dim * sizeof(__nv_bfloat16));
    Dev d_k(d_q.bytes);
    Dev d_v(static_cast<std::size_t>(kRows) * value_dim * sizeof(__nv_bfloat16));
    Dev d_dt(kVHeads * sizeof(__nv_bfloat16));
    Dev d_alog(kVHeads * sizeof(__nv_bfloat16));
    Dev d_state(static_cast<std::size_t>(kRows) * kVHeads * kStateStride * sizeof(float));
    Dev d_out(static_cast<std::size_t>(kRows) * value_dim * sizeof(__nv_bfloat16));

    to_device(d_wb.bf16(), h_wb, h_wb.size());
    to_device(d_wa.bf16(), h_wa, h_wa.size());
    to_device(d_conv_w.bf16(), h_conv_w, h_conv_w.size());
    to_device(d_dt.bf16(), h_dt_bias, h_dt_bias.size());
    to_device(d_alog.bf16(), h_a_log, h_a_log.size());

    auto make_spec = [&](int rows, bool has_previous_state) {
        GdnDecodeRowsSpec s;
        s.branch_in_bf16 = d_in.ptr;
        s.in_proj_b_w = d_wb.ptr;
        s.in_proj_a_w = d_wa.ptr;
        s.out_b_bf16 = d_b.ptr;
        s.out_a_bf16 = d_a.ptr;
        s.mixed_qkv_bf16 = d_qkv.ptr;
        s.conv1d_w = d_conv_w.ptr;
        s.conv_state_bf16 = d_conv.ptr;
        s.q_bf16 = d_q.ptr;
        s.k_bf16 = d_k.ptr;
        s.v_bf16 = d_v.ptr;
        s.dt_bias_bf16 = d_dt.ptr;
        s.a_log_bf16 = d_alog.ptr;
        s.recurrent_state_f32 = d_state.f32();
        s.out_bf16 = d_out.ptr;
        s.rows = rows;
        s.hidden = kHidden;
        s.num_k_heads = kKHeads;
        s.num_v_heads = kVHeads;
        s.head_dim = kHeadDim;
        s.has_previous_state = has_previous_state;
        s.stream = nullptr;
        return s;
    };

    const std::size_t conv_row = static_cast<std::size_t>(conv_dim) * 4;
    const std::size_t state_row = static_cast<std::size_t>(kVHeads) * kStateStride;

    struct Row {
        std::vector<__nv_bfloat16> out, b, a, conv;
        std::vector<float> state;
    };
    auto read_rows = [&](int rows) {
        std::vector<Row> r(static_cast<std::size_t>(rows));
        const auto out = from_device(d_out.bf16(), static_cast<std::size_t>(rows) * value_dim);
        const auto b = from_device(d_b.bf16(), static_cast<std::size_t>(rows) * kVHeads);
        const auto a = from_device(d_a.bf16(), static_cast<std::size_t>(rows) * kVHeads);
        const auto conv = from_device(d_conv.bf16(), rows * conv_row);
        const auto state = from_device(d_state.f32(), rows * state_row);
        for (int i = 0; i < rows; ++i) {
            auto& e = r[static_cast<std::size_t>(i)];
            e.out.assign(out.begin() + i * value_dim, out.begin() + (i + 1) * value_dim);
            e.b.assign(b.begin() + static_cast<std::ptrdiff_t>(i) * kVHeads,
                       b.begin() + static_cast<std::ptrdiff_t>(i + 1) * kVHeads);
            e.a.assign(a.begin() + static_cast<std::ptrdiff_t>(i) * kVHeads,
                       a.begin() + static_cast<std::ptrdiff_t>(i + 1) * kVHeads);
            e.conv.assign(conv.begin() + static_cast<std::ptrdiff_t>(i * conv_row),
                          conv.begin() + static_cast<std::ptrdiff_t>((i + 1) * conv_row));
            e.state.assign(state.begin() + static_cast<std::ptrdiff_t>(i * state_row),
                           state.begin() + static_cast<std::ptrdiff_t>((i + 1) * state_row));
        }
        return r;
    };

    // Load row `r`'s inputs into slot `slot` without touching another slot.
    auto load_row_into_slot = [&](int r, int slot) {
        check(cudaMemcpy(d_in.bf16() + static_cast<std::size_t>(slot) * kHidden,
                         h_in.data() + static_cast<std::size_t>(r) * kHidden,
                         kHidden * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "row in");
        check(cudaMemcpy(d_qkv.bf16() + static_cast<std::size_t>(slot) * conv_dim,
                         h_qkv.data() + static_cast<std::size_t>(r) * conv_dim,
                         static_cast<std::size_t>(conv_dim) * sizeof(__nv_bfloat16),
                         cudaMemcpyHostToDevice), "row qkv");
        check(cudaMemcpy(d_conv.bf16() + slot * conv_row,
                         h_conv0.data() + static_cast<std::size_t>(r) * conv_row,
                         conv_row * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "row conv");
        check(cudaMemcpy(d_state.f32() + slot * state_row,
                         h_state0.data() + static_cast<std::size_t>(r) * state_row,
                         state_row * sizeof(float), cudaMemcpyHostToDevice), "row state");
    };

    // ---- 1. reference: each row stepped on its own ---------------------------------
    std::printf("\n[1] width 1, every row on its own\n");
    std::vector<Row> alone(static_cast<std::size_t>(kRows));
    for (int r = 0; r < kRows; ++r) {
        load_row_into_slot(r, 0);
        qwen38_gdn_decode_rows(make_spec(1, true));
        check(cudaDeviceSynchronize(), "sync width 1");
        alone[static_cast<std::size_t>(r)] = read_rows(1)[0];
    }
    std::printf("  computed %d single-row steps\n", kRows);

    // ---- 2. continuity: the width-1 step is the frozen trio ------------------------
    // Two reachable variants. `has_previous_state == false` only ever coexists with a zeroed
    // conv slab (GdnLayerState::allocate/reset memset the slab and clear the flag together),
    // so the cold case runs against zeros -- which is also why honouring the flag instead of
    // reading the slab unconditionally cannot move the mono row.
    std::printf("\n[2] width 1 vs the frozen pre-fix trio\n");
    for (int warm = 1; warm >= 0; --warm) {
        int differing = 0;
        for (int r = 0; r < kRows; ++r) {
            load_row_into_slot(r, 0);
            if (!warm) check(cudaMemset(d_conv.ptr, 0, conv_row * sizeof(__nv_bfloat16)), "zero");
            qwen38_gdn_decode_rows(make_spec(1, warm != 0));
            check(cudaDeviceSynchronize(), "sync new");
            const Row got = read_rows(1)[0];

            load_row_into_slot(r, 0);
            if (!warm) check(cudaMemset(d_conv.ptr, 0, conv_row * sizeof(__nv_bfloat16)), "zero");
            run_frozen_single_row(make_spec(1, warm != 0), key_dim, value_dim);
            check(cudaDeviceSynchronize(), "sync frozen");
            const Row want = read_rows(1)[0];

            differing += compare_bits(got.out.data(), want.out.data(), got.out.size(), 2).differing;
            differing += compare_bits(got.b.data(), want.b.data(), got.b.size(), 2).differing;
            differing += compare_bits(got.a.data(), want.a.data(), got.a.size(), 2).differing;
            differing += compare_bits(got.conv.data(), want.conv.data(), got.conv.size(), 2).differing;
            differing += compare_bits(got.state.data(), want.state.data(), got.state.size(), 4).differing;
        }
        std::printf("  %s: %d differing over %d rows x (out, b, a, conv, state)\n",
                    warm ? "warm (has_previous_state set)" : "cold (zeroed conv slab)", differing,
                    kRows);
        require(differing == 0, "the width-1 step is bit-identical to the frozen mono trio");
    }

    // ---- 3. invariance across every decode width -----------------------------------
    std::printf("\n[3] width 2..%d vs the same row stepped alone\n", kRows);
    int total_differing = 0;
    const std::size_t row_elems = value_dim + 2ull * kVHeads + conv_row + state_row;
    for (int w = 2; w <= kRows; ++w) {
        for (int r = 0; r < w; ++r) load_row_into_slot(r, r);
        qwen38_gdn_decode_rows(make_spec(w, true));
        check(cudaDeviceSynchronize(), "sync wide");
        const std::vector<Row> got = read_rows(w);
        int differing = 0;
        for (int r = 0; r < w; ++r) {
            const Row& ref = alone[static_cast<std::size_t>(r)];
            const Row& g = got[static_cast<std::size_t>(r)];
            const Diff dout = compare_bits(g.out.data(), ref.out.data(), ref.out.size(), 2);
            const Diff db = compare_bits(g.b.data(), ref.b.data(), ref.b.size(), 2);
            const Diff da = compare_bits(g.a.data(), ref.a.data(), ref.a.size(), 2);
            const Diff dc = compare_bits(g.conv.data(), ref.conv.data(), ref.conv.size(), 2);
            const Diff ds = compare_bits(g.state.data(), ref.state.data(), ref.state.size(), 4);
            const int row_diff =
                dout.differing + db.differing + da.differing + dc.differing + ds.differing;
            if (row_diff != 0 && differing == 0) {
                std::printf("    width %d row %d: out %d b %d a %d conv %d state %d\n", w, r,
                            dout.differing, db.differing, da.differing, dc.differing,
                            ds.differing);
                if (dout.at >= 0)
                    std::printf("      first out element %d: got %04x want %04x\n", dout.at,
                                dout.got, dout.want);
                if (ds.at >= 0)
                    std::printf("      first state word %d: got %08x want %08x\n", ds.at, ds.got,
                                ds.want);
            }
            differing += row_diff;
        }
        total_differing += differing;
        std::printf("  width %d: %d/%zu row-elements differ%s\n", w, differing, w * row_elems,
                    differing == 0 ? "" : "  <-- M-dependent");
    }
    require(total_differing == 0, "every row of every width is bit-identical to the same row alone");

    // ---- 4. exactness against a float64 replay of the same step --------------------
    // Invariance on its own is satisfied by being consistently wrong, so row 0 of a width-1
    // step is replayed in float64 from the operands the kernel actually consumed: the a/b
    // gates and the q/k/v the conv produced are all readable before the recurrence runs, and
    // the recurrence itself is 128-element dots over a 128x128 state.
    std::printf("\n[4] float64 replay of row 0\n");
    {
        load_row_into_slot(0, 0);
        qwen38_gdn_decode_rows(make_spec(1, true));
        check(cudaDeviceSynchronize(), "sync replay");
        const std::vector<Row> rows = read_rows(1);
        const Row& got = rows[0];
        const auto qb = from_device(d_q.bf16(), key_dim);
        const auto kb = from_device(d_k.bf16(), key_dim);
        const auto vb = from_device(d_v.bf16(), value_dim);

        double worst_state_rel = 0.0;
        int state_beyond = 0;
        int out_exact = 0, out_within_two = 0, out_beyond = 0;
        double worst_out_ulp = 0.0;

        for (int h = 0; h < kVHeads; ++h) {
            const int kh = h / repeat;
            double q2 = 0.0, k2 = 0.0;
            for (int c = 0; c < 128; ++c) {
                const double qv = __bfloat162float(qb[static_cast<std::size_t>(kh) * 128 + c]);
                const double kv = __bfloat162float(kb[static_cast<std::size_t>(kh) * 128 + c]);
                q2 += qv * qv;
                k2 += kv * kv;
            }
            const double inv_q = 1.0 / std::sqrt(q2 + 1e-6) * (1.0 / std::sqrt(128.0));
            const double inv_k = 1.0 / std::sqrt(k2 + 1e-6);
            std::vector<double> qn(128), kn(128);
            for (int c = 0; c < 128; ++c) {
                qn[c] = __bfloat162float(qb[static_cast<std::size_t>(kh) * 128 + c]) * inv_q;
                kn[c] = __bfloat162float(kb[static_cast<std::size_t>(kh) * 128 + c]) * inv_k;
            }
            // The gates exactly as the kernel rounds them.
            const double b_f = __bfloat162float(got.b[static_cast<std::size_t>(h)]);
            const double beta =
                __bfloat162float(__float2bfloat16(static_cast<float>(1.0 / (1.0 + std::exp(-b_f)))));
            const double a_f = __bfloat162float(got.a[static_cast<std::size_t>(h)]);
            const double dt_b = __bfloat162float(h_dt_bias[static_cast<std::size_t>(h)]);
            const double x = a_f + dt_b;
            const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
            const double decay =
                std::exp(-std::exp(__bfloat162float(h_a_log[static_cast<std::size_t>(h)])) * sp);

            std::vector<double> s(128 * 128), s_new(128 * 128);
            for (int r = 0; r < 128; ++r) {
                for (int c = 0; c < 128; ++c) {
                    const std::size_t i = static_cast<std::size_t>(r) * 128 + c;
                    s[i] = static_cast<double>(
                               h_state0[static_cast<std::size_t>(h) * kStateStride + i]) *
                           decay;
                }
            }
            for (int d = 0; d < 128; ++d) {
                double kv_dot = 0.0;
                for (int r = 0; r < 128; ++r)
                    kv_dot += s[static_cast<std::size_t>(r) * 128 + d] * kn[r];
                const double delta =
                    (__bfloat162float(vb[static_cast<std::size_t>(h) * 128 + d]) - kv_dot) * beta;
                double out_dot = 0.0;
                for (int r = 0; r < 128; ++r) {
                    const std::size_t i = static_cast<std::size_t>(r) * 128 + d;
                    const double v = s[i] + kn[r] * delta;
                    s_new[i] = v;
                    out_dot += v * qn[r];
                }
                // Output as the kernel produced it.
                const double got_out =
                    __bfloat162float(got.out[static_cast<std::size_t>(h) * 128 + d]);
                const double ulp = bf16_ulp(out_dot);
                const double err = std::fabs(got_out - out_dot);
                if (ulp > 0.0) {
                    const double in_ulp = err / ulp;
                    if (in_ulp <= 0.5) {
                        ++out_exact;
                    } else if (in_ulp <= 2.0) {
                        ++out_within_two;
                    } else {
                        ++out_beyond;
                    }
                    worst_out_ulp = std::max(worst_out_ulp, in_ulp);
                }
            }
            // State, as the kernel wrote it back.
            for (int r = 0; r < 128; ++r) {
                for (int d = 0; d < 128; ++d) {
                    const std::size_t i = static_cast<std::size_t>(r) * 128 + d;
                    const std::size_t k = static_cast<std::size_t>(h) * kStateStride + i;
                    const double diff = std::fabs(static_cast<double>(got.state[k]) - s_new[i]);
                    worst_state_rel = std::max(worst_state_rel, diff);
                    if (diff > 1e-3) ++state_beyond;
                }
            }
        }
        const int total_out = kVHeads * 128;
        std::printf("  output vs float64: %d/%d correctly rounded, %d within 2 ulp, %d beyond; "
                    "worst %.3f ulp\n",
                    out_exact, total_out, out_within_two, out_beyond, worst_out_ulp);
        std::printf("  state vs float64: worst abs deviation %.3e over %d elements (%d above "
                    "1e-3)\n",
                    worst_state_rel, kVHeads * 128 * 128, state_beyond);
        require(out_exact + out_within_two >= total_out * 99 / 100,
                "99% of the outputs land within 2 BF16 ulp of the float64 step");
        require(state_beyond == 0, "the FP32 state tracks the float64 step");
    }

    std::printf("\nGDN_DECODE_WIDTH_INVARIANCE_TEST_STATUS: PASS\n");
    return 0;
}

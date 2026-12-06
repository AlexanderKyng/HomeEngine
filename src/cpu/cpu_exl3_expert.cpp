#include "homeengine/cpu_exl3_expert.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace homeengine::cpu {

namespace {

// Constants matching ExLlamaV3 codebook.cuh mul1 (cb = 2)
constexpr float kInvF16Val  = 0.00676727294921875f;  // 0x1eee
constexpr float kSwInt8     = 4.0f * kInvF16Val;     // 0.027069091796875f
constexpr float kRSqrt128   = 0.08838834764831845f; // 1 / sqrt(128)
constexpr int   kStackDim   = 2560;                 // Fast stack path for Qwen3.8-Flash-Next K <= 2560
constexpr int   kStackPanel = 4 * (kStackDim / 4) * 128; // 320 KiB L2-resident decoded weight panel

struct TileExtractLUT {
    alignas(64) std::int32_t i0[16][16];
    alignas(64) std::int32_t i1[16][16];
    alignas(64) std::int32_t s_lo[16][16];
    alignas(64) std::int32_t s_hi[16][16];
};

TileExtractLUT make_tile_lut(int bpw)
{
    TileExtractLUT lut{};
    const int n_u32 = 8 * bpw;
    for (int blk = 0; blk < 16; ++blk) {
        for (int j = 0; j < 16; ++j) {
            const int t_off = blk * 16 + j;
            const int b0    = (t_off + 257) * bpw - 16;
            const int b1    = b0 + 16;
            const int i0    = (b0 >> 5) % n_u32;
            const int i1    = ((b1 - 1) >> 5) % n_u32;
            const int s0    = (((b1 - 1) >> 5) + 1) * 32 - b1;
            lut.i0[blk][j]   = i0;
            lut.i1[blk][j]   = i1;
            lut.s_lo[blk][j] = s0;
            lut.s_hi[blk][j] = 32 - s0;
        }
    }
    return lut;
}

const TileExtractLUT g_lut2 = make_tile_lut(2);
const TileExtractLUT g_lut3 = make_tile_lut(3);
const TileExtractLUT g_lut4 = make_tile_lut(4);
const TileExtractLUT g_lut5 = make_tile_lut(5);

TileExtractLUT make_tile_lut_3p5()
{
    // EXL3 fractional tile_u16=56: 256 indices form an MSB-first bit ring.
    // KA=3, MASK=0xAAAA assigns 3 bits to even positions and 4 to odd positions.
    TileExtractLUT lut{};
    constexpr int words_u32 = 28;
    for (int blk = 0; blk < 16; ++blk) {
        for (int j = 0; j < 16; ++j) {
            const int i = blk * 16 + j;
            const int d = 3 + (i & 1);
            const int rem = (i + 1) % 16;
            const int end = 896 + ((i + 1) / 16) * 56 + rem * 3 + rem / 2;
            const int b0 = end - 16;
            const int b1 = end;
            const int i0 = (b0 >> 5) % words_u32;
            const int i1 = ((b1 - 1) >> 5) % words_u32;
            const int s0 = (((b1 - 1) >> 5) + 1) * 32 - b1;
            lut.i0[blk][j] = i0;
            lut.i1[blk][j] = i1;
            lut.s_lo[blk][j] = s0;
            lut.s_hi[blk][j] = 32 - s0;
        }
    }
    return lut;
}

const TileExtractLUT g_lut3p5 = make_tile_lut_3p5();

inline const TileExtractLUT& select_lut(int bpw, bool half_bpw) noexcept
{
    if (half_bpw) return g_lut3p5;
    return (bpw == 2) ? g_lut2 : ((bpw == 3) ? g_lut3 : ((bpw == 4) ? g_lut4 : g_lut5));
}

inline void h16_in_zmm(__m512& z) noexcept
{
    const __m512i s1_mask = _mm512_set_epi32(
        0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0,
        0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0);
    const __m512i s2_mask = _mm512_set_epi32(
        0x80000000, 0x80000000, 0, 0, 0x80000000, 0x80000000, 0, 0,
        0x80000000, 0x80000000, 0, 0, 0x80000000, 0x80000000, 0, 0);
    const __m512i s4_mask = _mm512_set_epi32(
        0x80000000, 0x80000000, 0x80000000, 0x80000000, 0, 0, 0, 0,
        0x80000000, 0x80000000, 0x80000000, 0x80000000, 0, 0, 0, 0);
    const __m512i s8_mask = _mm512_set_epi32(
        0x80000000, 0x80000000, 0x80000000, 0x80000000,
        0x80000000, 0x80000000, 0x80000000, 0x80000000,
        0, 0, 0, 0, 0, 0, 0, 0);

    const __m512 p1 = _mm512_permute_ps(z, 0xB1);
    z = _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(z), s1_mask)), p1);
    const __m512 p2 = _mm512_permute_ps(z, 0x4E);
    z = _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(z), s2_mask)), p2);
    const __m512 p4 = _mm512_shuffle_f32x4(z, z, 0xB1);
    z = _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(z), s4_mask)), p4);
    const __m512 p8 = _mm512_shuffle_f32x4(z, z, 0x4E);
    z = _mm512_add_ps(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(z), s8_mask)), p8);
}

inline void had128_avx512(__m512 z[8]) noexcept
{
    for (int i = 0; i < 8; ++i) {
        h16_in_zmm(z[i]);
    }
    for (int i = 0; i < 8; i += 2) {
        const __m512 a = z[i];
        const __m512 b = z[i + 1];
        z[i]     = _mm512_add_ps(a, b);
        z[i + 1] = _mm512_sub_ps(a, b);
    }
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m512 a = z[i + j];
            const __m512 b = z[i + j + 2];
            z[i + j]     = _mm512_add_ps(a, b);
            z[i + j + 2] = _mm512_sub_ps(a, b);
        }
    }
    const __m512 norm = _mm512_set1_ps(kRSqrt128);
    for (int j = 0; j < 4; ++j) {
        const __m512 a = z[j];
        const __m512 b = z[j + 4];
        z[j]     = _mm512_mul_ps(_mm512_add_ps(a, b), norm);
        z[j + 4] = _mm512_mul_ps(_mm512_sub_ps(a, b), norm);
    }
}

inline void decode_exl3_tile_u8_vnni(
    const std::uint16_t* __restrict__ trellis_tile,
    int bpw,
    bool half_bpw,
    std::uint8_t* __restrict__ dst_k4_n16_k4) noexcept
{
    const TileExtractLUT& lut = select_lut(bpw, half_bpw);
    const std::uint32_t* tp   = reinterpret_cast<const std::uint32_t*>(trellis_tile);

    const __m512i w_lo = _mm512_loadu_si512(tp);
    const __m512i w_hi = half_bpw ? _mm512_maskz_loadu_epi32(0x0FFFu, tp + 16)
                       : (bpw == 2) ? w_lo
                       : (bpw == 3) ? _mm512_maskz_loadu_epi32(0x00FFu, tp + 16)
                                    : _mm512_loadu_si512(tp + 16);

    const __m512i vmask16  = _mm512_set1_epi32(0xFFFF);
    const __m512i vmul1    = _mm512_set1_epi32(static_cast<std::int32_t>(0x83DCD12Du));
    const __m512i vones_u8 = _mm512_set1_epi32(0x01010101);
    const __m512i vtwo     = _mm512_set1_epi32(2);
    const __m512i vzero    = _mm512_setzero_si512();

    const __m128i shuf_pair = _mm_set_epi8(
        15, 14, 7, 6,  11, 10, 3, 2,
        13, 12, 5, 4,   9,  8, 1, 0);

    std::uint32_t* dst32 = reinterpret_cast<std::uint32_t*>(dst_k4_n16_k4);
    for (int blk = 0; blk < 16; ++blk) {
        const __m512i vi0   = _mm512_loadu_si512(lut.i0[blk]);
        const __m512i vi1   = _mm512_loadu_si512(lut.i1[blk]);
        const __m512i vlo_s = _mm512_loadu_si512(lut.s_lo[blk]);
        const __m512i vhi_s = _mm512_loadu_si512(lut.s_hi[blk]);

        // tile_u16=80 (5 bpw) contains 40 dwords, beyond the 32-dword
        // two-source permute window. Gather only the 16 words needed for each
        // vector; all other formats retain their existing register path.
        const __m512i a = (bpw == 5 && !half_bpw)
            ? _mm512_i32gather_epi32(vi0, tp, 4)
            : _mm512_permutex2var_epi32(w_lo, vi0, w_hi);
        const __m512i b = (bpw == 5 && !half_bpw)
            ? _mm512_i32gather_epi32(vi1, tp, 4)
            : _mm512_permutex2var_epi32(w_lo, vi1, w_hi);
        const __m512i w0 = _mm512_and_epi32(
            _mm512_or_epi32(_mm512_sllv_epi32(a, vhi_s), _mm512_srlv_epi32(b, vlo_s)),
            vmask16);

        const __m512i p     = _mm512_mullo_epi32(w0, vmul1);
        const __m512i bs    = _mm512_dpbusd_epi32(vzero, p, vones_u8);          // [0, 1020]
        const __m512i u8_32 = _mm512_srli_epi32(_mm512_add_epi32(bs, vtwo), 2); // rounded [0, 255]
        const __m128i b16   = _mm512_cvtepi32_epi8(u8_32);
        const __m128i reord = _mm_shuffle_epi8(b16, shuf_pair);

        const int g    = blk >> 1;
        const int h    = blk & 1;
        const int k4_a = h;
        const int k4_b = h + 2;

        std::uint32_t d[4];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), reord);

        dst32[k4_a * 16 + g]     = d[0];
        dst32[k4_a * 16 + g + 8] = d[1];
        dst32[k4_b * 16 + g]     = d[2];
        dst32[k4_b * 16 + g + 8] = d[3];
    }
}

inline void run_act_prep_i8_rows(
    const std::uint16_t* __restrict__ x_bf16,
    const std::int32_t* __restrict__ src_tok,
    const std::uint16_t* __restrict__ suh_f16,
    std::int8_t* __restrict__ a_i8,
    float* __restrict__ s_a,
    float* __restrict__ sum_a,
    int r_start,
    int r_end,
    int k) noexcept
{
    const int n128 = k / 128;

    alignas(64) float suh_stack[kStackDim];
    alignas(64) float hbuf_stack[kStackDim];
    std::vector<float> suh_heap;
    std::vector<float> hbuf_heap;
    float* suh_f32 = suh_stack;
    float* hbuf    = hbuf_stack;
    if (k > kStackDim) {
        suh_heap.resize(k);
        hbuf_heap.resize(k);
        suh_f32 = suh_heap.data();
        hbuf    = hbuf_heap.data();
    }

    for (int idx = 0; idx < k; idx += 16) {
        const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(suh_f16 + idx));
        _mm512_storeu_ps(suh_f32 + idx, _mm512_cvtph_ps(vh));
    }

    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vmin_q   = _mm512_set1_ps(-127.0f);
    const __m512 vmax_q   = _mm512_set1_ps(127.0f);

    for (int r = r_start; r < r_end; ++r) {
        const int src                    = src_tok ? src_tok[r] : r;
        const std::uint16_t* xrow        = x_bf16 + static_cast<std::size_t>(src) * k;
        __m512 vmax                      = _mm512_setzero_ps();

        for (int c = 0; c < n128; ++c) {
            const int base = c * 128;
            __m512 z[8];
            for (int i = 0; i < 8; ++i) {
                const __m256i xb = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xrow + base + i * 16));
                const __m512 xf = _mm512_castsi512_ps(
                    _mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16));
                z[i] = _mm512_mul_ps(xf, _mm512_loadu_ps(suh_f32 + base + i * 16));
            }
            had128_avx512(z);
            for (int i = 0; i < 8; ++i) {
                _mm512_storeu_ps(hbuf + base + i * 16, z[i]);
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(z[i], abs_mask));
            }
        }

        const float row_max = std::max(_mm512_reduce_max_ps(vmax), 1e-12f);
        s_a[r]              = row_max / 127.0f;
        const __m512 vinv   = _mm512_set1_ps(127.0f / row_max);
        __m512i vsum        = _mm512_setzero_si512();
        std::int8_t* arow   = a_i8 + static_cast<std::size_t>(r) * k;

        for (int idx = 0; idx < k; idx += 16) {
            __m512 qf = _mm512_mul_ps(_mm512_loadu_ps(hbuf + idx), vinv);
            qf        = _mm512_min_ps(vmax_q, _mm512_max_ps(vmin_q, qf));
            const __m512i qi = _mm512_cvtps_epi32(qf);
            vsum             = _mm512_add_epi32(vsum, qi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(arow + idx), _mm512_cvtsepi32_epi8(qi));
        }
        sum_a[r] = static_cast<float>(_mm512_reduce_add_epi32(vsum));
    }
}

inline void run_vnni_gemm_chunk(
    const Exl3ProjectionView& pv,
    const std::int8_t* __restrict__ a_i8_base,
    const float* __restrict__ s_a_base,
    const float* __restrict__ sum_a_base,
    std::uint16_t* __restrict__ y_base,
    std::uint8_t* __restrict__ b_buf,
    int m_start,
    int m_end,
    int n128) noexcept
{
    const int k                = pv.k;
    const int n                = pv.n;
    const int bpw              = pv.bpw;
    const bool half_bpw        = pv.half_bpw;
    const int tiles_n          = n >> 4;
    const int tiles_k          = k >> 4;
    const int words_u16        = half_bpw ? 56 : 16 * bpw;
    const int k4_total         = k >> 2;
    const std::size_t strip_b  = static_cast<std::size_t>(k4_total) * 128;

    for (int s = 0; s < 4; ++s) {
        std::uint8_t* dst_strip = b_buf + s * strip_b;
        const int tn0           = n128 * 8 + s * 2;
        const int tn1           = tn0 + 1;
        for (int tk = 0; tk < tiles_k; ++tk) {
            alignas(64) std::uint8_t t0[256];
            alignas(64) std::uint8_t t1[256];
            decode_exl3_tile_u8_vnni(
                pv.trellis + static_cast<std::size_t>(tk * tiles_n + tn0) * words_u16, bpw, half_bpw, t0);
            decode_exl3_tile_u8_vnni(
                pv.trellis + static_cast<std::size_t>(tk * tiles_n + tn1) * words_u16, bpw, half_bpw, t1);
            for (int k4 = 0; k4 < 4; ++k4) {
                std::uint8_t* out = dst_strip + static_cast<std::size_t>(tk * 4 + k4) * 128;
                _mm512_storeu_si512(out + 0, _mm512_loadu_si512(t0 + k4 * 64));
                _mm512_storeu_si512(out + 64, _mm512_loadu_si512(t1 + k4 * 64));
            }
        }
    }

    const int n_base = n128 * 128;
    __m512 vsvh[8];
    for (int i = 0; i < 8; ++i) {
        const __m256i vh = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(pv.svh + n_base + i * 16));
        vsvh[i] = _mm512_cvtph_ps(vh);
    }

    for (int m = m_start; m < m_end; m += 8) {
        const int mr = std::min(8, m_end - m);
        alignas(64) float h_rows[8][128];

        const std::int8_t* a_ptrs[8];
        for (int r = 0; r < mr; ++r) {
            a_ptrs[r] = a_i8_base + static_cast<std::size_t>(m + r) * k;
        }
        for (int r = mr; r < 8; ++r) {
            a_ptrs[r] = a_ptrs[0];
        }

        for (int s = 0; s < 4; ++s) {
            const std::uint8_t* bp = b_buf + s * strip_b;
            __m512i acc0[8];
            __m512i acc1[8];
            for (int r = 0; r < 8; ++r) {
                acc0[r] = _mm512_setzero_si512();
                acc1[r] = _mm512_setzero_si512();
            }

            for (int k4 = 0; k4 < k4_total; ++k4) {
                const __m512i b0 = _mm512_loadu_si512(bp + static_cast<std::size_t>(k4) * 128 + 0);
                const __m512i b1 = _mm512_loadu_si512(bp + static_cast<std::size_t>(k4) * 128 + 64);
                const int k_off  = k4 * 4;
                for (int r = 0; r < 8; ++r) {
                    std::int32_t a4;
                    std::memcpy(&a4, a_ptrs[r] + k_off, 4);
                    const __m512i va = _mm512_set1_epi32(a4);
                    acc0[r]          = _mm512_dpbusd_epi32(acc0[r], b0, va);
                    acc1[r]          = _mm512_dpbusd_epi32(acc1[r], b1, va);
                }
            }

            for (int r = 0; r < mr; ++r) {
                const __m512 vzp = _mm512_set1_ps(127.5f * sum_a_base[m + r]);
                const __m512 vsc = _mm512_set1_ps(s_a_base[m + r] * kSwInt8);
                const __m512 f0  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(acc0[r]), vzp), vsc);
                const __m512 f1  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(acc1[r]), vzp), vsc);
                _mm512_storeu_ps(&h_rows[r][s * 32 + 0], f0);
                _mm512_storeu_ps(&h_rows[r][s * 32 + 16], f1);
            }
        }

        for (int r = 0; r < mr; ++r) {
            __m512 z[8];
            for (int i = 0; i < 8; ++i) {
                z[i] = _mm512_loadu_ps(&h_rows[r][i * 16]);
            }
            had128_avx512(z);
            std::uint16_t* yptr = y_base + static_cast<std::size_t>(m + r) * n + n_base;
            for (int i = 0; i < 8; i += 2) {
                const __m512 y0   = _mm512_mul_ps(z[i], vsvh[i]);
                const __m512 y1   = _mm512_mul_ps(z[i + 1], vsvh[i + 1]);
                const __m512bh bp = _mm512_cvtne2ps_pbh(y1, y0);
                _mm512_storeu_si512(yptr + i * 16, (__m512i)bp);
            }
        }
    }
}

inline float bf16_to_f32_scalar(std::uint16_t b) noexcept
{
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::uint16_t f32_to_bf16_rn_scalar(float f) noexcept
{
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

inline std::uint8_t* acquire_panel_buf(
    std::uint8_t* stack_buf,
    std::vector<std::uint8_t>& heap_buf,
    int k)
{
    const std::size_t need = static_cast<std::size_t>(k) * 128; // 4 strips * (k/4) * 128B
    if (need <= kStackPanel) {
        return stack_buf;
    }
    if (heap_buf.size() < need) {
        heap_buf.resize(need);
    }
    return heap_buf.data();
}

template <typename T>
void grow_if_smaller(std::vector<T>& vec, std::size_t target)
{
    if (vec.size() < target) {
        vec.resize(target);
    }
}

int compute_m_splits(int m_e, int chunks_n128) noexcept
{
    return (chunks_n128 <= 5) ? std::min(std::max(1, m_e / 32), 6) : (m_e >= 512 ? 2 : 1);
}

float decode_mul1_6_scalar(const std::uint32_t* trellis_tile, int weight_index) noexcept
{
    constexpr float inv = 0.00676727294921875f;
    constexpr float bias = -10.3828125f;
    constexpr int words = 48;
    const int b0 = (weight_index + 257) * 6 - 16;
    const int b1 = b0 + 16;
    const int i0 = (b0 >> 5) % words;
    const int i1 = ((b1 - 1) >> 5) % words;
    const int s0 = (((b1 - 1) >> 5) + 1) * 32 - b1;
    const std::uint32_t code =
        ((trellis_tile[i0] << (32 - s0)) | (trellis_tile[i1] >> s0)) & 0xffffu;
    const std::uint32_t product = code * 0x83DCD12Du;
    const int byte_sum = static_cast<int>((product & 0xffu) + ((product >> 8) & 0xffu) +
                                          ((product >> 16) & 0xffu) + ((product >> 24) & 0xffu));
    return static_cast<float>(byte_sum + 1024) * inv + bias;
}

float decode_mul1_scalar(const std::uint32_t* trellis_tile,
                         int weight_index,
                         int bpw,
                         bool half_bpw) noexcept
{
    constexpr float inv = 0.00676727294921875f;
    constexpr float bias = -10.3828125f;
    const int words = half_bpw ? 28 : 8 * bpw;
    int b0 = 0;
    if (half_bpw) {
        const int rem = (weight_index + 1) % 16;
        const int end = 896 + ((weight_index + 1) / 16) * 56 + rem * 3 + rem / 2;
        b0 = end - 16;
    } else {
        b0 = (weight_index + 257) * bpw - 16;
    }
    const int b1 = b0 + 16;
    const int i0 = (b0 >> 5) % words;
    const int i1 = ((b1 - 1) >> 5) % words;
    const int s0 = (((b1 - 1) >> 5) + 1) * 32 - b1;
    const std::uint32_t lo = trellis_tile[i0] << (32 - s0);
    const std::uint32_t hi = s0 == 32 ? 0u : trellis_tile[i1] >> s0;
    const std::uint32_t code = (lo | hi) & 0xffffu;
    const std::uint32_t product = code * 0x83DCD12Du;
    const int byte_sum = static_cast<int>((product & 0xffu) + ((product >> 8) & 0xffu) +
                                          ((product >> 16) & 0xffu) + ((product >> 24) & 0xffu));
    return static_cast<float>(byte_sum + 1024) * inv + bias;
}

void decode_mul1_6_tile_scalar(const std::uint16_t* tile_u16, float out_kn[16][16]) noexcept
{
    const auto* trellis_tile = reinterpret_cast<const std::uint32_t*>(tile_u16);
    for (int blk = 0; blk < 16; ++blk) {
        const int group = blk >> 1;
        const int half = blk & 1;
        const int k0 = half * 2;
        float decoded[16];
        for (int j = 0; j < 16; ++j) {
            decoded[j] = decode_mul1_6_scalar(trellis_tile, blk * 16 + j);
        }
        auto put = [&](int k, int n, int pair) {
            const int row = k * 2;
            out_kn[row][n] = decoded[pair];
            out_kn[row + 1][n] = decoded[pair + 1];
        };
        put(k0 + 0, group + 0, 0);
        put(k0 + 4, group + 0, 2);
        put(k0 + 0, group + 8, 4);
        put(k0 + 4, group + 8, 6);
        put(k0 + 1, group + 0, 8);
        put(k0 + 5, group + 0, 10);
        put(k0 + 1, group + 8, 12);
        put(k0 + 5, group + 8, 14);
    }
}

void decode_mul1_tile_scalar(const std::uint16_t* tile_u16,
                             int bpw,
                             bool half_bpw,
                             float out_kn[16][16]) noexcept
{
    const auto* words = reinterpret_cast<const std::uint32_t*>(tile_u16);
    for (int blk = 0; blk < 16; ++blk) {
        const int group = blk >> 1;
        const int half = blk & 1;
        const int k0 = half * 2;
        float decoded[16];
        for (int j = 0; j < 16; ++j) {
            decoded[j] = decode_mul1_scalar(words, blk * 16 + j, bpw, half_bpw);
        }
        auto put = [&](int k, int n, int pair) {
            const int row = k * 2;
            out_kn[row][n] = decoded[pair];
            out_kn[row + 1][n] = decoded[pair + 1];
        };
        put(k0 + 0, group + 0, 0);
        put(k0 + 4, group + 0, 2);
        put(k0 + 0, group + 8, 4);
        put(k0 + 4, group + 8, 6);
        put(k0 + 1, group + 0, 8);
        put(k0 + 5, group + 0, 10);
        put(k0 + 1, group + 8, 12);
        put(k0 + 5, group + 8, 14);
    }
}

}  // namespace

void exl3_prepare_w8a8_6bpw(const Exl3ProjectionView& proj,
                            std::int8_t* weights_kn_i8,
                            float* weight_scales_f32)
{
    if (!proj.trellis || !weights_kn_i8 || !weight_scales_f32 || proj.bpw != 6 || proj.half_bpw ||
        proj.k <= 0 || proj.n <= 0 || (proj.k % 128) != 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("exl3_prepare_w8a8_6bpw requires a valid 6-bpw projection and outputs");
    }
    const int tiles_k = proj.k / 16;
    const int tiles_n = proj.n / 16;
    const std::size_t tile_u16 = 96;

    // Each OpenMP worker owns one output tile, so per-column maxima are race-free.
    #pragma omp parallel for schedule(static)
    for (int tn = 0; tn < tiles_n; ++tn) {
        float maxima[16] = {};
        for (int tk = 0; tk < tiles_k; ++tk) {
            float decoded[16][16];
            const auto* tile = proj.trellis +
                (static_cast<std::size_t>(tk) * tiles_n + tn) * tile_u16;
            decode_mul1_6_tile_scalar(tile, decoded);
            for (int k = 0; k < 16; ++k) {
                for (int n = 0; n < 16; ++n) {
                    maxima[n] = std::max(maxima[n], std::fabs(decoded[k][n]));
                }
            }
        }
        for (int n = 0; n < 16; ++n) {
            weight_scales_f32[tn * 16 + n] = maxima[n] == 0.0f ? 1.0f : maxima[n] / 127.0f;
        }
    }

    #pragma omp parallel for schedule(static)
    for (int tn = 0; tn < tiles_n; ++tn) {
        for (int tk = 0; tk < tiles_k; ++tk) {
            float decoded[16][16];
            const auto* tile = proj.trellis +
                (static_cast<std::size_t>(tk) * tiles_n + tn) * tile_u16;
            decode_mul1_6_tile_scalar(tile, decoded);
            for (int k = 0; k < 16; ++k) {
                for (int n = 0; n < 16; ++n) {
                    const int global_k = tk * 16 + k;
                    const int global_n = tn * 16 + n;
                    const float value = decoded[k][n];
                    const float q = std::nearbyint(value / weight_scales_f32[global_n]);
                    const int bounded = std::max(-127, std::min(127, static_cast<int>(q)));
                    weights_kn_i8[static_cast<std::size_t>(global_k) * proj.n + global_n] =
                        static_cast<std::int8_t>(bounded);
                }
            }
        }
    }
}

inline float f16_to_f32_scalar(std::uint16_t h) noexcept
{
    const std::uint32_t sign = (h >> 15) & 1u;
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x3ffu;
    std::uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign << 31;
        } else {
            int e = -1;
            std::uint32_t m = mant;
            do { m <<= 1; --e; } while (!(m & 0x400u));
            bits = (sign << 31) | (static_cast<std::uint32_t>(127 - 15 + 1 + e) << 23) |
                   ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

// In-place normalized Walsh-Hadamard transform of 128 floats (1/sqrt(128) scaling).
inline void fwht128_f32(float* v) noexcept
{
    constexpr float rsqrt = 0.08838834764831845f;
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= rsqrt;
}

static void exl3_prepare_w8a8_impl(const Exl3ProjectionView& proj,
                                  std::int8_t* weights_i8,
                                  float* weight_scales_f32,
                                  bool output_nk)
{
    const bool format_supported = proj.half_bpw ? proj.bpw == 3
                                                : (proj.bpw >= 2 && proj.bpw <= 8);
    if (!proj.trellis || proj.k <= 0 || proj.n <= 0 || (proj.k % 128) != 0 ||
        (proj.n % 128) != 0 || !format_supported) {
        throw std::invalid_argument("exl3_prepare_w8a8 requires a supported EXL3 projection");
    }
    if (!weights_i8 || !weight_scales_f32) {
        throw std::invalid_argument("exl3_prepare_w8a8 requires output buffers");
    }
    const int tiles_k = proj.k / 16;
    const int tiles_n = proj.n / 16;
    const std::size_t tile_u16 = proj.half_bpw ? 56u : static_cast<std::size_t>(16 * proj.bpw);

    #pragma omp parallel for schedule(static)
    for (int tn = 0; tn < tiles_n; ++tn) {
        float maxima[16] = {};
        for (int tk = 0; tk < tiles_k; ++tk) {
            float decoded[16][16];
            const auto* tile = proj.trellis +
                (static_cast<std::size_t>(tk) * tiles_n + tn) * tile_u16;
            decode_mul1_tile_scalar(tile, proj.bpw, proj.half_bpw, decoded);
            for (int k = 0; k < 16; ++k) {
                for (int n = 0; n < 16; ++n) {
                    maxima[n] = std::max(maxima[n], std::fabs(decoded[k][n]));
                }
            }
        }
        for (int n = 0; n < 16; ++n) {
            const int global_n = tn * 16 + n;
            weight_scales_f32[global_n] = maxima[n] == 0.0f ? 1.0f : maxima[n] / 127.0f;
        }
    }

    #pragma omp parallel for schedule(static)
    for (int tn = 0; tn < tiles_n; ++tn) {
        for (int tk = 0; tk < tiles_k; ++tk) {
            float decoded[16][16];
            const auto* tile = proj.trellis +
                (static_cast<std::size_t>(tk) * tiles_n + tn) * tile_u16;
            decode_mul1_tile_scalar(tile, proj.bpw, proj.half_bpw, decoded);
            for (int k = 0; k < 16; ++k) {
                for (int n = 0; n < 16; ++n) {
                    const int global_k = tk * 16 + k;
                    const int global_n = tn * 16 + n;
                    const float q = std::nearbyint(decoded[k][n] / weight_scales_f32[global_n]);
                    const int bounded = std::max(-127, std::min(127, static_cast<int>(q)));
                    const std::size_t offset = output_nk
                        ? static_cast<std::size_t>(global_n) * proj.k + global_k
                        : static_cast<std::size_t>(global_k) * proj.n + global_n;
                    weights_i8[offset] = static_cast<std::int8_t>(bounded);
                }
            }
        }
    }
}

void exl3_prepare_w8a8(const Exl3ProjectionView& proj,
                       std::int8_t* weights_kn_i8,
                       float* weight_scales_f32)
{
    exl3_prepare_w8a8_impl(proj, weights_kn_i8, weight_scales_f32, false);
}

void exl3_prepare_w8a8_prepared(const Exl3ProjectionView& proj,
                                std::int8_t* weights_nk_i8,
                                float* weight_scales_f32)
{
    exl3_prepare_w8a8_impl(proj, weights_nk_i8, weight_scales_f32, true);
}

void exl3_prepare_w8a8_prepared_sliced(
    const Exl3ProjectionView& proj,
    int k_begin,
    int k_len,
    std::span<const std::pair<int, int>> n_ranges,
    std::int8_t* weights_nk_i8,
    float* weight_scales_f32)
{
    const bool format_supported = proj.half_bpw ? proj.bpw == 3
                                                : (proj.bpw >= 2 && proj.bpw <= 8);
    if (!proj.trellis || proj.k <= 0 || proj.n <= 0 || (proj.k % 128) != 0 ||
        (proj.n % 128) != 0 || !format_supported) {
        throw std::invalid_argument("exl3_prepare_w8a8_prepared_sliced requires a supported EXL3 projection");
    }
    if (!weights_nk_i8 || !weight_scales_f32) {
        throw std::invalid_argument("exl3_prepare_w8a8_prepared_sliced requires output buffers");
    }
    if (k_begin < 0 || k_len <= 0 || (k_begin % 128) != 0 || (k_len % 128) != 0 ||
        k_begin + k_len > proj.k) {
        throw std::invalid_argument("exl3_prepare_w8a8_prepared_sliced invalid K slice range");
    }

    const std::pair<int, int> full_n_range{0, proj.n};
    const std::span<const std::pair<int, int>> active_ranges =
        n_ranges.empty() ? std::span<const std::pair<int, int>>(&full_n_range, 1) : n_ranges;

    struct TileNWork {
        int src_tn;
        int dst_n_base;
    };
    std::vector<TileNWork> n_work;
    int total_local_n = 0;
    for (const auto& [n_begin, n_len] : active_ranges) {
        if (n_begin < 0 || n_len <= 0 || (n_begin % 128) != 0 || (n_len % 128) != 0 ||
            n_begin + n_len > proj.n) {
            throw std::invalid_argument("exl3_prepare_w8a8_prepared_sliced invalid N slice range");
        }
        const int tn_begin = n_begin / 16;
        const int tn_count = n_len / 16;
        for (int off = 0; off < tn_count; ++off) {
            n_work.push_back(TileNWork{tn_begin + off, total_local_n + off * 16});
        }
        total_local_n += n_len;
    }

    const int tiles_n_full = proj.n / 16;
    const int tk_begin = k_begin / 16;
    const int tk_count = k_len / 16;
    const std::size_t tile_u16 = proj.half_bpw ? 56u : static_cast<std::size_t>(16 * proj.bpw);
    const int num_work = static_cast<int>(n_work.size());

    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < num_work; ++idx) {
        const auto item = n_work[static_cast<std::size_t>(idx)];
        float maxima[16] = {};
        for (int tk_off = 0; tk_off < tk_count; ++tk_off) {
            float decoded[16][16];
            const auto* tile = proj.trellis +
                (static_cast<std::size_t>(tk_begin + tk_off) * tiles_n_full + item.src_tn) * tile_u16;
            decode_mul1_tile_scalar(tile, proj.bpw, proj.half_bpw, decoded);
            for (int k = 0; k < 16; ++k) {
                for (int n = 0; n < 16; ++n) {
                    maxima[n] = std::max(maxima[n], std::fabs(decoded[k][n]));
                }
            }
        }
        for (int n = 0; n < 16; ++n) {
            weight_scales_f32[item.dst_n_base + n] = maxima[n] == 0.0f ? 1.0f : maxima[n] / 127.0f;
        }
    }

    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < num_work; ++idx) {
        const auto item = n_work[static_cast<std::size_t>(idx)];
        for (int tk_off = 0; tk_off < tk_count; ++tk_off) {
            float decoded[16][16];
            const auto* tile = proj.trellis +
                (static_cast<std::size_t>(tk_begin + tk_off) * tiles_n_full + item.src_tn) * tile_u16;
            decode_mul1_tile_scalar(tile, proj.bpw, proj.half_bpw, decoded);
            for (int n = 0; n < 16; ++n) {
                const int local_n = item.dst_n_base + n;
                const float inv_scale = 1.0f / weight_scales_f32[local_n];
                std::int8_t* dst = weights_nk_i8 + static_cast<std::size_t>(local_n) * k_len + tk_off * 16;
                for (int k = 0; k < 16; ++k) {
                    const float q = std::nearbyint(decoded[k][n] * inv_scale);
                    dst[k] = static_cast<std::int8_t>(std::max(-127, std::min(127, static_cast<int>(q))));
                }
            }
        }
    }
}

// Alternative W6A8 preparation: reconstruct the effective matrix in the original
// basis, W = diag(suh) @ H128 @ q @ H128 @ diag(svh) (normalized H128 per 128
// block), then symmetric per-output-column INT8. Runtime then needs no Hadamard
// transforms at all. `output_nk` selects the W8A8Gemm prepared [N,K] layout.
static void exl3_prepare_w8a8_orig_base_impl(const Exl3ProjectionView& proj,
                                             std::int8_t* weights_i8,
                                             float* weight_scales_f32,
                                             bool output_nk)
{
    const bool format_supported = proj.half_bpw ? proj.bpw == 3
                                                : (proj.bpw >= 2 && proj.bpw <= 8);
    if (!proj.trellis || !proj.suh || !proj.svh || proj.k <= 0 || proj.n <= 0 ||
        (proj.k % 128) != 0 || (proj.n % 128) != 0 || !format_supported) {
        throw std::invalid_argument("exl3_prepare_w8a8_orig_base requires a supported EXL3 projection");
    }
    if (!weights_i8 || !weight_scales_f32) {
        throw std::invalid_argument("exl3_prepare_w8a8_orig_base requires output buffers");
    }
    const int k = proj.k;
    const int n = proj.n;
    const int tiles_k = k / 16;
    const int tiles_n = n / 16;
    const std::size_t tile_u16 = proj.half_bpw ? 56u : static_cast<std::size_t>(16 * proj.bpw);

    // Decode the rotated-basis q [K,N] once (FP32).
    std::vector<float> q(static_cast<std::size_t>(k) * n);
    #pragma omp parallel for schedule(static)
    for (int tn = 0; tn < tiles_n; ++tn) {
        for (int tk = 0; tk < tiles_k; ++tk) {
            float decoded[16][16];
            const auto* tile = proj.trellis +
                (static_cast<std::size_t>(tk) * tiles_n + tn) * tile_u16;
            decode_mul1_tile_scalar(tile, proj.bpw, proj.half_bpw, decoded);
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 16; ++j)
                    q[static_cast<std::size_t>(tk * 16 + i) * n + (tn * 16 + j)] = decoded[i][j];
        }
    }

    std::vector<float> suh_f(k), svh_f(n);
    for (int i = 0; i < k; ++i) suh_f[i] = f16_to_f32_scalar(proj.suh[i]);
    for (int j = 0; j < n; ++j) svh_f[j] = f16_to_f32_scalar(proj.svh[j]);

    // W = diag(suh) @ Hn @ q @ Hn @ diag(svh), applied per 128 block.
    // Pass 1: Hn along K, then scale rows by suh.
    #pragma omp parallel for schedule(static)
    for (int kb = 0; kb < k / 128; ++kb) {
        float buf[128];
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < 128; ++i) buf[i] = q[static_cast<std::size_t>(kb * 128 + i) * n + j];
            fwht128_f32(buf);
            for (int i = 0; i < 128; ++i)
                q[static_cast<std::size_t>(kb * 128 + i) * n + j] = buf[i] * suh_f[kb * 128 + i];
        }
    }
    // Pass 2: Hn along N per 128 block, then scale columns by svh. Column-major
    // staging keeps the transform cache friendly.
    #pragma omp parallel for schedule(static)
    for (int nb = 0; nb < n / 128; ++nb) {
        float buf[128];
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < 128; ++j) buf[j] = q[static_cast<std::size_t>(i) * n + (nb * 128 + j)];
            fwht128_f32(buf);
            for (int j = 0; j < 128; ++j)
                q[static_cast<std::size_t>(i) * n + (nb * 128 + j)] = buf[j] * svh_f[nb * 128 + j];
        }
    }

    // Per-output-column symmetric INT8.
    #pragma omp parallel for schedule(static)
    for (int nb = 0; nb < n; ++nb) {
        float m = 0.0f;
        for (int i = 0; i < k; ++i) m = std::max(m, std::fabs(q[static_cast<std::size_t>(i) * n + nb]));
        weight_scales_f32[nb] = m == 0.0f ? 1.0f : m / 127.0f;
    }
    #pragma omp parallel for schedule(static)
    for (int nb = 0; nb < n; ++nb) {
        const float s = weight_scales_f32[nb];
        for (int i = 0; i < k; ++i) {
            const float v = q[static_cast<std::size_t>(i) * n + nb];
            const int bounded = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(v / s))));
            const std::size_t offset = output_nk ? static_cast<std::size_t>(nb) * k + i
                                                 : static_cast<std::size_t>(i) * n + nb;
            weights_i8[offset] = static_cast<std::int8_t>(bounded);
        }
    }
}

void exl3_prepare_w8a8_orig_base(const Exl3ProjectionView& proj,
                                 std::int8_t* weights_kn_i8,
                                 float* weight_scales_f32)
{
    exl3_prepare_w8a8_orig_base_impl(proj, weights_kn_i8, weight_scales_f32, false);
}

void exl3_prepare_w8a8_orig_base_prepared(const Exl3ProjectionView& proj,
                                          std::int8_t* weights_nk_i8,
                                          float* weight_scales_f32)
{
    exl3_prepare_w8a8_orig_base_impl(proj, weights_nk_i8, weight_scales_f32, true);
}

void validate_exl3_projection(const Exl3ProjectionView& proj)
{
    if (!proj.trellis || !proj.suh || !proj.svh) {
        throw std::invalid_argument("Exl3ProjectionView contains null tensor pointer");
    }
    if (proj.k <= 0 || (proj.k % 128) != 0) {
        throw std::invalid_argument("Exl3ProjectionView.k must be a positive multiple of 128");
    }
    if (proj.n <= 0 || (proj.n % 128) != 0) {
        throw std::invalid_argument("Exl3ProjectionView.n must be a positive multiple of 128");
    }
    if (proj.half_bpw ? proj.bpw != 3 : (proj.bpw < 2 || proj.bpw > 5)) {
        throw std::invalid_argument("Exl3ProjectionView must describe 2, 3, 4, 5, or explicit 3.5 bpw");
    }
}

void validate_exl3_expert(const Exl3ExpertView& expert)
{
    validate_exl3_projection(expert.gate);
    validate_exl3_projection(expert.up);
    validate_exl3_projection(expert.down);
    if (expert.gate.k != expert.up.k || expert.gate.n != expert.up.n) {
        throw std::invalid_argument("Exl3ExpertView gate and up shapes must match");
    }
    if (expert.down.k != expert.gate.n || expert.down.n != expert.gate.k) {
        throw std::invalid_argument("Exl3ExpertView down shape must transpose gate/up dimensions");
    }
}

Exl3CpuWorkspace::Exl3CpuWorkspace(
    int max_tokens,
    int max_pairs,
    int max_experts,
    int hidden_dim,
    int inter_dim)
{
    reserve(max_tokens, max_pairs, max_experts, hidden_dim, inter_dim);
}

void Exl3CpuWorkspace::reserve(
    int max_tokens,
    int max_pairs,
    int max_experts,
    int hidden_dim,
    int inter_dim)
{
    if (max_tokens < 0 || max_pairs < 0 || max_experts < 0 || hidden_dim <= 0 || inter_dim <= 0) {
        throw std::invalid_argument("Invalid negative or zero workspace capacity");
    }
    const int k_max = std::max(hidden_dim, inter_dim);

    grow_if_smaller(exp_counts, static_cast<std::size_t>(max_experts));
    grow_if_smaller(exp_cursor, static_cast<std::size_t>(max_experts));
    grow_if_smaller(row_to_tok, static_cast<std::size_t>(max_pairs));
    grow_if_smaller(tok_cnt, static_cast<std::size_t>(max_tokens));
    grow_if_smaller(tok_rows, static_cast<std::size_t>(max_pairs));
    grow_if_smaller(tok_weights, static_cast<std::size_t>(max_pairs));

    active_buckets.reserve(static_cast<std::size_t>(max_experts));
    act_tasks.reserve(static_cast<std::size_t>(max_experts) + static_cast<std::size_t>(max_pairs) / 32 + 16);
    const int chunks_gu = std::max(1, inter_dim / 128);
    const int chunks_dn = std::max(1, hidden_dim / 128);
    gu_tasks.reserve((static_cast<std::size_t>(max_experts) * 6 + 16) * chunks_gu);
    dn_tasks.reserve((static_cast<std::size_t>(max_experts) * 2 + 16) * chunks_dn);

    grow_if_smaller(a_i8, static_cast<std::size_t>(max_pairs) * k_max);
    grow_if_smaller(s_a, static_cast<std::size_t>(max_pairs));
    grow_if_smaller(sum_a, static_cast<std::size_t>(max_pairs));
    grow_if_smaller(gate_out, static_cast<std::size_t>(max_pairs) * inter_dim);
    grow_if_smaller(up_out, static_cast<std::size_t>(max_pairs) * inter_dim);
    grow_if_smaller(mid_out, static_cast<std::size_t>(max_pairs) * inter_dim);
    grow_if_smaller(down_out, static_cast<std::size_t>(max_pairs) * hidden_dim);
}

void Exl3CpuWorkspace::ensure_linear_capacity(int m, int k)
{
    grow_if_smaller(a_i8, static_cast<std::size_t>(m) * k);
    grow_if_smaller(s_a, static_cast<std::size_t>(m));
    grow_if_smaller(sum_a, static_cast<std::size_t>(m));
}

void Exl3CpuWorkspace::ensure_expert_capacity(int m, int hidden_dim, int inter_dim)
{
    const int k_max = std::max(hidden_dim, inter_dim);
    grow_if_smaller(a_i8, static_cast<std::size_t>(m) * k_max);
    grow_if_smaller(s_a, static_cast<std::size_t>(m));
    grow_if_smaller(sum_a, static_cast<std::size_t>(m));
    grow_if_smaller(gate_out, static_cast<std::size_t>(m) * inter_dim);
    grow_if_smaller(up_out, static_cast<std::size_t>(m) * inter_dim);
    grow_if_smaller(mid_out, static_cast<std::size_t>(m) * inter_dim);
}

void Exl3CpuWorkspace::ensure_moe_capacity(
    int num_tokens,
    int max_pairs,
    int num_experts,
    int hidden_dim,
    int inter_dim)
{
    const int k_max = std::max(hidden_dim, inter_dim);
    grow_if_smaller(exp_counts, static_cast<std::size_t>(num_experts));
    grow_if_smaller(exp_cursor, static_cast<std::size_t>(num_experts));
    grow_if_smaller(row_to_tok, static_cast<std::size_t>(max_pairs));
    grow_if_smaller(tok_cnt, static_cast<std::size_t>(num_tokens));
    grow_if_smaller(tok_rows, static_cast<std::size_t>(max_pairs));
    grow_if_smaller(tok_weights, static_cast<std::size_t>(max_pairs));

    grow_if_smaller(a_i8, static_cast<std::size_t>(max_pairs) * k_max);
    grow_if_smaller(s_a, static_cast<std::size_t>(max_pairs));
    grow_if_smaller(sum_a, static_cast<std::size_t>(max_pairs));
    grow_if_smaller(gate_out, static_cast<std::size_t>(max_pairs) * inter_dim);
    grow_if_smaller(up_out, static_cast<std::size_t>(max_pairs) * inter_dim);
    grow_if_smaller(mid_out, static_cast<std::size_t>(max_pairs) * inter_dim);
    grow_if_smaller(down_out, static_cast<std::size_t>(max_pairs) * hidden_dim);
}

std::size_t Exl3CpuWorkspace::transient_bytes() const noexcept
{
    auto cap_bytes = [](const auto& v) -> std::size_t {
        using Elem = typename std::decay_t<decltype(v)>::value_type;
        return v.capacity() * sizeof(Elem);
    };
    return cap_bytes(exp_counts) + cap_bytes(exp_cursor) + cap_bytes(row_to_tok) +
           cap_bytes(tok_cnt) + cap_bytes(tok_rows) + cap_bytes(tok_weights) +
           cap_bytes(active_buckets) + cap_bytes(act_tasks) + cap_bytes(gu_tasks) + cap_bytes(dn_tasks) +
           cap_bytes(a_i8) + cap_bytes(s_a) + cap_bytes(sum_a) +
           cap_bytes(gate_out) + cap_bytes(up_out) + cap_bytes(mid_out) + cap_bytes(down_out);
}

void exl3_suh_had128_quant_i8_cpu(
    const std::uint16_t* input_bf16,
    const std::uint16_t* suh_f16,
    std::int8_t* output_i8,
    float* row_scales,
    float* row_sums,
    int m,
    int k)
{
    if (m < 0 || k <= 0 || (k % 128) != 0) {
        throw std::invalid_argument("Invalid dimensions in exl3_suh_had128_quant_i8_cpu");
    }
    if (m == 0) {
        return;
    }
    if (!input_bf16 || !suh_f16 || !output_i8 || !row_scales || !row_sums) {
        throw std::invalid_argument("Null pointer in exl3_suh_had128_quant_i8_cpu");
    }

    if (m < 8) {
        run_act_prep_i8_rows(input_bf16, nullptr, suh_f16, output_i8, row_scales, row_sums, 0, m, k);
        return;
    }

    #pragma omp parallel
    {
        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const int chunk    = (m + nthreads - 1) / nthreads;
        const int r0       = std::min(m, tid * chunk);
        const int r1       = std::min(m, r0 + chunk);
        if (r0 < r1) {
            run_act_prep_i8_rows(input_bf16, nullptr, suh_f16, output_i8, row_scales, row_sums, r0, r1, k);
        }
    }
}

void exl3_u8a8_project_quantized_cpu(
    const std::int8_t* a_i8,
    const float* s_a,
    const float* sum_a,
    const Exl3ProjectionView& proj,
    std::uint16_t* output_bf16,
    int m)
{
    validate_exl3_projection(proj);
    if (m < 0) {
        throw std::invalid_argument("Negative m in exl3_u8a8_project_quantized_cpu");
    }
    if (m == 0) {
        return;
    }
    if (!a_i8 || !s_a || !sum_a || !output_bf16) {
        throw std::invalid_argument("Null buffer pointer in exl3_u8a8_project_quantized_cpu");
    }

    const int chunks_n128 = proj.n / 128;
    const int m_splits    = compute_m_splits(m, chunks_n128);
    const int m_per_split = ((m + m_splits - 1) / m_splits + 7) & ~7;
    const int total_tasks = m_splits * chunks_n128;

    #pragma omp parallel
    {
        alignas(64) std::uint8_t b_stack[kStackPanel];
        std::vector<std::uint8_t> b_heap;
        std::uint8_t* b_buf = acquire_panel_buf(b_stack, b_heap, proj.k);

        #pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < total_tasks; ++task) {
            const int ms      = task / chunks_n128;
            const int n128    = task - ms * chunks_n128;
            const int m_start = ms * m_per_split;
            const int m_end   = std::min(m, m_start + m_per_split);
            if (m_start >= m_end) {
                continue;
            }
            run_vnni_gemm_chunk(proj, a_i8, s_a, sum_a, output_bf16, b_buf, m_start, m_end, n128);
        }
    }
}

void exl3_u8a8_linear_cpu(
    const std::uint16_t* input_bf16,
    const Exl3ProjectionView& proj,
    Exl3CpuWorkspace& workspace,
    std::uint16_t* output_bf16,
    int m)
{
    validate_exl3_projection(proj);
    if (m < 0) {
        throw std::invalid_argument("Negative m in exl3_u8a8_linear_cpu");
    }
    if (m == 0) {
        return;
    }
    if (!input_bf16 || !output_bf16) {
        throw std::invalid_argument("Null I/O pointer in exl3_u8a8_linear_cpu");
    }

    workspace.ensure_linear_capacity(m, proj.k);
    const int chunks_n128 = proj.n / 128;
    const int m_splits    = compute_m_splits(m, chunks_n128);
    const int m_per_split = ((m + m_splits - 1) / m_splits + 7) & ~7;
    const int total_tasks = m_splits * chunks_n128;

    #pragma omp parallel
    {
        alignas(64) std::uint8_t b_stack[kStackPanel];
        std::vector<std::uint8_t> b_heap;
        std::uint8_t* b_buf = acquire_panel_buf(b_stack, b_heap, proj.k);

        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const int r_chunk  = (m + nthreads - 1) / nthreads;
        const int r0       = std::min(m, tid * r_chunk);
        const int r1       = std::min(m, r0 + r_chunk);
        if (r0 < r1) {
            run_act_prep_i8_rows(input_bf16, nullptr, proj.suh,
                                 workspace.a_i8.data(), workspace.s_a.data(), workspace.sum_a.data(),
                                 r0, r1, proj.k);
        }
        #pragma omp barrier

        #pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < total_tasks; ++task) {
            const int ms      = task / chunks_n128;
            const int n128    = task - ms * chunks_n128;
            const int m_start = ms * m_per_split;
            const int m_end   = std::min(m, m_start + m_per_split);
            if (m_start >= m_end) {
                continue;
            }
            run_vnni_gemm_chunk(proj,
                                workspace.a_i8.data(),
                                workspace.s_a.data(),
                                workspace.sum_a.data(),
                                output_bf16,
                                b_buf,
                                m_start,
                                m_end,
                                n128);
        }
    }
}

void exl3_u8a8_expert_forward_cpu(
    const std::uint16_t* input_bf16,
    const Exl3ExpertView& expert,
    Exl3CpuWorkspace& workspace,
    std::uint16_t* output_bf16,
    int m,
    bool shared_gate_up_suh)
{
    validate_exl3_expert(expert);
    if (m < 0) {
        throw std::invalid_argument("Negative m in exl3_u8a8_expert_forward_cpu");
    }
    if (m == 0) {
        return;
    }
    if (!input_bf16 || !output_bf16) {
        throw std::invalid_argument("Null I/O pointer in exl3_u8a8_expert_forward_cpu");
    }

    const int hidden_dim = expert.gate.k;
    const int inter_dim  = expert.gate.n;
    workspace.ensure_expert_capacity(m, hidden_dim, inter_dim);

    const int chunks_gu  = inter_dim / 128;
    const int m_spl_gu   = compute_m_splits(m, chunks_gu);
    const int m_per_gu   = ((m + m_spl_gu - 1) / m_spl_gu + 7) & ~7;
    const int tasks_gu   = m_spl_gu * chunks_gu;

    const int chunks_dn  = hidden_dim / 128;
    const int m_spl_dn   = compute_m_splits(m, chunks_dn);
    const int m_per_dn   = ((m + m_spl_dn - 1) / m_spl_dn + 7) & ~7;
    const int tasks_dn   = m_spl_dn * chunks_dn;

    const int k_max      = std::max(hidden_dim, inter_dim);
    const int total_mid  = m * inter_dim;

    #pragma omp parallel
    {
        alignas(64) std::uint8_t b_stack[kStackPanel];
        std::vector<std::uint8_t> b_heap;
        std::uint8_t* b_buf = acquire_panel_buf(b_stack, b_heap, k_max);

        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const int r_chunk  = (m + nthreads - 1) / nthreads;
        const int r0       = std::min(m, tid * r_chunk);
        const int r1       = std::min(m, r0 + r_chunk);

        // 1) Gate activation quant
        if (r0 < r1) {
            run_act_prep_i8_rows(input_bf16, nullptr, expert.gate.suh,
                                 workspace.a_i8.data(), workspace.s_a.data(), workspace.sum_a.data(),
                                 r0, r1, hidden_dim);
        }
        #pragma omp barrier

        // 2) Gate projection
        #pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < tasks_gu; ++task) {
            const int ms      = task / chunks_gu;
            const int n128    = task - ms * chunks_gu;
            const int m_start = ms * m_per_gu;
            const int m_end   = std::min(m, m_start + m_per_gu);
            if (m_start < m_end) {
                run_vnni_gemm_chunk(expert.gate,
                                    workspace.a_i8.data(),
                                    workspace.s_a.data(),
                                    workspace.sum_a.data(),
                                    workspace.gate_out.data(),
                                    b_buf,
                                    m_start,
                                    m_end,
                                    n128);
            }
        }

        // 3) Up activation quant (optional reuse if calibrated shared suh)
        if (!shared_gate_up_suh) {
            if (r0 < r1) {
                run_act_prep_i8_rows(input_bf16, nullptr, expert.up.suh,
                                     workspace.a_i8.data(), workspace.s_a.data(), workspace.sum_a.data(),
                                     r0, r1, hidden_dim);
            }
            #pragma omp barrier
        }

        // 4) Up projection
        #pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < tasks_gu; ++task) {
            const int ms      = task / chunks_gu;
            const int n128    = task - ms * chunks_gu;
            const int m_start = ms * m_per_gu;
            const int m_end   = std::min(m, m_start + m_per_gu);
            if (m_start < m_end) {
                run_vnni_gemm_chunk(expert.up,
                                    workspace.a_i8.data(),
                                    workspace.s_a.data(),
                                    workspace.sum_a.data(),
                                    workspace.up_out.data(),
                                    b_buf,
                                    m_start,
                                    m_end,
                                    n128);
            }
        }

        // 5) SwiGLU activation
        #pragma omp for schedule(static)
        for (int i = 0; i < total_mid; ++i) {
            const float gf = bf16_to_f32_scalar(workspace.gate_out[i]);
            const float uf = bf16_to_f32_scalar(workspace.up_out[i]);
            const float s  = gf / (1.0f + std::exp(-gf));
            workspace.mid_out[i] = f32_to_bf16_rn_scalar(s * uf);
        }

        // 6) Down activation quant
        if (r0 < r1) {
            run_act_prep_i8_rows(workspace.mid_out.data(), nullptr, expert.down.suh,
                                 workspace.a_i8.data(), workspace.s_a.data(), workspace.sum_a.data(),
                                 r0, r1, inter_dim);
        }
        #pragma omp barrier

        // 7) Down projection -> output_bf16
        #pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < tasks_dn; ++task) {
            const int ms      = task / chunks_dn;
            const int n128    = task - ms * chunks_dn;
            const int m_start = ms * m_per_dn;
            const int m_end   = std::min(m, m_start + m_per_dn);
            if (m_start < m_end) {
                run_vnni_gemm_chunk(expert.down,
                                    workspace.a_i8.data(),
                                    workspace.s_a.data(),
                                    workspace.sum_a.data(),
                                    output_bf16,
                                    b_buf,
                                    m_start,
                                    m_end,
                                    n128);
            }
        }
    }
}

void exl3_u8a8_moe_forward_cpu(
    const std::uint16_t* input_bf16,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    int num_tokens,
    int topk,
    std::span<const Exl3ExpertView> experts,
    Exl3CpuWorkspace& workspace,
    std::uint16_t* output_bf16,
    bool shared_gate_up_suh)
{
    if (experts.empty()) {
        throw std::invalid_argument("experts span must not be empty in exl3_u8a8_moe_forward_cpu");
    }
    if (num_tokens < 0 || topk <= 0) {
        throw std::invalid_argument("Invalid num_tokens or topk in exl3_u8a8_moe_forward_cpu");
    }
    if (num_tokens == 0) {
        return;
    }
    if (!input_bf16 || !topk_ids || !topk_weights || !output_bf16) {
        throw std::invalid_argument("Null pointer passed to exl3_u8a8_moe_forward_cpu");
    }

    const int hidden_dim = experts[0].gate.k;
    const int inter_dim  = experts[0].gate.n;
    const int num_exp    = static_cast<int>(experts.size());

    for (const auto& ex : experts) {
        validate_exl3_expert(ex);
        if (ex.gate.k != hidden_dim || ex.gate.n != inter_dim) {
            throw std::invalid_argument("All experts in exl3_u8a8_moe_forward_cpu must share dimensions");
        }
    }

    const int max_pairs = num_tokens * topk;
    workspace.ensure_moe_capacity(num_tokens, max_pairs, num_exp, hidden_dim, inter_dim);

    // 1) Dispatch & CSR bucketing
    std::fill_n(workspace.exp_counts.data(), num_exp, 0);
    int total_pairs = 0;
    for (int t = 0; t < num_tokens; ++t) {
        int c = 0;
        for (int j = 0; j < topk; ++j) {
            const std::int32_t e = topk_ids[t * topk + j];
            if (e < 0) {
                continue;
            }
            if (e >= num_exp) {
                throw std::out_of_range("Routing expert ID exceeds experts.size()");
            }
            workspace.exp_counts[e]++;
            ++c;
            ++total_pairs;
        }
        workspace.tok_cnt[t] = c;
    }

    if (total_pairs == 0) {
        std::memset(output_bf16, 0, static_cast<std::size_t>(num_tokens) * hidden_dim * sizeof(std::uint16_t));
        return;
    }

    workspace.active_buckets.clear();
    for (int e = 0; e < num_exp; ++e) {
        if (workspace.exp_counts[e] > 0) {
            workspace.active_buckets.push_back({e, 0, workspace.exp_counts[e]});
        }
    }
    // Schedule heavy experts first to prevent stragglers under dynamic scheduling
    std::sort(workspace.active_buckets.begin(), workspace.active_buckets.end(),
              [](const Exl3CpuWorkspace::Bucket& a, const Exl3CpuWorkspace::Bucket& b) {
                  if (a.m_e != b.m_e) {
                      return a.m_e > b.m_e;
                  }
                  return a.exp_id < b.exp_id;
              });

    int cur = 0;
    for (auto& b : workspace.active_buckets) {
        b.r_start = cur;
        workspace.exp_cursor[b.exp_id] = cur;
        cur += b.m_e;
    }

    for (int t = 0; t < num_tokens; ++t) {
        int c = 0;
        for (int j = 0; j < topk; ++j) {
            const std::int32_t e = topk_ids[t * topk + j];
            if (e >= 0) {
                const int r = workspace.exp_cursor[e]++;
                workspace.row_to_tok[r]              = t;
                workspace.tok_rows[t * topk + c]     = r;
                workspace.tok_weights[t * topk + c]  = topk_weights[t * topk + j];
                ++c;
            }
        }
    }

    const int chunks_gu = inter_dim / 128;
    const int chunks_dn = hidden_dim / 128;

    workspace.act_tasks.clear();
    workspace.gu_tasks.clear();
    workspace.dn_tasks.clear();

    for (int idx = 0; idx < static_cast<int>(workspace.active_buckets.size()); ++idx) {
        const int r0  = workspace.active_buckets[idx].r_start;
        const int m_e = workspace.active_buckets[idx].m_e;

        for (int r = 0; r < m_e; r += 32) {
            workspace.act_tasks.push_back({idx, r0 + r, r0 + std::min(m_e, r + 32)});
        }

        const int m_spl_gu = compute_m_splits(m_e, chunks_gu);
        const int m_per_gu = ((m_e + m_spl_gu - 1) / m_spl_gu + 7) & ~7;
        for (int ms = 0; ms < m_spl_gu; ++ms) {
            const int m0 = ms * m_per_gu;
            const int m1 = std::min(m_e, m0 + m_per_gu);
            if (m0 >= m1) {
                continue;
            }
            for (int n128 = 0; n128 < chunks_gu; ++n128) {
                workspace.gu_tasks.push_back({idx, m0, m1, n128});
            }
        }

        const int m_spl_dn = compute_m_splits(m_e, chunks_dn);
        const int m_per_dn = ((m_e + m_spl_dn - 1) / m_spl_dn + 7) & ~7;
        for (int ms = 0; ms < m_spl_dn; ++ms) {
            const int m0 = ms * m_per_dn;
            const int m1 = std::min(m_e, m0 + m_per_dn);
            if (m0 >= m1) {
                continue;
            }
            for (int n128 = 0; n128 < chunks_dn; ++n128) {
                workspace.dn_tasks.push_back({idx, m0, m1, n128});
            }
        }
    }

    const int n_act     = static_cast<int>(workspace.act_tasks.size());
    const int n_gu      = static_cast<int>(workspace.gu_tasks.size());
    const int n_dn      = static_cast<int>(workspace.dn_tasks.size());
    const int total_mid = total_pairs * inter_dim;
    const int k_max     = std::max(hidden_dim, inter_dim);

    // 2) Single-region parallel execution across all active experts and stages
    #pragma omp parallel
    {
        alignas(64) std::uint8_t b_stack[kStackPanel];
        std::vector<std::uint8_t> b_heap;
        std::uint8_t* b_buf = acquire_panel_buf(b_stack, b_heap, k_max);

        // Gate activation prep (gather X[src_tok] + suh + H128 + quant_i8)
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n_act; ++t) {
            const auto& at = workspace.act_tasks[t];
            const auto& ex = experts[workspace.active_buckets[at.bucket_idx].exp_id];
            run_act_prep_i8_rows(input_bf16, workspace.row_to_tok.data(), ex.gate.suh,
                                 workspace.a_i8.data(), workspace.s_a.data(), workspace.sum_a.data(),
                                 at.r_start, at.r_end, hidden_dim);
        }

        // Gate GEMM
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n_gu; ++t) {
            const auto& gt = workspace.gu_tasks[t];
            const auto& ab = workspace.active_buckets[gt.bucket_idx];
            run_vnni_gemm_chunk(experts[ab.exp_id].gate,
                                workspace.a_i8.data() + static_cast<std::size_t>(ab.r_start) * hidden_dim,
                                workspace.s_a.data() + ab.r_start,
                                workspace.sum_a.data() + ab.r_start,
                                workspace.gate_out.data() + static_cast<std::size_t>(ab.r_start) * inter_dim,
                                b_buf,
                                gt.m_start,
                                gt.m_end,
                                gt.n128);
        }

        // Up activation prep (optional reuse if shared suh)
        if (!shared_gate_up_suh) {
            #pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < n_act; ++t) {
                const auto& at = workspace.act_tasks[t];
                const auto& ex = experts[workspace.active_buckets[at.bucket_idx].exp_id];
                run_act_prep_i8_rows(input_bf16, workspace.row_to_tok.data(), ex.up.suh,
                                     workspace.a_i8.data(), workspace.s_a.data(), workspace.sum_a.data(),
                                     at.r_start, at.r_end, hidden_dim);
            }
        }

        // Up GEMM
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n_gu; ++t) {
            const auto& gt = workspace.gu_tasks[t];
            const auto& ab = workspace.active_buckets[gt.bucket_idx];
            run_vnni_gemm_chunk(experts[ab.exp_id].up,
                                workspace.a_i8.data() + static_cast<std::size_t>(ab.r_start) * hidden_dim,
                                workspace.s_a.data() + ab.r_start,
                                workspace.sum_a.data() + ab.r_start,
                                workspace.up_out.data() + static_cast<std::size_t>(ab.r_start) * inter_dim,
                                b_buf,
                                gt.m_start,
                                gt.m_end,
                                gt.n128);
        }

        // SwiGLU
        #pragma omp for schedule(static)
        for (int i = 0; i < total_mid; ++i) {
            const float gf = bf16_to_f32_scalar(workspace.gate_out[i]);
            const float uf = bf16_to_f32_scalar(workspace.up_out[i]);
            const float s  = gf / (1.0f + std::exp(-gf));
            workspace.mid_out[i] = f32_to_bf16_rn_scalar(s * uf);
        }

        // Down activation prep
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n_act; ++t) {
            const auto& at = workspace.act_tasks[t];
            const auto& ex = experts[workspace.active_buckets[at.bucket_idx].exp_id];
            run_act_prep_i8_rows(workspace.mid_out.data(), nullptr, ex.down.suh,
                                 workspace.a_i8.data(), workspace.s_a.data(), workspace.sum_a.data(),
                                 at.r_start, at.r_end, inter_dim);
        }

        // Down GEMM
        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n_dn; ++t) {
            const auto& dt = workspace.dn_tasks[t];
            const auto& ab = workspace.active_buckets[dt.bucket_idx];
            run_vnni_gemm_chunk(experts[ab.exp_id].down,
                                workspace.a_i8.data() + static_cast<std::size_t>(ab.r_start) * inter_dim,
                                workspace.s_a.data() + ab.r_start,
                                workspace.sum_a.data() + ab.r_start,
                                workspace.down_out.data() + static_cast<std::size_t>(ab.r_start) * hidden_dim,
                                b_buf,
                                dt.m_start,
                                dt.m_end,
                                dt.n128);
        }

        // Race-free weighted output scatter-add over tokens
        #pragma omp for schedule(static)
        for (int t = 0; t < num_tokens; ++t) {
            const int cnt                = workspace.tok_cnt[t];
            const std::int32_t* rows     = workspace.tok_rows.data() + t * topk;
            const float* wts             = workspace.tok_weights.data() + t * topk;
            std::uint16_t* yout          = output_bf16 + static_cast<std::size_t>(t) * hidden_dim;

            for (int base = 0; base < hidden_dim; base += 128) {
                __m512 acc[8];
                for (int i = 0; i < 8; ++i) {
                    acc[i] = _mm512_setzero_ps();
                }
                for (int c = 0; c < cnt; ++c) {
                    const std::uint16_t* dptr =
                        workspace.down_out.data() + static_cast<std::size_t>(rows[c]) * hidden_dim + base;
                    const __m512 vw = _mm512_set1_ps(wts[c]);
                    for (int i = 0; i < 8; ++i) {
                        const __m256i vb = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(dptr + i * 16));
                        const __m512 xf = _mm512_castsi512_ps(
                            _mm512_slli_epi32(_mm512_cvtepu16_epi32(vb), 16));
                        acc[i] = _mm512_fmadd_ps(vw, xf, acc[i]);
                    }
                }
                for (int i = 0; i < 8; i += 2) {
                    const __m512bh bp = _mm512_cvtne2ps_pbh(acc[i + 1], acc[i]);
                    _mm512_storeu_si512(yout + base + i * 16, (__m512i)bp);
                }
            }
        }
    }
}

}  // namespace homeengine::cpu

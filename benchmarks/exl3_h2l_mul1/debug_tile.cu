// Empirical check: GPU extract_lane8 + mul1_centered per (lane, code) vs host
// decode_mul1_6_tile_scalar put-table mapping. Solves the actual (k,n) of each
// lane code by matching decoded integer limbs against the host decode.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include "homeengine/model_loader.hpp"

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), \
                         __FILE__, __LINE__);                                    \
            std::exit(1);                                                       \
        }                                                                        \
    } while (0)

constexpr std::uint32_t kMul1Constant = 0x83DCD12Du;

__device__ __forceinline__ std::int32_t mul1_centered(std::uint32_t w) {
    return static_cast<std::int32_t>(
        __dp4a(w * kMul1Constant, 0x01010101u, static_cast<std::uint32_t>(-510)));
}

__device__ __forceinline__ std::uint32_t make_lane_meta(int lane_id) {
    constexpr int bits = 6;
    constexpr int n_u32 = bits * 8;
    constexpr int n_bits = 256 * bits;
    const int b0 = ((lane_id * 8 + 257) * bits - 16) % n_bits;
    const int w0 = b0 >> 5;
    const int w1 = (w0 + 1 >= n_u32) ? 0 : (w0 + 1);
    const int w2 = (w1 + 1 >= n_u32) ? 0 : (w1 + 1);
    return static_cast<std::uint32_t>(w0) |
           (static_cast<std::uint32_t>(w1) << 8) |
           (static_cast<std::uint32_t>(w2) << 16) |
           (static_cast<std::uint32_t>(b0 & 31) << 24);
}

template <int J>
__device__ __forceinline__ std::uint32_t pick_word(std::uint32_t hi, std::uint32_t lo,
                                                   std::uint32_t tail) {
    constexpr int end = J * 6 + 16;
    if constexpr (end <= 32) {
        return (hi >> (32 - end)) & 0xffffu;
    } else if constexpr (end <= 48) {
        return __funnelshift_r(lo, hi, 64 - end) & 0xffffu;
    } else if constexpr (end <= 64) {
        return (lo >> (64 - end)) & 0xffffu;
    } else if constexpr (end <= 80) {
        return __funnelshift_r(tail, lo, 96 - end) & 0xffffu;
    } else {
        return (tail >> (96 - end)) & 0xffffu;
    }
}

__device__ __forceinline__ void extract_lane8(const std::uint32_t* ptr, std::uint32_t meta,
                                              std::uint32_t w[8]) {
    const std::uint32_t w0 = meta & 0xffu;
    const std::uint32_t w1 = (meta >> 8) & 0xffu;
    const std::uint32_t w2 = (meta >> 16) & 0xffu;
    const std::uint32_t off = meta >> 24;
    const std::uint32_t v0 = ptr[w0];
    const std::uint32_t v1 = ptr[w1];
    const std::uint32_t v2 = ptr[w2];
    const std::uint32_t hi = __funnelshift_l(v1, v0, off);
    const std::uint32_t lo = __funnelshift_l(v2, v1, off);
    const std::uint32_t tail = v2 << off;
    w[0] = pick_word<0>(hi, lo, tail);
    w[1] = pick_word<1>(hi, lo, tail);
    w[2] = pick_word<2>(hi, lo, tail);
    w[3] = pick_word<3>(hi, lo, tail);
    w[4] = pick_word<4>(hi, lo, tail);
    w[5] = pick_word<5>(hi, lo, tail);
    w[6] = pick_word<6>(hi, lo, tail);
    w[7] = pick_word<7>(hi, lo, tail);
}

// out[lane*8 + j] = centered q of that lane's code j
__global__ void decode_tile_kernel(const std::uint32_t* tile, std::int32_t* out) {
    const int lane = threadIdx.x & 31;
    std::uint32_t w[8];
    extract_lane8(tile, make_lane_meta(lane), w);
    for (int j = 0; j < 8; ++j) out[lane * 8 + j] = mul1_centered(w[j]);
}

float decode_mul1_6_scalar_host(const std::uint32_t* trellis_tile, int weight_index) {
    constexpr float inv = 0.00676727294921875f;
    constexpr float bias = -10.3828125f;
    constexpr int words = 48;
    const int b0 = (weight_index + 257) * 6 - 16;
    const int b1 = b0 + 16;
    const int i0 = (b0 >> 5) % words;
    const int i1 = ((b1 - 1) >> 5) % words;
    const int s0 = (((b1 - 1) >> 5) + 1) * 32 - b1;
    const std::uint32_t lo = trellis_tile[i0] << (32 - s0);
    const std::uint32_t hi = s0 == 32 ? 0u : trellis_tile[i1] >> s0;
    const std::uint32_t code = (lo | hi) & 0xffffu;
    const std::uint32_t product = code * kMul1Constant;
    const int byte_sum = static_cast<int>((product & 0xffu) + ((product >> 8) & 0xffu) +
                                          ((product >> 16) & 0xffu) + ((product >> 24) & 0xffu));
    return static_cast<float>(byte_sum + 1024) * inv + bias;
}

int main(int argc, char** argv) {
    std::string ckpt = "local/path";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--checkpoint") ckpt = argv[++i];
    homeengine::runtime::CheckpointStore store(ckpt);
    char name[256];
    std::snprintf(name, sizeof(name),
                  "model.language_model.layers.5.mlp.experts.0.gate_proj.trellis");
    auto t = store.load_cpu(name);
    // tile (kt=0, nt=0): first 96 u16 words
    std::vector<std::uint16_t> tile(t.size() / 2);
    std::memcpy(tile.data(), t.data(), t.size());
    std::printf("trellis words total: %zu, tile0 first words: %04x %04x %04x %04x\n",
                tile.size(), tile[0], tile[1], tile[2], tile[3]);

    // host decode of tile 0 with put table -> q per (k,n)
    float out_kn[16][16];
    {
        const auto* tt = reinterpret_cast<const std::uint32_t*>(tile.data());
        for (int blk = 0; blk < 16; ++blk) {
            const int group = blk >> 1;
            const int half = blk & 1;
            const int k0 = half * 2;
            float decoded[16];
            for (int j = 0; j < 16; ++j)
                decoded[j] = decode_mul1_6_scalar_host(tt, blk * 16 + j);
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
    int q_kn[16][16];
    for (int k = 0; k < 16; ++k)
        for (int n = 0; n < 16; ++n) {
            const float qf = out_kn[k][n] / 0.00676727294921875f + 510.f;
            q_kn[k][n] = static_cast<int>(qf + (qf >= 0 ? 0.5f : -0.5f));
        }

    // GPU decode: lane*8+j -> q
    std::uint32_t* d_tile;
    std::int32_t* d_out;
    CUDA_CHECK(cudaMalloc(&d_tile, 48 * 4));
    CUDA_CHECK(cudaMalloc(&d_out, 256 * 4));
    CUDA_CHECK(cudaMemcpy(d_tile, tile.data(), 96 * 2, cudaMemcpyHostToDevice));
    decode_tile_kernel<<<1, 32>>>(d_tile, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::int32_t> hout(256);
    CUDA_CHECK(cudaMemcpy(hout.data(), d_out, 256 * 4, cudaMemcpyDeviceToHost));

    // direct stream-index comparison: GPU (lane,j) vs host stream 8*lane+j
    {
        const auto* tt = reinterpret_cast<const std::uint32_t*>(tile.data());
        int match = 0;
        for (int l = 0; l < 32; ++l) {
            for (int j = 0; j < 8; ++j) {
                const int s = 8 * l + j;
                const float w = decode_mul1_6_scalar_host(tt, s);
                const float qf = w / 0.00676727294921875f + 510.f;
                const int q = static_cast<int>(qf + (qf >= 0 ? 0.5f : -0.5f));
                if (q == hout[l * 8 + j]) ++match;
                else if (match < 8)
                    std::printf("stream %3d (lane %d j %d): host q=%d gpu q=%d\n", s, l, j, q,
                                hout[l * 8 + j]);
            }
        }
        std::printf("stream-index matches: %d / 256\n", match);
    }
    // solve mapping: for each (lane, j), find (k, n) with matching q (must be unique)
    int map_k[32][8], map_n[32][8];
    int ambiguous = 0, unmatched = 0;
    for (int l = 0; l < 32; ++l) {
        for (int j = 0; j < 8; ++j) {
            const int q = hout[l * 8 + j];
            int found = 0;
            for (int k = 0; k < 16 && found < 20; ++k)
                for (int n = 0; n < 16 && found < 20; ++n)
                    if (q_kn[k][n] == q) {
                        if (found == 0) { map_k[l][j] = k; map_n[l][j] = n; }
                        ++found;
                    }
            if (found == 0) ++unmatched;
            else if (found > 1) ++ambiguous;
        }
    }
    std::printf("unmatched: %d, ambiguous: %d\n", unmatched, ambiguous);
    std::printf("lane->(k,n) for codes j=0..7 (g=lane/4):\n");
    for (int l = 0; l < 32; ++l) {
        std::printf("lane %2d: ", l);
        for (int j = 0; j < 8; ++j) std::printf("(%2d,%2d)", map_k[l][j], map_n[l][j]);
        std::printf("\n");
    }
    return 0;
}

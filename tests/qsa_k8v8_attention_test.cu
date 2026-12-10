#include "homeengine/qsa_k8v8_attention.hpp"
#include "homeengine/qsa_block_union.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qsa_k8v8.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <tuple>
#include <vector>

namespace {
void check(cudaError_t s) {
    if (s != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s\n", cudaGetErrorString(s));
        std::exit(1);
    }
}
bool pv_u16_enabled() {
    const char* value = std::getenv("HOMEENGINE_QSA_K8V8_PV_U16");
    return value && value[0] == '1' && value[1] == '\0';
}
template <class T> struct Device {
    T* p = nullptr;
    explicit Device(std::size_t n) {
        check(cudaMalloc(&p, n * sizeof(T)));
    }
    ~Device() {
        cudaFree(p);
    }
    void put(const std::vector<T>& h) {
        check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(std::size_t n) {
        std::vector<T> h(n);
        check(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};
template <bool Long> void verify(bool graph) {
    constexpr int batch = 2, seq = 5, heads = 8, dim = 256;
    constexpr int past = Long ? 2048 : 64, cache = Long ? 2112 : 80, maxsel = Long ? 2051 : 67,
                  unioncap = Long ? 2048 : 64;
    constexpr int groups = (seq + 3) / 4, debug_tiles = Long ? 70 : 4;
    std::mt19937 rng(1549);
    std::vector<std::int8_t> q(batch * seq * heads * dim), k(batch * cache * dim), v(batch * cache * dim);
    std::vector<__half> qs(batch * seq * heads * 4), ks(batch * cache * 4), vs(batch * cache);
    std::vector<float> gate(batch * seq * heads * dim);
    for (auto& x : q) {
        x = static_cast<int>(rng() % 61) - 30;
    }
    for (auto& x : k) {
        x = static_cast<int>(rng() % 61) - 30;
    }
    for (auto& x : v) {
        x = static_cast<int>(rng() % 61) - 30;
    }
    for (auto& x : qs) {
        x = __float2half(0.005f + (rng() % 20) * 0.0007f);
    }
    for (auto& x : ks) {
        x = __float2half(0.004f + (rng() % 20) * 0.0006f);
    }
    for (auto& x : vs) {
        x = __float2half(0.002f + (rng() % 20) * 0.0004f);
    }
    for (auto& x : gate) {
        x = (static_cast<int>(rng() % 101) - 50) * 0.02f;
    }
    std::vector<std::int32_t> indices(batch * seq * maxsel, -5), counts(batch * seq, 0),
        blocks(batch * groups * unioncap, -1), ucounts(batch * groups);
    std::vector<std::uint8_t> masks(batch * groups * unioncap, 0);
    for (int row = 0; row < batch * seq; ++row) {
        int t = row % seq;
        if (t == 0) {
            continue;
        }
        std::vector<int> selected;
        for (int b = 0; b < (Long ? 512 : 16); ++b) {
            if ((Long && t == 2) || (b + t) % 3 != 0) {
                selected.push_back(b);
            }
        }
        if (!Long && t == 1) {
            selected.push_back(16);
        }
        int n = 0;
        for (int b : selected) {
            for (int j = 0; j < 4; ++j) {
                indices[row * maxsel + n++] = b * 4 + j;
            }
        }
        const int tail = (past + t + 1) % 4;
        for (int j = 0; j < tail; ++j) {
            indices[row * maxsel + n++] = (past + t + 1) / 4 * 4 + j;
        }
        counts[row] = n;
    }
    if (Long) {
        for (int b = 0; b < batch; ++b) {
            for (int d = 0; d < dim; ++d) {
                k[(b * cache + 2047) * dim + d] = 127;
            }
            for (int h = 0; h < heads; ++h) {
                for (int d = 0; d < dim; ++d) {
                    q[((b * seq + 2) * heads + h) * dim + d] = 127;
                }
            }
        }
    }
    for (int b = 0; b < batch; ++b) {
        for (int g = 0; g < groups; ++g) {
            int gi = b * groups + g;
            std::map<int, unsigned> union_map;
            for (int j = 0; j < 4 && 4 * g + j < seq; ++j) {
                int t = b * seq + 4 * g + j;
                for (int i = 0; i < counts[t] / 4; ++i) {
                    union_map[indices[t * maxsel + 4 * i] / 4] |= 1u << j;
                }
            }
            int u = 0;
            for (auto [b, m] : union_map) {
                blocks[gi * unioncap + u] = b;
                masks[gi * unioncap + u] = m;
                ++u;
            }
            ucounts[gi] = u;
        }
    }
    std::vector<float> row_weight_scales(batch * seq, 1.0f);
    const bool pv_u16 = pv_u16_enabled();
    for (int row = 0; row < batch * seq; ++row) {
        float max_vscale = 0.0f;
        const int batch_idx = row / seq;
        for (int i = 0; i < counts[row]; ++i) {
            const int position = indices[row * maxsel + i];
            max_vscale = std::max(max_vscale, __half2float(vs[batch_idx * cache + position]));
        }
        if (max_vscale > 0.0f) {
            row_weight_scales[row] = max_vscale / 255.0f;
        }
    }
    Device<std::int8_t> dq(q.size()), dk(k.size()), dv(v.size());
    Device<__half> dqs(qs.size()), dks(ks.size()), dvs(vs.size());
    Device<float> dgate(gate.size());
    Device<__nv_bfloat16> dout(gate.size());
    Device<std::int32_t> dsel(indices.size()), dcounts(counts.size()), dblocks(blocks.size()),
        ducounts(ucounts.size()), dpast(1);
    Device<std::uint8_t> dmasks(masks.size());
    constexpr std::size_t db_count = batch * groups * debug_tiles * 32 * 32;
    constexpr std::size_t qk_count = db_count * 4, pv_count = batch * groups * debug_tiles * 32 * 256;
    Device<float> dlog(db_count), dprob(db_count);
    Device<std::uint8_t> dweights(db_count * (pv_u16 ? 2 : 1));
    Device<std::int32_t> dqk(qk_count), dpv(pv_count);
    dq.put(q);
    dk.put(k);
    dv.put(v);
    dqs.put(qs);
    dks.put(ks);
    dvs.put(vs);
    dgate.put(gate);
    dsel.put(indices);
    dcounts.put(counts);
    dblocks.put(blocks);
    dmasks.put(masks);
    ducounts.put(ucounts);
    std::vector<int> hpast{past};
    dpast.put(hpast);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto launch = [&]() {
        homeengine::runtime::launch_qsa_k8v8_attention(
            dq.p, dqs.p, dgate.p, dk.p, dks.p, dv.p, dvs.p, dsel.p, dcounts.p, dblocks.p, dmasks.p,
            ducounts.p, dout.p, batch, seq, past, cache, maxsel, unioncap, stream, graph ? dpast.p : nullptr,
            dlog.p, dprob.p, dweights.p, debug_tiles, dqk.p, dpv.p);
    };
    if (graph) {
        cudaGraph_t g;
        cudaGraphExec_t e;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch();
        check(cudaStreamEndCapture(stream, &g));
        check(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
        int first_past = 0;
        check(cudaMemcpyAsync(dpast.p, &first_past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(e, stream));
        check(cudaMemcpyAsync(dpast.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(e, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaGraphExecDestroy(e));
        check(cudaGraphDestroy(g));
    } else {
        launch();
        check(cudaStreamSynchronize(stream));
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    auto out = dout.get(gate.size());
    auto log = dlog.get(db_count);
    auto prob = dprob.get(db_count);
    auto weights = dweights.get(db_count * (pv_u16 ? 2 : 1));
    auto qk = dqk.get(qk_count);
    auto pv = dpv.get(pv_count);
    for (int b = 0; b < batch; ++b) {
        for (int g = 0; g < groups; ++g) {
            const int gi = b * groups + g;
            int nt = (ucounts[gi] + 7) / 8, tiles = nt + 1;
            float accum[32][256] = {}, m[32], l[32] = {};
            std::fill(m, m + 32, -std::numeric_limits<float>::infinity());
            for (int tile = 0; tile < tiles; ++tile) {
                int pos[32];
                unsigned mask[32];
                for (int key = 0; key < 32; ++key) {
                    pos[key] = -1;
                    mask[key] = 0;
                    if (tile < nt) {
                        int slot = tile * 8 + key / 4;
                        if (slot < ucounts[gi]) {
                            pos[key] = blocks[gi * unioncap + slot] * 4 + key % 4;
                            mask[key] = masks[gi * unioncap + slot];
                        }
                    } else if (key < 12) {
                        int r = key / 3, t = g * 4 + r, j = key % 3;
                        if (t < seq) {
                            int row = b * seq + t;
                            int tail = counts[row] % 4;
                            if (j < tail) {
                                pos[key] = indices[row * maxsel + counts[row] - tail + j];
                                mask[key] = 1u << r;
                            }
                        }
                    }
                }
                for (int qr = 0; qr < 32; ++qr) {
                    int token = g * 4 + qr / 8, head = qr % 8;
                    float scores[32], localmax = -std::numeric_limits<float>::infinity();
                    for (int key = 0; key < 32; ++key) {
                        float score = 0;
                        for (int band = 0; band < 4; ++band) {
                            int sum = 0;
                            for (int d = 0; d < 64; ++d) {
                                if (token < seq && pos[key] >= 0) {
                                    sum += int(q[((b * seq + token) * 8 + head) * 256 + band * 64 + d]) *
                                           int(k[(b * cache + pos[key]) * 256 + band * 64 + d]);
                                }
                            }
                            const auto qi = (((gi * debug_tiles + tile) * 4 + band) * 32 + qr) * 32 + key;
                            if (qk[qi] != sum) {
                                std::fprintf(stderr,
                                             "QK mismatch g=%d tile=%d q=%d k=%d band=%d actual=%d ref=%d\n",
                                             g, tile, qr, key, band, qk[qi], sum);
                                std::exit(1);
                            }
                            if (token < seq && pos[key] >= 0) {
                                score += sum * __half2float(qs[((b * seq + token) * 8 + head) * 4 + band]) *
                                         __half2float(ks[(b * cache + pos[key]) * 4 + band]) * 0.0625f;
                            }
                        }
                        bool valid = token < seq && pos[key] >= 0 && pos[key] <= past + token &&
                                     (mask[key] & (1u << (qr / 8)));
                        scores[key] = valid ? score : -std::numeric_limits<float>::infinity();
                        localmax = std::max(localmax, scores[key]);
                        const auto di = ((gi * debug_tiles + tile) * 32 + qr) * 32 + key;
                        if ((valid && std::abs(log[di] - score) > 2e-5f) ||
                            (!valid && !std::isinf(log[di]))) {
                            std::fprintf(stderr, "score mismatch\n");
                            std::exit(1);
                        }
                    }
                    const float newmax = std::max(m[qr], localmax);
                    const float alpha = l[qr] == 0 ? 0 : std::exp(m[qr] - newmax);
                    float ps[32], sum = 0;
                    for (int key = 0; key < 32; ++key) {
                        ps[key] = std::isfinite(scores[key]) ? std::exp(scores[key] - newmax) : 0;
                        sum += ps[key];
                    }
                    const float scale = row_weight_scales[b * seq + token];
                    int effective_weights[32] = {}, debug_effective_weights[32] = {};
                    for (int key = 0; key < 32; ++key) {
                        const auto di = ((gi * debug_tiles + tile) * 32 + qr) * 32 + key;
                        if (std::abs(prob[di] - ps[key]) > 2e-6f) {
                            std::fprintf(stderr, "prob mismatch\n");
                            std::exit(1);
                        }
                        const float scaled = pos[key] >= 0
                            ? std::clamp(
                                  ps[key] * __half2float(vs[b * cache + pos[key]]) / scale, 0.0f, 255.0f)
                            : 0.0f;
                        int high = 0, low = 0;
                        if (pv_u16) {
                            high = std::clamp(static_cast<int>(std::floor(scaled)), 0, 255);
                            low = std::clamp(static_cast<int>(std::nearbyint((scaled - high) * 255.0f)), 0, 255);
                        } else {
                            high = std::clamp(static_cast<int>(std::nearbyint(scaled)), 0, 255);
                        }
                        const int gpu_high = int(weights[pv_u16 ? 2 * di : di]);
                        const int gpu_low = pv_u16 ? int(weights[2 * di + 1]) : 0;
                        if ((pv_u16 && std::abs(gpu_high * 255 + gpu_low - high * 255 - low) > 1) ||
                            (!pv_u16 && std::abs(int(weights[di]) - high) > 1)) {
                            std::fprintf(stderr,
                                         "weights mismatch q=%d key=%d actual=(%d,%d) ref=(%d,%d) scaled=%.9g\n",
                                         qr, key, gpu_high, gpu_low, high, low, scaled);
                            std::exit(1);
                        }
                        effective_weights[key] = pv_u16 ? high * 255 + low : int(weights[di]);
                        debug_effective_weights[key] = pv_u16
                            ? gpu_high * 255 + gpu_low
                            : int(weights[di]);
                    }
                    for (int d = 0; d < 256; ++d) {
                        int p = 0, debug_p = 0;
                        for (int key = 0; key < 32; ++key) {
                            if (pos[key] >= 0) {
                                const int value = int(v[(b * cache + pos[key]) * 256 + d]);
                                p += value * effective_weights[key];
                                debug_p += value * debug_effective_weights[key];
                            }
                        }
                        const auto pi = ((gi * debug_tiles + tile) * 32 + qr) * 256 + d;
                        if (pv[pi] != debug_p) {
                            std::fprintf(stderr, "PV mismatch g=%d tile=%d q=%d d=%d actual=%d ref=%d\n", g,
                                         tile, qr, d, pv[pi], debug_p);
                            std::exit(1);
                        }
                        accum[qr][d] = accum[qr][d] * alpha + p * (pv_u16 ? scale / 255.0f : scale);
                    }
                    l[qr] = l[qr] * alpha + sum;
                    m[qr] = newmax;
                }
            }
            for (int qr = 0; qr < 32; ++qr) {
                int token = g * 4 + qr / 8;
                if (token >= seq) {
                    continue;
                }
                for (int d = 0; d < 256; ++d) {
                    double sum = 0;
                    for (int j = 0; j < 256; ++j) {
                        sum += (__builtin_parity(unsigned(d & j)) ? -1 : 1) *
                               (l[qr] > 0 ? accum[qr][j] / l[qr] : 0);
                    }
                    float expected =
                        (sum / 16) /
                        (1 + std::exp(-gate[((b * seq + token) * 8 + qr % 8) * 256 + d]));
                    float actual = __bfloat162float(out[((b * seq + token) * 8 + qr % 8) * 256 + d]);
                    if (std::abs(actual - expected) > 0.003f + std::abs(expected) * 0.005f) {
                        std::fprintf(stderr, "output mismatch t=%d h=%d d=%d actual=%g expected=%g\n", token,
                                     qr % 8, d, actual, expected);
                        std::exit(1);
                    }
                }
            }
        }
    }
    check(cudaStreamDestroy(stream));
}

void verify_union_invariance() {
    constexpr int heads = 8, dim = 256, past = 2048, cache = 2112, maxsel = 2051;
    constexpr int unioncap = 2048, debug_tiles = 70;
    std::mt19937 rng(7921);
    std::vector<std::int8_t> k(cache * dim), v(cache * dim);
    std::vector<__half> ks(cache * 4), vs(cache);
    std::vector<std::int8_t> q_one(heads * dim), q_group(4 * heads * dim);
    std::vector<__half> qs_one(heads * 4), qs_group(4 * heads * 4);
    std::vector<float> gate_one(heads * dim), gate_group(4 * heads * dim);
    for (auto& x : k) x = static_cast<std::int8_t>(static_cast<int>(rng() % 101) - 50);
    for (auto& x : v) x = static_cast<std::int8_t>(static_cast<int>(rng() % 101) - 50);
    for (int i = 0; i < cache; ++i) {
        vs[i] = __float2half(0.002f + (i % 37) * 0.0007f);
        for (int band = 0; band < 4; ++band) {
            ks[i * 4 + band] = __float2half(0.004f + ((i + band * 3) % 23) * 0.0005f);
        }
    }
    for (auto& x : q_one) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : qs_one) x = __float2half(0.006f + (rng() % 17) * 0.0005f);
    std::fill(gate_one.begin(), gate_one.end(), 0.0f);
    std::copy(q_one.begin(), q_one.end(), q_group.begin());
    std::copy(qs_one.begin(), qs_one.end(), qs_group.begin());
    std::copy(gate_one.begin(), gate_one.end(), gate_group.begin());
    for (std::size_t i = heads * dim; i < gate_group.size(); ++i) {
        gate_group[i] = 0.0f;
    }
    for (int token = 1; token < 4; ++token) {
        for (int i = 0; i < heads * dim; ++i) {
            q_group[token * heads * dim + i] =
                static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
        }
        for (int i = 0; i < heads * 4; ++i) {
            qs_group[token * heads * 4 + i] = __float2half(0.006f + (rng() % 17) * 0.0005f);
        }
    }

    auto selections = [&](int seq, int pattern) {
        std::vector<std::int32_t> indices(seq * maxsel, -1), counts(seq, 0), blocks(unioncap, -1),
            ucounts(1, 0);
        std::vector<std::uint8_t> masks(unioncap, 0);
        std::map<int, unsigned> union_map;
        for (int token = 0; token < seq; ++token) {
            const int residue = token == 0 ? 0 : 1 + ((token - 1 + pattern * 3) % 7);
            int count = 0;
            for (int block = residue; block < 512; block += 8) {
                for (int j = 0; j < 4; ++j) {
                    indices[token * maxsel + count++] = block * 4 + j;
                }
                union_map[block] |= 1u << token;
            }
            counts[token] = count;
        }
        int slot = 0;
        for (const auto& [block, mask] : union_map) {
            blocks[slot] = block;
            masks[slot] = static_cast<std::uint8_t>(mask);
            ++slot;
        }
        ucounts[0] = slot;
        return std::tuple{std::move(indices), std::move(counts), std::move(blocks),
                          std::move(masks), std::move(ucounts), std::move(union_map)};
    };

    auto run = [&](int seq, const std::vector<std::int8_t>& q,
                   const std::vector<__half>& qs, const std::vector<float>& gate,
                   auto& sel) {
        auto& [indices, counts, blocks, masks, union_counts, union_map] = sel;
        Device<std::int8_t> dq(q.size()), dk(k.size()), dv(v.size());
        Device<__half> dqs(qs.size()), dks(ks.size()), dvs(vs.size());
        Device<float> dgate(gate.size());
        Device<__nv_bfloat16> dout(gate.size());
        Device<std::int32_t> dsel(indices.size()), dcounts(counts.size()), dblocks(blocks.size()),
            ducounts(union_counts.size());
        Device<std::uint8_t> dmasks(masks.size());
        dq.put(q);
        dk.put(k);
        dv.put(v);
        dqs.put(qs);
        dks.put(ks);
        dvs.put(vs);
        dgate.put(gate);
        dsel.put(indices);
        dcounts.put(counts);
        dblocks.put(blocks);
        dmasks.put(masks);
        ducounts.put(union_counts);
        cudaStream_t stream;
        check(cudaStreamCreate(&stream));
        homeengine::runtime::launch_qsa_k8v8_attention(
            dq.p, dqs.p, dgate.p, dk.p, dks.p, dv.p, dvs.p, dsel.p, dcounts.p,
            dblocks.p, dmasks.p, ducounts.p, dout.p, 1, seq, past, cache, maxsel,
            unioncap, stream, nullptr, nullptr, nullptr, nullptr, debug_tiles);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        auto out = dout.get(gate.size());
        check(cudaStreamDestroy(stream));
        return out;
    };

    auto one = selections(1, 0);
    const auto out_one = run(1, q_one, qs_one, gate_one, one);
    for (int pattern = 0; pattern < 7; ++pattern) {
        auto grouped = selections(4, pattern);
        const auto out_grouped = run(4, q_group, qs_group, gate_group, grouped);
        float max_abs = 0.0f;
        for (int i = 0; i < heads * dim; ++i) {
            max_abs = std::max(max_abs, std::abs(__bfloat162float(out_one[i]) -
                                                  __bfloat162float(out_grouped[i])));
        }
        if (max_abs > 0.00391f) {
            std::fprintf(stderr, "causal union invariance mismatch pattern=%d max_abs=%g\n",
                         pattern, max_abs);
            std::exit(1);
        }
    }
}

std::vector<float> decode_split_reference(const std::vector<std::int8_t>& q,
                                          const std::vector<__half>& qs,
                                          const std::vector<float>& gate,
                                          const std::vector<std::int8_t>& k,
                                          const std::vector<__half>& ks,
                                          const std::vector<std::int8_t>& v,
                                          const std::vector<__half>& vs,
                                          const std::vector<int>& selected,
                                          int count,
                                          int past,
                                          int cache,
                                          bool pv_u16,
                                          bool split_scales) {
    constexpr int heads = 8, dim = 256, tile_keys = homeengine::runtime::kQsaK8V8DecodeKeysPerSplit;
    float global_max_vscale = 0.0f;
    if (!split_scales) {
        for (int i = 0; i < count; ++i) {
            if (selected[i] >= 0 && selected[i] < cache && selected[i] <= past) {
                global_max_vscale = std::max(global_max_vscale, __half2float(vs[selected[i]]));
            }
        }
    }
    std::vector<float> output(heads * dim, 0.0f);
    for (int head = 0; head < heads; ++head) {
        std::vector<float> scores(count, -std::numeric_limits<float>::infinity());
        for (int i = 0; i < count; ++i) {
            const int position = selected[i];
            if (position < 0 || position >= cache || position > past) continue;
            float score = 0.0f;
            for (int band = 0; band < 4; ++band) {
                int dot = 0;
                for (int d = 0; d < 64; ++d) {
                    dot += int(q[head * dim + band * 64 + d]) *
                           int(k[position * dim + band * 64 + d]);
                }
                score += dot * __half2float(qs[head * 4 + band]) *
                         __half2float(ks[position * 4 + band]) * 0.0625f;
            }
            scores[i] = score;
        }

        struct Partial {
            float max = -std::numeric_limits<float>::infinity();
            float sum = 0.0f;
            std::vector<float> output = std::vector<float>(dim, 0.0f);
        };
        std::vector<Partial> partials;
        for (int begin = 0; begin < count; begin += tile_keys) {
            const int end = std::min(count, begin + tile_keys);
            Partial part;
            for (int i = begin; i < end; ++i) part.max = std::max(part.max, scores[i]);
            if (part.max != -std::numeric_limits<float>::infinity()) {
                float max_vscale = global_max_vscale;
                if (split_scales) {
                    for (int i = begin; i < end; ++i) {
                        const int position = selected[i];
                        if (position >= 0 && position < cache && position <= past) {
                            max_vscale = std::max(max_vscale, __half2float(vs[position]));
                        }
                    }
                }
                const float weight_scale = max_vscale > 0.0f ? max_vscale / 255.0f : 1.0f;
                std::vector<int> high(dim, 0), low(pv_u16 ? dim : 0, 0);
                for (int i = begin; i < end; ++i) {
                    if (!std::isfinite(scores[i])) continue;
                    const float probability = std::exp(scores[i] - part.max);
                    part.sum += probability;
                    const float scaled = std::clamp(
                        probability * __half2float(vs[selected[i]]) / weight_scale, 0.0f, 255.0f);
                    const int high_weight = pv_u16
                        ? std::clamp(static_cast<int>(std::floor(scaled)), 0, 255)
                        : std::clamp(static_cast<int>(std::nearbyint(scaled)), 0, 255);
                    const int low_weight = pv_u16
                        ? std::clamp(static_cast<int>(std::nearbyint((scaled - high_weight) * 255.0f)), 0, 255)
                        : 0;
                    for (int d = 0; d < dim; ++d) {
                        high[d] += int(v[selected[i] * dim + d]) * high_weight;
                        if (pv_u16) low[d] += int(v[selected[i] * dim + d]) * low_weight;
                    }
                }
                for (int d = 0; d < dim; ++d) {
                    part.output[d] = high[d] * weight_scale +
                                     (pv_u16 ? low[d] * (weight_scale / 255.0f) : 0.0f);
                }
            }
            partials.push_back(std::move(part));
        }

        float global_max = -std::numeric_limits<float>::infinity();
        for (const auto& part : partials) {
            if (part.sum > 0.0f) global_max = std::max(global_max, part.max);
        }
        float denom = 0.0f;
        std::vector<float> rotated(dim, 0.0f);
        if (global_max != -std::numeric_limits<float>::infinity()) {
            for (const auto& part : partials) {
                if (part.sum == 0.0f) continue;
                const float factor = std::exp(part.max - global_max);
                denom += part.sum * factor;
                for (int d = 0; d < dim; ++d) rotated[d] += part.output[d] * factor;
            }
            for (float& x : rotated) x /= denom;
        }
        for (int d = 0; d < dim; ++d) {
            float value = 0.0f;
            for (int j = 0; j < dim; ++j) {
                value += (__builtin_parity(static_cast<unsigned>(d & j)) ? -1.0f : 1.0f) * rotated[j];
            }
            const float g = gate[head * dim + d];
            output[head * dim + d] = denom > 0.0f ? (value * 0.0625f) / (1.0f + std::exp(-g)) : 0.0f;
        }
    }
    return output;
}

void verify_decode_split_graph(bool force_decode_split) {
    constexpr int heads = 8, dim = 256, cache = 2112, maxsel = 2051;
    std::mt19937 rng(11029);
    std::vector<std::int8_t> q(heads * dim), k(cache * dim), v(cache * dim);
    std::vector<__half> qs(heads * 4), ks(cache * 4), vs(cache);
    std::vector<float> gate(heads * dim);
    for (auto& x : q) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : k) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : v) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : qs) x = __float2half(0.005f + (rng() % 20) * 0.0007f);
    for (auto& x : ks) x = __float2half(0.004f + (rng() % 20) * 0.0006f);
    for (int i = 0; i < cache; ++i) {
        vs[i] = __float2half(0.002f + (i % 37) * 0.0004f);
    }
    vs[2050] = __float2half(0.08f); // Future scale must not affect any causal split.
    for (auto& x : gate) x = (static_cast<int>(rng() % 101) - 50) * 0.02f;

    std::vector<std::int32_t> indices(maxsel, -1), counts(1, 0);
    Device<std::int8_t> dq(q.size()), dk(k.size()), dv(v.size());
    Device<__half> dqs(qs.size()), dks(ks.size()), dvs(vs.size());
    Device<float> dgate(gate.size()), partials(homeengine::runtime::kQsaK8V8DecodePartialFloats);
    Device<__nv_bfloat16> dout(gate.size());
    Device<std::int32_t> dsel(indices.size()), dcounts(1), dpast(1);
    dq.put(q); dk.put(k); dv.put(v); dqs.put(qs); dks.put(ks); dvs.put(vs); dgate.put(gate);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto launch = [&]() {
        homeengine::runtime::launch_qsa_k8v8_attention(
            dq.p, dqs.p, dgate.p, dk.p, dks.p, dv.p, dvs.p, dsel.p, dcounts.p,
            nullptr, nullptr, nullptr, dout.p, 1, 1, 2048, cache, maxsel, 0, stream, dpast.p,
            nullptr, nullptr, nullptr, 0, nullptr, nullptr, partials.p, force_decode_split);
    };
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch();
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));

    const bool pv_u16 = pv_u16_enabled();
    const std::vector<int> replay_counts = force_decode_split
        ? std::vector<int>{2051, 2048, 2051, 1, 0, 2051, 3, 4, 31, 32, 33, 63, 64, 65,
                           255, 256, 2047, 2049, 2050}
        : std::vector<int>{0, 1, 3, 4, 31, 32, 33, 63, 64, 65, 255, 256,
                           2047, 2048, 2049, 2050, 2051};
    std::vector<__nv_bfloat16> future_scale_high_output;
    for (std::size_t replay = 0; replay < replay_counts.size(); ++replay) {
        const int count = replay_counts[replay];
        const int past = (count == 1 || count == 0) ? 0 : 2048;
        std::fill(indices.begin(), indices.end(), -1);
        for (int i = 0; i < count; ++i) indices[i] = i;
        counts[0] = count;
        check(cudaMemcpyAsync(dsel.p, indices.data(), indices.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dcounts.p, counts.data(), sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dpast.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        const auto actual = dout.get(gate.size());
        const auto expected = decode_split_reference(q, qs, gate, k, ks, v, vs, indices, count, past,
                                                     cache, pv_u16, force_decode_split || count >= 256);
        if (!force_decode_split && count == 2051 && past == 2048) {
            future_scale_high_output = actual;
        }
        float max_error = 0.0f;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const float got = __bfloat162float(actual[i]);
            const float error = std::abs(got - expected[i]);
            max_error = std::max(max_error, error);
            if (error > 0.003f + std::abs(expected[i]) * 0.005f) {
                std::fprintf(stderr, "decode split mismatch replay=%zu count=%d i=%zu actual=%g expected=%g error=%g\n",
                             replay, count, i, got, expected[i], error);
                std::exit(1);
            }
        }
        if (count == 2051 && max_error > 0.003f) {
            std::fprintf(stderr, "decode split long case error=%g\n", max_error);
            std::exit(1);
        }
    }
    if (!force_decode_split) {
        if (future_scale_high_output.size() != gate.size()) {
            std::fprintf(stderr, "adaptive decode graph did not capture the causal outlier case\n");
            std::exit(1);
        }
        vs[2050] = __float2half(0.002f + (2050 % 37) * 0.0004f);
        dvs.put(vs);
        std::fill(indices.begin(), indices.end(), -1);
        for (int i = 0; i < 2051; ++i) indices[i] = i;
        counts[0] = 2051;
        const int past = 2048;
        check(cudaMemcpyAsync(dsel.p, indices.data(), indices.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dcounts.p, counts.data(), sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dpast.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        const auto future_scale_low_output = dout.get(gate.size());
        for (std::size_t i = 0; i < future_scale_low_output.size(); ++i) {
            if (__bfloat162float(future_scale_low_output[i]) !=
                __bfloat162float(future_scale_high_output[i])) {
                std::fprintf(stderr, "future V scale changed causal decode output at element %zu\n", i);
                std::exit(1);
            }
        }
    }
    std::vector<int> invalid_indices(maxsel, -1);
    for (int i = 0; i < 2051; ++i) invalid_indices[i] = i;
    invalid_indices[2050] = cache + 17;
    counts[0] = 2051;
    const int past = cache + 17;
    check(cudaMemcpyAsync(dsel.p, invalid_indices.data(), invalid_indices.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dcounts.p, counts.data(), sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dpast.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    const auto invalid_index_output = dout.get(gate.size());
    const auto invalid_index_expected = decode_split_reference(
        q, qs, gate, k, ks, v, vs, invalid_indices, 2051, past, cache, pv_u16, true);
    for (std::size_t i = 0; i < invalid_index_output.size(); ++i) {
        const float got = __bfloat162float(invalid_index_output[i]);
        const float error = std::abs(got - invalid_index_expected[i]);
        if (error > 0.003f + std::abs(invalid_index_expected[i]) * 0.005f) {
            std::fprintf(stderr, "invalid selected index mismatch at element %zu: got=%g expected=%g\n",
                         i, got, invalid_index_expected[i]);
            std::exit(1);
        }
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
}

void run_prefill_profile_case() {
    constexpr int batch = 1, seq = 2048, heads = 8, dim = 256, cache = 2112;
    constexpr int maxsel = 2051, unioncap = 2048, groups = (seq + 3) / 4;
    std::mt19937 rng(17381);
    std::vector<std::int8_t> q(batch * seq * heads * dim), k(batch * cache * dim), v(batch * cache * dim);
    std::vector<__half> qs(batch * seq * heads * 4), ks(batch * cache * 4), vs(batch * cache);
    std::vector<float> gate(batch * seq * heads * dim, 0.0f);
    std::vector<std::int32_t> indices(batch * seq * maxsel, -1), counts(batch * seq, 2048);
    std::vector<std::int32_t> blocks(batch * groups * unioncap, -1), union_counts(batch * groups, 0);
    std::vector<std::uint8_t> masks(batch * groups * unioncap, 0);
    for (auto& x : q) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : k) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : v) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : qs) x = __float2half(0.005f + (rng() % 20) * 0.0007f);
    for (auto& x : ks) x = __float2half(0.004f + (rng() % 20) * 0.0006f);
    for (auto& x : vs) x = __float2half(0.002f + (rng() % 20) * 0.0004f);
    for (int row = 0; row < batch * seq; ++row) {
        for (int i = 0; i < 2048; ++i) indices[row * maxsel + i] = i;
    }

    Device<std::int8_t> dq(q.size()), dk(k.size()), dv(v.size());
    Device<__half> dqs(qs.size()), dks(ks.size()), dvs(vs.size());
    Device<float> dgate(gate.size());
    Device<__nv_bfloat16> dout(gate.size());
    Device<std::int32_t> dsel(indices.size()), dcounts(counts.size()), dblocks(blocks.size()),
        ducounts(union_counts.size());
    Device<std::uint8_t> dmasks(masks.size());
    dq.put(q); dk.put(k); dv.put(v); dqs.put(qs); dks.put(ks); dvs.put(vs); dgate.put(gate);
    dsel.put(indices); dcounts.put(counts); dblocks.put(blocks); dmasks.put(masks); ducounts.put(union_counts);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    homeengine::runtime::launch_qsa_block_union(dsel.p, dcounts.p, dblocks.p, dmasks.p, ducounts.p,
                                                batch, seq, maxsel, unioncap, stream);
    homeengine::runtime::launch_qsa_k8v8_attention(
        dq.p, dqs.p, dgate.p, dk.p, dks.p, dv.p, dvs.p, dsel.p, dcounts.p, dblocks.p, dmasks.p,
        ducounts.p, dout.p, batch, seq, 0, cache, maxsel, unioncap, stream);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
    check(cudaStreamDestroy(stream));
}

void verify_prefix_dispatch() {
    constexpr int batch = 1, seq = 257, heads = 8, kv_heads = 1, dim = 256;
    constexpr int max_selected = 32, union_capacity = 32, prefix_cap = 256, cache = 257;
    if (homeengine::runtime::qsa_k8v8_prefix_rows(0, seq) != 256 ||
        homeengine::runtime::qsa_k8v8_prefix_rows(255, 4) != 1 ||
        homeengine::runtime::qsa_k8v8_prefix_rows(256, 1) != 0) {
        std::fprintf(stderr, "K8V8 prefix row boundary mismatch\n");
        std::exit(1);
    }

    std::mt19937 rng(2931);
    std::vector<__nv_bfloat16> q_prefix(prefix_cap * heads * dim), gate_prefix(q_prefix.size());
    std::vector<__nv_bfloat16> k_prefix(prefix_cap * kv_heads * dim), v_prefix(k_prefix.size());
    std::vector<std::int8_t> q8(seq * heads * dim), k8(cache * kv_heads * dim), v8(k8.size());
    std::vector<__half> q_scales(seq * heads * 4, __float2half(0.01f));
    std::vector<__half> k_scales(cache * kv_heads * 4, __float2half(0.01f));
    std::vector<__half> v_scales(cache * kv_heads, __float2half(0.01f));
    std::vector<float> gate_f32(seq * heads * dim, 0.0f);
    std::vector<std::int32_t> indices(seq * max_selected, -1), counts(seq, 1);
    for (auto& x : q_prefix) x = __float2bfloat16((static_cast<int>(rng() % 101) - 50) * 0.02f);
    for (auto& x : gate_prefix) x = __float2bfloat16((static_cast<int>(rng() % 101) - 50) * 0.02f);
    for (auto& x : k_prefix) x = __float2bfloat16((static_cast<int>(rng() % 101) - 50) * 0.02f);
    for (auto& x : v_prefix) x = __float2bfloat16((static_cast<int>(rng() % 101) - 50) * 0.02f);
    for (auto& x : q8) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : k8) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : v8) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (int row = 0; row < seq; ++row) indices[row * max_selected] = row;
    for (int i = 0; i < dim * heads; ++i) gate_f32[256 * dim * heads + i] = 0.15f;

    Device<__nv_bfloat16> dq_prefix(q_prefix.size()), dgate_prefix(gate_prefix.size()),
        dk_prefix(k_prefix.size()), dv_prefix(v_prefix.size());
    Device<std::int8_t> dq8(q8.size()), dk8(k8.size()), dv8(v8.size());
    Device<__half> dqs(q_scales.size()), dks(k_scales.size()), dvs(v_scales.size());
    Device<float> dgate(gate_f32.size());
    Device<std::int32_t> dsel(indices.size()), dcounts(counts.size()), dblocks(union_capacity),
        ducounts(1);
    const std::size_t tc_workspace_bytes =
        homeengine::runtime::qsa_sparse_gqa_tc_workspace_bytes(prefix_cap, max_selected, heads, dim);
    Device<float> dtc_workspace(tc_workspace_bytes / sizeof(float));
    Device<int> dpast(1);
    Device<std::uint8_t> dmasks(union_capacity);
    Device<__nv_bfloat16> actual(seq * heads * dim), expected_prefix(prefix_cap * heads * dim),
        expected_suffix(heads * dim);
    dq_prefix.put(q_prefix); dgate_prefix.put(gate_prefix); dk_prefix.put(k_prefix); dv_prefix.put(v_prefix);
    dq8.put(q8); dk8.put(k8); dv8.put(v8); dqs.put(q_scales); dks.put(k_scales); dvs.put(v_scales);
    dgate.put(gate_f32); dsel.put(indices); dcounts.put(counts);

    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    homeengine::runtime::launch_qsa_sparse_gqa_forward(
        dq_prefix.p, dgate_prefix.p, dk_prefix.p, dv_prefix.p, dsel.p, dcounts.p,
        expected_prefix.p, 1, prefix_cap, prefix_cap, max_selected, heads, kv_heads, dim,
        0, 0, stream, dtc_workspace.p, tc_workspace_bytes, nullptr, 1);
    homeengine::runtime::launch_qsa_block_union(
        dsel.p + prefix_cap * max_selected, dcounts.p + prefix_cap, dblocks.p, dmasks.p, ducounts.p,
        1, 1, max_selected, union_capacity, stream);
    homeengine::runtime::launch_qsa_k8v8_attention(
        dq8.p + prefix_cap * heads * dim, dqs.p + prefix_cap * heads * 4,
        dgate.p + prefix_cap * heads * dim, dk8.p, dks.p, dv8.p, dvs.p,
        dsel.p + prefix_cap * max_selected, dcounts.p + prefix_cap,
        dblocks.p, dmasks.p, ducounts.p, expected_suffix.p, 1, 1, prefix_cap,
        cache, max_selected, union_capacity, stream);
    const homeengine::runtime::QsaK8V8PrefixBuffers prefix{
        dq_prefix.p, dgate_prefix.p, dk_prefix.p, dv_prefix.p};
    homeengine::runtime::launch_qsa_k8v8_attention_with_prefix(
        prefix, dq8.p, dqs.p, dgate.p, dk8.p, dks.p, dv8.p, dvs.p,
        dsel.p, dcounts.p, dblocks.p, dmasks.p, ducounts.p, actual.p,
        batch, seq, 0, cache, max_selected, union_capacity, heads, kv_heads, dim,
        0, stream, nullptr, nullptr, dtc_workspace.p, tc_workspace_bytes);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));

    const auto got = actual.get(seq * heads * dim);
    const auto first_256 = expected_prefix.get(prefix_cap * heads * dim);
    const auto last = expected_suffix.get(heads * dim);
    for (std::size_t i = 0; i < first_256.size(); ++i) {
        if (got[i] != first_256[i]) {
            std::fprintf(stderr, "BF16 prefix dispatch mismatch at element %zu\n", i);
            std::exit(1);
        }
    }
    for (std::size_t i = 0; i < last.size(); ++i) {
        if (got[prefix_cap * heads * dim + i] != last[i]) {
            std::fprintf(stderr, "K8V8 suffix dispatch mismatch at element %zu\n", i);
            std::exit(1);
        }
    }

    const int past_at_capture = 255;
    check(cudaMemcpy(dpast.p, &past_at_capture, sizeof(int), cudaMemcpyHostToDevice));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    homeengine::runtime::launch_qsa_k8v8_attention_with_prefix(
        prefix, dq8.p, dqs.p, dgate.p, dk8.p, dks.p, dv8.p, dvs.p,
        dsel.p + 255 * max_selected, dcounts.p + 255, dblocks.p, dmasks.p, ducounts.p, actual.p,
        1, 1, past_at_capture, cache, max_selected, union_capacity, heads, kv_heads, dim,
        0, stream, dpast.p, nullptr, dtc_workspace.p, tc_workspace_bytes);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (const int past : {254, 255}) {
        check(cudaMemcpyAsync(dpast.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dsel.p + 255 * max_selected, &past, sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
}

std::vector<float> transposed_reference(
    const std::vector<std::int8_t>& q, const std::vector<__half>& qs,
    const std::vector<float>& gate, const std::vector<std::int8_t>& k,
    const std::vector<__half>& ks, const std::vector<std::int8_t>& v,
    const std::vector<__half>& vs, const std::vector<std::int32_t>& selected,
    int count, int past, int cache, bool pv_u16, bool decode) {
    constexpr int heads = 8, dim = 256, tile_keys = 32, splits = 32;
    struct Partial {
        float max = -std::numeric_limits<float>::infinity();
        float sum = 0.0f;
        std::vector<float> output = std::vector<float>(dim, 0.0f);
    };
    std::vector<Partial> partials(decode ? splits : 1);
    for (int split = 0; split < static_cast<int>(partials.size()); ++split) {
        const int begin = decode ? split * 64 : 0;
        int end = decode ? std::min(count, begin + 64) : count;
        if (decode && split == splits - 1) end = count;
        Partial& partial = partials[split];
        for (int tile_begin = begin; tile_begin < end; tile_begin += tile_keys) {
            const int tile_end = std::min(end, tile_begin + tile_keys);
            for (int head = 0; head < heads; ++head) {
                float scores[tile_keys];
                std::fill(scores, scores + tile_keys,
                          -std::numeric_limits<float>::infinity());
                float tile_max = -std::numeric_limits<float>::infinity();
                for (int slot = tile_begin; slot < tile_end; ++slot) {
                    const int pos = selected[slot];
                    if (pos < 0 || pos >= cache || pos > past) continue;
                    float score = 0.0f;
                    for (int band = 0; band < 4; ++band) {
                        int dot = 0;
                        for (int d = 0; d < 64; ++d) {
                            dot += int(q[head * dim + band * 64 + d]) *
                                   int(k[pos * dim + band * 64 + d]);
                        }
                        score += dot * __half2float(qs[head * 4 + band]) *
                                 __half2float(ks[pos * 4 + band]) * 0.0625f;
                    }
                    scores[slot - tile_begin] = score;
                    tile_max = std::max(tile_max, score);
                }
                const float max_new = std::max(partial.max, tile_max);
                const float alpha = partial.sum == 0.0f ? 0.0f : std::exp(partial.max - max_new);
                float probabilities[tile_keys] = {};
                float sum_tile = 0.0f;
                float max_weighted = 0.0f;
                for (int slot = tile_begin; slot < tile_end; ++slot) {
                    const int local = slot - tile_begin;
                    const int pos = selected[slot];
                    if (!std::isfinite(scores[local])) continue;
                    probabilities[local] = std::exp(scores[local] - max_new);
                    sum_tile += probabilities[local];
                    max_weighted = std::max(max_weighted,
                        probabilities[local] * __half2float(vs[pos]));
                }
                const float pv_scale = max_weighted / 255.0f;
                int high[tile_keys] = {}, low[tile_keys] = {};
                for (int slot = tile_begin; slot < tile_end; ++slot) {
                    const int local = slot - tile_begin;
                    if (probabilities[local] == 0.0f || max_weighted == 0.0f) continue;
                    const int pos = selected[slot];
                    const float quantized = 255.0f *
                        (probabilities[local] * __half2float(vs[pos]) / max_weighted);
                    high[local] = std::clamp(
                        pv_u16 ? static_cast<int>(std::floor(quantized))
                               : static_cast<int>(std::nearbyint(quantized)), 0, 255);
                    if (pv_u16) {
                        low[local] = std::clamp(static_cast<int>(std::nearbyint(
                            (quantized - high[local]) * 255.0f)), 0, 255);
                    }
                }
                for (int d = 0; d < dim; ++d) {
                    int dot_high = 0, dot_low = 0;
                    for (int slot = tile_begin; slot < tile_end; ++slot) {
                        const int pos = selected[slot];
                        if (pos < 0 || pos >= cache || pos > past) continue;
                        const int local = slot - tile_begin;
                        dot_high += int(v[pos * dim + d]) * high[local];
                        dot_low += int(v[pos * dim + d]) * low[local];
                    }
                    partial.output[d] = partial.output[d] * alpha + dot_high * pv_scale +
                        (pv_u16 ? dot_low * (pv_scale / 255.0f) : 0.0f);
                }
                partial.sum = partial.sum * alpha + sum_tile;
                partial.max = max_new;
            }
        }
    }

    float global_max = -std::numeric_limits<float>::infinity();
    for (const Partial& partial : partials) {
        if (partial.sum > 0.0f) global_max = std::max(global_max, partial.max);
    }
    float denominator = 0.0f;
    std::vector<float> rotated(dim, 0.0f);
    if (std::isfinite(global_max)) {
        for (const Partial& partial : partials) {
            if (partial.sum == 0.0f) continue;
            const float factor = std::exp(partial.max - global_max);
            denominator += partial.sum * factor;
            for (int d = 0; d < dim; ++d) rotated[d] += partial.output[d] * factor;
        }
        for (float& x : rotated) x /= denominator;
    }
    std::vector<float> output(heads * dim, 0.0f);
    for (int head = 0; head < heads; ++head) {
        for (int d = 0; d < dim; ++d) {
            double transformed = 0.0;
            for (int j = 0; j < dim; ++j) {
                transformed += (__builtin_parity(static_cast<unsigned>(d & j)) ? -1.0 : 1.0) *
                              rotated[j];
            }
            const float g = gate[head * dim + d];
            output[head * dim + d] = denominator > 0.0f
                ? (static_cast<float>(transformed) * 0.0625f) / (1.0f + std::exp(-g))
                : 0.0f;
        }
    }
    return output;
}

std::vector<float> prefill_debug_reference(
    const std::vector<__half>& vs, const std::vector<float>& gate,
    const std::vector<std::int32_t>& selected, int count, int past, int cache,
    bool pv_u16, const std::vector<float>& logits,
    const std::vector<float>& probabilities, const std::vector<std::int32_t>& pv) {
    constexpr int heads = 8, dim = 256, tile_keys = 32;
    std::vector<float> output(heads * dim, 0.0f);
    const int tiles = (count + tile_keys - 1) / tile_keys;
    for (int head = 0; head < heads; ++head) {
        float max_prev = -std::numeric_limits<float>::infinity();
        float sum_prev = 0.0f;
        std::vector<float> accum(dim, 0.0f);
        for (int tile = 0; tile < tiles; ++tile) {
            float tile_max = -std::numeric_limits<float>::infinity();
            float sum_tile = 0.0f;
            float max_weighted = 0.0f;
            for (int key = 0; key < tile_keys; ++key) {
                const int slot = tile * tile_keys + key;
                const int pos = slot < count ? selected[slot] : -1;
                const bool valid = pos >= 0 && pos < cache && pos <= past;
                const std::size_t index = (tile * 32 + head) * tile_keys + key;
                const float score = logits[index];
                if (std::isfinite(score)) tile_max = std::max(tile_max, score);
                const float p = probabilities[index];
                sum_tile += p;
                if (valid) max_weighted = std::max(max_weighted, p * __half2float(vs[pos]));
            }
            const float max_new = std::max(max_prev, tile_max);
            const float alpha = sum_prev == 0.0f ? 0.0f : std::exp(max_prev - max_new);
            const float scale = max_weighted / 255.0f;
            for (int d = 0; d < dim; ++d) {
                const std::size_t index = (tile * 32 + head) * dim + d;
                accum[d] = accum[d] * alpha + pv[index] * scale / (pv_u16 ? 255.0f : 1.0f);
            }
            sum_prev = sum_prev * alpha + sum_tile;
            max_prev = max_new;
        }
        if (sum_prev > 0.0f) {
            for (float& x : accum) x /= sum_prev;
        }
        for (int d = 0; d < dim; ++d) {
            double transformed = 0.0;
            for (int j = 0; j < dim; ++j) {
                transformed += (__builtin_parity(static_cast<unsigned>(d & j)) ? -1.0 : 1.0) *
                              accum[j];
            }
            const float g = gate[head * dim + d];
            output[head * dim + d] = sum_prev > 0.0f
                ? (static_cast<float>(transformed) * 0.0625f) / (1.0f + std::exp(-g))
                : 0.0f;
        }
    }
    return output;
}

void check_bf16_output(const std::vector<__nv_bfloat16>& actual,
                       const std::vector<float>& expected, const char* label,
                       float absolute_tolerance = 0.003f) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const float got = __bfloat162float(actual[i]);
        const float error = std::abs(got - expected[i]);
        if (error > absolute_tolerance + std::abs(expected[i]) * 0.005f) {
            std::fprintf(stderr, "%s output mismatch at %zu: got=%g expected=%g error=%g\n",
                         label, i, got, expected[i], error);
            std::exit(1);
        }
    }
}

void verify_transposed_prefill() {
    constexpr int heads = 8, dim = 256, cache = 2112, maxsel = 2051, debug_tiles = 65;
    const bool pv_u16 = pv_u16_enabled();
    std::mt19937 rng(30917);
    std::vector<std::int8_t> q(heads * dim), k(cache * dim), v(cache * dim);
    std::vector<__half> qs(heads * 4), ks(cache * 4), vs(cache);
    std::vector<float> gate(heads * dim);
    for (auto& x : q) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : k) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : v) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : qs) x = __float2half(0.005f + (rng() % 20) * 0.0007f);
    for (auto& x : ks) x = __float2half(0.004f + (rng() % 20) * 0.0006f);
    for (auto& x : vs) x = __float2half(0.002f + (rng() % 20) * 0.0004f);
    for (auto& x : gate) x = (static_cast<int>(rng() % 101) - 50) * 0.02f;

    std::vector<std::int32_t> indices(maxsel, -1), counts(1, 0), blocks(1, 0);
    std::vector<std::uint8_t> masks(1, 0);
    Device<std::int8_t> dq(q.size()), dk(k.size()), dv(v.size());
    Device<__half> dqs(qs.size()), dks(ks.size()), dvs(vs.size());
    Device<float> dgate(gate.size()), logits(debug_tiles * 32 * 32), probabilities(debug_tiles * 32 * 32);
    Device<__nv_bfloat16> dout(gate.size());
    Device<std::int32_t> dsel(indices.size()), dcounts(1), dblocks(1), dunion_counts(1);
    Device<int> dpast(1);
    Device<std::uint8_t> dmasks(1), weights(debug_tiles * 32 * 32 * (pv_u16 ? 2 : 1));
    Device<std::int32_t> qk(debug_tiles * 4 * 32 * 32), pv(debug_tiles * 32 * dim);
    dq.put(q); dk.put(k); dv.put(v); dqs.put(qs); dks.put(ks); dvs.put(vs); dgate.put(gate);
    dblocks.put(blocks); dmasks.put(masks); dunion_counts.put(blocks);

    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto launch = [&] {
        homeengine::runtime::launch_qsa_k8v8_attention(
            dq.p, dqs.p, dgate.p, dk.p, dks.p, dv.p, dvs.p, dsel.p, dcounts.p,
            dblocks.p, dmasks.p, dunion_counts.p, dout.p, 1, 1, cache - 1, cache,
            maxsel, 1, stream, dpast.p, logits.p, probabilities.p, weights.p,
            debug_tiles, qk.p, pv.p);
    };
    launch();
    check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch();
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));

    for (const int count : {0, 1, 3, 4, 255, 256, 257, 258, 259, 2051}) {
        std::fill(indices.begin(), indices.end(), -1);
        for (int i = 0; i < count; ++i) indices[i] = i;
        int past = count == 2051 ? 2048 : cache - 1;
        if (count == 2051) {
            indices[17] = -7;
            indices[1025] = cache + 17;
        }
        counts[0] = count;
        check(cudaMemcpyAsync(dpast.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dsel.p, indices.data(), indices.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dcounts.p, counts.data(), sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));

        const auto actual = dout.get(gate.size());
        const auto gpu_logits = logits.get(debug_tiles * 32 * 32);
        const auto gpu_probabilities = probabilities.get(debug_tiles * 32 * 32);
        const auto gpu_weights = weights.get(debug_tiles * 32 * 32 * (pv_u16 ? 2 : 1));
        const auto gpu_qk = qk.get(debug_tiles * 4 * 32 * 32);
        const auto gpu_pv = pv.get(debug_tiles * 32 * dim);
        const int tiles = (count + 31) / 32;
        for (int tile = 0; tile < tiles; ++tile) {
            for (int key = 0; key < 32; ++key) {
                const int slot = tile * 32 + key;
                const int pos = slot < count ? indices[slot] : -1;
                const bool valid = pos >= 0 && pos < cache && pos <= past;
                for (int head = 0; head < heads; ++head) {
                    float score = 0.0f;
                    for (int band = 0; band < 4; ++band) {
                        int dot = 0;
                        if (valid) {
                            for (int d = 0; d < 64; ++d) {
                                dot += int(q[head * dim + band * 64 + d]) *
                                       int(k[pos * dim + band * 64 + d]);
                            }
                        }
                        const std::size_t qi = (((tile * 4 + band) * 32 + head) * 32 + key);
                        if (gpu_qk[qi] != dot) {
                            std::fprintf(stderr,
                                "transposed QK mismatch count=%d tile=%d head=%d key=%d band=%d got=%d expected=%d\n",
                                count, tile, head, key, band, gpu_qk[qi], dot);
                            std::exit(1);
                        }
                        score += dot * __half2float(qs[head * 4 + band]) *
                                 (valid ? __half2float(ks[pos * 4 + band]) : 0.0f) * 0.0625f;
                    }
                    const std::size_t li = (tile * 32 + head) * 32 + key;
                    if (valid && std::abs(gpu_logits[li] - score) > 2.0e-5f) {
                        std::fprintf(stderr, "transposed score mismatch count=%d head=%d key=%d\n",
                                     count, head, key);
                        std::exit(1);
                    }
                    if (!valid && !std::isinf(gpu_logits[li])) {
                        std::fprintf(stderr, "invalid transposed score was finite count=%d key=%d\n",
                                     count, key);
                        std::exit(1);
                    }
                }
            }
            for (int head = 0; head < heads; ++head) {
                for (int d = 0; d < dim; ++d) {
                    int dot = 0;
                    for (int key = 0; key < 32; ++key) {
                        const int slot = tile * 32 + key;
                        if (slot >= count) continue;
                        const int pos = indices[slot];
                        if (pos < 0 || pos >= cache || pos > past) continue;
                        const std::size_t wi = (tile * 32 + head) * 32 + key;
                        const int high = int(gpu_weights[pv_u16 ? 2 * wi : wi]);
                        const int low = pv_u16 ? int(gpu_weights[2 * wi + 1]) : 0;
                        const int packed_weight = pv_u16 ? high * 255 + low : high;
                        dot += int(v[pos * dim + d]) * packed_weight;
                    }
                    const std::size_t pi = (tile * 32 + head) * dim + d;
                    if (gpu_pv[pi] != dot) {
                        std::fprintf(stderr,
                            "transposed PV mismatch count=%d tile=%d head=%d d=%d got=%d expected=%d\n",
                            count, tile, head, d, gpu_pv[pi], dot);
                        std::exit(1);
                    }
                }
            }
        }
        const auto expected = prefill_debug_reference(vs, gate, indices, count, past, cache,
            pv_u16, gpu_logits, gpu_probabilities, gpu_pv);
        char label[64];
        std::snprintf(label, sizeof(label), "prefill count=%d", count);
        check_bf16_output(actual, expected, label);
        const auto independent_expected = transposed_reference(
            q, qs, gate, k, ks, v, vs, indices, count, past, cache, pv_u16, false);
        check_bf16_output(actual, independent_expected, "prefill CPU", 0.006f);
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
}

void verify_transposed_decode_graph() {
    constexpr int heads = 8, dim = 256, cache = 2112, maxsel = 2051;
    const bool pv_u16 = pv_u16_enabled();
    std::mt19937 rng(11029);
    std::vector<std::int8_t> q(heads * dim), k(cache * dim), v(cache * dim);
    std::vector<__half> qs(heads * 4), ks(cache * 4), vs(cache);
    std::vector<float> gate(heads * dim);
    for (auto& x : q) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : k) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : v) x = static_cast<std::int8_t>(static_cast<int>(rng() % 61) - 30);
    for (auto& x : qs) x = __float2half(0.005f + (rng() % 20) * 0.0007f);
    for (auto& x : ks) x = __float2half(0.004f + (rng() % 20) * 0.0006f);
    for (int i = 0; i < cache; ++i) vs[i] = __float2half(0.002f + (i % 37) * 0.0004f);
    vs[2050] = __float2half(0.08f);
    for (auto& x : gate) x = (static_cast<int>(rng() % 101) - 50) * 0.02f;
    std::vector<std::int32_t> indices(maxsel, -1), counts(1, 0);
    Device<std::int8_t> dq(q.size()), dk(k.size()), dv(v.size());
    Device<__half> dqs(qs.size()), dks(ks.size()), dvs(vs.size());
    Device<float> dgate(gate.size()), partials(homeengine::runtime::kQsaK8V8DecodePartialFloats);
    Device<__nv_bfloat16> dout(gate.size());
    Device<__nv_bfloat16> prefill_output(gate.size());
    Device<std::int32_t> dsel(indices.size()), dcounts(1), dpast(1);
    Device<std::int32_t> dummy_blocks(1), dummy_union_counts(1);
    Device<std::uint8_t> dummy_masks(1);
    dq.put(q); dk.put(k); dv.put(v); dqs.put(qs); dks.put(ks); dvs.put(vs); dgate.put(gate);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto launch = [&] {
        homeengine::runtime::launch_qsa_k8v8_attention(
            dq.p, dqs.p, dgate.p, dk.p, dks.p, dv.p, dvs.p, dsel.p, dcounts.p,
            nullptr, nullptr, nullptr, dout.p, 1, 1, 2048, cache, maxsel, 0,
            stream, dpast.p, nullptr, nullptr, nullptr, 0, nullptr, nullptr, partials.p);
    };
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch();
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    const std::vector<int> replay_counts{0, 1, 3, 4, 31, 32, 33, 63, 64, 65,
                                         255, 256, 257, 258, 259, 2048, 2049, 2050, 2051};
    std::vector<__nv_bfloat16> causal_outlier_output;
    for (const int count : replay_counts) {
        std::fill(indices.begin(), indices.end(), -1);
        for (int i = 0; i < count; ++i) indices[i] = i;
        const int past = count == 2051 ? 2048 : cache - 1;
        if (count == 2051) {
            indices[17] = -7;
            indices[1025] = cache + 17;
        }
        counts[0] = count;
        check(cudaMemcpyAsync(dsel.p, indices.data(), indices.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dcounts.p, counts.data(), sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(dpast.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        const auto actual = dout.get(gate.size());
        const auto expected = transposed_reference(q, qs, gate, k, ks, v, vs, indices,
                                                   count, past, cache, pv_u16, true);
        check_bf16_output(actual, expected, "decode", 0.005f);
        homeengine::runtime::launch_qsa_k8v8_attention(
            dq.p, dqs.p, dgate.p, dk.p, dks.p, dv.p, dvs.p, dsel.p, dcounts.p,
            dummy_blocks.p, dummy_masks.p, dummy_union_counts.p, prefill_output.p,
            1, 1, 2048, cache, maxsel, 1, stream, dpast.p);
        check(cudaStreamSynchronize(stream));
        const auto prefill_actual = prefill_output.get(gate.size());
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const float error = std::abs(__bfloat162float(actual[i]) -
                                         __bfloat162float(prefill_actual[i]));
            if (error > 0.001f) {
                std::fprintf(stderr,
                    "decode split/prefill mismatch count=%d at %zu: decode=%g prefill=%g\n",
                    count, i, __bfloat162float(actual[i]), __bfloat162float(prefill_actual[i]));
                std::exit(1);
            }
        }
        if (count == 2051) causal_outlier_output = actual;
    }
    if (causal_outlier_output.size() != gate.size()) {
        std::fprintf(stderr, "decode graph did not cover the causal outlier case\n");
        std::exit(1);
    }
    vs[2050] = __float2half(0.002f + (2050 % 37) * 0.0004f);
    dvs.put(vs);
    std::fill(indices.begin(), indices.end(), -1);
    for (int i = 0; i < maxsel; ++i) indices[i] = i;
    indices[17] = -7;
    indices[1025] = cache + 17;
    counts[0] = maxsel;
    const int past = 2048;
    check(cudaMemcpyAsync(dsel.p, indices.data(), indices.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dcounts.p, counts.data(), sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dpast.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    const auto changed_future_scale_output = dout.get(gate.size());
    for (std::size_t i = 0; i < changed_future_scale_output.size(); ++i) {
        if (changed_future_scale_output[i] != causal_outlier_output[i]) {
            std::fprintf(stderr, "future V scale changed causal decode output at %zu\n", i);
            std::exit(1);
        }
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
}
} // namespace
int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--decode-split-only") == 0) {
        verify_transposed_decode_graph();
        std::puts("QSA K8V8 decode split and adaptive CUDA Graph parity PASS");
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--prefill-profile-only") == 0) {
        run_prefill_profile_case();
        std::puts("QSA K8V8 prefill profile case PASS");
        return 0;
    }
    verify_transposed_prefill();
    verify_union_invariance();
    verify_prefix_dispatch();
    verify_transposed_decode_graph();
    std::puts("HomeAttention K8V8 transposed CPU parity PASS");
}

// Persistent KV/QSA state writes: width invariance and route equivalence.
//
// The mono-sequence path and the multi-sequence path persist the same state tensors but
// reach them through different call shapes: a one-element absolute cursor versus a per-row
// incremental one, and a whole-range block pooler versus a per-row incremental one. A
// divergence between those shapes is inherited by later steps, so it shows up one step
// after the write and is invisible at the step that produced it.
//
// This test drives the writers with strictly identical inputs and compares the resulting
// bytes. Every section feeds the same values to every row of the wide launch and to the
// single-row launch, so a differing byte can only come from the width.
//
// Sections:
//   1. width invariance  - each writer, batch 1 vs batch N, identical per-row cursor
//   2. cursor equivalence - absolute past_len (no cursor) vs a per-row cursor holding it
//   3. pooler equivalence - pool_blocks (whole range) vs pool_block_m1 (per-row, cursor)
//   4. cursor advance     - set_past_len(past + seq) vs advance_past_len(seq, rows)
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qsa_k8v8.hpp"
#include "homeengine/qsa_k8v8_attention.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

template <class T>
struct Device {
    T* p = nullptr;
    std::size_t n = 0;
    explicit Device(std::size_t count) : n(count) {
        check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
        check(cudaMemset(p, 0, n * sizeof(T)));
    }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& v) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

// Qwen4 TP attention geometry, as QsaLayerState::allocate validates it for native K8V8.
constexpr int kQHeads = 8;
constexpr int kKvHeads = 1;
constexpr int kHeadDim = 256;
constexpr int kRotaryDim = 64;
constexpr int kHalfRotary = kRotaryDim / 2;
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kBlock = 4;
constexpr int kTopkBlocks = 512;  // qsa_attention.hpp indexer_topk_blocks
constexpr int kPrefixCap = 256;  // qsa_k8v8.hpp kPrefixBf16Cap
constexpr int kMaxSeq = 384;

std::vector<float> random_floats(std::size_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(count);
    for (auto& x : v) x = dist(rng);
    return v;
}

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& v) {
    std::vector<__nv_bfloat16> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = __float2bfloat16_rn(v[i]);
    return out;
}

// FNV-1a over the bytes, so a pass can be reported with one stable number.
std::uint64_t digest(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}


struct Result {
    bool ok = true;
};

std::size_t nonzero_bytes(const unsigned char* p, std::size_t bytes) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < bytes; ++i) {
        if (p[i] != 0) ++n;
    }
    return n;
}

// Compares one row of the wide launch against the mono launch's only row, byte for byte.
// A zero-filled slab would pass vacuously, so the live byte count is part of the line.
template <class V>
void compare_rows(const char* name, const V& a, const V& b, std::size_t row_a,
                  std::size_t rows_a, std::size_t row_b, std::size_t rows_b,
                  Result& result) {
    const std::size_t stride_a = a.size() * sizeof(a[0]) / rows_a;
    const std::size_t stride_b = b.size() * sizeof(b[0]) / rows_b;
    if (stride_a != stride_b) {
        std::printf("    %-18s SHAPE row %zu B vs %zu B\n", name, stride_a, stride_b);
        result.ok = false;
        return;
    }
    const std::size_t stride = stride_a;
    const auto* x = reinterpret_cast<const unsigned char*>(a.data()) + row_a * stride;
    const auto* y = reinterpret_cast<const unsigned char*>(b.data()) + row_b * stride;
    std::size_t differing = 0, first = stride;
    for (std::size_t i = 0; i < stride; ++i) {
        if (x[i] != y[i]) {
            if (first == stride) first = i;
            ++differing;
        }
    }
    if (differing != 0) result.ok = false;
    std::printf("    %-18s %-7s live=%-7zu digest=%016llx\n", name,
                differing == 0 ? "same" : "DIFFERS", nonzero_bytes(x, stride),
                static_cast<unsigned long long>(digest(x, stride)));
    if (differing != 0) {
        std::printf("      %zu/%zu bytes differ, first at +%zu\n", differing, stride, first);
    }
}

// Everything one decode step persists, in one place so the comparison is exhaustive.
struct StateBuffers {
    int width = 1;
    const int max_seq = kMaxSeq;
    const int blocks = kMaxSeq / kBlock;

    Device<std::uint8_t> valid_mask;
    Device<std::int32_t> d_past_len;
    Device<__nv_bfloat16> pos_cos, pos_sin;
    Device<__nv_bfloat16> indexer_k_cache;
    Device<__nv_bfloat16> block_keys;
    Device<std::int8_t> k8_cache, v8_cache;
    Device<__half> k8_scales, v8_scales;
    Device<__nv_bfloat16> k_bf16_prefix, v_bf16_prefix;

    explicit StateBuffers(int w)
        : width(w),
          valid_mask(static_cast<std::size_t>(w) * max_seq),
          d_past_len(static_cast<std::size_t>(w)),
          pos_cos(static_cast<std::size_t>(w) * max_seq * kHalfRotary),
          pos_sin(pos_cos.n),
          indexer_k_cache(static_cast<std::size_t>(w) * max_seq * kIdxDim),
          block_keys(static_cast<std::size_t>(w) * blocks * kIdxDim),
          k8_cache(static_cast<std::size_t>(w) * max_seq * kKvHeads * kHeadDim),
          v8_cache(k8_cache.n),
          k8_scales(static_cast<std::size_t>(w) * max_seq * kKvHeads * 4),
          v8_scales(static_cast<std::size_t>(w) * max_seq * kKvHeads),
          k_bf16_prefix(static_cast<std::size_t>(w) * kPrefixCap * kKvHeads * kHeadDim),
          v_bf16_prefix(k_bf16_prefix.n) {}
};

// Inputs of one decode step. Rows are literal copies of the same row, so any difference
// between a wide row and the mono row is caused by the width and nothing else.
struct StepInputs {
    std::vector<float> q_proj, k_proj, v_proj;  // per row
    std::vector<__nv_bfloat16> q_norm, k_norm, idx_norm;
    std::vector<__nv_bfloat16> idx_qk;          // per row, (kIdxHeads + 1) channels

    explicit StepInputs(int width, std::uint32_t seed) {
        const std::size_t q_row = std::size_t(kQHeads) * 512;
        const std::size_t kv_row = std::size_t(kKvHeads) * kHeadDim;
        const std::size_t idx_row = std::size_t(kIdxHeads + 1) * kIdxDim;
        const auto q0 = random_floats(q_row, seed);
        const auto k0 = random_floats(kv_row, seed + 1);
        const auto v0 = random_floats(kv_row, seed + 2);
        q_norm = to_bf16(random_floats(kHeadDim, seed + 3));
        k_norm = to_bf16(random_floats(kHeadDim, seed + 4));
        idx_norm = to_bf16(random_floats(kIdxDim, seed + 5));
        const auto i0 = to_bf16(random_floats(idx_row, seed + 6));
        for (int r = 0; r < width; ++r) {
            q_proj.insert(q_proj.end(), q0.begin(), q0.end());
            k_proj.insert(k_proj.end(), k0.begin(), k0.end());
            v_proj.insert(v_proj.end(), v0.begin(), v0.end());
            idx_qk.insert(idx_qk.end(), i0.begin(), i0.end());
        }
    }
};

struct StepScratch {
    Device<std::int8_t> q8;
    Device<__half> q8_scales;
    Device<float> gate;
    Device<__nv_bfloat16> idx_q_out;
    Device<__nv_bfloat16> q_bf16_prefix, gate_bf16_prefix;

    explicit StepScratch(int width)
        : q8(static_cast<std::size_t>(width) * kQHeads * kHeadDim),
          q8_scales(static_cast<std::size_t>(width) * kQHeads * 4),
          gate(static_cast<std::size_t>(width) * kQHeads * kHeadDim),
          idx_q_out(static_cast<std::size_t>(width) * kIdxHeads * kIdxDim),
          q_bf16_prefix(static_cast<std::size_t>(width) * kPrefixCap * kQHeads * kHeadDim),
          gate_bf16_prefix(q_bf16_prefix.n) {}
};

// Writes every persistent KV/QSA buffer for one step. `use_cursor` false makes the kernels
// read the uniform host past_len instead of the device cursor.
void run_writers(StateBuffers& s, StepScratch& scratch, StepInputs& in, int past, int seq,
                 bool use_cursor, cudaStream_t stream) {
    Device<float> dq(in.q_proj.size()), dk(in.k_proj.size()), dv(in.v_proj.size());
    Device<__nv_bfloat16> dqn(kHeadDim), dkn(kHeadDim), dinorm(kIdxDim), didx(in.idx_qk.size());
    dq.upload(in.q_proj);
    dk.upload(in.k_proj);
    dv.upload(in.v_proj);
    dqn.upload(in.q_norm);
    dkn.upload(in.k_norm);
    dinorm.upload(in.idx_norm);
    didx.upload(in.idx_qk);

    const int* cursor = use_cursor ? s.d_past_len.p : nullptr;

    homeengine::runtime::launch_compute_mrope_cos_sin(
        nullptr, s.pos_cos.p, s.pos_sin.p, s.width, seq, past, kMaxSeq, kRotaryDim, 1e7,
        stream, cursor);

    homeengine::runtime::launch_update_valid_mask(
        s.valid_mask.p, nullptr, s.width, seq, past, kMaxSeq, stream, cursor);

    homeengine::runtime::launch_qsa_indexer_prep_q_cache_k(
        didx.p, dinorm.p, s.pos_cos.p, s.pos_sin.p, scratch.idx_q_out.p,
        s.indexer_k_cache.p, s.width, seq, past, kMaxSeq, kIdxHeads, kIdxDim, kRotaryDim,
        1e-6f, stream, cursor);

    homeengine::runtime::launch_qsa_pool_block_m1(
        s.indexer_k_cache.p, dinorm.p, s.pos_cos.p, s.pos_sin.p, s.block_keys.p,
        s.d_past_len.p, kMaxSeq, kMaxSeq / kBlock, kIdxDim, kRotaryDim, kBlock, 1e-6f,
        stream, s.width, seq);

    homeengine::runtime::launch_qsa_k8v8_prepare(
        dq.p, dk.p, dv.p, dqn.p, dkn.p, s.pos_cos.p, s.pos_sin.p, scratch.q8.p,
        scratch.q8_scales.p, scratch.gate.p, s.k8_cache.p, s.k8_scales.p, s.v8_cache.p,
        s.v8_scales.p, s.width, seq, past, kMaxSeq, kMaxSeq, kQHeads, kKvHeads, kRotaryDim,
        1e-6f, stream, cursor, scratch.q_bf16_prefix.p, scratch.gate_bf16_prefix.p,
        s.k_bf16_prefix.p, s.v_bf16_prefix.p);
}

}  // namespace

int main() {
    if (!homeengine::runtime::qsa_kv_k8v8_enabled()) {
        std::printf("native K8V8 is disabled; unset HOMEENGINE_QSA_KV_K8V8 or set it to 1\n");
        return 77;
    }
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    bool all_ok = true;

    // 1. Width invariance. past = 160 keeps the BF16 prefix live and lands mid-block
    // (160 % 4 == 0, so no block completes); past = 300 puts the prefix behind its cap and
    // completes a block (300 % 4 == 0 -> block 75 completes at 304, so use 303 for a pool).
    for (const int past : {160, 299}) {
        for (const int width : {2, 4}) {
            std::printf("1. width invariance  past=%d width=%d seq=1\n", past, width);
            Result r;
            StateBuffers mono(1), wide(width);
            StepInputs in(width, 1234u);
            StepScratch ms(1), ws(width);
            std::vector<std::int32_t> mc{static_cast<std::int32_t>(past)};
            std::vector<std::int32_t> wc(static_cast<std::size_t>(width),
                                         static_cast<std::int32_t>(past));
            mono.d_past_len.upload(mc);
            wide.d_past_len.upload(wc);
            run_writers(mono, ms, in, past, 1, true, stream);
            run_writers(wide, ws, in, past, 1, true, stream);
            check(cudaStreamSynchronize(stream));

            const auto m_pos = mono.pos_cos.download(), w_pos = wide.pos_cos.download();
            const auto m_sin = mono.pos_sin.download(), w_sin = wide.pos_sin.download();
            const auto m_val = mono.valid_mask.download(), w_val = wide.valid_mask.download();
            const auto m_idx = mono.indexer_k_cache.download();
            const auto w_idx = wide.indexer_k_cache.download();
            const auto m_blk = mono.block_keys.download(), w_blk = wide.block_keys.download();
            const auto m_k8 = mono.k8_cache.download(), w_k8 = wide.k8_cache.download();
            const auto m_ks = mono.k8_scales.download(), w_ks = wide.k8_scales.download();
            const auto m_v8 = mono.v8_cache.download(), w_v8 = wide.v8_cache.download();
            const auto m_vs = mono.v8_scales.download(), w_vs = wide.v8_scales.download();
            const auto m_kp = mono.k_bf16_prefix.download(), w_kp = wide.k_bf16_prefix.download();
            const auto m_vp = mono.v_bf16_prefix.download(), w_vp = wide.v_bf16_prefix.download();

            for (int row = 0; row < width; ++row) {
                if (row != 0) std::printf("  row %d\n", row);
                compare_rows("pos_cos", m_pos, w_pos, 0, 1, row, width, r);
                compare_rows("pos_sin", m_sin, w_sin, 0, 1, row, width, r);
                compare_rows("valid_mask", m_val, w_val, 0, 1, row, width, r);
                compare_rows("indexer_k_cache", m_idx, w_idx, 0, 1, row, width, r);
                compare_rows("block_keys", m_blk, w_blk, 0, 1, row, width, r);
                compare_rows("k8_cache", m_k8, w_k8, 0, 1, row, width, r);
                compare_rows("k8_scales", m_ks, w_ks, 0, 1, row, width, r);
                compare_rows("v8_cache", m_v8, w_v8, 0, 1, row, width, r);
                compare_rows("v8_scales", m_vs, w_vs, 0, 1, row, width, r);
                compare_rows("k_bf16_prefix", m_kp, w_kp, 0, 1, row, width, r);
                compare_rows("v_bf16_prefix", m_vp, w_vp, 0, 1, row, width, r);
            }
            std::printf("  verdict: %s\n\n", r.ok ? "PASS" : "FAIL");
            all_ok = all_ok && r.ok;
        }
    }

    // 2. A uniform past_len and a per-row cursor holding that same value must land the bytes
    // identically. That is the mono-prefill (no cursor) vs multi-decode (cursor) contrast.
    {
        std::printf("2. cursor equivalence  past=299 width=4\n");
        Result r;
        StateBuffers uniform(4), cursor(4);
        StepInputs in(4, 99u);
        StepScratch s1(4), s2(4);
        std::vector<std::int32_t> cur(4, 299);
        uniform.d_past_len.upload(cur);
        cursor.d_past_len.upload(cur);
        run_writers(uniform, s1, in, 299, 1, false, stream);
        run_writers(cursor, s2, in, 299, 1, true, stream);
        check(cudaStreamSynchronize(stream));
        const auto u_pos = uniform.pos_cos.download(), c_pos = cursor.pos_cos.download();
        const auto u_idx = uniform.indexer_k_cache.download();
        const auto c_idx = cursor.indexer_k_cache.download();
        const auto u_blk = uniform.block_keys.download(), c_blk = cursor.block_keys.download();
        const auto u_k8 = uniform.k8_cache.download(), c_k8 = cursor.k8_cache.download();
        const auto u_ks = uniform.k8_scales.download(), c_ks = cursor.k8_scales.download();
        const auto u_kp = uniform.k_bf16_prefix.download();
        const auto c_kp = cursor.k_bf16_prefix.download();
        for (int row = 0; row < 4; ++row) {
            if (row != 0) std::printf("  row %d\n", row);
            compare_rows("pos_cos", u_pos, c_pos, row, 4, row, 4, r);
            compare_rows("indexer_k_cache", u_idx, c_idx, row, 4, row, 4, r);
            compare_rows("block_keys", u_blk, c_blk, row, 4, row, 4, r);
            compare_rows("k8_cache", u_k8, c_k8, row, 4, row, 4, r);
            compare_rows("k8_scales", u_ks, c_ks, row, 4, row, 4, r);
            compare_rows("k_bf16_prefix", u_kp, c_kp, row, 4, row, 4, r);
        }
        std::printf("  verdict: %s\n\n", r.ok ? "PASS" : "FAIL");
        all_ok = all_ok && r.ok;
    }

    // 3. The whole-range pooler (mono prefill) and the per-row incremental pooler (used by
    // both decode routes) must write the same block bytes for the same completed blocks.
    {
        std::printf("3. pooler equivalence  fill [0,304) then pool, width=4\n");
        Result r;
        StateBuffers whole(4), incremental(4);
        StepInputs in(4, 7u);
        StepScratch s1(4), s2(4);
        std::vector<std::int32_t> fill(4, 300), at304(4, 304);
        whole.d_past_len.upload(fill);
        incremental.d_past_len.upload(fill);
        run_writers(whole, s1, in, 300, 4, true, stream);
        run_writers(incremental, s2, in, 300, 4, true, stream);
        whole.d_past_len.upload(at304);
        incremental.d_past_len.upload(at304);
        Device<__nv_bfloat16> dqn(kIdxDim);
        dqn.upload(in.idx_norm);
        homeengine::runtime::launch_qsa_pool_blocks(
            whole.indexer_k_cache.p, dqn.p, whole.pos_cos.p, whole.pos_sin.p, nullptr,
            nullptr, whole.block_keys.p, 4, 304, kMaxSeq, kMaxSeq / kBlock, kIdxDim,
            kRotaryDim, kBlock, 1e-6f, stream, 0);
        homeengine::runtime::launch_qsa_pool_block_m1(
            incremental.indexer_k_cache.p, dqn.p, incremental.pos_cos.p,
            incremental.pos_sin.p, incremental.block_keys.p, incremental.d_past_len.p,
            kMaxSeq, kMaxSeq / kBlock, kIdxDim, kRotaryDim, kBlock, 1e-6f, stream, 4, 4);
        check(cudaStreamSynchronize(stream));
        const auto a = whole.block_keys.download(), b = incremental.block_keys.download();
        for (int row = 0; row < 4; ++row) {
            if (row != 0) std::printf("  row %d\n", row);
            compare_rows("block_keys", a, b, row, 4, row, 4, r);
        }
        std::printf("  verdict: %s\n\n", r.ok ? "PASS" : "FAIL");
        all_ok = all_ok && r.ok;
    }

    // 4. Absolute reseed vs incremental advance must land every row on the same cursor.
    {
        std::printf("4. cursor advance  past=160 seq=1 width=4\n");
        Result r;
        StateBuffers mono(1), wide(4);
        std::vector<std::int32_t> one{160}, four(4, 160);
        mono.d_past_len.upload(one);
        wide.d_past_len.upload(four);
        homeengine::runtime::launch_qsa_set_past_len(mono.d_past_len.p, 161, stream);
        homeengine::runtime::launch_qsa_advance_past_len(wide.d_past_len.p, 1, stream, 4);
        check(cudaStreamSynchronize(stream));
        const auto m = mono.d_past_len.download(), w = wide.d_past_len.download();
        for (int row = 0; row < 4; ++row) {
            if (row != 0) std::printf("  row %d\n", row);
            compare_rows("d_past_len", m, w, 0, 1, row, 4, r);
        }
        std::printf("  verdict: %s\n\n", r.ok ? "PASS" : "FAIL");
        all_ok = all_ok && r.ok;
    }

    // 5. A copied row carries no M-RoPE table of its own. `copy_layer_state_row` moves every
    // cache a row owns and leaves the table behind, because the table is a pure function of the
    // position; the pooler then reads the entry of the block's *first* position, which sits up to
    // `indexer_block_size - 1` behind the cursor of the step that completes the block. So the
    // step that completes a block has to write that position. This drives two states with the
    // same cache bytes: one whose table was written forward from position 0 (what the prefill
    // lane does), one whose table was written by a single decode step (what a batch row that just
    // received the copy does). Their pooled block keys must agree, and they must not agree when
    // that step rewinds nothing -- otherwise this section is not looking at the read it guards.
    {
        const int past = 299;
        const int block = past / kBlock;  // the block this step completes: [296, 300)
        std::printf("5. copied row        past=%d, block %d pooled from a table written by one step\n",
                    past, block);
        Result r;
        StateBuffers source(1), copied(1), unrewound(1);
        StepInputs in(1, 99u);
        StepScratch s1(1), s2(1);
        std::vector<std::int32_t> cursor{static_cast<std::int32_t>(past)};
        source.d_past_len.upload(cursor);
        run_writers(source, s1, in, past, 1, true, stream);
        // The whole prefix's table, the way a state that prefilled its own history has it.
        homeengine::runtime::launch_compute_mrope_cos_sin(
            nullptr, source.pos_cos.p, source.pos_sin.p, 1, past + 1, 0, kMaxSeq, kRotaryDim,
            10000000.0, stream, nullptr);

        for (StateBuffers* target : {&copied, &unrewound}) {
            // The copy moves the caches and nothing else, which is what the engine does.
            check(cudaMemcpy(target->indexer_k_cache.p, source.indexer_k_cache.p,
                             source.indexer_k_cache.n * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice));
            target->d_past_len.upload(cursor);
        }
        Device<__nv_bfloat16> dqn(kIdxDim);
        dqn.upload(in.idx_norm);

        homeengine::runtime::launch_qsa_pool_block_m1(
            source.indexer_k_cache.p, dqn.p, source.pos_cos.p, source.pos_sin.p,
            source.block_keys.p, source.d_past_len.p, kMaxSeq, kMaxSeq / kBlock, kIdxDim,
            kRotaryDim, kBlock, 1e-6f, stream, 1, 1);
        for (StateBuffers* target : {&copied, &unrewound}) {
            const int rewind = target == &copied ? kBlock - 1 : 0;
            homeengine::runtime::launch_compute_mrope_cos_sin(
                nullptr, target->pos_cos.p, target->pos_sin.p, 1, 1, past, kMaxSeq, kRotaryDim,
                10000000.0, stream, target->d_past_len.p, rewind);
            homeengine::runtime::launch_qsa_pool_block_m1(
                target->indexer_k_cache.p, dqn.p, target->pos_cos.p, target->pos_sin.p,
                target->block_keys.p, target->d_past_len.p, kMaxSeq, kMaxSeq / kBlock, kIdxDim,
                kRotaryDim, kBlock, 1e-6f, stream, 1, 1);
        }
        check(cudaStreamSynchronize(stream));

        const auto ref = source.block_keys.download();
        const auto with_rewind = copied.block_keys.download();
        const auto without = unrewound.block_keys.download();
        const std::size_t at = std::size_t(block) * kIdxDim;
        std::size_t same_rotated = 0;
        for (std::size_t i = at; i < at + kIdxDim; ++i) {
            if (ref[i] == with_rewind[i]) ++same_rotated;
        }
        std::size_t blind_rotated = 0;
        for (std::size_t i = at; i < at + kIdxDim; ++i) {
            if (ref[i] != without[i]) ++blind_rotated;
        }
        std::printf("    block %d key: %zu/%d values identical after the copy, %zu/%d differ "
                    "with no rewind\n", block, same_rotated, kIdxDim, blind_rotated, kIdxDim);
        if (same_rotated != std::size_t(kIdxDim)) {
            std::printf("  FAIL: the copy lost the pooler's rotation entry\n");
            r.ok = false;
        }
        if (blind_rotated == 0) {
            std::printf("  FAIL: no-rewind control agrees, so this section proves nothing\n");
            r.ok = false;
        }
        std::printf("  verdict: %s\n\n", r.ok ? "PASS" : "FAIL");
        all_ok = all_ok && r.ok;
    }

    // 6. Route equivalence. A single-sequence state takes the BF16-prefix attention route
    // whenever the query position is below the prefix cap; a multi-row state always reads
    // the INT8 cache. Same state, same selection, two routes: this measures whether the
    // routes are numerically the same, which is the only remaining mono/multi difference
    // once every writer above is byte-identical.
    for (const int past : {160, 299}) {
        std::printf("6. route equivalence  past=%d, prefix vs INT8 at identical state\n", past);
        const int width = 1;
        const int max_selected = kTopkBlocks * kBlock + (kBlock - 1);
        StateBuffers s(1);
        StepInputs in(width, 4321u);
        StepScratch scratch(width);
        std::vector<std::int32_t> cur{static_cast<std::int32_t>(past)};
        s.d_past_len.upload(cur);
        run_writers(s, scratch, in, past, 1, true, stream);

        Device<__nv_bfloat16> dqn(kIdxDim);
        dqn.upload(in.idx_norm);
        Device<std::uint32_t> scores(static_cast<std::size_t>(kMaxSeq / kBlock));
        Device<std::int32_t> selected(static_cast<std::size_t>(max_selected));
        Device<std::int32_t> counts(1);
        Device<std::int32_t> candidates(512);
        homeengine::runtime::launch_qsa_score_select_blocks(
            scratch.idx_q_out.p, s.block_keys.p, nullptr, nullptr, scores.p, selected.p,
            counts.p, width, 1, past, kMaxSeq, kMaxSeq / kBlock, max_selected, kIdxHeads,
            kIdxDim, kBlock, kTopkBlocks, stream, s.d_past_len.p, candidates.p);
        check(cudaStreamSynchronize(stream));
        const auto sel_count = counts.download();
        std::printf("    selected=%d of %d\n", sel_count[0], max_selected);

        Device<__nv_bfloat16> out_int8(static_cast<std::size_t>(kQHeads) * kHeadDim);
        Device<__nv_bfloat16> out_prefix(out_int8.n);
        Device<float> partials(1 * homeengine::runtime::kQsaK8V8DecodePartialFloats);

        homeengine::runtime::launch_qsa_k8v8_attention(
            scratch.q8.p, scratch.q8_scales.p, scratch.gate.p, s.k8_cache.p, s.k8_scales.p,
            s.v8_cache.p, s.v8_scales.p, selected.p, counts.p, nullptr, nullptr, nullptr,
            out_int8.p, width, 1, past, kMaxSeq, max_selected, 0, stream, s.d_past_len.p,
            nullptr, nullptr, nullptr, 0, nullptr, nullptr, partials.p);

        const homeengine::runtime::QsaK8V8PrefixBuffers prefix{
            scratch.q_bf16_prefix.p, scratch.gate_bf16_prefix.p, s.k_bf16_prefix.p,
            s.v_bf16_prefix.p};
        homeengine::runtime::launch_qsa_k8v8_attention_with_prefix(
            prefix, scratch.q8.p, scratch.q8_scales.p, scratch.gate.p, s.k8_cache.p,
            s.k8_scales.p, s.v8_cache.p, s.v8_scales.p, selected.p, counts.p, nullptr,
            nullptr, nullptr, out_prefix.p, width, 1, past, kMaxSeq, max_selected,
            max_selected, kQHeads, kKvHeads, kHeadDim, 0, stream, s.d_past_len.p,
            partials.p);
        check(cudaStreamSynchronize(stream));

        const auto a = out_int8.download(), b = out_prefix.download();
        std::size_t differing = 0;
        double maxabs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double x = __bfloat162float(a[i]);
            const double y = __bfloat162float(b[i]);
            if (a[i] != b[i]) ++differing;
            maxabs = std::max(maxabs, std::fabs(x - y));
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
        std::printf("    attention out  int8 vs prefix: %zu/%zu differ, maxabs=%.6f cos=%.9f\n",
                    differing, a.size(), maxabs, cos);
        // Reported, not gated: the routes are allowed to differ, and their difference is the
        // measurement. A caller that needs mono/multi parity has to know its size.
    }

    check(cudaStreamDestroy(stream));
    std::printf("QSA KV state width invariance: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

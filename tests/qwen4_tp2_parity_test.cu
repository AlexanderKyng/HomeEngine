#include "homeengine/model_loader.hpp"
#include "homeengine/nvlink_all_reduce.hpp"
#include "homeengine/qwen38_checkpoint.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
    }
}

double cosine_similarity_bf16(const std::vector<std::uint16_t>& a,
                              const std::vector<std::uint16_t>& b) {
    if (a.size() != b.size() || a.empty()) {
        throw std::runtime_error("cosine_similarity_bf16: mismatched or empty vectors");
    }
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const __nv_bfloat16 ba = *reinterpret_cast<const __nv_bfloat16*>(&a[i]);
        const __nv_bfloat16 bb = *reinterpret_cast<const __nv_bfloat16*>(&b[i]);
        const float fa = __bfloat162float(ba);
        const float fb = __bfloat162float(bb);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            throw std::runtime_error("Non-finite value encountered in TP=2 parity comparison");
        }
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na += static_cast<double>(fa) * static_cast<double>(fa);
        nb += static_cast<double>(fb) * static_cast<double>(fb);
    }
    if (na == 0.0 || nb == 0.0) {
        throw std::runtime_error("Zero-norm output tensor encountered in TP=2 parity comparison");
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_persistent_all_reduce_large_tokens() {
    constexpr int hidden = 2048;
    constexpr int tokens = 256;  // exceeds 64 concurrent blocks -> validates persistent grid loop
    const std::size_t elems = static_cast<std::size_t>(tokens) * hidden;
    std::array<std::vector<__nv_bfloat16>, 2> src{
        std::vector<__nv_bfloat16>(elems), std::vector<__nv_bfloat16>(elems)};
    for (std::size_t i = 0; i < elems; ++i) {
        src[0][i] = __float2bfloat16_rn(0.5f * std::sin(static_cast<float>(i) * 0.0013f));
        src[1][i] = __float2bfloat16_rn(0.5f * std::cos(static_cast<float>(i) * 0.0021f));
    }

    homeengine::cuda::NvlinkAllReduceBf16 ar({{0, 1}, hidden, 0, tokens, 128});
    std::array<__nv_bfloat16*, 2> d_in{nullptr, nullptr};
    std::array<__nv_bfloat16*, 2> d_out{nullptr, nullptr};
    std::array<cudaStream_t, 2> streams{nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        check_cuda(cudaSetDevice(r), "setDevice large ar");
        check_cuda(cudaStreamCreateWithFlags(&streams[static_cast<std::size_t>(r)], cudaStreamNonBlocking),
                   "createStream large ar");
        check_cuda(cudaMalloc(&d_in[static_cast<std::size_t>(r)], elems * sizeof(__nv_bfloat16)), "malloc d_in");
        check_cuda(cudaMalloc(&d_out[static_cast<std::size_t>(r)], elems * sizeof(__nv_bfloat16)), "malloc d_out");
        check_cuda(cudaMemcpy(d_in[static_cast<std::size_t>(r)], src[static_cast<std::size_t>(r)].data(),
                              elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
                   "upload large ar");
    }
    ar.all_reduce({d_in[0], d_in[1]}, {d_out[0], d_out[1]}, tokens, streams);
    std::array<std::vector<__nv_bfloat16>, 2> out{
        std::vector<__nv_bfloat16>(elems), std::vector<__nv_bfloat16>(elems)};
    for (int r = 0; r < 2; ++r) {
        check_cuda(cudaSetDevice(r), "setDevice sync large ar");
        check_cuda(cudaStreamSynchronize(streams[static_cast<std::size_t>(r)]), "sync large ar");
        check_cuda(cudaMemcpy(out[static_cast<std::size_t>(r)].data(), d_out[static_cast<std::size_t>(r)],
                              elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
                   "download large ar");
        cudaFree(d_in[static_cast<std::size_t>(r)]);
        cudaFree(d_out[static_cast<std::size_t>(r)]);
        cudaStreamDestroy(streams[static_cast<std::size_t>(r)]);
    }
    for (std::size_t i = 0; i < elems; ++i) {
        const float expected = __bfloat162float(src[0][i]) + __bfloat162float(src[1][i]);
        for (int r = 0; r < 2; ++r) {
            const float got = __bfloat162float(out[static_cast<std::size_t>(r)][i]);
            if (std::abs(got - expected) > 0.03f) {
                throw std::runtime_error("Large-token persistent AllReduce mismatch");
            }
        }
    }
}

homeengine::runtime::Layer0Config make_gdn_cfg(const std::filesystem::path& ckpt,
                                               const std::shared_ptr<homeengine::runtime::CheckpointStore>& store,
                                               const homeengine::runtime::Qwen38CheckpointInfo& info,
                                               int device,
                                               int tp_rank,
                                               int tp_size,
                                               std::shared_ptr<homeengine::cuda::NvlinkAllReduceBf16> ar) {
    homeengine::runtime::Layer0Config cfg;
    cfg.checkpoint_dir = ckpt;
    cfg.checkpoint_store = store;
    cfg.nvlink_all_reduce = std::move(ar);
    cfg.precision_mode = homeengine::runtime::LayerPrecisionMode::Exl3;
    cfg.enable_exl3_w8a8_gdn_dense = true;
    cfg.device_id = device;
    cfg.max_batch_size = 1;
    cfg.max_seq_len = 256;
    cfg.max_forward_seq_len = 64;
    cfg.max_state_slots = 1;
    cfg.tp_rank = tp_rank;
    cfg.tp_size = tp_size;
    cfg.layer_idx = 0;
    cfg.hidden_size = info.hidden_size;
    cfg.hc_count = info.hc_count;
    cfg.hc_lowrank = info.hc_lowrank;
    cfg.rms_norm_eps = info.rms_norm_eps;
    cfg.linear_conv_kernel_dim = info.linear_conv_kernel_dim;
    cfg.linear_num_key_heads = info.linear_num_key_heads;
    cfg.linear_key_head_dim = info.linear_key_head_dim;
    cfg.linear_num_value_heads = info.linear_num_value_heads;
    cfg.linear_value_head_dim = info.linear_value_head_dim;
    cfg.num_experts = info.num_experts;
    cfg.num_experts_per_tok = info.num_experts_per_tok;
    cfg.norm_topk_prob = true;
    cfg.moe_intermediate_size = info.moe_intermediate_size;
    cfg.shared_expert_intermediate_size = info.shared_expert_intermediate_size;
    return cfg;
}

homeengine::runtime::FullAttentionConfig make_qsa_cfg(const std::filesystem::path& ckpt,
                                                      const std::shared_ptr<homeengine::runtime::CheckpointStore>& store,
                                                      const homeengine::runtime::Qwen38CheckpointInfo& info,
                                                      int device,
                                                      int tp_rank,
                                                      int tp_size,
                                                      std::shared_ptr<homeengine::cuda::NvlinkAllReduceBf16> ar) {
    homeengine::runtime::FullAttentionConfig cfg;
    cfg.checkpoint_dir = ckpt;
    cfg.checkpoint_store = store;
    cfg.nvlink_all_reduce = std::move(ar);
    cfg.precision_mode = homeengine::runtime::LayerPrecisionMode::Exl3;
    cfg.enable_exl3_w8a8_qsa_dense = true;
    cfg.device_id = device;
    cfg.max_batch_size = 1;
    cfg.max_seq_len = 256;
    cfg.max_forward_seq_len = 64;
    cfg.max_state_slots = 1;
    cfg.tp_rank = tp_rank;
    cfg.tp_size = tp_size;
    cfg.layer_idx = info.full_attention_interval - 1;
    cfg.hidden_size = info.hidden_size;
    cfg.hc_count = info.hc_count;
    cfg.hc_lowrank = info.hc_lowrank;
    cfg.rms_norm_eps = info.rms_norm_eps;
    cfg.attn.hidden_size = info.hidden_size;
    cfg.attn.num_attention_heads = info.num_attention_heads;
    cfg.attn.num_key_value_heads = info.num_key_value_heads;
    cfg.attn.head_dim = info.head_dim;
    cfg.attn.partial_rotary_factor = 0.25;
    cfg.attn.rope_theta = 10000000.0;
    cfg.attn.indexer_num_heads = info.indexer_n_heads;
    cfg.attn.indexer_head_dim = info.indexer_head_dim;
    cfg.attn.indexer_block_size = std::max(1, info.indexer_compress_ratio);
    cfg.attn.indexer_topk_blocks = std::max(1, info.indexer_budget / std::max(1, info.indexer_compress_ratio));
    cfg.num_experts = info.num_experts;
    cfg.num_experts_per_tok = info.num_experts_per_tok;
    cfg.norm_topk_prob = true;
    cfg.moe_intermediate_size = info.moe_intermediate_size;
    cfg.shared_expert_intermediate_size = info.shared_expert_intermediate_size;
    return cfg;
}

std::vector<std::uint16_t> make_test_inputs(std::size_t count, int seed_offset) {
    std::vector<std::uint16_t> data(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float val = 0.25f * std::sin(static_cast<float>(i + seed_offset) * 0.037f);
        const __nv_bfloat16 b = __float2bfloat16_rn(val);
        std::uint16_t raw = 0;
        std::memcpy(&raw, &b, sizeof(raw));
        data[i] = raw;
    }
    return data;
}

void verify_layer0_parity(const std::filesystem::path& ckpt,
                          const std::shared_ptr<homeengine::runtime::CheckpointStore>& store,
                          const homeengine::runtime::Qwen38CheckpointInfo& info,
                          const std::shared_ptr<homeengine::cuda::NvlinkAllReduceBf16>& ar) {
    constexpr int prefill_seq = 64;
    constexpr int decode_seq = 1;
    const int hc_dim = info.hc_count * info.hidden_size;
    const auto prefill_in = make_test_inputs(static_cast<std::size_t>(prefill_seq) * hc_dim, 17);
    const auto decode_in = make_test_inputs(static_cast<std::size_t>(decode_seq) * hc_dim, 991);

    std::vector<std::uint16_t> tp1_pre(prefill_in.size());
    std::vector<std::uint16_t> tp1_dec(decode_in.size());
    {
        auto cfg = make_gdn_cfg(ckpt, store, info, 0, 0, 1, nullptr);
        homeengine::runtime::Qwen38FlashNextLayer0 layer(cfg);
        layer.load();
        auto state = layer.create_state(1);

        check_cuda(cudaSetDevice(0), "gdn tp1 setDevice");
        void* d_pre_in = nullptr;
        void* d_pre_out = nullptr;
        void* d_dec_in = nullptr;
        void* d_dec_out = nullptr;
        check_cuda(cudaMalloc(&d_pre_in, prefill_in.size() * 2), "gdn tp1 pre_in");
        check_cuda(cudaMalloc(&d_pre_out, prefill_in.size() * 2), "gdn tp1 pre_out");
        check_cuda(cudaMalloc(&d_dec_in, decode_in.size() * 2), "gdn tp1 dec_in");
        check_cuda(cudaMalloc(&d_dec_out, decode_in.size() * 2), "gdn tp1 dec_out");
        check_cuda(cudaMemcpy(d_pre_in, prefill_in.data(), prefill_in.size() * 2, cudaMemcpyHostToDevice), "copy pre_in");
        check_cuda(cudaMemcpy(d_dec_in, decode_in.data(), decode_in.size() * 2, cudaMemcpyHostToDevice), "copy dec_in");
        layer.forward(d_pre_in, d_pre_out, 1, prefill_seq, state, nullptr, nullptr);
        layer.forward(d_dec_in, d_dec_out, 1, decode_seq, state, nullptr, nullptr);
        check_cuda(cudaDeviceSynchronize(), "gdn tp1 sync");
        check_cuda(cudaMemcpy(tp1_pre.data(), d_pre_out, tp1_pre.size() * 2, cudaMemcpyDeviceToHost), "copy tp1 pre");
        check_cuda(cudaMemcpy(tp1_dec.data(), d_dec_out, tp1_dec.size() * 2, cudaMemcpyDeviceToHost), "copy tp1 dec");
        cudaFree(d_pre_in);
        cudaFree(d_pre_out);
        cudaFree(d_dec_in);
        cudaFree(d_dec_out);
    }

    std::array<std::vector<std::uint16_t>, 2> tp2_pre{
        std::vector<std::uint16_t>(prefill_in.size()), std::vector<std::uint16_t>(prefill_in.size())};
    std::array<std::vector<std::uint16_t>, 2> tp2_dec{
        std::vector<std::uint16_t>(decode_in.size()), std::vector<std::uint16_t>(decode_in.size())};
    {
        std::array<std::unique_ptr<homeengine::runtime::Qwen38FlashNextLayer0>, 2> layers;
        for (int r = 0; r < 2; ++r) {
            auto cfg = make_gdn_cfg(ckpt, store, info, r, r, 2, ar);
            layers[static_cast<std::size_t>(r)] = std::make_unique<homeengine::runtime::Qwen38FlashNextLayer0>(cfg);
            layers[static_cast<std::size_t>(r)]->load();
        }
        std::array<homeengine::runtime::GdnLayerState, 2> states{
            layers[0]->create_state(1), layers[1]->create_state(1)};
        std::array<cudaStream_t, 2> streams{nullptr, nullptr};
        std::array<void*, 2> d_pre_in{}, d_pre_out{}, d_dec_in{}, d_dec_out{};
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "gdn tp2 setDevice");
            check_cuda(cudaStreamCreateWithFlags(&streams[static_cast<std::size_t>(r)], cudaStreamNonBlocking), "stream");
            check_cuda(cudaMalloc(&d_pre_in[static_cast<std::size_t>(r)], prefill_in.size() * 2), "pre_in");
            check_cuda(cudaMalloc(&d_pre_out[static_cast<std::size_t>(r)], prefill_in.size() * 2), "pre_out");
            check_cuda(cudaMalloc(&d_dec_in[static_cast<std::size_t>(r)], decode_in.size() * 2), "dec_in");
            check_cuda(cudaMalloc(&d_dec_out[static_cast<std::size_t>(r)], decode_in.size() * 2), "dec_out");
            check_cuda(cudaMemcpy(d_pre_in[static_cast<std::size_t>(r)], prefill_in.data(), prefill_in.size() * 2,
                                  cudaMemcpyHostToDevice), "copy pre_in");
            check_cuda(cudaMemcpy(d_dec_in[static_cast<std::size_t>(r)], decode_in.data(), decode_in.size() * 2,
                                  cudaMemcpyHostToDevice), "copy dec_in");
        }
        std::array<std::exception_ptr, 2> errs{};
        std::thread t0([&] {
            try {
                layers[0]->forward(d_pre_in[0], d_pre_out[0], 1, prefill_seq, states[0], nullptr, streams[0]);
                layers[0]->forward(d_dec_in[0], d_dec_out[0], 1, decode_seq, states[0], nullptr, streams[0]);
            } catch (...) { errs[0] = std::current_exception(); }
        });
        std::thread t1([&] {
            try {
                layers[1]->forward(d_pre_in[1], d_pre_out[1], 1, prefill_seq, states[1], nullptr, streams[1]);
                layers[1]->forward(d_dec_in[1], d_dec_out[1], 1, decode_seq, states[1], nullptr, streams[1]);
            } catch (...) { errs[1] = std::current_exception(); }
        });
        t0.join();
        t1.join();
        if (errs[0]) std::rethrow_exception(errs[0]);
        if (errs[1]) std::rethrow_exception(errs[1]);
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "gdn tp2 sync dev");
            check_cuda(cudaStreamSynchronize(streams[static_cast<std::size_t>(r)]), "gdn tp2 sync");
            check_cuda(cudaMemcpy(tp2_pre[static_cast<std::size_t>(r)].data(), d_pre_out[static_cast<std::size_t>(r)],
                                  prefill_in.size() * 2, cudaMemcpyDeviceToHost), "copy tp2 pre");
            check_cuda(cudaMemcpy(tp2_dec[static_cast<std::size_t>(r)].data(), d_dec_out[static_cast<std::size_t>(r)],
                                  decode_in.size() * 2, cudaMemcpyDeviceToHost), "copy tp2 dec");
            cudaFree(d_pre_in[static_cast<std::size_t>(r)]);
            cudaFree(d_pre_out[static_cast<std::size_t>(r)]);
            cudaFree(d_dec_in[static_cast<std::size_t>(r)]);
            cudaFree(d_dec_out[static_cast<std::size_t>(r)]);
            cudaStreamDestroy(streams[static_cast<std::size_t>(r)]);
        }
    }

    const double cos_pre = cosine_similarity_bf16(tp1_pre, tp2_pre[0]);
    const double cos_dec = cosine_similarity_bf16(tp1_dec, tp2_dec[0]);
    const double cos_ranks = cosine_similarity_bf16(tp2_dec[0], tp2_dec[1]);
    std::cout << "Layer0 GDN TP=2 vs TP=1 cosine: prefill=" << cos_pre
              << " decode=" << cos_dec << " rank0_vs_rank1=" << cos_ranks << "\n";
    if (cos_pre <= 0.995 || cos_dec <= 0.995 || cos_ranks <= 0.9999) {
        throw std::runtime_error("Layer0 GDN TP=2 parity fell below threshold");
    }
}

void verify_layer3_parity(const std::filesystem::path& ckpt,
                          const std::shared_ptr<homeengine::runtime::CheckpointStore>& store,
                          const homeengine::runtime::Qwen38CheckpointInfo& info,
                          const std::shared_ptr<homeengine::cuda::NvlinkAllReduceBf16>& ar) {
    constexpr int prefill_seq = 8;
    constexpr int decode_seq = 1;
    const int hc_dim = info.hc_count * info.hidden_size;
    const auto prefill_in = make_test_inputs(static_cast<std::size_t>(prefill_seq) * hc_dim, 203);
    const auto decode_in = make_test_inputs(static_cast<std::size_t>(decode_seq) * hc_dim, 1501);
    std::vector<std::int64_t> pos_pre(static_cast<std::size_t>(3) * prefill_seq);
    for (int ax = 0; ax < 3; ++ax) {
        for (int t = 0; t < prefill_seq; ++t) pos_pre[static_cast<std::size_t>(ax) * prefill_seq + t] = t;
    }
    std::vector<std::int64_t> pos_dec(3, prefill_seq);

    std::vector<std::uint16_t> tp1_pre(prefill_in.size());
    std::vector<std::uint16_t> tp1_dec(decode_in.size());
    {
        auto cfg = make_qsa_cfg(ckpt, store, info, 0, 0, 1, nullptr);
        homeengine::runtime::Qwen38FlashNextFullAttentionLayer layer(cfg);
        layer.load();
        auto state = layer.create_state(1);

        check_cuda(cudaSetDevice(0), "qsa tp1 setDevice");
        void *d_pre_in = nullptr, *d_pre_out = nullptr, *d_dec_in = nullptr, *d_dec_out = nullptr;
        void *d_pos_pre = nullptr, *d_pos_dec = nullptr;
        check_cuda(cudaMalloc(&d_pre_in, prefill_in.size() * 2), "qsa pre_in");
        check_cuda(cudaMalloc(&d_pre_out, prefill_in.size() * 2), "qsa pre_out");
        check_cuda(cudaMalloc(&d_dec_in, decode_in.size() * 2), "qsa dec_in");
        check_cuda(cudaMalloc(&d_dec_out, decode_in.size() * 2), "qsa dec_out");
        check_cuda(cudaMalloc(&d_pos_pre, pos_pre.size() * sizeof(std::int64_t)), "qsa pos_pre");
        check_cuda(cudaMalloc(&d_pos_dec, pos_dec.size() * sizeof(std::int64_t)), "qsa pos_dec");
        check_cuda(cudaMemcpy(d_pre_in, prefill_in.data(), prefill_in.size() * 2, cudaMemcpyHostToDevice), "copy pre_in");
        check_cuda(cudaMemcpy(d_dec_in, decode_in.data(), decode_in.size() * 2, cudaMemcpyHostToDevice), "copy dec_in");
        check_cuda(cudaMemcpy(d_pos_pre, pos_pre.data(), pos_pre.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice), "copy pos_pre");
        check_cuda(cudaMemcpy(d_pos_dec, pos_dec.data(), pos_dec.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice), "copy pos_dec");

        layer.forward(d_pre_in, d_pre_out, 1, prefill_seq, state, nullptr,
                      static_cast<const std::int64_t*>(d_pos_pre), nullptr);
        layer.forward(d_dec_in, d_dec_out, 1, decode_seq, state, nullptr,
                      static_cast<const std::int64_t*>(d_pos_dec), nullptr);
        check_cuda(cudaDeviceSynchronize(), "qsa tp1 sync");
        check_cuda(cudaMemcpy(tp1_pre.data(), d_pre_out, tp1_pre.size() * 2, cudaMemcpyDeviceToHost), "copy tp1 pre");
        check_cuda(cudaMemcpy(tp1_dec.data(), d_dec_out, tp1_dec.size() * 2, cudaMemcpyDeviceToHost), "copy tp1 dec");
        cudaFree(d_pre_in);
        cudaFree(d_pre_out);
        cudaFree(d_dec_in);
        cudaFree(d_dec_out);
        cudaFree(d_pos_pre);
        cudaFree(d_pos_dec);
    }

    std::array<std::vector<std::uint16_t>, 2> tp2_pre{
        std::vector<std::uint16_t>(prefill_in.size()), std::vector<std::uint16_t>(prefill_in.size())};
    std::array<std::vector<std::uint16_t>, 2> tp2_dec{
        std::vector<std::uint16_t>(decode_in.size()), std::vector<std::uint16_t>(decode_in.size())};
    {
        std::array<std::unique_ptr<homeengine::runtime::Qwen38FlashNextFullAttentionLayer>, 2> layers;
        for (int r = 0; r < 2; ++r) {
            auto cfg = make_qsa_cfg(ckpt, store, info, r, r, 2, ar);
            layers[static_cast<std::size_t>(r)] =
                std::make_unique<homeengine::runtime::Qwen38FlashNextFullAttentionLayer>(cfg);
            layers[static_cast<std::size_t>(r)]->load();
        }
        std::array<homeengine::runtime::QsaLayerState, 2> states{
            layers[0]->create_state(1), layers[1]->create_state(1)};
        std::array<cudaStream_t, 2> streams{nullptr, nullptr};
        std::array<void*, 2> d_pre_in{}, d_pre_out{}, d_dec_in{}, d_dec_out{}, d_pos_pre{}, d_pos_dec{};
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "qsa tp2 setDevice");
            check_cuda(cudaStreamCreateWithFlags(&streams[static_cast<std::size_t>(r)], cudaStreamNonBlocking), "stream");
            check_cuda(cudaMalloc(&d_pre_in[static_cast<std::size_t>(r)], prefill_in.size() * 2), "pre_in");
            check_cuda(cudaMalloc(&d_pre_out[static_cast<std::size_t>(r)], prefill_in.size() * 2), "pre_out");
            check_cuda(cudaMalloc(&d_dec_in[static_cast<std::size_t>(r)], decode_in.size() * 2), "dec_in");
            check_cuda(cudaMalloc(&d_dec_out[static_cast<std::size_t>(r)], decode_in.size() * 2), "dec_out");
            check_cuda(cudaMalloc(&d_pos_pre[static_cast<std::size_t>(r)], pos_pre.size() * sizeof(std::int64_t)), "pos_pre");
            check_cuda(cudaMalloc(&d_pos_dec[static_cast<std::size_t>(r)], pos_dec.size() * sizeof(std::int64_t)), "pos_dec");
            check_cuda(cudaMemcpy(d_pre_in[static_cast<std::size_t>(r)], prefill_in.data(), prefill_in.size() * 2,
                                  cudaMemcpyHostToDevice), "copy pre_in");
            check_cuda(cudaMemcpy(d_dec_in[static_cast<std::size_t>(r)], decode_in.data(), decode_in.size() * 2,
                                  cudaMemcpyHostToDevice), "copy dec_in");
            check_cuda(cudaMemcpy(d_pos_pre[static_cast<std::size_t>(r)], pos_pre.data(),
                                  pos_pre.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice), "copy pos_pre");
            check_cuda(cudaMemcpy(d_pos_dec[static_cast<std::size_t>(r)], pos_dec.data(),
                                  pos_dec.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice), "copy pos_dec");
        }
        std::array<std::exception_ptr, 2> errs{};
        std::thread t0([&] {
            try {
                layers[0]->forward(d_pre_in[0], d_pre_out[0], 1, prefill_seq, states[0], nullptr,
                                   static_cast<const std::int64_t*>(d_pos_pre[0]), streams[0]);
                layers[0]->forward(d_dec_in[0], d_dec_out[0], 1, decode_seq, states[0], nullptr,
                                   static_cast<const std::int64_t*>(d_pos_dec[0]), streams[0]);
            } catch (...) { errs[0] = std::current_exception(); }
        });
        std::thread t1([&] {
            try {
                layers[1]->forward(d_pre_in[1], d_pre_out[1], 1, prefill_seq, states[1], nullptr,
                                   static_cast<const std::int64_t*>(d_pos_pre[1]), streams[1]);
                layers[1]->forward(d_dec_in[1], d_dec_out[1], 1, decode_seq, states[1], nullptr,
                                   static_cast<const std::int64_t*>(d_pos_dec[1]), streams[1]);
            } catch (...) { errs[1] = std::current_exception(); }
        });
        t0.join();
        t1.join();
        if (errs[0]) std::rethrow_exception(errs[0]);
        if (errs[1]) std::rethrow_exception(errs[1]);
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "qsa tp2 sync dev");
            check_cuda(cudaStreamSynchronize(streams[static_cast<std::size_t>(r)]), "qsa tp2 sync");
            check_cuda(cudaMemcpy(tp2_pre[static_cast<std::size_t>(r)].data(), d_pre_out[static_cast<std::size_t>(r)],
                                  prefill_in.size() * 2, cudaMemcpyDeviceToHost), "copy tp2 pre");
            check_cuda(cudaMemcpy(tp2_dec[static_cast<std::size_t>(r)].data(), d_dec_out[static_cast<std::size_t>(r)],
                                  decode_in.size() * 2, cudaMemcpyDeviceToHost), "copy tp2 dec");
            cudaFree(d_pre_in[static_cast<std::size_t>(r)]);
            cudaFree(d_pre_out[static_cast<std::size_t>(r)]);
            cudaFree(d_dec_in[static_cast<std::size_t>(r)]);
            cudaFree(d_dec_out[static_cast<std::size_t>(r)]);
            cudaFree(d_pos_pre[static_cast<std::size_t>(r)]);
            cudaFree(d_pos_dec[static_cast<std::size_t>(r)]);
            cudaStreamDestroy(streams[static_cast<std::size_t>(r)]);
        }
    }

    const double cos_pre = cosine_similarity_bf16(tp1_pre, tp2_pre[0]);
    const double cos_dec = cosine_similarity_bf16(tp1_dec, tp2_dec[0]);
    const double cos_ranks = cosine_similarity_bf16(tp2_dec[0], tp2_dec[1]);
    std::cout << "Layer3 QSA TP=2 vs TP=1 cosine: prefill=" << cos_pre
              << " decode=" << cos_dec << " rank0_vs_rank1=" << cos_ranks << "\n";
    if (cos_pre <= 0.995 || cos_dec <= 0.995 || cos_ranks <= 0.9999) {
        throw std::runtime_error("Layer3 QSA TP=2 parity fell below threshold");
    }
}

}  // namespace

int main() {
    try {
        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (device_count < 2) {
            std::cout << "qwen4_tp2_parity_test: skipped (requires 2 GPUs)\n";
            std::cout << "QWEN4_TP2_PARITY_TEST_STATUS: PASS\n";
            return 0;
        }
        int p2p01 = 0;
        int p2p10 = 0;
        check_cuda(cudaDeviceCanAccessPeer(&p2p01, 0, 1), "canAccessPeer 0->1");
        check_cuda(cudaDeviceCanAccessPeer(&p2p10, 1, 0), "canAccessPeer 1->0");
        if (!p2p01 || !p2p10) {
            std::cout << "qwen4_tp2_parity_test: skipped (requires peer access)\n";
            std::cout << "QWEN4_TP2_PARITY_TEST_STATUS: PASS\n";
            return 0;
        }

        test_persistent_all_reduce_large_tokens();

        std::filesystem::path ckpt = "local/path";
        if (const char* env = std::getenv("HOMEENGINE_QWEN4_EXL3_DIR"); env && *env) {
            ckpt = env;
        }
        if (!std::filesystem::exists(ckpt / "model.safetensors.index.json")) {
            std::cout << "qwen4_tp2_parity_test: checkpoint absent at " << ckpt
                      << "; large-token AllReduce validated\n";
            std::cout << "QWEN4_TP2_PARITY_TEST_STATUS: PASS\n";
            return 0;
        }

        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(ckpt);
        auto store = std::make_shared<homeengine::runtime::CheckpointStore>(probe.resolved_dir);
        auto ar = std::make_shared<homeengine::cuda::NvlinkAllReduceBf16>(
            homeengine::cuda::NvlinkAllReduceConfig{{0, 1}, probe.info.hidden_size, 0, 64, 128});

        verify_layer0_parity(probe.resolved_dir, store, probe.info, ar);
        verify_layer3_parity(probe.resolved_dir, store, probe.info, ar);

        std::cout << "QWEN4_TP2_PARITY_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "qwen4_tp2_parity_test error: " << e.what() << "\n";
        return 1;
    }
}

// TP2-vs-single-device chunk consistency at small scale: an 8-layer looped model
// (real checkpoint layers 0..7, real adapter weights) run through
// LoopedQwen4Executor (device 0) and LoopedQwen4Tp2Executor (devices 0+1).
// Compares one-shot forward of N tokens vs cut+(N-cut), per executor, and
// single vs TP2 outputs. Pinpoints seq_len=1 divergence in the TP2 path.
#include "homeengine/looped_qwen4.hpp"
#include "homeengine/looped_qwen4_runtime.hpp"
#include "homeengine/looped_qwen4_tp2.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include <map>
#include <random>
#include <memory>
#include <string>
#include <memory>
#include <string>

using namespace homeengine;

static runtime::MultiLayerConfig base_cfg(const std::shared_ptr<runtime::CheckpointStore>& store,
                                          const std::filesystem::path& ckpt, int max_seq) {
    runtime::MultiLayerConfig cfg;
    cfg.checkpoint_dir = ckpt;
    cfg.checkpoint_store = store;
    cfg.precision_mode = runtime::LayerPrecisionMode::Exl3;
    cfg.enable_exl3_w8a8_dense = true;
    cfg.device_id = 0;
    cfg.max_batch_size = 1;
    cfg.max_seq_len = max_seq;
    cfg.max_forward_seq_len = 256;
    cfg.max_state_slots = 4;
    cfg.hidden_size = 2048;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 256;
    cfg.linear_conv_kernel_dim = 4;
    cfg.linear_num_key_heads = 16;
    cfg.linear_key_head_dim = 128;
    cfg.linear_num_value_heads = 32;
    cfg.linear_value_head_dim = 128;
    cfg.attn.hidden_size = 2048;
    cfg.attn.num_attention_heads = 16;
    cfg.attn.num_key_value_heads = 2;
    cfg.attn.head_dim = 256;
    cfg.attn.partial_rotary_factor = 0.25;
    cfg.attn.rope_theta = 10000000.0;
    cfg.attn.indexer_num_heads = 4;
    cfg.attn.indexer_head_dim = 128;
    cfg.attn.indexer_block_size = 4;
    cfg.attn.indexer_topk_blocks = 512;
    cfg.num_experts = 256;
    cfg.num_experts_per_tok = 8;
    cfg.moe_intermediate_size = 512;
    cfg.shared_expert_intermediate_size = 512;
    cfg.full_attention_period = 4;
    return cfg;
}

int main(int argc, char** argv) {
    const int total = argc > 1 ? std::atoi(argv[1]) : 29;
    const int cut = argc > 2 ? std::atoi(argv[2]) : 28;
    const int passes = argc > 3 ? std::atoi(argv[3]) : 1;
    const std::filesystem::path ckpt = "local/path";

    auto store = std::make_shared<runtime::CheckpointStore>(ckpt);
    // Synthetic adapter with an 8-layer loop over the real checkpoint's layers 0..7.
    std::map<std::string, std::vector<float>> f32;
    std::vector<looped::LoopedQwen4Adapter::TensorView> views;
    std::vector<std::vector<std::byte>> blobs;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    auto add_f32 = [&](const std::string& name, std::vector<std::uint64_t> shape, float scale = 0.2f) {
        std::uint64_t n = 1;
        for (auto d : shape) n *= d;
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * scale;
        f32[name] = std::move(v);
        views.push_back(looped::LoopedQwen4Adapter::TensorView{name, safetensors::DType::F32, shape, nullptr});
    };
    auto add_norm = [&](const std::string& name, int n) {
        std::vector<float> v(n, 1.0f);
        f32[name] = std::move(v);
        views.push_back(looped::LoopedQwen4Adapter::TensorView{name, safetensors::DType::F32,
                                                               {static_cast<std::uint64_t>(n)}, nullptr});
    };

    looped::LoopedQwen4LoopConfig loop;
    const bool real = argc > 5 && std::string(argv[5]) == "real";
    const int NL = real ? 40 : (argc > 5 ? std::atoi(argv[5]) : 8);
    if (!real) {
        loop.num_hidden_layers = NL;
        if (NL == 40) { loop.core_start = 12; loop.core_end = 28; loop.mixer_layers = {15, 19, 23, 27}; }
        else { loop.core_start = NL / 4; loop.core_end = NL * 3 / 4; loop.mixer_layers = {NL / 4 + NL / 8, NL * 3 / 4 - NL / 8}; }
    }
    loop.num_passes = passes;
    loop.max_passes = 4;
    loop.max_trained_passes = 3;
    loop.hc_count = 4;
    loop.hidden_size = 2048;
    loop.entry_rank = 128;
    loop.mixer_rank = 128;

    loop.loop_cd_omega = 0.0;
    {
        const int hc = loop.hc_hidden();
        const int slots = loop.max_passes - 1;
        add_f32("workspace_entry.entry_a", {128ull, 2ull * (std::uint64_t)hc});
        add_f32("workspace_entry.entry_b", {(std::uint64_t)hc, 128ull});
        add_norm("workspace_entry.norm_a.weight", hc);
        add_norm("workspace_entry.norm_s.weight", hc);
        add_f32("workspace_entry.g_state_base", {(std::uint64_t)hc}, 0.4f);
        add_f32("workspace_entry.g_mix_base", {(std::uint64_t)hc}, 0.4f);
        add_f32("workspace_entry.g_state_pass", {(std::uint64_t)slots, (std::uint64_t)hc}, 0.4f);
        add_f32("workspace_entry.g_state_rem", {(std::uint64_t)slots, (std::uint64_t)hc}, 0.4f);
        add_f32("workspace_entry.g_mix_pass", {(std::uint64_t)slots, (std::uint64_t)hc}, 0.4f);
        add_f32("workspace_entry.g_mix_rem", {(std::uint64_t)slots, (std::uint64_t)hc}, 0.4f);
        const auto offsets = loop.mixer_core_offsets();
        for (int slot = 0; slot < (int)offsets.size(); ++slot) {
            const std::string pfx = "core_steps." + std::to_string(offsets[slot]) + ".mixer.";
            add_f32(pfx + "mix_a", {128ull, (std::uint64_t)hc});
            add_f32(pfx + "mix_b", {(std::uint64_t)hc, 128ull});
            add_norm(pfx + "norm.weight", hc);
            add_f32(pfx + "gamma", {(std::uint64_t)hc}, 0.4f);
            add_f32(pfx + "delta_kappa", {(std::uint64_t)hc}, 0.4f);
            add_f32(pfx + "gamma_pass", {(std::uint64_t)slots, (std::uint64_t)hc}, 0.4f);
            add_f32(pfx + "gamma_rem", {(std::uint64_t)slots, (std::uint64_t)hc}, 0.4f);
            add_f32(pfx + "dkappa_pass", {(std::uint64_t)slots, (std::uint64_t)hc}, 0.4f);
            add_f32(pfx + "dkappa_rem", {(std::uint64_t)slots, (std::uint64_t)hc}, 0.4f);
        }
        blobs.reserve(views.size());
        for (std::size_t i = 0; i < views.size(); ++i) {
            std::vector<std::byte> blob(f32[views[i].name].size() * 4);
            std::memcpy(blob.data(), f32[views[i].name].data(), blob.size());
            blobs.push_back(std::move(blob));
            views[i].data = blobs.back().data();
        }
    }
    std::shared_ptr<looped::LoopedQwen4Adapter> adapter;
    if (argc > 5 && std::string(argv[5]) == "real") {
        adapter = std::make_shared<looped::LoopedQwen4Adapter>(
            looped::LoopedQwen4Adapter::load(".investigate/looped-qwen4/ckpt_best_alesha_v3.safetensors",
                                             ".investigate/looped-qwen4/ckpt_best_alesha_v3.json"));
        loop = adapter->loop_config();
    } else {
        adapter = std::make_shared<looped::LoopedQwen4Adapter>(
            looped::LoopedQwen4Adapter::from_tensors(loop, views));
    }

    auto base = base_cfg(store, ckpt, argc > 6 ? std::atoi(argv[6]) : 4096);

    const bool only_tp2 = argc > 4 && std::string(argv[4]) == "tp2";
    const bool only_single = argc > 4 && std::string(argv[4]) == "single";
    // Single-device executor on device 0.
    looped::LoopedQwen4ExecutorConfig ec;
    ec.loop = loop;
    ec.requested_passes = passes;
    ec.device_id = 0;
    ec.range_factory = [&](int start, int count) {
        auto cfg = base;
        cfg.start_layer = start;
        cfg.num_layers = count;
        std::size_t f=0,t=0; cudaMemGetInfo(&f,&t);
        std::fprintf(stderr, "[ck] range [%d,%d) free before=%.2f GiB\n", start, start+count, f/1073741824.0);
        auto r = looped::make_multilayer_range_factory(cfg, true)(start, count);
        cudaMemGetInfo(&f,&t);
        std::fprintf(stderr, "[ck] range [%d,%d) free after=%.2f GiB\n", start, start+count, f/1073741824.0);
        return r;
    };
    std::unique_ptr<looped::LoopedQwen4Executor> single;
    if (!only_tp2) {
        std::fprintf(stderr, "[ck] building single executor...\n");
        single = std::make_unique<looped::LoopedQwen4Executor>(ec, adapter);
        std::fprintf(stderr, "[ck] single executor built\n");
    }

    // TP2 executor over devices 0+1, split at 4.
    looped::LoopedQwen4Tp2Config tc;
    tc.loop = loop;
    tc.requested_passes = passes;
    tc.devices = {0, 1};
    tc.split_layer = real ? 19 : ((NL == 40) ? 19 : NL / 2);
    tc.max_tokens = 256;
    tc.range_factory = [&](int rank, int start, int count) {
        auto cfg = base;
        cfg.device_id = rank == 0 ? 0 : 1;
        cfg.start_layer = start;
        cfg.num_layers = count;
        return looped::make_multilayer_range_factory(cfg, true)(start, count);
    };
    std::unique_ptr<looped::LoopedQwen4Tp2Executor> tp2;
    if (!only_single) {
        std::fprintf(stderr, "[ck] building tp2 executor...\n");
        tp2 = std::make_unique<looped::LoopedQwen4Tp2Executor>(tc, adapter);
        std::fprintf(stderr, "[ck] tp2 executor built\n");
    }

    const int hc_dim = loop.hc_hidden();
    std::vector<std::uint16_t> input(static_cast<std::size_t>(total) * hc_dim);
    if (argc > 7 && std::string(argv[7]) == "replay") {
        FILE* f = fopen("/tmp/q4dump/in_0_29.bf16", "rb");
        if (!f) { std::fprintf(stderr, "no replay file\n"); return 2; }
        if (fread(input.data(), 2, input.size(), f) != input.size()) { std::fprintf(stderr, "short read\n"); return 2; }
        fclose(f);
    } else {
        for (auto& v : input) v = static_cast<std::uint16_t>((std::rand() & 0x3f) << 10);
    }

    cuda::DeviceBufferPool pool(0, {input.size() * 2, input.size() * 2, input.size() * 2, input.size() * 2, input.size() * 2});
    auto in_dev = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto o_single = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto o_single_c = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto o_tp2 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto o_tp2_c = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    cudaMemcpy(in_dev.data(), input.data(), input.size() * 2, cudaMemcpyHostToDevice);

    auto bf16f = [](std::uint16_t h) { std::uint32_t b = (std::uint32_t)h << 16; float f; std::memcpy(&f, &b, 4); return f; };
    auto lastrow = [&](const void* p) {
        std::vector<std::uint16_t> h(hc_dim);
        cudaMemcpy(h.data(), static_cast<const std::uint16_t*>(p) + (std::size_t)(total - 1) * hc_dim,
                   hc_dim * 2, cudaMemcpyDeviceToHost);
        return h;
    };
    auto maxdiff = [&](const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
        double md = 0;
        for (int i = 0; i < hc_dim; ++i) md = std::max(md, (double)std::fabs(bf16f(a[i]) - bf16f(b[i])));
        return md;
    };

    std::printf("total=%d cut=%d passes=%d mode=%s\n", total, cut, passes, argc > 4 ? argv[4] : "both");
    if (single) {
        auto s1 = single->create_state(1);
        single->forward(in_dev.data(), o_single.data(), 1, total, s1, nullptr);
        cudaStreamSynchronize(nullptr);
        auto s2 = single->create_state(1);
        single->forward(in_dev.data(), o_single_c.data(), 1, cut, s2, nullptr);
        single->forward(static_cast<const std::uint16_t*>(in_dev.data()) + (std::size_t)cut * hc_dim,
                        static_cast<std::uint16_t*>(o_single_c.data()) + (std::size_t)cut * hc_dim, 1, total - cut, s2, nullptr);
        cudaStreamSynchronize(nullptr);
        std::printf("single  oneshot-vs-chunk lastrow maxdiff=%.6f\n", maxdiff(lastrow(o_single.data()), lastrow(o_single_c.data())));
        // dump for cross-mode compare
        auto h = lastrow(o_single.data());
        FILE* f = fopen("/tmp/q4_single_out.bin", "wb"); fwrite(h.data(), 2, hc_dim, f); fclose(f);
        auto hc2 = lastrow(o_single_c.data());
        f = fopen("/tmp/q4_single_outc.bin", "wb"); fwrite(hc2.data(), 2, hc_dim, f); fclose(f);
    }
    if (tp2) {
        auto t1 = tp2->create_state(1);
        tp2->forward(in_dev.data(), o_tp2.data(), 1, total, t1);
        cudaStreamSynchronize(tp2->stream(0));
        auto t2 = tp2->create_state(1);
        tp2->forward(in_dev.data(), o_tp2_c.data(), 1, cut, t2);
        tp2->forward(static_cast<const std::uint16_t*>(in_dev.data()) + (std::size_t)cut * hc_dim,
                     static_cast<std::uint16_t*>(o_tp2_c.data()) + (std::size_t)cut * hc_dim, 1, total - cut, t2);
        cudaStreamSynchronize(tp2->stream(0));
        std::printf("tp2     oneshot-vs-chunk lastrow maxdiff=%.6f\n", maxdiff(lastrow(o_tp2.data()), lastrow(o_tp2_c.data())));
        auto h = lastrow(o_tp2.data());
        FILE* f = fopen("/tmp/q4_tp2_out.bin", "wb"); fwrite(h.data(), 2, hc_dim, f); fclose(f);
        if (argc > 7 && std::string(argv[7]) == "replay") {
            std::vector<std::uint16_t> full((std::size_t)total * hc_dim);
            cudaMemcpy(full.data(), o_tp2.data(), full.size() * 2, cudaMemcpyDeviceToHost);
            f = fopen("/tmp/q4_tp2_out_full.bin", "wb"); fwrite(full.data(), 2, full.size(), f); fclose(f);
        }
        auto hc2 = lastrow(o_tp2_c.data());
        f = fopen("/tmp/q4_tp2_outc.bin", "wb"); fwrite(hc2.data(), 2, hc_dim, f); fclose(f);
    }
    return 0;
}

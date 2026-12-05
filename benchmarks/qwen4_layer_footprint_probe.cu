// Probe: per-layer pool footprint of Qwen38FlashNextMultiLayer (Exl3) with Qwen4 dims.
#include "homeengine/looped_qwen4_runtime.hpp"
#include "homeengine/qwen38_checkpoint.hpp"
#include "homeengine/model_loader.hpp"

#include <cstdio>
#include <filesystem>
#include <memory>
#include <algorithm>

using namespace homeengine;

int main(int argc, char** argv) {
    std::filesystem::path ckpt = "local/path";
    if (argc > 1) ckpt = argv[1];
    int start = 0, count = 1, max_seq = 8192, max_fwd = 2048, slots = 5;
    if (argc > 2) start = std::atoi(argv[2]);
    if (argc > 3) count = std::atoi(argv[3]);
    if (argc > 4) max_seq = std::atoi(argv[4]);
    if (argc > 5) max_fwd = std::atoi(argv[5]);
    if (argc > 6) slots = std::atoi(argv[6]);

    auto store = std::make_shared<runtime::CheckpointStore>(ckpt);
    runtime::MultiLayerConfig cfg;
    cfg.checkpoint_dir = ckpt;
    cfg.checkpoint_store = store;
    cfg.precision_mode = runtime::LayerPrecisionMode::Exl3;
    cfg.enable_exl3_w8a8_dense = true;
    cfg.start_layer = start;
    cfg.num_layers = count;
    cfg.device_id = 0;
    cfg.max_batch_size = 1;
    cfg.max_seq_len = max_seq;
    cfg.max_forward_seq_len = max_fwd;
    cfg.max_state_slots = slots;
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

    auto fp = runtime::estimate_qwen38_flash_next_text_layer_footprints(cfg);
    {
        runtime::MultiLayerConfig c1 = cfg; c1.num_layers = 1;
        runtime::Qwen38FlashNextMultiLayer ml(c1);
        auto rep = ml.memory_report();
        std::fprintf(stderr, "  report: weight_pool=%.2f GiB scratch_pool=%.2f GiB state_pool=%.2f GiB inter=%.2f GiB\n",
                     rep.weight_pool_reserved_bytes/1073741824.0, rep.scratch_pool_reserved_bytes/1073741824.0,
                     rep.state_pool_reserved_bytes/1073741824.0, rep.inter_layer_pool_reserved_bytes/1073741824.0);
        for (auto& l : rep.per_layer)
            std::fprintf(stderr, "  per-layer: w=%.3f s=%.3f st=%.3f cpu_exl3=%.3f gpu_routed=%.3f (GiB)\n",
                         l.weight_pool_reserved_bytes/1073741824.0, l.scratch_pool_reserved_bytes/1073741824.0,
                         l.state_pool_reserved_bytes/1073741824.0, l.cpu_exl3_compressed_bytes/1073741824.0,
                         l.gpu_routed_expert_bytes/1073741824.0);
    }
    for (int i = 0; i < count; ++i) {
        std::size_t w = 0, c = 0;
        for (auto b : fp.weight_pool_capacities[static_cast<std::size_t>(i)]) w += b;
        std::fprintf(stderr, "layer %d kind=%s weight=%.2f GiB context_caps...\n", start + i,
                     fp.weight_pool_capacities[static_cast<std::size_t>(i)].empty() ? "?" : "",
                     w / 1073741824.0);
        std::fprintf(stderr, "  context_bytes=%.2f GiB weight_bytes=%.2f GiB\n",
                     fp.context_bytes[static_cast<std::size_t>(i)] / 1073741824.0,
                     fp.weight_bytes[static_cast<std::size_t>(i)] / 1073741824.0);
        auto caps = fp.weight_pool_capacities[static_cast<std::size_t>(i)];
        std::sort(caps.begin(), caps.end(), std::greater<>());
        std::fprintf(stderr, "  top weight caps (MiB):");
        for (int k = 0; k < 6 && k < (int)caps.size(); ++k) std::fprintf(stderr, " %.0f", caps[k]/1048576.0);
        std::fprintf(stderr, "\n");
    }
    return 0;
}

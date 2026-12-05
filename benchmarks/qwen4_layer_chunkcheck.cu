// Layer-level chunk-consistency check: for a single Qwen38FlashNextMultiLayer
// (Qwen4 dims, EXL3), compare one-shot forward of N tokens vs 28+1 chunked forward
// and report max abs diff of the layer output. Isolates GDN vs QSA decode divergence.
#include "homeengine/looped_qwen4_runtime.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>

using namespace homeengine;

int main(int argc, char** argv) {
    const int layer = argc > 1 ? std::atoi(argv[1]) : 0;   // start layer
    const int count = argc > 2 ? std::atoi(argv[2]) : 1;   // layers in range
    const int total = argc > 3 ? std::atoi(argv[3]) : 29;
    const int cut = argc > 4 ? std::atoi(argv[4]) : 28;
    const std::filesystem::path ckpt = "local/path";

    auto store = std::make_shared<runtime::CheckpointStore>(ckpt);
    runtime::MultiLayerConfig cfg;
    cfg.checkpoint_dir = ckpt;
    cfg.checkpoint_store = store;
    cfg.precision_mode = runtime::LayerPrecisionMode::Exl3;
    cfg.enable_exl3_w8a8_dense = true;
    cfg.start_layer = layer;
    cfg.num_layers = count;
    cfg.device_id = 0;
    cfg.max_batch_size = 1;
    cfg.max_seq_len = 4096;
    cfg.max_forward_seq_len = 256;
    cfg.max_state_slots = 2;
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

    auto range = looped::make_multilayer_range_factory(cfg, /*resident=*/true)(layer, count);
    const int hc_dim = cfg.hc_count * cfg.hidden_size;
    const int st1 = range->create_state(1);
    const int st2 = range->create_state(1);

    std::vector<std::uint16_t> input(static_cast<std::size_t>(total) * hc_dim);
    if (argc > 5 && std::string(argv[5]) == "replay") {
        FILE* f = fopen("/tmp/q4dump/in_0_29.bf16", "rb");
        if (!f || fread(input.data(), 2, input.size(), f) != input.size()) { std::fprintf(stderr, "replay read failed\n"); return 2; }
        fclose(f);
    } else {
        for (auto& v : input) v = static_cast<std::uint16_t>((std::rand() & 0x3f) << 10);  // small bf16
    }

    cuda::DeviceBufferPool pool(0, {input.size() * 2, input.size() * 2, input.size() * 2});
    auto in_dev = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto out1 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto out2 = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    cudaMemcpy(in_dev.data(), input.data(), input.size() * 2, cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    // one-shot
    range->forward(st1, in_dev.data(), out1.data(), 1, total, stream);
    // chunked cut + (total-cut)
    range->forward(st2, in_dev.data(), out2.data(), 1, cut, stream);
    range->forward(st2, static_cast<const std::uint16_t*>(in_dev.data()) + (std::size_t)cut * hc_dim,
                   static_cast<std::uint16_t*>(out2.data()) + (std::size_t)cut * hc_dim,
                   1, total - cut, stream);
    cudaStreamSynchronize(stream);

    std::vector<std::uint16_t> h1(input.size()), h2(input.size());
    // compare only the LAST position output (decode-relevant)
    cudaMemcpy(h1.data(), static_cast<const std::uint16_t*>(out1.data()) + (std::size_t)(total - 1) * hc_dim,
               hc_dim * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h2.data(), static_cast<const std::uint16_t*>(out2.data()) + (std::size_t)(total - 1) * hc_dim,
               hc_dim * 2, cudaMemcpyDeviceToHost);
    double maxdiff = 0.0;
    auto bf16 = [](std::uint16_t h) { std::uint32_t b = (std::uint32_t)h << 16; float f; std::memcpy(&f, &b, 4); return f; };
    for (int i = 0; i < hc_dim; ++i)
        maxdiff = std::max(maxdiff, (double)std::fabs(bf16(h1[i]) - bf16(h2[i])));
    std::printf("range=[%d,%d) total=%d cut=%d last_pos_maxdiff=%.6f\n", layer, layer + count, total, cut, maxdiff);
    return maxdiff > 0.01 ? 1 : 0;
}

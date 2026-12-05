// Per-stage chunk-consistency for one GDN layer (Qwen4 dims): one-shot N tokens
// vs cut+(N-cut), capturing attn_hc_input / gdn_output / post_attn_streams /
// mlp_hc_input / router_logits / topk / moe_output / final output at the last position.
#include "homeengine/qwen38_flash_next_layer.hpp"
#include "homeengine/model_loader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace homeengine;

int main(int argc, char** argv) {
    const int layer = argc > 1 ? std::atoi(argv[1]) : 29;
    const int total = argc > 2 ? std::atoi(argv[2]) : 29;
    const int cut = argc > 3 ? std::atoi(argv[3]) : 28;
    const bool replay = argc > 4 && std::string(argv[4]) == "replay";
    const std::filesystem::path ckpt = "local/path";

    auto store = std::make_shared<runtime::CheckpointStore>(ckpt);
    runtime::Layer0Config cfg;
    cfg.checkpoint_dir = ckpt;
    cfg.checkpoint_store = store;
    cfg.precision_mode = runtime::LayerPrecisionMode::Exl3;
    cfg.enable_exl3_w8a8_gdn_dense = true;
    cfg.device_id = 0;
    cfg.max_batch_size = 1;
    cfg.max_seq_len = 4096;
    cfg.max_forward_seq_len = 256;
    cfg.max_state_slots = 2;
    cfg.layer_idx = layer;
    cfg.hidden_size = 2048;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 256;
    cfg.rms_norm_eps = 1e-6f;
    cfg.linear_conv_kernel_dim = 4;
    cfg.linear_num_key_heads = 16;
    cfg.linear_key_head_dim = 128;
    cfg.linear_num_value_heads = 32;
    cfg.linear_value_head_dim = 128;
    cfg.num_experts = 256;
    cfg.num_experts_per_tok = 8;
    cfg.norm_topk_prob = true;
    cfg.moe_intermediate_size = 512;
    cfg.shared_expert_intermediate_size = 512;

    runtime::Qwen38FlashNextLayer0 ml(cfg);
    ml.load();
    const int H = cfg.hidden_size;
    const int hc_dim = cfg.hc_count * H;

    std::vector<std::uint16_t> input((std::size_t)total * hc_dim);
    if (replay) {
        FILE* f = fopen("/tmp/q4dump/in_0_29.bf16", "rb");
        if (!f || fread(input.data(), 2, input.size(), f) != input.size()) return 2;
        fclose(f);
    } else {
        for (auto& v : input) v = (std::uint16_t)((std::rand() & 0xff) << 8);
    }

    std::vector<std::size_t> caps{input.size() * 2, input.size() * 2, input.size() * 2};
    caps.push_back((std::size_t)total * H * 2);            // attn_hc_input
    caps.push_back((std::size_t)total * H * 2);            // gdn_output
    caps.push_back((std::size_t)total * hc_dim * 2);       // post_attn_streams
    caps.push_back((std::size_t)total * hc_dim * 2);       // mlp_hc_input
    caps.push_back((std::size_t)total * cfg.num_experts * 4);       // router logits
    caps.push_back((std::size_t)total * cfg.num_experts_per_tok * 4);  // topk ids
    caps.push_back((std::size_t)total * cfg.num_experts_per_tok * 4);  // topk w
    caps.push_back((std::size_t)total * H * 2);            // moe_output
    caps.push_back((std::size_t)total * H * 2);            // extra A captures
    caps.push_back((std::size_t)total * hc_dim * 2);
    caps.push_back((std::size_t)total * hc_dim * 2);
    caps.push_back((std::size_t)total * cfg.num_experts * 4);
    caps.push_back((std::size_t)total * cfg.num_experts_per_tok * 4);
    caps.push_back((std::size_t)total * cfg.num_experts_per_tok * 4);
    caps.push_back((std::size_t)total * H * 2);
    caps.push_back((std::size_t)total * H * 2);
    caps.push_back((std::size_t)total * H * 2);
    cuda::DeviceBufferPool pool(0, caps);
    auto in_dev = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto outA = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto outB = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto capA_hc_in = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, H});
    auto capA_gdn = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, H});
    auto capA_post = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto capA_mlp = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto capA_router = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {(std::int64_t)total, cfg.num_experts});
    auto capA_topk = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {(std::int64_t)total, cfg.num_experts_per_tok});
    auto capA_topkw = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {(std::int64_t)total, cfg.num_experts_per_tok});
    auto capA_moe = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, H});
    auto capB_hc_in = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, H});
    auto capB_gdn = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, H});
    auto capB_post = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto capB_mlp = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, hc_dim});
    auto capB_router = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {(std::int64_t)total, cfg.num_experts});
    auto capB_topk = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {(std::int64_t)total, cfg.num_experts_per_tok});
    auto capB_topkw = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {(std::int64_t)total, cfg.num_experts_per_tok});
    auto capB_moe = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {(std::int64_t)total, H});
    cudaMemcpy(in_dev.data(), input.data(), input.size() * 2, cudaMemcpyHostToDevice);

    runtime::Qwen38FlashNextLayer0Captures capA{capA_hc_in.data(), capA_gdn.data(), capA_post.data(),
                                                capA_mlp.data(), capA_router.data(), capA_topk.data(),
                                                capA_topkw.data(), capA_moe.data()};
    runtime::Qwen38FlashNextLayer0Captures capB{capB_hc_in.data(), capB_gdn.data(), capB_post.data(),
                                                capB_mlp.data(), capB_router.data(), capB_topk.data(),
                                                capB_topkw.data(), capB_moe.data()};

    auto stA = ml.create_state(1);
    auto stB = ml.create_state(1);
    ml.forward(in_dev.data(), outA.data(), 1, total, stA, nullptr, nullptr, &capA);
    cudaStreamSynchronize(nullptr);
    ml.forward(in_dev.data(), outB.data(), 1, cut, stB, nullptr, nullptr, &capB);
    ml.forward((const std::uint16_t*)in_dev.data() + (std::size_t)cut * hc_dim,
               (std::uint16_t*)outB.data() + (std::size_t)cut * hc_dim, 1, total - cut, stB, nullptr, nullptr, &capB);
    cudaStreamSynchronize(nullptr);

    auto last = [&](const cuda::DeviceTensor& t, std::size_t row, std::size_t row_elems, bool is_i32) {
        std::vector<std::byte> buf(row_elems * (is_i32 ? 4 : 2));
        std::size_t off = row * row_elems;
        cudaMemcpy(buf.data(), (const std::byte*)t.data() + off * (is_i32 ? 4 : 2), buf.size(), cudaMemcpyDeviceToHost);
        return buf;
    };
    auto cmp = [&](const char* name, const cuda::DeviceTensor& a, const cuda::DeviceTensor& b,
                   std::size_t row_elems, bool is_i32, bool b_at_zero = false) {
        auto ha = last(a, total - 1, row_elems, is_i32);
        auto hb = last(b, b_at_zero ? (std::size_t)(total - cut - 1) : (std::size_t)(total - 1), row_elems, is_i32);
        double md = 0;
        for (std::size_t i = 0; i < row_elems; ++i) {
            float fa, fb;
            if (is_i32) {
                std::int32_t xa, xb;
                std::memcpy(&xa, ha.data() + i * 4, 4); std::memcpy(&xb, hb.data() + i * 4, 4);
                md = std::max(md, (double)std::abs(xa - xb));
            } else {
                std::uint16_t xa, xb;
                std::memcpy(&xa, ha.data() + i * 2, 2); std::memcpy(&xb, hb.data() + i * 2, 2);
                std::uint32_t ba = (std::uint32_t)xa << 16, bb = (std::uint32_t)xb << 16;
                std::memcpy(&fa, &ba, 4); std::memcpy(&fb, &bb, 4);
                md = std::max(md, (double)std::fabs(fa - fb));
            }
        }
        std::printf("  stage %-18s maxdiff=%.6f\n", name, md);
    };
    std::printf("layer=%d total=%d cut=%d replay=%d\n", layer, total, cut, (int)replay);
    cmp("attn_hc_input", capA_hc_in, capB_hc_in, H, false, true);
    cmp("gdn_output", capA_gdn, capB_gdn, H, false, true);
    cmp("post_attn_streams", capA_post, capB_post, hc_dim, false, true);
    cmp("mlp_hc_input", capA_mlp, capB_mlp, hc_dim, false, true);
    cmp("router_logits", capA_router, capB_router, cfg.num_experts, true, true);
    cmp("topk_ids", capA_topk, capB_topk, cfg.num_experts_per_tok, true, true);
    cmp("moe_output", capA_moe, capB_moe, H, false, true);
    cmp("final_output", outA, outB, hc_dim, false);
    return 0;
}

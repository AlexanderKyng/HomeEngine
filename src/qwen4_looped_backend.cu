#include "homeengine/qwen4_looped_backend.hpp"

#include "homeengine/chat_worker.hpp"
#include "homeengine/json.hpp"
#include "homeengine/looped_qwen4.hpp"
#include "homeengine/looped_qwen4_runtime.hpp"
#include "homeengine/looped_qwen4_tp2.hpp"
#include "homeengine/model_loader.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/qwen38_checkpoint.hpp"
#include "homeengine/qwen38_flash_next_model.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace homeengine::server {

namespace {

using namespace homeengine;
using looped::ILoopRange;
using looped::LoopedQwen4Adapter;
using looped::LoopedQwen4Tp2Config;
using looped::LoopedQwen4Tp2Executor;
using runtime::CheckpointStore;
using runtime::MultiLayerConfig;

void cuda_check(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("qwen4_looped_backend CUDA error at ") + op + ": " +
                                 cudaGetErrorString(status));
}

std::string b64_encode(std::string_view in) {
    static const char k[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (std::size_t i = 0; i < in.size(); i += 3) {
        const unsigned a = static_cast<unsigned char>(in[i]);
        const unsigned b = i + 1 < in.size() ? static_cast<unsigned char>(in[i + 1]) : 0;
        const unsigned c = i + 2 < in.size() ? static_cast<unsigned char>(in[i + 2]) : 0;
        out.push_back(k[a >> 2]);
        out.push_back(k[((a & 3) << 4) | (b >> 4)]);
        out.push_back(i + 1 < in.size() ? k[((b & 15) << 2) | (c >> 6)] : '=');
        out.push_back(i + 2 < in.size() ? k[c & 63] : '=');
    }
    return out;
}

int b64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

std::string b64_decode(std::string_view in) {
    std::string out;
    int acc = 0, bits = 0;
    for (char c : in) {
        const int v = b64_value(c);
        if (v < 0) break;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

__global__ void embedding_lookup_bf16_kernel(const __nv_bfloat16* __restrict__ embedding,
                                             const std::int32_t* __restrict__ token_ids,
                                             __nv_bfloat16* __restrict__ out,
                                             int seq_len,
                                             int hidden) {
    const int row = blockIdx.y;
    if (row >= seq_len) return;
    const std::int32_t id = token_ids[row];
    const __nv_bfloat16* src = embedding + static_cast<std::size_t>(id) * hidden;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(row) * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += blockDim.x * gridDim.x)
        dst[i] = src[i];
}

std::vector<std::int32_t> read_eos_ids(const std::filesystem::path& dir) {
    std::vector<std::int32_t> eos{248046, 248044};
    std::ifstream in(dir / "generation_config.json");
    if (in) {
        try {
            const auto v = json::Value::parse(std::string(std::istreambuf_iterator<char>(in),
                                                          std::istreambuf_iterator<char>()));
            const json::Value* e = v.find("eos_token_id");
            if (e && e->is_number()) eos = {static_cast<std::int32_t>(e->as_integer())};
            else if (e && e->is_array()) {
                eos.clear();
                for (const auto& x : e->as_array())
                    if (x.is_number()) eos.push_back(static_cast<std::int32_t>(x.as_integer()));
            }
        } catch (...) {}
    }
    return eos;
}


// ---------------------------------------------------------------------------
// EXL3 token-embedding decode (ngram ring codec, exllamav3 modules/quant/
// exl3_lib/ngram_codec.py): each vocab row is `groups` back-to-back 256-wide
// rings; ring = [f16 scale word, 16*K-bit trellis bitstream]; a position's
// state stacks the low K bits of the K preceding symbols (tail-biting);
// group = signs[g] * hadamard256(mul1_codebook[state] * scale).
// ---------------------------------------------------------------------------

float mul1_codebook_value(std::uint16_t state) {
    const std::uint32_t prod = (static_cast<std::uint32_t>(state) * 0x83DCD12Du) & 0xFFFFFFFFu;
    const std::uint32_t bsum = (prod & 255u) + ((prod >> 8) & 255u) + ((prod >> 16) & 255u) + ((prod >> 24) & 255u);
    const float h = static_cast<float>(1024u + bsum);
    std::uint16_t ki_bits = 0x1eee, kb_bits = 0xc931;
    float k_inv, k_bias;
    std::memcpy(&k_inv, &ki_bits, 2);
    std::memcpy(&k_bias, &kb_bits, 2);
    // f16 bit patterns reinterpreted as float
    auto f16_to_f32 = [](std::uint16_t h) -> float {
        const std::uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
        std::uint32_t bits;
        if (exp == 0) bits = sign << 31;  // subnormals ~0 for our constants
        else bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    (void)k_inv; (void)k_bias;
    return h * f16_to_f32(0x1eee) + f16_to_f32(0xc931);
}

// Decode one embedding row (groups*256 wide) into BF16 out (hidden wide).
void dequant_embed_row(const std::int16_t* row_words, int words, const float* signs_g, int groups,
                       int K, __nv_bfloat16* out, int hidden) {
    const int words_per_group = 1 + 16 * K;  // dim=256 ring
    float val[256];
    for (int g = 0; g < groups && g * 256 < hidden; ++g) {
        const std::int16_t* ring = row_words + static_cast<std::size_t>(g) * words_per_group;
        const std::uint16_t scale_bits = static_cast<std::uint16_t>(ring[0]);
        float scale;
        {
            const std::uint32_t sign = (scale_bits >> 15) & 1, exp = (scale_bits >> 10) & 0x1f,
                                frac = scale_bits & 0x3ff;
            std::uint32_t bits;
            if (exp == 0)
                bits = (sign << 31) | (frac << 13);  // subnormal path (rare for scales)
            else
                bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
            std::memcpy(&scale, &bits, 4);
        }
        const int stream_words = words_per_group - 1;  // 16*K/16 = K*16 bits... = dim*K/16
        std::uint16_t sym[256];
        for (int i = 0; i < 256; ++i) {
            const int bit = i * K;
            const std::uint32_t w0 = static_cast<std::uint16_t>(ring[1 + (bit >> 4)]);
            const std::uint32_t w1 = static_cast<std::uint16_t>(ring[1 + (((bit >> 4) + 1) % stream_words)]);
            const std::uint32_t window = w0 | (w1 << 16);
            sym[i] = static_cast<std::uint16_t>((window >> (bit & 15)) & ((1u << K) - 1u));
        }
        std::uint16_t state[256];
        for (int i = 0; i < 256; ++i) {
            std::uint32_t st = 0;
            for (int j = 0; j < (15 + K) / K; ++j) {
                const int src = (i - j + 256) % 256;  // roll(symbols, j): state gets symbol of pos i-j
                st |= static_cast<std::uint32_t>(sym[src]) << (j * K);
            }
            state[i] = static_cast<std::uint16_t>(st & 0xFFFFu);
        }
        for (int i = 0; i < 256; ++i) val[i] = mul1_codebook_value(state[i]) * scale;
        // Walsh-Hadamard butterfly (normalized), matching hadamard_rotate
        for (int h = 1; h < 256; h *= 2) {
            for (int base = 0; base < 256; base += 2 * h) {
                for (int i = 0; i < h; ++i) {
                    const float a = val[base + i], b = val[base + h + i];
                    val[base + i] = a + b;
                    val[base + h + i] = a - b;
                }
            }
        }
        const float norm = 1.0f / 16.0f;  // 256 ** -0.5
        for (int i = 0; i < 256 && g * 256 + i < hidden; ++i)
            out[g * 256 + i] = __float2bfloat16(val[i] * norm * signs_g[static_cast<std::size_t>(g) * 256 + i]);
    }
}

// Dequant the full EXL3 embedding table to BF16 [vocab, hidden] on the host.
std::vector<std::uint16_t> dequant_exl3_embedding(const CheckpointStore& store, int vocab, int hidden,
                                                  int* groups_out, int* k_out) {
    const auto trellis = store.load_cpu("model.language_model.embed_tokens.trellis");
    const auto signs = store.load_cpu("model.language_model.embed_tokens.signs");
    const auto& tinfo = store.info("model.language_model.embed_tokens.trellis");
    const auto& sinfo = store.info("model.language_model.embed_tokens.signs");
    if (tinfo.dtype != safetensors::DType::I16 || tinfo.shape.size() != 2 ||
        tinfo.shape[0] != static_cast<std::uint64_t>(vocab))
        throw std::runtime_error("bad EXL3 embedding trellis");
    const int groups = static_cast<int>(sinfo.shape[0]);
    const int words = static_cast<int>(tinfo.shape[1]);
    if (words % groups != 0 || ((words / groups - 1) % 16) != 0)
        throw std::runtime_error("bad EXL3 embedding ring geometry");
    const int K = (words / groups - 1) / 16;
    *groups_out = groups;
    *k_out = K;
    // signs as float [groups, 256]
    std::vector<float> signs_f(static_cast<std::size_t>(groups) * 256);
    for (std::size_t i = 0; i < signs_f.size(); ++i) {
        const std::uint16_t h = reinterpret_cast<const std::uint16_t*>(signs.data())[i];
        const std::uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
        std::uint32_t bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
        if (exp == 0) bits = (sign << 31) | (frac << 13);
        std::memcpy(&signs_f[i], &bits, 4);
    }
    const auto* rows = reinterpret_cast<const std::int16_t*>(trellis.data());
    std::vector<std::uint16_t> out(static_cast<std::size_t>(vocab) * hidden);
    const int words_per_row = words;
    #pragma omp parallel for schedule(dynamic, 256)
    for (int r = 0; r < vocab; ++r) {
        dequant_embed_row(rows + static_cast<std::size_t>(r) * words_per_row, words_per_row,
                          signs_f.data(), groups, K,
                          reinterpret_cast<__nv_bfloat16*>(out.data()) + static_cast<std::size_t>(r) * hidden,
                          hidden);
    }
    return out;
}

class Qwen4LoopedBackend : public IServingBackend {
public:
    explicit Qwen4LoopedBackend(Qwen4LoopedBackendConfig cfg)
        : cfg_(std::move(cfg)),
          worker_(std::filesystem::path(HOMEENGINE_SOURCE_DIR), cfg_.tokenizer_dir) {
        // ---- checkpoint validation ----
        auto probe = runtime::probe_qwen38_checkpoint(cfg_.checkpoint_dir);
        if (probe.info.family != runtime::Qwen38ModelFamily::Qwen4_35B_A3B)
            throw std::runtime_error("qwen4_looped_backend: checkpoint is not Qwen4-35B-A3B (qwen4_moe): " +
                                     cfg_.checkpoint_dir.string());
        if (probe.info.weight_format != runtime::Qwen38WeightFormat::Exl3)
            throw std::runtime_error(
                "qwen4_looped_backend: EXL3 W6A8 checkpoint required (LIN-59); this checkpoint is not EXL3: " +
                cfg_.checkpoint_dir.string() + " (BF16 weights ~70GB do not fit 2x24GB)");
        const auto& info = probe.info;
        vocab_ = info.vocab_size;
        probe_hc_lowrank_ = info.hc_lowrank;
        eos_ = read_eos_ids(probe.resolved_dir);

        // ---- adapter ----
        adapter_ = std::make_shared<LoopedQwen4Adapter>(
            LoopedQwen4Adapter::load(cfg_.adapter_path, cfg_.adapter_json));
        const auto& loop = adapter_->loop_config();
        if (loop.hidden_size != info.hidden_size || loop.hc_count != info.hc_count)
            throw std::runtime_error("qwen4_looped_backend: adapter/checkpoint HC geometry mismatch");

        // ---- model-level weights on device 0 ----
        const int hidden = info.hidden_size;
        const int hc = info.hc_count;
        const int hc_dim = hidden * hc;
        const int hc_lowrank = info.hc_lowrank;
        const int max_m = cfg_.prefill_chunk;
        store_ = std::make_shared<CheckpointStore>(probe.resolved_dir);
        cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice");
        const std::size_t mib = 1024ull * 1024ull;
        std::vector<std::size_t> caps{
            static_cast<std::size_t>(vocab_) * hidden * 2,                 // embedding
            static_cast<std::size_t>(hc_dim) * 2,                           // hc_norm
            static_cast<std::size_t>(hc_lowrank) * hc_dim * 2,              // final down
            static_cast<std::size_t>(hc_dim) * hc_lowrank * 2,              // final up
            static_cast<std::size_t>(max_m) * sizeof(std::int32_t),         // token ids
            static_cast<std::size_t>(max_m) * hidden * 2,                   // embed out
            static_cast<std::size_t>(max_m) * hc_dim * 2,                   // hyper in
            static_cast<std::size_t>(max_m) * hc_dim * 2,                   // hyper out
            static_cast<std::size_t>(max_m) * hc_dim * 2,                   // final normed
            static_cast<std::size_t>(max_m) * hc_dim * 2,                   // ple_proj_in (f16)
            static_cast<std::size_t>(max_m) * hc_lowrank * 2,               // final down out (f16)
            static_cast<std::size_t>(max_m) * hc_lowrank * 2,               // final down act (bf16)
            static_cast<std::size_t>(max_m) * hc_dim * 2,                   // final up out (f16->bf16)
            static_cast<std::size_t>(max_m) * hidden * 2,                   // collapsed
            static_cast<std::size_t>(max_m) * vocab_ * 2,                   // logits bf16
            static_cast<std::size_t>(max_m) * hidden * 2,                   // head hadamard
            static_cast<std::size_t>(max_m) * hidden,                       // head act i8
            static_cast<std::size_t>(max_m) * sizeof(float),                // head act scales
            static_cast<std::size_t>(max_m) * vocab_ * sizeof(std::int32_t),  // head accum
            64ull * mib,                                                    // w8a8 workspace
            static_cast<std::size_t>(vocab_) * hidden,                      // lm_head prepared i8
            static_cast<std::size_t>(vocab_) * sizeof(float),               // lm_head scales
            static_cast<std::size_t>(hidden) * 2,                           // lm_head suh
            static_cast<std::size_t>(vocab_) * 2,                           // lm_head svh
        };
        pool_.emplace(cfg_.devices[0], caps);
        auto& pool = *pool_;

        const std::string lm = "model.language_model.";
        auto load_bf16 = [&](const std::string& key, std::initializer_list<std::uint64_t> shape) {
            store_->validate_tensor(key, safetensors::DType::BF16, shape);
            return store_->load_device(key, pool);
        };
        if (store_->contains(lm + "embed_tokens.weight")) {
            embedding_ = load_bf16(lm + "embed_tokens.weight", {static_cast<std::uint64_t>(vocab_),
                                                                 static_cast<std::uint64_t>(hidden)});
        } else {
            // EXL3 ring-codec embedding: dequant the full table to BF16 on the host once.
            int groups = 0, k = 0;
            auto bf16 = dequant_exl3_embedding(*store_, vocab_, hidden, &groups, &k);
            embedding_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16,
                                                     {static_cast<std::int64_t>(vocab_), hidden});
            cuda_check(cudaMemcpy(embedding_.data(), bf16.data(), bf16.size() * 2, cudaMemcpyHostToDevice),
                       "upload dequantized embedding");
        }
        store_->validate_tensor(lm + "hyper_connection_mixer.hc_norm.weight", safetensors::DType::F16,
                                {static_cast<std::uint64_t>(hc_dim)});
        final_norm_ = store_->load_device(lm + "hyper_connection_mixer.hc_norm.weight", pool);
        store_->validate_tensor(lm + "hyper_connection_mixer.input_mix_weight_down.weight", safetensors::DType::F16,
                                {static_cast<std::uint64_t>(hc_lowrank), static_cast<std::uint64_t>(hc_dim)});
        store_->validate_tensor(lm + "hyper_connection_mixer.input_mix_weight_up.weight", safetensors::DType::F16,
                                {static_cast<std::uint64_t>(hc_dim), static_cast<std::uint64_t>(hc_lowrank)});
        final_down_ = store_->load_device(lm + "hyper_connection_mixer.input_mix_weight_down.weight", pool);
        final_up_ = store_->load_device(lm + "hyper_connection_mixer.input_mix_weight_up.weight", pool);
        lm_head_ = runtime::load_exl3_projection(*store_, "lm_head", hidden, vocab_, pool);

        token_ids_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {max_m});
        embed_out_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hidden});
        hyper_in_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hc_dim});
        hyper_out_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hc_dim});
        final_normed_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hc_dim});
        proj_in_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {max_m, hc_dim});
        down_out_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {max_m, hc_lowrank});
        down_act_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hc_lowrank});
        up_out_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hc_dim});
        collapsed_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hidden});
        logits_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, vocab_});
        head_had_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hidden});
        head_act_i8_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {max_m, hidden});
        head_scales_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {max_m});
        head_accum_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {max_m, vocab_});
        head_ws_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::U8, {64ull * mib});
        gemm_ = std::make_unique<cuda::CublasBf16Gemm>(cfg_.devices[0], 32ull * mib);
        head_gemm_ = std::make_unique<cuda::W8A8Gemm>(head_ws_.lease());

        // ---- layer ranges + looped TP2 executor ----
        MultiLayerConfig base;
        base.checkpoint_dir = probe.resolved_dir;
        base.checkpoint_store = store_;
        base.precision_mode = runtime::LayerPrecisionMode::Exl3;
        base.enable_exl3_w8a8_dense = true;
        base.gpu_memory_limit_bytes = cfg_.gpu_memory_limit_mib * mib;
        base.max_batch_size = 1;
        base.max_seq_len = std::max(cfg_.max_context, max_m);
        base.max_forward_seq_len = max_m;
        // Each session owns (max_passes+1) pass-state slots in every per-layer
        // state pool; the pools must hold that times the number of concurrent
        // sessions, otherwise acquire() fails with "no free preallocated CUDA
        // buffer" once sessions overlap.
        base.max_state_slots = (loop.max_passes + 1) * std::max(1, cfg_.max_sessions);
        base.hidden_size = info.hidden_size;
        base.hc_count = info.hc_count;
        base.hc_lowrank = info.hc_lowrank;
        base.rms_norm_eps = info.rms_norm_eps;
        base.linear_conv_kernel_dim = info.linear_conv_kernel_dim;
        base.linear_num_key_heads = info.linear_num_key_heads;
        base.linear_key_head_dim = info.linear_key_head_dim;
        base.linear_num_value_heads = info.linear_num_value_heads;
        base.linear_value_head_dim = info.linear_value_head_dim;
        base.attn.hidden_size = info.hidden_size;
        base.attn.num_attention_heads = info.num_attention_heads;
        base.attn.num_key_value_heads = info.num_key_value_heads;
        base.attn.head_dim = info.head_dim;
        base.attn.partial_rotary_factor = 0.25;
        base.attn.rope_theta = 10000000.0;
        base.attn.indexer_num_heads = info.indexer_n_heads;
        base.attn.indexer_head_dim = info.indexer_head_dim;
        base.attn.indexer_block_size = std::max(1, info.indexer_compress_ratio);
        base.attn.indexer_topk_blocks = std::max(1, info.indexer_budget / std::max(1, info.indexer_compress_ratio));
        base.num_experts = info.num_experts;
        base.num_experts_per_tok = info.num_experts_per_tok;
        base.moe_intermediate_size = info.moe_intermediate_size;
        base.shared_expert_intermediate_size = info.shared_expert_intermediate_size;
        base.full_attention_period = info.full_attention_interval;

        // All ranges are resident: each layer owns a private weight pool
        // (~0.81 GiB EXL3 each, ~32 GiB total across both GPUs) and is loaded
        // once at startup, so loop passes and decode steps pay no weight-load
        // cost. This fits 2x24 GiB only with the reduced prefill chunk and
        // context cap below (per-layer scratch scales with prefill_chunk,
        // QSA state with max_seq_len).
        LoopedQwen4Tp2Config tcfg;
        tcfg.loop = loop;
        tcfg.requested_passes = cfg_.loop_passes;
        tcfg.devices = cfg_.devices;
        tcfg.split_layer = cfg_.split_layer;
        tcfg.max_tokens = max_m;
        tcfg.range_factory = [&, base](int rank, int start, int count) {
            MultiLayerConfig rc = base;
            rc.device_id = cfg_.devices[static_cast<std::size_t>(rank)];
            rc.start_layer = start;
            rc.num_layers = count;
            return looped::make_multilayer_range_factory(rc, /*resident=*/true)(start, count);
        };
        executor_ = std::make_unique<LoopedQwen4Tp2Executor>(tcfg, adapter_);
        passes_ = executor_->effective_passes();
        if (cfg_.enable_ple)
            throw std::runtime_error(
                "qwen4_looped_backend: PLE/Engram hook not yet active (LIN-59 INT8 PLE table pending); "
                "restart with --no-ple (default). Both benchmark arms use the same setting.");
    }

    [[nodiscard]] std::string model_id() const override { return cfg_.model_id; }
    [[nodiscard]] std::string backend_name() const override {
        return "qwen4-moe-loop37-tp2-nvlink-T" + std::to_string(passes_);
    }
    [[nodiscard]] int vocab_size() const override { return vocab_; }
    [[nodiscard]] std::vector<std::int32_t> eos_token_ids() const override { return eos_; }
    [[nodiscard]] int context_window() const override { return cfg_.max_context; }

    [[nodiscard]] std::vector<std::int32_t> apply_chat_template(const json::Value& messages,
                                                                const json::Value* tools,
                                                                bool add_generation_prompt,
                                                                bool enable_thinking,
                                                                const std::string& reasoning_effort) override {
        json::Value req = json::Value::object({
            {"messages", messages},
            {"add_generation_prompt", json::Value::boolean(add_generation_prompt)},
            {"enable_thinking", json::Value::boolean(enable_thinking)},
        });
        if (tools) req.as_object()["tools"] = *tools;
        if (!reasoning_effort.empty()) req.as_object()["reasoning_effort"] = json::Value::string(reasoning_effort);
        const std::string resp = worker_.request("C\t" + b64_encode(req.dump()));
        if (resp.rfind("C\t", 0) != 0) throw std::runtime_error("qwen4 chat worker: bad C response");
        return ChatWorker::parse_ids(resp.substr(2));
    }

    [[nodiscard]] std::string decode(const std::vector<std::int32_t>& ids, bool skip_special) override {
        std::string line = skip_special ? "D\t" : "R\t";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i) line.push_back(',');
            line += std::to_string(ids[i]);
        }
        const std::string resp = worker_.request(line);
        if (resp.size() < 2 || resp[1] != '\t') throw std::runtime_error("qwen4 chat worker: bad decode response");
        return b64_decode(std::string_view(resp).substr(2));
    }

    struct Qwen4Session : Session {
        LoopedQwen4Tp2Executor::State state;
    };

    [[nodiscard]] std::unique_ptr<Session> create_session() override {
        auto s = std::make_unique<Qwen4Session>();
        s->state = executor_->create_state(1);
        return s;
    }
    void destroy_session(Session& s) override { executor_->destroy_state(static_cast<Qwen4Session&>(s).state); }

    std::vector<float> forward_last_logits(Session& session, const std::vector<std::int32_t>& tokens) override {
        auto& qs = static_cast<Qwen4Session&>(session);
        const int hidden = adapter_->loop_config().hidden_size;
        const int hc_dim = adapter_->loop_config().hc_hidden();
        const int hc = adapter_->loop_config().hc_count;
        const int hc_lowrank = probe_hc_lowrank_;
        const int chunk = cfg_.prefill_chunk;
        cudaStream_t stream = executor_->stream(0);
        cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice");

        std::vector<float> last_logits;
        for (std::size_t off = 0; off < tokens.size(); off += static_cast<std::size_t>(chunk)) {
            const int m = static_cast<int>(std::min<std::size_t>(chunk, tokens.size() - off));
            cuda_check(cudaMemcpyAsync(token_ids_.data(), tokens.data() + off, m * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream), "h2d tokens");
            embedding_lookup_bf16_kernel<<<dim3(32, m), 256, 0, stream>>>(
                embedding_.data_as<const __nv_bfloat16>(), token_ids_.data_as<const std::int32_t>(),
                embed_out_.data_as<__nv_bfloat16>(), m, hidden);
            cuda::repeat_streams_bf16(embed_out_.data(), hyper_in_.data(), m, hc, hidden, stream);
            executor_->forward(hyper_in_.data(), hyper_out_.data(), 1, m, qs.state);

            // Final HC readout on rank 0 (coda output gathered to devices[0]).
            const __nv_bfloat16* streams = static_cast<const __nv_bfloat16*>(hyper_out_.data()) +
                                           static_cast<std::size_t>(m - 1) * hc_dim;
            cuda::grouped_rms_norm_zero_centered_f16w_bf16(streams, final_norm_.data(), final_normed_.data(),
                                                            1, hc_dim, hidden, 1e-6f, stream);
            cuda::bf16_to_f16(final_normed_.data(), proj_in_.data(), hc_dim, stream);
            gemm_->linear_f16(proj_in_.data(), final_down_.data(), down_out_.data(), 1, hc_lowrank, hc_dim, stream);
            cuda::f16_to_bf16(down_out_.data(), down_act_.data(), hc_lowrank, stream);
            cuda::scale_silu_bf16(down_act_.data(), down_act_.data(), hc_lowrank, 1.0f / hc, stream);
            cuda::bf16_to_f16(down_act_.data(), proj_in_.data(), hc_lowrank, stream);
            gemm_->linear_f16(proj_in_.data(), final_up_.data(), up_out_.data(), 1, hc_dim, hc_lowrank, stream);
            cuda::hc_mix_streams_bf16(up_out_.data(), final_normed_.data(), collapsed_.data(), 1, hc, hidden, stream);
            cuda::exl3_w8a8_input_transform_bf16(collapsed_.data(), lm_head_.suh.data(), head_had_.data(), 1, hidden,
                                                 stream);
            cuda::w8a8_linear_prepared(*head_gemm_, head_had_.lease(), head_act_i8_.lease(), head_scales_.lease(),
                                       lm_head_.w8a8_prepared_i8.lease(), lm_head_.w8a8_scale_f32.lease(),
                                       head_accum_.lease(), logits_.lease(), 1, vocab_, hidden, stream);
            cuda::exl3_w8a8_output_transform_bf16(logits_.data(), lm_head_.svh.data(), logits_.data(), 1, vocab_,
                                                  stream);
            last_logits.assign(static_cast<std::size_t>(vocab_), 0.0f);
            {
                std::vector<std::uint16_t> raw(static_cast<std::size_t>(vocab_));
                cuda_check(cudaMemcpyAsync(raw.data(), logits_.data(), raw.size() * 2, cudaMemcpyDeviceToHost, stream),
                           "d2h logits");
                cuda_check(cudaStreamSynchronize(stream), "sync logits");
                for (std::size_t i = 0; i < raw.size(); ++i) {
                    std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) << 16;
                    float f;
                    std::memcpy(&f, &bits, 4);
                    last_logits[i] = f;
                }
            }
        }
        return last_logits;
    }

private:
    Qwen4LoopedBackendConfig cfg_;
    ChatWorker worker_;
    std::shared_ptr<LoopedQwen4Adapter> adapter_;
    std::shared_ptr<CheckpointStore> store_;
    std::optional<cuda::DeviceBufferPool> pool_;
    std::unique_ptr<LoopedQwen4Tp2Executor> executor_;
    int vocab_ = 248320;
    int probe_hc_lowrank_ = 256;
    int passes_ = 1;
    std::vector<std::int32_t> eos_;
    cuda::DeviceTensor embedding_, final_norm_, final_down_, final_up_;
    cuda::LoadedExl3Projection lm_head_{};
    cuda::DeviceTensor token_ids_, embed_out_, hyper_in_, hyper_out_, final_normed_, proj_in_, down_out_,
        down_act_, up_out_, collapsed_, logits_, head_had_, head_act_i8_, head_scales_, head_accum_, head_ws_;
    std::unique_ptr<cuda::CublasBf16Gemm> gemm_;
    std::unique_ptr<cuda::W8A8Gemm> head_gemm_;
};

}  // namespace

std::unique_ptr<IServingBackend> create_qwen4_looped_backend(Qwen4LoopedBackendConfig config) {
    return std::make_unique<Qwen4LoopedBackend>(std::move(config));
}

}  // namespace homeengine::server

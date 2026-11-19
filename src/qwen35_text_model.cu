#include "homeengine/qwen35_text_model.hpp"

#include "homeengine/exl3_kernel.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/paged_kv_cache.hpp"
#include "homeengine/sage_attention_sm86.hpp"
#include "homeengine/qwen35_hybrid_ops.hpp"
#include "homeengine/w4a16_expert.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace homeengine::runtime {
namespace {

constexpr std::size_t kGemmWorkspaceBytes = 8ull * 1024 * 1024;
constexpr int kGdnConvDim = 10240;
constexpr int kGdnKeyDim = 2048;
constexpr int kGdnValueDim = 6144;
constexpr int kGdnHeads = 48;
constexpr int kGdnHeadDim = 128;
constexpr int kRotaryDim = 64;
constexpr int kDenseAttentionMaxSplits = 64;

std::string text_key(const std::string& suffix) {
    return "model.language_model." + suffix;
}

std::string layer_key(int layer, const std::string& suffix) {
    return "model.language_model.layers." + std::to_string(layer) + "." + suffix;
}

void validate_shape(const CheckpointStore& store,
                    const std::string& key,
                    std::initializer_list<std::uint64_t> shape) {
    const auto& info = store.info(key);
    if (!std::equal(info.shape.begin(), info.shape.end(), shape.begin(), shape.end())) {
        throw std::runtime_error("checkpoint tensor shape mismatch for " + key);
    }
}

void validate_dtype_shape(const CheckpointStore& store,
                          const std::string& key,
                          safetensors::DType dtype,
                          std::initializer_list<std::uint64_t> shape) {
    store.validate_tensor(key, dtype, shape);
}

struct Exl3Projection {
    cuda::DeviceTensor trellis;
    cuda::DeviceTensor suh;
    cuda::DeviceTensor svh;
    cuda::Exl3GpuPtrs ptrs;
};

Exl3Projection load_exl3(const CheckpointStore& store,
                          const std::string& base,
                          int k,
                          int n,
                          cuda::DeviceBufferPool& pool) {
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % 128) != 0) {
        throw std::runtime_error("EXL3 projection dimensions must be positive multiples of 128: " + base);
    }

    const std::string mul_key = base + ".mul1";
    store.validate_tensor(mul_key, safetensors::DType::I32, {});
    const auto mul_bytes = store.load_cpu(mul_key);
    if (mul_bytes.size() != sizeof(std::uint32_t)) {
        throw std::runtime_error("invalid EXL3 mul1 tensor size for " + base);
    }
    std::uint32_t mul = 0;
    std::memcpy(&mul, mul_bytes.data(), sizeof(mul));
    if (mul != cuda::kExl3Mul1Constant) {
        throw std::runtime_error("unsupported EXL3 codebook for " + base);
    }

    const std::string trellis_key = base + ".trellis";
    const auto& trellis_info = store.info(trellis_key);
    if (trellis_info.dtype != safetensors::DType::I16 || trellis_info.shape.size() != 3 ||
        trellis_info.shape[0] != static_cast<std::uint64_t>(k / 16) ||
        trellis_info.shape[1] != static_cast<std::uint64_t>(n / 16)) {
        throw std::runtime_error("invalid EXL3 trellis geometry for " + base);
    }

    const std::string suh_key = base + ".suh";
    const std::string svh_key = base + ".svh";
    validate_dtype_shape(store, suh_key, safetensors::DType::F16,
                         {static_cast<std::uint64_t>(k)});
    validate_dtype_shape(store, svh_key, safetensors::DType::F16,
                         {static_cast<std::uint64_t>(n)});

    Exl3Projection result;
    result.trellis = store.load_device(trellis_key, pool);
    result.suh = store.load_device(suh_key, pool);
    result.svh = store.load_device(svh_key, pool);
    result.ptrs = {result.trellis.data_as<const std::uint16_t>(), result.suh.data(),
                   result.svh.data(), k, n,
                   cuda::exl3_k2_from_tile_width(static_cast<int>(trellis_info.shape[2]))};
    return result;
}

void validate_exl3_metadata(const CheckpointStore& store,
                            const std::string& base,
                            int k,
                            int n) {
    if ((k % 128) != 0 || (n % 128) != 0) {
        throw std::runtime_error("unaligned tensor must remain unquantized: " + base);
    }
    const std::string mul_key = base + ".mul1";
    store.validate_tensor(mul_key, safetensors::DType::I32, {});
    const auto mul_bytes = store.load_cpu(mul_key);
    if (mul_bytes.size() != sizeof(std::uint32_t)) {
        throw std::runtime_error("invalid EXL3 mul1 tensor size for " + base);
    }
    std::uint32_t mul = 0;
    std::memcpy(&mul, mul_bytes.data(), sizeof(mul));
    if (mul != cuda::kExl3Mul1Constant) {
        throw std::runtime_error("unsupported EXL3 codebook for " + base);
    }
    const auto& t = store.info(base + ".trellis");
    if (t.dtype != safetensors::DType::I16 || t.shape.size() != 3 ||
        t.shape[0] != static_cast<std::uint64_t>(k / 16) ||
        t.shape[1] != static_cast<std::uint64_t>(n / 16)) {
        throw std::runtime_error("invalid EXL3 trellis shape for " + base);
    }
    validate_dtype_shape(store, base + ".suh", safetensors::DType::F16,
                         {static_cast<std::uint64_t>(k)});
    validate_dtype_shape(store, base + ".svh", safetensors::DType::F16,
                         {static_cast<std::uint64_t>(n)});
    (void)cuda::exl3_k2_from_tile_width(static_cast<int>(t.shape[2]));
}

void append_projection_sizes(const CheckpointStore& store,
                             const std::string& base,
                             std::vector<std::size_t>& sizes) {
    for (const char* suffix : {".trellis", ".suh", ".svh"}) {
        sizes.push_back(static_cast<std::size_t>(store.info(base + suffix).byte_size));
    }
}

void append_layer_sizes(const CheckpointStore& store,
                        const Qwen35DenseTextConfig& cfg,
                        int layer,
                        std::vector<std::size_t>& sizes) {
    const auto add_raw = [&](const std::string& key) {
        sizes.push_back(static_cast<std::size_t>(store.info(key).byte_size));
    };
    if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
        for (const char* p : {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                              "linear_attn.out_proj"}) {
            append_projection_sizes(store, layer_key(layer, p), sizes);
        }
        add_raw(layer_key(layer, "linear_attn.in_proj_a.weight"));
        add_raw(layer_key(layer, "linear_attn.in_proj_b.weight"));
        add_raw(layer_key(layer, "linear_attn.conv1d.weight"));
        add_raw(layer_key(layer, "linear_attn.A_log"));
        add_raw(layer_key(layer, "linear_attn.dt_bias"));
        add_raw(layer_key(layer, "linear_attn.norm.weight"));
    } else {
        for (const char* p : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                              "self_attn.o_proj"}) {
            append_projection_sizes(store, layer_key(layer, p), sizes);
        }
        add_raw(layer_key(layer, "self_attn.q_norm.weight"));
        add_raw(layer_key(layer, "self_attn.k_norm.weight"));
    }
    for (const char* p : {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
        append_projection_sizes(store, layer_key(layer, p), sizes);
    }
    add_raw(layer_key(layer, "input_layernorm.weight"));
    add_raw(layer_key(layer, "post_attention_layernorm.weight"));
}

std::vector<std::size_t> layer_pool_capacities(const CheckpointStore& store,
                                               const Qwen35DenseTextConfig& cfg) {
    std::vector<std::vector<std::size_t>> layer_sizes;
    layer_sizes.reserve(static_cast<std::size_t>(cfg.num_hidden_layers));
    std::size_t max_count = 0;
    for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
        layer_sizes.emplace_back();
        append_layer_sizes(store, cfg, layer, layer_sizes.back());
        auto& sizes = layer_sizes.back();
        std::sort(sizes.begin(), sizes.end(), std::greater<>());
        max_count = std::max(max_count, sizes.size());
    }

    std::vector<std::size_t> capacities(max_count, 0);
    for (const auto& sizes : layer_sizes) {
        for (std::size_t i = 0; i < sizes.size(); ++i) {
            capacities[i] = std::max(capacities[i], sizes[i]);
        }
    }
    return capacities;
}

__global__ void embedding_lookup_bf16(const __nv_bfloat16* weight,
                                      const std::int32_t* ids,
                                      __nv_bfloat16* output,
                                      int tokens,
                                      int hidden_size,
                                      int vocab_size) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = tokens * hidden_size;
    if (index >= total) return;
    const int row = index / hidden_size;
    const int col = index - row * hidden_size;
    const int token = ids[row];
    if (token >= 0 && token < vocab_size) {
        output[index] = weight[static_cast<std::size_t>(token) * hidden_size + col];
    } else {
        output[index] = __float2bfloat16(0.0f);
    }
}

struct LayerWeights {
    Exl3Projection qkv;
    Exl3Projection z;
    Exl3Projection gdn_out;
    Exl3Projection q;
    Exl3Projection k;
    Exl3Projection v;
    Exl3Projection attn_out;
    Exl3Projection mlp_gate;
    Exl3Projection mlp_up;
    Exl3Projection mlp_down;
    cuda::DeviceTensor in_proj_a;
    cuda::DeviceTensor in_proj_b;
    cuda::DeviceTensor conv1d;
    cuda::DeviceTensor a_log;
    cuda::DeviceTensor dt_bias;
    cuda::DeviceTensor gdn_norm;
    cuda::DeviceTensor input_norm;
    cuda::DeviceTensor post_norm;
    cuda::DeviceTensor q_norm;
    cuda::DeviceTensor k_norm;
};

cuda::DeviceTensor load_bf16(const CheckpointStore& store,
                             const std::string& key,
                             std::initializer_list<std::uint64_t> shape,
                             cuda::DeviceBufferPool& pool) {
    store.validate_tensor(key, safetensors::DType::BF16, shape);
    return store.load_device(key, pool);
}

cuda::DeviceTensor load_ab(const CheckpointStore& store,
                           const std::string& key,
                           std::initializer_list<std::uint64_t> shape,
                           cuda::DeviceBufferPool& pool) {
    const auto& info = store.info(key);
    if (info.dtype == safetensors::DType::F16) {
        store.validate_tensor(key, safetensors::DType::F16, shape);
    } else if (info.dtype == safetensors::DType::BF16) {
        store.validate_tensor(key, safetensors::DType::BF16, shape);
    } else {
        throw std::runtime_error("GDN in_proj_a/b must be F16 or BF16: " + key);
    }
    return store.load_device(key, pool);
}

LayerWeights load_layer(const CheckpointStore& store,
                        const Qwen35DenseTextConfig& cfg,
                        int layer,
                        cuda::DeviceBufferPool& pool) {
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    LayerWeights w;
    if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
        w.qkv = load_exl3(store, layer_key(layer, "linear_attn.in_proj_qkv"), H, kGdnConvDim, pool);
        w.z = load_exl3(store, layer_key(layer, "linear_attn.in_proj_z"), H, kGdnValueDim, pool);
        w.gdn_out = load_exl3(store, layer_key(layer, "linear_attn.out_proj"), kGdnValueDim, H, pool);
        w.in_proj_a = load_ab(store, layer_key(layer, "linear_attn.in_proj_a.weight"),
                              {kGdnHeads, static_cast<std::uint64_t>(H)}, pool);
        w.in_proj_b = load_ab(store, layer_key(layer, "linear_attn.in_proj_b.weight"),
                              {kGdnHeads, static_cast<std::uint64_t>(H)}, pool);
        w.conv1d = load_bf16(store, layer_key(layer, "linear_attn.conv1d.weight"),
                             {kGdnConvDim, 1, static_cast<std::uint64_t>(cfg.linear_conv_kernel_dim)}, pool);
        w.a_log = load_bf16(store, layer_key(layer, "linear_attn.A_log"), {kGdnHeads}, pool);
        w.dt_bias = load_bf16(store, layer_key(layer, "linear_attn.dt_bias"), {kGdnHeads}, pool);
        w.gdn_norm = load_bf16(store, layer_key(layer, "linear_attn.norm.weight"), {kGdnHeadDim}, pool);
    } else {
        w.q = load_exl3(store, layer_key(layer, "self_attn.q_proj"), H,
                        cfg.num_attention_heads * 2 * cfg.head_dim, pool);
        w.k = load_exl3(store, layer_key(layer, "self_attn.k_proj"), H,
                        cfg.num_key_value_heads * cfg.head_dim, pool);
        w.v = load_exl3(store, layer_key(layer, "self_attn.v_proj"), H,
                        cfg.num_key_value_heads * cfg.head_dim, pool);
        w.attn_out = load_exl3(store, layer_key(layer, "self_attn.o_proj"),
                               cfg.num_attention_heads * cfg.head_dim, H, pool);
        w.q_norm = load_bf16(store, layer_key(layer, "self_attn.q_norm.weight"),
                             {static_cast<std::uint64_t>(cfg.head_dim)}, pool);
        w.k_norm = load_bf16(store, layer_key(layer, "self_attn.k_norm.weight"),
                             {static_cast<std::uint64_t>(cfg.head_dim)}, pool);
    }
    w.mlp_gate = load_exl3(store, layer_key(layer, "mlp.gate_proj"), H, I, pool);
    w.mlp_up = load_exl3(store, layer_key(layer, "mlp.up_proj"), H, I, pool);
    w.mlp_down = load_exl3(store, layer_key(layer, "mlp.down_proj"), I, H, pool);
    w.input_norm = load_bf16(store, layer_key(layer, "input_layernorm.weight"), {static_cast<std::uint64_t>(H)}, pool);
    w.post_norm = load_bf16(store, layer_key(layer, "post_attention_layernorm.weight"), {static_cast<std::uint64_t>(H)}, pool);
    return w;
}

void validate_checkpoint(const CheckpointStore& store, const Qwen35DenseTextConfig& cfg) {
    const int H = cfg.hidden_size;
    validate_dtype_shape(store, text_key("embed_tokens.weight"), safetensors::DType::BF16,
                         {static_cast<std::uint64_t>(cfg.vocab_size), static_cast<std::uint64_t>(H)});
    validate_dtype_shape(store, text_key("norm.weight"), safetensors::DType::BF16,
                         {static_cast<std::uint64_t>(H)});
    validate_exl3_metadata(store, "lm_head", H, cfg.vocab_size);
    for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
        const int I = cfg.intermediate_size;
        validate_exl3_metadata(store, layer_key(layer, "mlp.gate_proj"), H, I);
        validate_exl3_metadata(store, layer_key(layer, "mlp.up_proj"), H, I);
        validate_exl3_metadata(store, layer_key(layer, "mlp.down_proj"), I, H);
        validate_dtype_shape(store, layer_key(layer, "input_layernorm.weight"), safetensors::DType::BF16,
                             {static_cast<std::uint64_t>(H)});
        validate_dtype_shape(store, layer_key(layer, "post_attention_layernorm.weight"), safetensors::DType::BF16,
                             {static_cast<std::uint64_t>(H)});
        if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
            validate_exl3_metadata(store, layer_key(layer, "linear_attn.in_proj_qkv"), H, kGdnConvDim);
            validate_exl3_metadata(store, layer_key(layer, "linear_attn.in_proj_z"), H, kGdnValueDim);
            validate_exl3_metadata(store, layer_key(layer, "linear_attn.out_proj"), kGdnValueDim, H);
            validate_shape(store, layer_key(layer, "linear_attn.in_proj_a.weight"),
                           {kGdnHeads, static_cast<std::uint64_t>(H)});
            validate_shape(store, layer_key(layer, "linear_attn.in_proj_b.weight"),
                           {kGdnHeads, static_cast<std::uint64_t>(H)});
            const auto a_type = store.info(layer_key(layer, "linear_attn.in_proj_a.weight")).dtype;
            const auto b_type = store.info(layer_key(layer, "linear_attn.in_proj_b.weight")).dtype;
            if ((a_type != safetensors::DType::F16 && a_type != safetensors::DType::BF16) ||
                (b_type != safetensors::DType::F16 && b_type != safetensors::DType::BF16)) {
                throw std::runtime_error("GDN in_proj_a/b must use F16 or BF16 at layer " + std::to_string(layer));
            }
            validate_dtype_shape(store, layer_key(layer, "linear_attn.conv1d.weight"), safetensors::DType::BF16,
                                 {kGdnConvDim, 1, static_cast<std::uint64_t>(cfg.linear_conv_kernel_dim)});
            validate_dtype_shape(store, layer_key(layer, "linear_attn.A_log"), safetensors::DType::BF16, {kGdnHeads});
            validate_dtype_shape(store, layer_key(layer, "linear_attn.dt_bias"), safetensors::DType::BF16, {kGdnHeads});
            validate_dtype_shape(store, layer_key(layer, "linear_attn.norm.weight"), safetensors::DType::BF16, {kGdnHeadDim});
        } else {
            validate_exl3_metadata(store, layer_key(layer, "self_attn.q_proj"), H,
                                   cfg.num_attention_heads * 2 * cfg.head_dim);
            validate_exl3_metadata(store, layer_key(layer, "self_attn.k_proj"), H,
                                   cfg.num_key_value_heads * cfg.head_dim);
            validate_exl3_metadata(store, layer_key(layer, "self_attn.v_proj"), H,
                                   cfg.num_key_value_heads * cfg.head_dim);
            validate_exl3_metadata(store, layer_key(layer, "self_attn.o_proj"),
                                   cfg.num_attention_heads * cfg.head_dim, H);
            validate_dtype_shape(store, layer_key(layer, "self_attn.q_norm.weight"), safetensors::DType::BF16,
                                 {static_cast<std::uint64_t>(cfg.head_dim)});
            validate_dtype_shape(store, layer_key(layer, "self_attn.k_norm.weight"), safetensors::DType::BF16,
                                 {static_cast<std::uint64_t>(cfg.head_dim)});
        }
    }
}

}  // namespace

struct Qwen35DenseTextModel::Impl {
    explicit Impl(const Qwen35DenseTextModelConfig& cfg)
        : gemm(cfg.device_id, kGemmWorkspaceBytes) {}

    std::unique_ptr<CheckpointStore> store;
    std::unique_ptr<cuda::DeviceBufferPool> model_pool;
    std::unique_ptr<cuda::DeviceBufferPool> layer_pool;
    std::unique_ptr<cuda::DeviceBufferPool> scratch_pool;
    std::unique_ptr<cuda::DeviceBufferPool> state_pool;
    cuda::CublasBf16Gemm gemm;
    bool loaded = false;

    cuda::DeviceTensor embedding;
    cuda::DeviceTensor final_norm;
    Exl3Projection lm_head;

    cuda::DeviceTensor ids;
    cuda::DeviceTensor x;
    cuda::DeviceTensor residual;
    cuda::DeviceTensor normalized;
    cuda::DeviceTensor branch;
    cuda::DeviceTensor linear_a_had;
    cuda::DeviceTensor split_c;
    cuda::DeviceTensor input_f16;
    cuda::DeviceTensor a_f16;
    cuda::DeviceTensor b_f16;
    cuda::DeviceTensor a_bf16;
    cuda::DeviceTensor b_bf16;
    cuda::DeviceTensor qkv;
    cuda::DeviceTensor z;
    cuda::DeviceTensor q;
    cuda::DeviceTensor k;
    cuda::DeviceTensor v;
    cuda::DeviceTensor beta;
    cuda::DeviceTensor g;
    cuda::DeviceTensor core;
    cuda::DeviceTensor gated;
    cuda::DeviceTensor q_raw;
    cuda::DeviceTensor k_raw;
    cuda::DeviceTensor v_raw;
    cuda::DeviceTensor q_states;
    cuda::DeviceTensor gate_states;
    cuda::DeviceTensor attn_out;
    cuda::DeviceTensor mlp_gate;
    cuda::DeviceTensor mlp_up;
    cuda::DeviceTensor mlp_mid;
    cuda::DeviceTensor pos_cos;
    cuda::DeviceTensor pos_sin;
    cuda::DeviceTensor attention_split_output;
    cuda::DeviceTensor attention_split_lse;
    cuda::DeviceTensor k_step;
    cuda::DeviceTensor v_step;
};

void Qwen35DenseTextState::reset(cudaStream_t stream) {
    for (auto& state : gdn_conv_states) state.zero_async(stream);
    for (auto& state : gdn_recurrent_states) state.zero_async(stream);
    for (std::size_t i = 0; i < attention_paged_kv_caches.size(); ++i) {
        auto& cache = *attention_paged_kv_caches[i];
        const int sequence_id = attention_paged_sequence_ids.at(i);
        cache.release_sequence(sequence_id, stream);
        attention_paged_sequence_ids[i] = cache.create_sequence();
    }
    sequence_length = 0;
}

Qwen35DenseTextModel::Qwen35DenseTextModel(Qwen35DenseTextModelConfig config)
    : config_(std::move(config)), impl_(std::make_unique<Impl>(config_)) {
    config_.model.validate();
    if (config_.model.checkpoint_dir.empty() || config_.max_seq_len <= 0 ||
        config_.max_forward_tokens <= 0 || config_.max_forward_tokens > config_.max_seq_len ||
        config_.kv_page_size <= 0 || config_.max_kv_physical_pages < 0 ||
        (config_.enable_sage_sm86_prefill && config_.enable_paged_int8_kv)) {
        throw std::invalid_argument("Qwen35DenseTextModel requires valid sequence/cache settings");
    }
}

Qwen35DenseTextModel::~Qwen35DenseTextModel() = default;

void Qwen35DenseTextModel::load() {
    if (impl_->loaded) return;
    cuda::DeviceGuard guard(config_.device_id);
    impl_->store = std::make_unique<CheckpointStore>(config_.model.checkpoint_dir);
    const auto& store = *impl_->store;
    validate_checkpoint(store, config_.model);

    std::vector<std::size_t> model_caps{
        static_cast<std::size_t>(store.info(text_key("embed_tokens.weight")).byte_size),
        static_cast<std::size_t>(store.info(text_key("norm.weight")).byte_size),
        static_cast<std::size_t>(store.info("lm_head.trellis").byte_size),
        static_cast<std::size_t>(store.info("lm_head.suh").byte_size),
        static_cast<std::size_t>(store.info("lm_head.svh").byte_size),
    };
    impl_->model_pool = std::make_unique<cuda::DeviceBufferPool>(config_.device_id, model_caps);
    impl_->embedding = store.load_device(text_key("embed_tokens.weight"), *impl_->model_pool);
    impl_->final_norm = load_bf16(store, text_key("norm.weight"),
                                  {static_cast<std::uint64_t>(config_.model.hidden_size)}, *impl_->model_pool);
    impl_->lm_head = load_exl3(store, "lm_head", config_.model.hidden_size,
                               config_.model.vocab_size, *impl_->model_pool);

    impl_->layer_pool = std::make_unique<cuda::DeviceBufferPool>(config_.device_id,
        layer_pool_capacities(store, config_.model));

    const std::size_t M = static_cast<std::size_t>(config_.max_forward_tokens);
    const std::size_t H = static_cast<std::size_t>(config_.model.hidden_size);
    const std::size_t I = static_cast<std::size_t>(config_.model.intermediate_size);
    const std::size_t V = static_cast<std::size_t>(config_.model.vocab_size);
    const std::size_t Q = static_cast<std::size_t>(config_.model.num_attention_heads * config_.model.head_dim);
    const std::size_t KV = static_cast<std::size_t>(config_.model.num_key_value_heads * config_.model.head_dim);
    const std::size_t max_linear = std::max({H, I, static_cast<std::size_t>(kGdnValueDim)});
    const auto split_elems = cuda::exl3_max_split_c_elements(
        config_.max_forward_tokens,
        {{static_cast<int>(H), static_cast<int>(kGdnConvDim)},
         {static_cast<int>(H), kGdnValueDim}, {kGdnValueDim, static_cast<int>(H)},
         {static_cast<int>(H), static_cast<int>(Q * 2)}, {static_cast<int>(H), static_cast<int>(KV)},
         {static_cast<int>(KV), static_cast<int>(H)}, {static_cast<int>(H), static_cast<int>(I)},
         {static_cast<int>(I), static_cast<int>(H)}, {static_cast<int>(H), static_cast<int>(V)}}, 16);
    std::vector<std::size_t> scratch_caps{
        M * sizeof(std::int32_t), M * H * 2, M * H * 2, M * H * 2, M * H * 2,
        M * max_linear * 2, split_elems * sizeof(float),
        M * H * 2, M * kGdnHeads * 2, M * kGdnHeads * 2,
        M * kGdnHeads * 2, M * kGdnHeads * 2,
        M * kGdnConvDim * 2, M * kGdnValueDim * 2,
        M * kGdnKeyDim * 2, M * kGdnKeyDim * 2, M * kGdnValueDim * 2,
        M * kGdnHeads * sizeof(float), M * kGdnHeads * sizeof(float),
        M * kGdnValueDim * 2, M * kGdnValueDim * 2,
        M * (Q * 2) * 2, M * KV * 2, M * KV * 2,
        M * Q * 2, M * Q * 2, M * Q * 2,
        M * I * 2, M * I * 2, M * I * 2,
        static_cast<std::size_t>(config_.max_seq_len) * (kRotaryDim / 2) * 2,
        static_cast<std::size_t>(config_.max_seq_len) * (kRotaryDim / 2) * 2,
    };
    if (config_.enable_splitkv_decode) {
        scratch_caps.push_back(static_cast<std::size_t>(config_.model.num_attention_heads) *
            kDenseAttentionMaxSplits * config_.model.head_dim * sizeof(float));
        scratch_caps.push_back(static_cast<std::size_t>(config_.model.num_attention_heads) *
            kDenseAttentionMaxSplits * sizeof(float));
    }
    if (config_.enable_paged_int8_kv) {
        scratch_caps.push_back(M * KV * 2);
        scratch_caps.push_back(M * KV * 2);
    }
    impl_->scratch_pool = std::make_unique<cuda::DeviceBufferPool>(config_.device_id, scratch_caps);
    impl_->ids = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::I32,
                                              {static_cast<std::int64_t>(M)});
    impl_->x = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
                                            {static_cast<std::int64_t>(M), static_cast<std::int64_t>(H)});
    impl_->residual = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
                                                   {static_cast<std::int64_t>(M), static_cast<std::int64_t>(H)});
    impl_->normalized = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
                                                     {static_cast<std::int64_t>(M), static_cast<std::int64_t>(H)});
    impl_->branch = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
                                                 {static_cast<std::int64_t>(M), static_cast<std::int64_t>(H)});
    impl_->linear_a_had = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(max_linear)});
    impl_->split_c = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F32,
        {static_cast<std::int64_t>(split_elems)});
    impl_->input_f16 = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(H)});
    impl_->a_f16 = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F16,
        {static_cast<std::int64_t>(M), kGdnHeads});
    impl_->b_f16 = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F16,
        {static_cast<std::int64_t>(M), kGdnHeads});
    impl_->a_bf16 = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnHeads});
    impl_->b_bf16 = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnHeads});
    impl_->qkv = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnConvDim});
    impl_->z = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnValueDim});
    impl_->q = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnKeyDim});
    impl_->k = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnKeyDim});
    impl_->v = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnValueDim});
    impl_->beta = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F32,
        {static_cast<std::int64_t>(M), kGdnHeads});
    impl_->g = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F32,
        {static_cast<std::int64_t>(M), kGdnHeads});
    impl_->core = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnValueDim});
    impl_->gated = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), kGdnValueDim});
    impl_->q_raw = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(Q * 2)});
    impl_->k_raw = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(KV)});
    impl_->v_raw = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(KV)});
    impl_->q_states = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(Q)});
    impl_->gate_states = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(Q)});
    impl_->attn_out = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(Q)});
    impl_->mlp_gate = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(I)});
    impl_->mlp_up = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(I)});
    impl_->mlp_mid = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {static_cast<std::int64_t>(M), static_cast<std::int64_t>(I)});
    impl_->pos_cos = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {config_.max_seq_len, kRotaryDim / 2});
    impl_->pos_sin = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
        {config_.max_seq_len, kRotaryDim / 2});
    if (config_.enable_splitkv_decode) {
        impl_->attention_split_output = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F32,
            {config_.model.num_attention_heads, kDenseAttentionMaxSplits, config_.model.head_dim});
        impl_->attention_split_lse = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::F32,
            {config_.model.num_attention_heads, kDenseAttentionMaxSplits});
    }
    if (config_.enable_paged_int8_kv) {
        impl_->k_step = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
            {static_cast<std::int64_t>(M), config_.model.num_key_value_heads, config_.model.head_dim});
        impl_->v_step = cuda::DeviceTensor::allocate(*impl_->scratch_pool, safetensors::DType::BF16,
            {static_cast<std::int64_t>(M), config_.model.num_key_value_heads, config_.model.head_dim});
    }
    launch_compute_mrope_cos_sin(nullptr, impl_->pos_cos.data(), impl_->pos_sin.data(), 1,
        config_.max_seq_len, 0, config_.max_seq_len, kRotaryDim, config_.model.rope_theta, nullptr);
    cuda::cuda_check(cudaDeviceSynchronize(), "initialize Qwen3.8-27B RoPE tables");
    impl_->loaded = true;
}

Qwen35DenseTextState Qwen35DenseTextModel::create_state() const {
    if (!impl_->loaded) throw std::logic_error("Qwen35DenseTextModel::create_state called before load()");
    const auto& cfg = config_.model;
    std::vector<std::size_t> caps;
    for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
        if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
            caps.push_back(static_cast<std::size_t>(kGdnConvDim) * 4 * 2);
            caps.push_back(static_cast<std::size_t>(kGdnHeads) * kGdnHeadDim * kGdnHeadDim * sizeof(float));
        } else if (!config_.enable_paged_int8_kv) {
            const std::size_t kv = static_cast<std::size_t>(config_.max_seq_len) *
                cfg.num_key_value_heads * cfg.head_dim * sizeof(std::uint16_t);
            caps.push_back(kv);
            caps.push_back(kv);
        }
    }
    impl_->state_pool = std::make_unique<cuda::DeviceBufferPool>(config_.device_id, caps);
    Qwen35DenseTextState state;
    state.gdn_conv_states.reserve(48);
    state.gdn_recurrent_states.reserve(48);
    state.attention_k_caches.reserve(16);
    state.attention_v_caches.reserve(16);
    state.attention_paged_kv_caches.reserve(config_.enable_paged_int8_kv ? 16 : 0);
    state.attention_paged_sequence_ids.reserve(config_.enable_paged_int8_kv ? 16 : 0);
    for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
        if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
            state.gdn_conv_states.push_back(cuda::DeviceTensor::allocate(*impl_->state_pool,
                safetensors::DType::BF16, {kGdnConvDim, 4}));
            state.gdn_recurrent_states.push_back(cuda::DeviceTensor::allocate(*impl_->state_pool,
                safetensors::DType::F32, {kGdnHeads, kGdnHeadDim, kGdnHeadDim}));
            state.gdn_conv_states.back().zero_async(nullptr);
            state.gdn_recurrent_states.back().zero_async(nullptr);
        } else {
            if (config_.enable_paged_int8_kv) {
                const int full_pages = static_cast<int>(
                    (static_cast<std::int64_t>(config_.max_seq_len) + config_.kv_page_size - 1) /
                    config_.kv_page_size);
                PagedKvCacheConfig kv_config;
                kv_config.device_id = config_.device_id;
                kv_config.max_sequences = 1;
                kv_config.max_seq_len = config_.max_seq_len;
                kv_config.page_size = config_.kv_page_size;
                kv_config.max_physical_pages = config_.max_kv_physical_pages == 0
                    ? full_pages : config_.max_kv_physical_pages;
                kv_config.num_kv_heads = cfg.num_key_value_heads;
                kv_config.head_dim = cfg.head_dim;
                state.attention_paged_kv_caches.push_back(std::make_shared<PagedKvCache>(std::move(kv_config)));
                state.attention_paged_sequence_ids.push_back(
                    state.attention_paged_kv_caches.back()->create_sequence());
            } else {
                state.attention_k_caches.push_back(cuda::DeviceTensor::allocate(*impl_->state_pool,
                    safetensors::DType::BF16,
                    {config_.max_seq_len, cfg.num_key_value_heads, cfg.head_dim}));
                state.attention_v_caches.push_back(cuda::DeviceTensor::allocate(*impl_->state_pool,
                    safetensors::DType::BF16,
                    {config_.max_seq_len, cfg.num_key_value_heads, cfg.head_dim}));
            }
        }
    }
    cuda::cuda_check(cudaDeviceSynchronize(), "initialize Qwen3.8-27B recurrent and KV state");
    return state;
}

void Qwen35DenseTextModel::forward(std::span<const std::int32_t> token_ids,
                                   Qwen35DenseTextState& state,
                                   void* logits_bf16,
                                   cudaStream_t stream) {
    if (!impl_->loaded) throw std::logic_error("Qwen35DenseTextModel::forward called before load()");
    if (token_ids.empty() || token_ids.size() > static_cast<std::size_t>(config_.max_forward_tokens) ||
        state.sequence_length < 0 ||
        state.sequence_length > config_.max_seq_len - static_cast<int>(token_ids.size()) ||
        state.gdn_conv_states.size() != 48 || state.gdn_recurrent_states.size() != 48 ||
        (config_.enable_paged_int8_kv &&
            (state.attention_paged_kv_caches.size() != 16 ||
             state.attention_paged_sequence_ids.size() != 16)) ||
        (!config_.enable_paged_int8_kv &&
            (state.attention_k_caches.size() != 16 || state.attention_v_caches.size() != 16)) ||
        !logits_bf16) {
        throw std::invalid_argument("Qwen35DenseTextModel::forward received invalid token or state bounds");
    }
    if (std::any_of(token_ids.begin(), token_ids.end(), [&](std::int32_t id) {
            return id < 0 || id >= config_.model.vocab_size;
        })) {
        throw std::invalid_argument("Qwen35DenseTextModel::forward received an out-of-range token ID");
    }
    const int M = static_cast<int>(token_ids.size());
    const int H = config_.model.hidden_size;
    const std::size_t Hbytes = static_cast<std::size_t>(M) * H * sizeof(std::uint16_t);
    cuda::DeviceGuard guard(config_.device_id);
    cuda::cuda_check(cudaMemcpyAsync(impl_->ids.data(), token_ids.data(),
        token_ids.size_bytes(), cudaMemcpyHostToDevice, stream), "copy Qwen3.8-27B token IDs");
    embedding_lookup_bf16<<<(M * H + 255) / 256, 256, 0, stream>>>(
        impl_->embedding.data_as<const __nv_bfloat16>(), impl_->ids.data_as<const std::int32_t>(),
        impl_->x.data_as<__nv_bfloat16>(), M, H, config_.model.vocab_size);
    cuda::cuda_check(cudaGetLastError(), "Qwen3.8-27B embedding lookup");

    cuda::Exl3LinearScratch exl3_scratch{
        impl_->linear_a_had.data(), impl_->split_c.data_as<float>(), 16};
    std::size_t gdn_index = 0;
    std::size_t attn_index = 0;
    for (int layer = 0; layer < config_.model.num_hidden_layers; ++layer) {
        LayerWeights w = load_layer(*impl_->store, config_.model, layer, *impl_->layer_pool);
        cuda::grouped_rms_norm_zero_centered_bf16(impl_->x.data(), w.input_norm.data(),
            impl_->normalized.data(), M, H, H, config_.model.rms_norm_eps, stream);

        if (config_.model.layer_kind(layer) == Qwen35LayerKind::Gdn) {
            cuda::exl3_linear_bf16(impl_->normalized.data(), w.qkv.ptrs, exl3_scratch,
                                    impl_->qkv.data(), M, stream);
            cuda::exl3_linear_bf16(impl_->normalized.data(), w.z.ptrs, exl3_scratch,
                                    impl_->z.data(), M, stream);
            if (w.in_proj_a.dtype() == safetensors::DType::F16 ||
                w.in_proj_b.dtype() == safetensors::DType::F16) {
                cuda::bf16_to_f16(impl_->normalized.data(), impl_->input_f16.data(), Hbytes / 2, stream);
            }
            const auto linear_ab = [&](const cuda::DeviceTensor& weight,
                                       cuda::DeviceTensor& out_f16,
                                       cuda::DeviceTensor& out_bf16) {
                if (weight.dtype() == safetensors::DType::F16) {
                    impl_->gemm.linear_f16(impl_->input_f16.data(), weight.data(), out_f16.data(),
                                           M, kGdnHeads, H, stream);
                    cuda::f16_to_bf16(out_f16.data(), out_bf16.data(),
                                      static_cast<std::size_t>(M) * kGdnHeads, stream);
                } else {
                    impl_->gemm.linear(impl_->normalized.data(), weight.data(), out_bf16.data(),
                                       M, kGdnHeads, H, stream);
                }
            };
            linear_ab(w.in_proj_a, impl_->a_f16, impl_->a_bf16);
            linear_ab(w.in_proj_b, impl_->b_f16, impl_->b_bf16);

            auto& conv_state = state.gdn_conv_states[gdn_index];
            auto& recurrent_state = state.gdn_recurrent_states[gdn_index];
            conv_state.wait_for_uses_on(stream);
            recurrent_state.wait_for_uses_on(stream);
            qwen35_gdn_causal_conv1d_silu(impl_->qkv.data(), w.conv1d.data(), conv_state.data(),
                impl_->q.data(), impl_->k.data(), impl_->v.data(), 1, M, kGdnConvDim,
                kGdnKeyDim, kGdnValueDim, state.sequence_length != 0, stream);
            qwen35_gdn_compute_gates(impl_->b_bf16.data(), impl_->a_bf16.data(),
                w.dt_bias.data(), w.a_log.data(), impl_->beta.data_as<float>(), impl_->g.data_as<float>(),
                M, kGdnHeads, stream);
            qwen35_gdn_delta_rule(impl_->q.data(), impl_->k.data(), impl_->v.data(),
                impl_->beta.data_as<const float>(), impl_->g.data_as<const float>(),
                recurrent_state.data_as<float>(), impl_->core.data(), 1, M,
                config_.model.linear_num_key_heads, config_.model.linear_num_value_heads,
                config_.model.linear_value_head_dim, state.sequence_length != 0, stream);
            cuda::gated_rms_norm_silu_bf16(impl_->core.data(), impl_->z.data(), w.gdn_norm.data(),
                impl_->gated.data(), M * kGdnHeads, kGdnHeadDim, config_.model.rms_norm_eps, stream);
            cuda::exl3_linear_bf16(impl_->gated.data(), w.gdn_out.ptrs, exl3_scratch,
                                    impl_->branch.data(), M, stream);
            conv_state.record_use(stream);
            recurrent_state.record_use(stream);
            ++gdn_index;
        } else {
            cuda::exl3_linear_bf16(impl_->normalized.data(), w.q.ptrs, exl3_scratch,
                                    impl_->q_raw.data(), M, stream);
            cuda::exl3_linear_bf16(impl_->normalized.data(), w.k.ptrs, exl3_scratch,
                                    impl_->k_raw.data(), M, stream);
            cuda::exl3_linear_bf16(impl_->normalized.data(), w.v.ptrs, exl3_scratch,
                                    impl_->v_raw.data(), M, stream);
            const int visible_len = state.sequence_length + M;
            if (config_.enable_paged_int8_kv) {
                auto& cache = *state.attention_paged_kv_caches[attn_index];
                const int sequence_id = state.attention_paged_sequence_ids[attn_index];
                if (cache.sequence_length(sequence_id) != state.sequence_length) {
                    throw std::logic_error("paged KV length does not match model sequence length");
                }
                launch_qsa_prep_qkv_rope_step(
                    impl_->q_raw.data(), impl_->k_raw.data(), impl_->v_raw.data(),
                    w.q_norm.data(), w.k_norm.data(), impl_->pos_cos.data(), impl_->pos_sin.data(),
                    impl_->q_states.data(), impl_->gate_states.data(), impl_->k_step.data(), impl_->v_step.data(),
                    1, M, state.sequence_length, config_.max_seq_len,
                    config_.model.num_attention_heads, config_.model.num_key_value_heads,
                    config_.model.head_dim, kRotaryDim, config_.model.rms_norm_eps, stream);
                cache.append(sequence_id, impl_->k_step.data(), impl_->v_step.data(), M, stream);
                const int splits = config_.enable_splitkv_decode && M == 1 && visible_len >= 512
                    ? std::min(kDenseAttentionMaxSplits, std::max(4, (visible_len + 511) / 512))
                    : 1;
                launch_dense_causal_gqa_paged_int8_splitkv_forward(
                    impl_->q_states.data(), impl_->gate_states.data(), cache.key_data(), cache.value_data(),
                    cache.key_scales(), cache.value_scales(),
                    cache.page_table() + static_cast<std::size_t>(sequence_id) * cache.pages_per_sequence(),
                    splits > 1 ? impl_->attention_split_output.data_as<float>() : nullptr,
                    splits > 1 ? impl_->attention_split_lse.data_as<float>() : nullptr,
                    impl_->attn_out.data(), 1, M, state.sequence_length, config_.max_seq_len,
                    config_.model.num_attention_heads, config_.model.num_key_value_heads,
                    config_.model.head_dim, cache.page_size(), splits, stream);
            } else {
                auto& k_cache = state.attention_k_caches[attn_index];
                auto& v_cache = state.attention_v_caches[attn_index];
                k_cache.wait_for_uses_on(stream);
                v_cache.wait_for_uses_on(stream);
                launch_qsa_prep_qkv_rope_cache(
                    impl_->q_raw.data(), impl_->k_raw.data(), impl_->v_raw.data(),
                    w.q_norm.data(), w.k_norm.data(), impl_->pos_cos.data(), impl_->pos_sin.data(),
                    impl_->q_states.data(), impl_->gate_states.data(), k_cache.data(), v_cache.data(),
                    1, M, state.sequence_length, config_.max_seq_len,
                    config_.model.num_attention_heads, config_.model.num_key_value_heads,
                    config_.model.head_dim, kRotaryDim, config_.model.rms_norm_eps, stream);
                if (config_.enable_sage_sm86_prefill && M > 1) {
                    launch_sage_sm86_prefill_gqa(
                        impl_->q_states.data(), impl_->gate_states.data(), k_cache.data(), v_cache.data(),
                        impl_->attn_out.data(), M, state.sequence_length, config_.max_seq_len,
                        config_.model.num_attention_heads, config_.model.num_key_value_heads,
                        config_.model.head_dim, stream);
                } else if (config_.enable_splitkv_decode && M == 1 && visible_len >= 512) {
                    const int splits = std::min(kDenseAttentionMaxSplits,
                        std::max(4, (visible_len + 511) / 512));
                    launch_dense_causal_gqa_splitkv_forward(
                        impl_->q_states.data(), impl_->gate_states.data(), k_cache.data(), v_cache.data(), nullptr,
                        impl_->attention_split_output.data_as<float>(), impl_->attention_split_lse.data_as<float>(),
                        impl_->attn_out.data(), 1, state.sequence_length, config_.max_seq_len,
                        config_.model.num_attention_heads, config_.model.num_key_value_heads,
                        config_.model.head_dim, splits, stream);
                } else {
                    launch_dense_causal_gqa_forward(
                        impl_->q_states.data(), impl_->gate_states.data(), k_cache.data(), v_cache.data(), nullptr,
                        impl_->attn_out.data(), 1, M, state.sequence_length, config_.max_seq_len,
                        config_.model.num_attention_heads, config_.model.num_key_value_heads,
                        config_.model.head_dim, stream);
                }
                k_cache.record_use(stream);
                v_cache.record_use(stream);
            }
            cuda::exl3_linear_bf16(impl_->attn_out.data(), w.attn_out.ptrs, exl3_scratch,
                                    impl_->branch.data(), M, stream);
            ++attn_index;
        }

        cuda::residual_add_bf16(impl_->x.data(), impl_->branch.data(), impl_->residual.data(), M * H, stream);
        cuda::grouped_rms_norm_zero_centered_bf16(impl_->residual.data(), w.post_norm.data(),
            impl_->normalized.data(), M, H, H, config_.model.rms_norm_eps, stream);
        cuda::exl3_linear_bf16(impl_->normalized.data(), w.mlp_gate.ptrs, exl3_scratch,
                                impl_->mlp_gate.data(), M, stream);
        cuda::exl3_linear_bf16(impl_->normalized.data(), w.mlp_up.ptrs, exl3_scratch,
                                impl_->mlp_up.data(), M, stream);
        cuda::swiglu_bf16_raw(impl_->mlp_gate.data(), impl_->mlp_up.data(), impl_->mlp_mid.data(),
                              M * config_.model.intermediate_size, stream);
        cuda::exl3_linear_bf16(impl_->mlp_mid.data(), w.mlp_down.ptrs, exl3_scratch,
                                impl_->branch.data(), M, stream);
        cuda::residual_add_bf16(impl_->residual.data(), impl_->branch.data(), impl_->x.data(), M * H, stream);
        cuda::cuda_check(cudaStreamSynchronize(stream), "finish Qwen3.8-27B layer");
    }

    if (gdn_index != 48 || attn_index != 16) {
        throw std::runtime_error("Qwen3.8-27B state layout does not match the 48/16 layer pattern");
    }
    cuda::grouped_rms_norm_zero_centered_bf16(impl_->x.data(), impl_->final_norm.data(),
        impl_->normalized.data(), M, H, H, config_.model.rms_norm_eps, stream);
    cuda::exl3_linear_bf16(impl_->normalized.data(), impl_->lm_head.ptrs, exl3_scratch,
                            logits_bf16, M, stream);
    cuda::cuda_check(cudaStreamSynchronize(stream), "finish Qwen3.8-27B forward");
    state.sequence_length += M;
}

const Qwen35DenseTextModelConfig& Qwen35DenseTextModel::config() const noexcept {
    return config_;
}

}  // namespace homeengine::runtime

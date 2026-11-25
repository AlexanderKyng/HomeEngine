#include "homeengine/qwen38_text_runtime.hpp"

#include <stdexcept>
#include <limits>
#include <utility>

namespace homeengine::runtime {

struct Qwen38AdaptiveTextRuntime::Impl {
    std::unique_ptr<Qwen38FlashNextTextModel> flash_next;
    std::unique_ptr<Qwen35DenseTextModel> dense_27b;
};

Qwen38AdaptiveTextRuntime::Qwen38AdaptiveTextRuntime(Qwen38AdaptiveRuntimeConfig config)
    : config_(std::move(config)),
      checkpoint_info_(config_.enable_homequant_native_w6a8
                           ? inspect_qwen38_homequant_checkpoint(config_.checkpoint_dir)
                           : inspect_qwen38_checkpoint(config_.checkpoint_dir)),
      impl_(std::make_unique<Impl>()) {
    if (config_.max_context <= 0 || config_.max_forward_tokens <= 0 ||
        config_.max_forward_tokens > config_.max_context || config_.device_id < 0 ||
        config_.flash_next_layer_device_count <= 0 || config_.flash_next_n_cpu_moe < 0 ||
        config_.flash_next_n_cpu_moe > 48) {
        throw std::invalid_argument("invalid adaptive Qwen3.8 runtime limits");
    }
    if (checkpoint_info_.family == Qwen38ModelFamily::Qwen38_27B &&
        config_.flash_next_n_cpu_moe != 0) {
        throw std::invalid_argument("Qwen3.8-27B is dense and does not support --n-cpu-moe");
    }
    if (config_.enable_homequant_native_w6a8 &&
        (!config_.enable_tp2 || config_.enable_w6a8_otf || config_.force_w6a8_opt3a_prefill)) {
        throw std::invalid_argument("--w6a8-native requires --tp2 and cannot be combined with EXL3 W6A8 options");
    }
}

Qwen38AdaptiveTextRuntime::~Qwen38AdaptiveTextRuntime() = default;

const Qwen38CheckpointInfo& Qwen38AdaptiveTextRuntime::checkpoint_info() const noexcept {
    return checkpoint_info_;
}

void Qwen38AdaptiveTextRuntime::load() {
    if (impl_->flash_next || impl_->dense_27b) return;

    if (checkpoint_info_.family == Qwen38ModelFamily::Qwen38_27B) {
        if (config_.flash_next_gpu_memory_limit_mib != 0) {
            throw std::invalid_argument("Qwen3.8-27B does not support --gpu-memory-limit-mib yet");
        }
        Qwen35DenseTextModelConfig model_config;
        model_config.model.checkpoint_dir = config_.checkpoint_dir;
        model_config.model.hidden_size = checkpoint_info_.hidden_size;
        model_config.model.intermediate_size = checkpoint_info_.intermediate_size;
        model_config.model.vocab_size = checkpoint_info_.vocab_size;
        model_config.model.num_hidden_layers = checkpoint_info_.num_hidden_layers;
        model_config.model.num_attention_heads = checkpoint_info_.num_attention_heads;
        model_config.model.num_key_value_heads = checkpoint_info_.num_key_value_heads;
        model_config.model.head_dim = checkpoint_info_.head_dim;
        model_config.model.linear_num_key_heads = checkpoint_info_.linear_num_key_heads;
        model_config.model.linear_key_head_dim = checkpoint_info_.linear_key_head_dim;
        model_config.model.linear_num_value_heads = checkpoint_info_.linear_num_value_heads;
        model_config.model.linear_value_head_dim = checkpoint_info_.linear_value_head_dim;
        model_config.model.linear_conv_kernel_dim = checkpoint_info_.linear_conv_kernel_dim;
        model_config.model.rms_norm_eps = checkpoint_info_.rms_norm_eps;
        model_config.max_seq_len = config_.max_context;
        model_config.max_forward_tokens = config_.max_forward_tokens;
        model_config.max_batch_size = config_.max_batch_size;
        model_config.device_id = config_.device_id;
        model_config.enable_splitkv_decode = config_.enable_splitkv_decode;
        model_config.enable_sage_sm86_prefill = config_.enable_sage_sm86_prefill;
        model_config.prefill_attention_backend = config_.prefill_attention_backend;
        model_config.enable_paged_int8_kv = config_.enable_paged_int8_kv;
        model_config.kv_page_size = config_.kv_page_size;
        model_config.max_kv_physical_pages = config_.max_kv_physical_pages;
        model_config.kv_cache_backend = config_.kv_cache_backend;
        model_config.kvarn_group_size = config_.kvarn_group_size;
        model_config.kvarn_sink_tokens = config_.kvarn_sink_tokens;
        model_config.kvarn_sinkhorn_iters = config_.kvarn_sinkhorn_iters;
        model_config.kvarn_enable_k_varn = config_.kvarn_enable_k_varn;
        model_config.kvarn_protect_k_sink_tail = config_.kvarn_protect_k_sink_tail;
        model_config.kvarn_pv_mma_mode = config_.kvarn_pv_mma_mode;
        model_config.max_kv_sequences = config_.max_kv_sequences;
        model_config.enable_w6a8_otf = config_.enable_w6a8_otf;
        model_config.enable_homequant_native_w6a8 = config_.enable_homequant_native_w6a8;
        model_config.force_w6a8_opt3a_prefill = config_.force_w6a8_opt3a_prefill;
        model_config.enable_w6a8_temp_i8_prefill =
            config_.enable_w6a8_otf && config_.enable_tp2 &&
            !config_.force_w6a8_opt3a_prefill &&
            config_.max_context <= 32768 && config_.max_forward_tokens >= 1024 &&
            config_.kv_cache_backend == KvCacheBackend::ContiguousBf16 &&
            !config_.enable_paged_int8_kv && config_.rope_profile == RopeProfile::Native &&
            !config_.enable_concurrent_rope_profiles &&
            config_.prefill_attention_backend != PrefillAttentionBackend::FlashAttn2Bf16;
        model_config.enable_tp2 = config_.enable_tp2;
        model_config.rope_profile = config_.rope_profile;
        model_config.enable_concurrent_rope_profiles = config_.enable_concurrent_rope_profiles;
        if (config_.gdn_prefill_backend == GdnPrefillBackend::RecurrenceFp32 &&
            config_.enable_gdn_wy_prefill) {
            throw std::invalid_argument(
                "conflicting GDN prefill options: --gdn-wy-prefill and --gdn-rec-prefill cannot be combined");
        }
        model_config.gdn_prefill_backend = config_.gdn_prefill_backend;
        model_config.enable_gdn_wy_prefill = config_.enable_gdn_wy_prefill;
        auto model = std::make_unique<Qwen35DenseTextModel>(std::move(model_config));
        model->load();
        impl_->dense_27b = std::move(model);
        return;
    }

    if (config_.enable_splitkv_decode || config_.enable_sage_sm86_prefill || config_.enable_paged_int8_kv ||
        config_.prefill_attention_backend != PrefillAttentionBackend::Auto ||
        config_.kv_cache_backend != KvCacheBackend::ContiguousBf16 ||
        config_.rope_profile != RopeProfile::Native ||
        config_.enable_concurrent_rope_profiles) {
        throw std::invalid_argument("dense attention / YaRN-x2 backends apply only to Qwen3.8-27B checkpoints");
    }
    Qwen38FlashNextTextModelConfig model_config;
    model_config.layers.checkpoint_dir = config_.checkpoint_dir;
    model_config.layers.precision_mode = LayerPrecisionMode::Exl3;
    model_config.layers.device_id = config_.device_id;
    model_config.layers.max_seq_len = config_.max_context;
    model_config.layers.max_forward_seq_len = config_.max_forward_tokens;
    model_config.layers.max_state_slots = 1;
    model_config.layer_device_count = config_.flash_next_layer_device_count;
    model_config.n_cpu_moe = config_.flash_next_n_cpu_moe;
    model_config.gpu_memory_limit_mib = config_.flash_next_gpu_memory_limit_mib;
    if (config_.flash_next_caller_logits_tokens >
        std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(checkpoint_info_.vocab_size) /
            sizeof(std::uint16_t)) {
        throw std::overflow_error("caller logits buffer size overflows size_t");
    }
    model_config.caller_logits_buffer_bytes = config_.flash_next_caller_logits_tokens *
        static_cast<std::size_t>(checkpoint_info_.vocab_size) * sizeof(std::uint16_t);
    auto model = std::make_unique<Qwen38FlashNextTextModel>(std::move(model_config));
    model->load();
    impl_->flash_next = std::move(model);
}

Qwen38AdaptiveTextState Qwen38AdaptiveTextRuntime::create_state() const {
    if (impl_->dense_27b) return impl_->dense_27b->create_state();
    if (impl_->flash_next) return impl_->flash_next->create_state(1);
    throw std::logic_error("adaptive Qwen3.8 runtime must be loaded before creating state");
}

Qwen38AdaptiveTextState Qwen38AdaptiveTextRuntime::create_state(RopeProfile rope_profile,
                                                                 int max_seq_len_override) const {
    if (impl_->dense_27b) return impl_->dense_27b->create_state(1, max_seq_len_override, rope_profile);
    if (impl_->flash_next) {
        if (rope_profile != RopeProfile::Native) {
            throw std::invalid_argument("YaRN-x2 RoPE profile is only supported for Qwen3.8-27B");
        }
        return impl_->flash_next->create_state(1);
    }
    throw std::logic_error("adaptive Qwen3.8 runtime must be loaded before creating state");
}

Qwen38FlashNextTextMemoryReport Qwen38AdaptiveTextRuntime::flash_next_memory_report(
    const Qwen38AdaptiveTextState& state) const {
    if (!impl_->flash_next) {
        throw std::logic_error("Flash-Next memory reporting is unavailable for the 27B backend");
    }
    const auto* flash_state = std::get_if<Qwen38FlashNextTextState>(&state);
    if (flash_state == nullptr) throw std::invalid_argument("state belongs to a different Qwen3.8 backend");
    return impl_->flash_next->memory_report(flash_state);
}

std::chrono::microseconds Qwen38AdaptiveTextRuntime::flash_next_last_prefill_latency() const noexcept {
    return impl_->flash_next ? impl_->flash_next->last_prefill_latency() : std::chrono::microseconds{};
}

void Qwen38AdaptiveTextRuntime::forward(std::span<const std::int32_t> token_ids,
                                         int batch_size,
                                         int seq_len,
                                         Qwen38AdaptiveTextState& state,
                                         void* logits_bf16,
                                         cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 ||
        token_ids.size() != static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(seq_len)) {
        throw std::invalid_argument("adaptive Qwen3.8 runtime received invalid token batch dimensions");
    }
    if (impl_->dense_27b) {
        auto* dense_state = std::get_if<Qwen35DenseTextState>(&state);
        if (dense_state == nullptr) throw std::invalid_argument("state belongs to a different Qwen3.8 backend");
        if (batch_size == 1 && seq_len <= impl_->dense_27b->config().max_forward_tokens) {
            impl_->dense_27b->forward(token_ids, *dense_state, logits_bf16, stream);
        } else {
            impl_->dense_27b->forward_batched(token_ids, batch_size, seq_len, *dense_state, logits_bf16, false, stream);
        }
        return;
    }
    if (batch_size != 1) {
        throw std::invalid_argument("adaptive Qwen3.8 Flash-Next runtime currently requires one contiguous batch");
    }
    if (impl_->flash_next) {
        auto* flash_state = std::get_if<Qwen38FlashNextTextState>(&state);
        if (flash_state == nullptr) throw std::invalid_argument("state belongs to a different Qwen3.8 backend");
        impl_->flash_next->forward(token_ids, batch_size, seq_len, *flash_state, logits_bf16, stream);
        return;
    }
    throw std::logic_error("adaptive Qwen3.8 runtime must be loaded before forward()");
}

int Qwen38AdaptiveTextRuntime::forward_greedy(std::span<const std::int32_t> token_ids,
                                              int batch_size,
                                              int seq_len,
                                              Qwen38AdaptiveTextState& state,
                                              cudaStream_t stream) {
    if (!impl_->flash_next) {
        throw std::logic_error("GPU greedy forward is currently available only for Flash-Next");
    }
    auto* flash_state = std::get_if<Qwen38FlashNextTextState>(&state);
    if (flash_state == nullptr) throw std::invalid_argument("state belongs to a different Qwen3.8 backend");
    return impl_->flash_next->forward_greedy(token_ids, batch_size, seq_len, *flash_state, stream);
}

}  // namespace homeengine::runtime

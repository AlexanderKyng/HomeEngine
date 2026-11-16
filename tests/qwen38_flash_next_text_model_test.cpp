#include "homeengine/qwen38_flash_next_model.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

std::vector<float> read_f32(const std::filesystem::path& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open reference logits: " + path.string());
    if (static_cast<std::size_t>(f.tellg()) != n * sizeof(float)) {
        throw std::runtime_error("reference logits have unexpected byte size: " + path.string());
    }
    std::vector<float> v(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!f) throw std::runtime_error("failed to read reference logits: " + path.string());
    return v;
}

std::vector<std::uint16_t> read_u16(const std::filesystem::path& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open reference layer boundary: " + path.string());
    if (static_cast<std::size_t>(f.tellg()) != n * sizeof(std::uint16_t)) {
        throw std::runtime_error("reference layer boundary has unexpected byte size: " + path.string());
    }
    std::vector<std::uint16_t> v(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(std::uint16_t)));
    if (!f) throw std::runtime_error("failed to read reference layer boundary: " + path.string());
    return v;
}

std::vector<float> copy_logits(void* device, std::size_t n) {
    std::vector<std::uint16_t> bits(n);
    check(cudaMemcpy(bits.data(), device, n * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "copy logits");
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        __nv_bfloat16 b;
        __builtin_memcpy(&b, &bits[i], sizeof(b));
        out[i] = __bfloat162float(b);
    }
    return out;
}

std::vector<float> copy_bf16(void* device, std::size_t n) {
    std::vector<std::uint16_t> bits(n);
    check(cudaMemcpy(bits.data(), device, n * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "copy BF16 capture");
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        __nv_bfloat16 b;
        __builtin_memcpy(&b, &bits[i], sizeof(b));
        out[i] = __bfloat162float(b);
    }
    return out;
}

struct Metrics { double cosine = 0, rmse = 0, max_abs = 0; std::size_t top1_native = 0, top1_ref = 0; };

Metrics compare(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::runtime_error("logit vector sizes differ");
    double dot = 0, aa = 0, bb = 0, sq = 0, mx = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("non-finite logits");
        dot += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
        const double d = std::abs(static_cast<double>(a[i]) - b[i]);
        sq += d * d;
        mx = std::max(mx, d);
    }
    Metrics m;
    m.cosine = dot / (std::sqrt(aa) * std::sqrt(bb));
    m.rmse = std::sqrt(sq / static_cast<double>(a.size()));
    m.max_abs = mx;
    m.top1_native = static_cast<std::size_t>(std::max_element(a.begin(), a.end()) - a.begin());
    m.top1_ref = static_cast<std::size_t>(std::max_element(b.begin(), b.end()) - b.begin());
    return m;
}

void reset_state(homeengine::runtime::Qwen38FlashNextTextState& state) {
    for (auto& layer : state.layers) layer.reset();
    check(cudaMemset(state.ple_conv_state.data(), 0, state.ple_conv_state.byte_size()), "reset PLE state");
    state.ple_token_history = {248044, 248044};
    state.ple_history_initialized = false;
}

void print_metrics(const char* name, const Metrics& m) {
    std::cout << name << " cosine=" << m.cosine << " rmse=" << m.rmse
              << " max_abs=" << m.max_abs << " top1_native=" << m.top1_native
              << " top1_exllama=" << m.top1_ref << " top1_match="
              << (m.top1_native == m.top1_ref ? "true" : "false") << '\n';
}

void print_boundary_file(const char* name, void* native_device,
                         const std::filesystem::path& reference_path, std::size_t n) {
    const auto native = copy_bf16(native_device, n);
    const auto ref_bits = read_u16(reference_path, n);
    std::vector<float> ref(n);
    for (std::size_t i = 0; i < n; ++i) {
        __nv_bfloat16 b;
        __builtin_memcpy(&b, &ref_bits[i], sizeof(b));
        ref[i] = __bfloat162float(b);
    }
    print_metrics(name, compare(native, ref));
}

} // namespace

int main() {
    using namespace homeengine::runtime;
    try {
        const char* model_env = std::getenv("HOMEENGINE_EXL3_MODEL_DIR");
        const char* ref_env = std::getenv("HOMEENGINE_FULL_TEXT_REFERENCE_DIR");
        if (!model_env || !ref_env) throw std::runtime_error("set HOMEENGINE_EXL3_MODEL_DIR and HOMEENGINE_FULL_TEXT_REFERENCE_DIR");
        const std::filesystem::path refs(ref_env);
        constexpr int vocab = 248320;
        constexpr int prefill_len = 3;
        constexpr std::int32_t prefill_ids[prefill_len] = {42, 314, 159};
        constexpr std::int32_t decode_id = 265;

        Qwen38FlashNextTextModelConfig cfg;
        cfg.layers.checkpoint_dir = model_env;
        cfg.layers.precision_mode = LayerPrecisionMode::Exl3;
        cfg.layers.device_id = 0;
        cfg.layers.max_batch_size = 1;
        cfg.layers.max_seq_len = 256;
        cfg.layers.max_forward_seq_len = prefill_len;
        cfg.layers.max_state_slots = 1;
        cfg.vocab_size = vocab;

        Qwen38FlashNextTextModel model(std::move(cfg));
        model.load();
        auto state = model.create_state(1);
        void *d_pre = nullptr, *d_dec = nullptr, *d_repeat = nullptr;
        const std::size_t out_bytes = static_cast<std::size_t>(vocab) * sizeof(std::uint16_t);
        check(cudaMalloc(&d_pre, prefill_len * out_bytes), "allocate prefill logits");
        check(cudaMalloc(&d_repeat, prefill_len * out_bytes), "allocate repeat logits");
        check(cudaMalloc(&d_dec, out_bytes), "allocate decode logits");

        constexpr std::size_t layer_bytes = static_cast<std::size_t>(prefill_len) * 4 * 2560 * sizeof(std::uint16_t);
        std::vector<void*> layer_outputs(48, nullptr);
        for (auto& ptr : layer_outputs) check(cudaMalloc(&ptr, layer_bytes), "allocate layer-boundary output");

        std::vector<void*> debug_buffers(5, nullptr);
        for (auto& ptr : debug_buffers) check(cudaMalloc(&ptr, layer_bytes), "allocate validation capture");
        Qwen38FlashNextTextCaptures pre_captures{
            debug_buffers[0], debug_buffers[1], debug_buffers[2], debug_buffers[3], debug_buffers[4]};

        model.forward(prefill_ids, 1, prefill_len, state, d_pre, nullptr, layer_outputs.data(), &pre_captures);
        const auto native_prefill = copy_logits(d_pre, static_cast<std::size_t>(prefill_len) * vocab);
        const std::size_t stream_count = static_cast<std::size_t>(prefill_len) * 4 * 2560;
        const std::size_t embedding_count = static_cast<std::size_t>(prefill_len) * 2560;
        print_boundary_file("token_embeddings_prefill", debug_buffers[0], refs / "prefill_token_embeddings.bf16", embedding_count);
        print_boundary_file("expanded_streams_prefill", debug_buffers[1], refs / "prefill_expanded_streams.bf16", stream_count);
        print_boundary_file("layer0_input_prefill", debug_buffers[2], refs / "prefill_layer0_input.bf16", stream_count);
        print_boundary_file("ple_input_prefill", debug_buffers[3], refs / "prefill_ple_input.bf16", stream_count);
        print_boundary_file("ple_output_prefill", debug_buffers[4], refs / "prefill_ple_output.bf16", stream_count);
        const auto pref_latency = model.last_prefill_latency();
        const auto memory_prefill = model.memory_report(&state);
        for (int l = 0; l < 48; ++l) {
            std::vector<std::uint16_t> bits(static_cast<std::size_t>(prefill_len) * 4 * 2560);
            check(cudaMemcpy(bits.data(), layer_outputs[static_cast<std::size_t>(l)], layer_bytes,
                             cudaMemcpyDeviceToHost), "copy layer-boundary output");
            const auto reference_bits = read_u16(refs / ("layer_" + (l < 10 ? std::string("0") : std::string()) +
                                                          std::to_string(l) + ".bf16"), bits.size());
            std::vector<float> native(bits.size());
            std::vector<float> reference(bits.size());
            for (std::size_t i = 0; i < bits.size(); ++i) {
                __nv_bfloat16 nb, rb;
                __builtin_memcpy(&nb, &bits[i], sizeof(nb));
                __builtin_memcpy(&rb, &reference_bits[i], sizeof(rb));
                native[i] = __bfloat162float(nb);
                reference[i] = __bfloat162float(rb);
            }
            print_metrics(("layer_" + std::to_string(l) + "_boundary").c_str(), compare(native, reference));
        }
        reset_state(state);
        model.forward(prefill_ids, 1, prefill_len, state, d_repeat);
        const auto repeated = copy_logits(d_repeat, static_cast<std::size_t>(prefill_len) * vocab);
        const bool deterministic = native_prefill.size() == repeated.size() &&
            std::memcmp(native_prefill.data(), repeated.data(), native_prefill.size() * sizeof(float)) == 0;

        Qwen38FlashNextTextCaptures dec_captures{
            debug_buffers[0], debug_buffers[1], debug_buffers[2], debug_buffers[3], debug_buffers[4]};
        model.forward(std::span<const std::int32_t>(&decode_id, 1), 1, 1, state, d_dec,
                      nullptr, layer_outputs.data(), &dec_captures);
        const auto native_decode = copy_logits(d_dec, vocab);
        print_boundary_file("token_embeddings_decode", debug_buffers[0], refs / "decode_token_embeddings.bf16", 2560);
        print_boundary_file("expanded_streams_decode", debug_buffers[1], refs / "decode_expanded_streams.bf16", 4 * 2560);
        print_boundary_file("layer0_input_decode", debug_buffers[2], refs / "decode_layer0_input.bf16", 4 * 2560);
        print_boundary_file("layer0_output_decode", layer_outputs[0], refs / "decode_layer_00.bf16", 4 * 2560);
        print_boundary_file("ple_input_decode", debug_buffers[3], refs / "decode_ple_input.bf16", 4 * 2560);
        print_boundary_file("ple_output_decode", debug_buffers[4], refs / "decode_ple_output.bf16", 4 * 2560);
        const auto dec_latency = model.last_prefill_latency();
        const auto memory_decode = model.memory_report(&state);
        std::unordered_set<const void*> state_buffers;
        int gdn_layers = 0, qsa_layers = 0;
        bool state_valid = state.ple_token_history[0] == 159 && state.ple_token_history[1] == decode_id;
        for (const auto& layer : state.layers) {
            if (layer.kind == LayerKind::Gdn) {
                ++gdn_layers;
                state_valid = state_valid && layer.gdn.has_previous_state &&
                    state_buffers.insert(layer.gdn.conv_state.data()).second &&
                    state_buffers.insert(layer.gdn.recurrent_state.data()).second;
            } else {
                ++qsa_layers;
                state_valid = state_valid && layer.qsa.current_seq_len == prefill_len + 1 &&
                    state_buffers.insert(layer.qsa.k_cache.data()).second &&
                    state_buffers.insert(layer.qsa.v_cache.data()).second &&
                    state_buffers.insert(layer.qsa.indexer_k_cache.data()).second;
            }
        }
        if (gdn_layers != 36 || qsa_layers != 12 || !state_valid) {
            throw std::runtime_error("per-layer recurrent/KV/indexer state did not advance independently");
        }
        const auto ref_pre = read_f32(refs / "prefill_logits.f32", static_cast<std::size_t>(prefill_len) * vocab);
        const auto ref_dec = read_f32(refs / "decode_logits.f32", vocab);
        const auto pre_metrics = compare(native_prefill, ref_pre);
        const auto dec_metrics = compare(native_decode, ref_dec);

        std::cout << "execution=complete layers=" << state.layers.size() << " prefill_tokens=" << prefill_len
                  << " decode_tokens=1 deterministic_bitwise=" << (deterministic ? "true" : "false") << '\n';
        std::cout << "state_independent=true gdn_layers=" << gdn_layers << " qsa_layers=" << qsa_layers
                  << " qsa_seq_len=" << prefill_len + 1 << " ple_history=" << state.ple_token_history[0]
                  << ',' << state.ple_token_history[1] << '\n';
        print_metrics("prefill_logits", pre_metrics);
        print_metrics("decode_logits", dec_metrics);
        std::cout << "prefill_latency_ms=" << pref_latency.count() / 1000.0
                  << " decode_latency_ms=" << dec_latency.count() / 1000.0 << '\n';
        std::cout << "model_resident_mib=" << memory_decode.model_resident_bytes / 1048576.0
                  << " active_layer_peak_mib=" << memory_decode.active_layer_bytes / 1048576.0
                  << " state_gdn_mib=" << memory_decode.recurrent_state_bytes / 1048576.0
                  << " state_qsa_mib=" << memory_decode.qsa_state_bytes / 1048576.0
                  << " state_ple_mib=" << memory_decode.ple_state_bytes / 1048576.0
                  << " cuda_used_mib=" << memory_decode.cuda_used_bytes / 1048576.0
                  << " cuda_total_mib=" << memory_decode.cuda_total_bytes / 1048576.0
                  << " host_rss_mib=" << memory_decode.host_rss_bytes / 1048576.0
                  << " host_peak_rss_mib=" << memory_decode.host_peak_rss_bytes / 1048576.0
                  << " cuda_used_delta_mib=" << (static_cast<double>(memory_decode.cuda_used_bytes) -
                                                   static_cast<double>(memory_prefill.cuda_used_bytes)) / 1048576.0
                  << " host_prefill_rss_mib=" << memory_prefill.host_rss_bytes / 1048576.0 << '\n';
        const bool parity = pre_metrics.top1_native == pre_metrics.top1_ref && dec_metrics.top1_native == dec_metrics.top1_ref;
        std::cout << "parity_top1=" << (parity ? "PASS" : "HOLD") << '\n';
        check(cudaFree(d_pre), "free prefill logits");
        check(cudaFree(d_repeat), "free repeat logits");
        check(cudaFree(d_dec), "free decode logits");
        for (auto ptr : layer_outputs) check(cudaFree(ptr), "free layer-boundary output");
        for (auto ptr : debug_buffers) check(cudaFree(ptr), "free validation capture");
        return deterministic && parity ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "QWEN38_FULL_TEXT_TEST_STATUS: FAIL: " << e.what() << '\n';
        return 1;
    }
}

#include "homeengine/qwen35_text_model.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace homeengine;

void cuda_ok(cudaError_t s, const char* what) {
    if (s != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(s));
    }
}

struct TensorStats {
    double cosine = 0.0;
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
    bool has_nonfinite = false;
};

template <typename T>
float to_f32(T v);

template <>
float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
float to_f32<float>(float v) {
    return v;
}

template <typename T>
TensorStats compare_vecs(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("vector size mismatch in compare_vecs");
    }
    TensorStats s;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    double err = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float fa = to_f32(a[i]);
        const float fb = to_f32(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            s.has_nonfinite = true;
        }
        const double da = static_cast<double>(fa);
        const double db = static_cast<double>(fb);
        dot += da * db;
        na += da * da;
        nb += db * db;
        const double d = da - db;
        err += d * d;
        s.max_abs = std::max(s.max_abs, std::abs(fa - fb));
    }
    if (na == 0.0 && nb == 0.0) {
        s.cosine = 1.0;
        s.rel_l2 = 0.0;
    } else {
        s.cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        s.rel_l2 = std::sqrt(err) / (std::sqrt(nb) + 1e-12);
    }
    return s;
}

int argmax_bf16(const std::vector<__nv_bfloat16>& logits) {
    float best = -std::numeric_limits<float>::infinity();
    int best_id = -1;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float f = __bfloat162float(logits[i]);
        if (f > best) {
            best = f;
            best_id = static_cast<int>(i);
        }
    }
    return best_id;
}

struct StateSnapshot {
    std::vector<__nv_bfloat16> logits;
    std::array<std::vector<std::vector<__nv_bfloat16>>, 2> gdn_conv;
    std::array<std::vector<std::vector<float>>, 2> gdn_rec;
    std::array<std::vector<std::vector<__nv_bfloat16>>, 2> k_caches;
    std::array<std::vector<std::vector<__nv_bfloat16>>, 2> v_caches;
};

std::vector<int> top_k_bf16(const std::vector<__nv_bfloat16>& logits, std::size_t k) {
    std::vector<int> ids(logits.size());
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>(i);
    std::partial_sort(ids.begin(), ids.begin() + std::min(k, ids.size()), ids.end(),
                      [&](int a, int b) {
                          return __bfloat162float(logits[static_cast<std::size_t>(a)]) >
                                 __bfloat162float(logits[static_cast<std::size_t>(b)]);
                      });
    ids.resize(std::min(k, ids.size()));
    return ids;
}

void report_snapshot_metrics(const char* label,
                             const StateSnapshot& ref,
                             const StateSnapshot& cand) {
    const auto logits = compare_vecs(cand.logits, ref.logits);
    const auto top_ref = top_k_bf16(ref.logits, 5);
    const auto top_cand = top_k_bf16(cand.logits, 5);
    std::size_t top5_common = 0;
    for (const int id : top_cand) {
        if (std::find(top_ref.begin(), top_ref.end(), id) != top_ref.end()) ++top5_common;
    }

    double min_conv_cos = 1.0, min_rec_cos = 1.0;
    double max_conv_rel_l2 = 0.0, max_rec_rel_l2 = 0.0;
    float max_conv_abs = 0.0f, max_rec_abs = 0.0f;
    bool state_nonfinite = false;
    for (int r = 0; r < 2; ++r) {
        const auto sr = static_cast<std::size_t>(r);
        for (std::size_t i = 0; i < ref.gdn_conv[sr].size(); ++i) {
            const auto conv = compare_vecs(cand.gdn_conv[sr][i], ref.gdn_conv[sr][i]);
            const auto rec = compare_vecs(cand.gdn_rec[sr][i], ref.gdn_rec[sr][i]);
            state_nonfinite = state_nonfinite || conv.has_nonfinite || rec.has_nonfinite;
            min_conv_cos = std::min(min_conv_cos, conv.cosine);
            min_rec_cos = std::min(min_rec_cos, rec.cosine);
            max_conv_rel_l2 = std::max(max_conv_rel_l2, conv.rel_l2);
            max_rec_rel_l2 = std::max(max_rec_rel_l2, rec.rel_l2);
            max_conv_abs = std::max(max_conv_abs, conv.max_abs);
            max_rec_abs = std::max(max_rec_abs, rec.max_abs);
        }
    }
    if (logits.has_nonfinite || state_nonfinite) {
        throw std::runtime_error(std::string(label) + " contains nonfinite logits or GDN state");
    }
    std::cout << std::fixed << std::setprecision(6)
              << "METRICS," << label
              << ",logit_cos=" << logits.cosine
              << ",logit_rel_l2=" << logits.rel_l2
              << ",logit_max_abs=" << logits.max_abs
              << ",top1=" << argmax_bf16(cand.logits) << "/" << argmax_bf16(ref.logits)
              << ",top5_overlap=" << top5_common << "/5"
              << ",min_conv_cos=" << min_conv_cos
              << ",max_conv_rel_l2=" << max_conv_rel_l2
              << ",max_conv_abs=" << max_conv_abs
              << ",min_rec_cos=" << min_rec_cos
              << ",max_rec_rel_l2=" << max_rec_rel_l2
              << ",max_rec_abs=" << max_rec_abs << '\n';
}

std::vector<__nv_bfloat16> copy_logits_d2h(const void* d_logits, int vocab_size) {
    std::vector<__nv_bfloat16> host(static_cast<std::size_t>(vocab_size));
    cuda_ok(cudaSetDevice(0), "set device 0 for logits D2H");
    cuda_ok(cudaMemcpy(host.data(), d_logits, host.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
            "copy logits D2H");
    return host;
}

template <typename T>
std::vector<T> copy_tensor_d2h(const cuda::DeviceTensor& t, std::size_t elem_count = 0) {
    const std::size_t n = (elem_count == 0) ? t.numel() : elem_count;
    std::vector<T> host(n);
    if (n == 0) return host;
    cuda_ok(cudaSetDevice(t.device()), "set device for tensor D2H");
    cuda_ok(cudaMemcpy(host.data(), t.data(), n * sizeof(T), cudaMemcpyDeviceToHost),
            "copy DeviceTensor D2H");
    return host;
}

StateSnapshot capture_snapshot(const runtime::Qwen35DenseTextState& state,
                               const void* d_logits,
                               int vocab_size,
                               int visible_tokens) {
    StateSnapshot snap;
    snap.logits = copy_logits_d2h(d_logits, vocab_size);
    const std::size_t kv_elems = static_cast<std::size_t>(visible_tokens) * 2 * 256;
    for (int r = 0; r < 2; ++r) {
        const auto sr = static_cast<std::size_t>(r);
        const auto& conv_vec = (r == 0) ? state.gdn_conv_states : state.tp1_gdn_conv_states;
        const auto& rec_vec = (r == 0) ? state.gdn_recurrent_states : state.tp1_gdn_recurrent_states;
        const auto& k_vec = (r == 0) ? state.attention_k_caches : state.tp1_attention_k_caches;
        const auto& v_vec = (r == 0) ? state.attention_v_caches : state.tp1_attention_v_caches;
        snap.gdn_conv[sr].resize(conv_vec.size());
        snap.gdn_rec[sr].resize(rec_vec.size());
        for (std::size_t i = 0; i < conv_vec.size(); ++i) {
            snap.gdn_conv[sr][i] = copy_tensor_d2h<__nv_bfloat16>(conv_vec[i]);
            snap.gdn_rec[sr][i] = copy_tensor_d2h<float>(rec_vec[i]);
        }
        snap.k_caches[sr].resize(k_vec.size());
        snap.v_caches[sr].resize(v_vec.size());
        for (std::size_t i = 0; i < k_vec.size(); ++i) {
            snap.k_caches[sr][i] = copy_tensor_d2h<__nv_bfloat16>(k_vec[i], kv_elems);
            snap.v_caches[sr][i] = copy_tensor_d2h<__nv_bfloat16>(v_vec[i], kv_elems);
        }
    }
    return snap;
}

void verify_zero_initial_gdn_state(const runtime::Qwen35DenseTextState& state, const char* label) {
    if (state.sequence_length != 0) {
        throw std::runtime_error(std::string(label) + " expected an initial sequence length of zero");
    }
    for (int r = 0; r < 2; ++r) {
        const auto& conv_vec = (r == 0) ? state.gdn_conv_states : state.tp1_gdn_conv_states;
        const auto& rec_vec = (r == 0) ? state.gdn_recurrent_states : state.tp1_gdn_recurrent_states;
        for (const auto& tensor : conv_vec) {
            for (const auto v : copy_tensor_d2h<__nv_bfloat16>(tensor)) {
                if (__bfloat162float(v) != 0.0f) {
                    throw std::runtime_error(std::string(label) + " expected zero initial GDN convolution state");
                }
            }
        }
        for (const auto& tensor : rec_vec) {
            for (const float v : copy_tensor_d2h<float>(tensor)) {
                if (v != 0.0f) {
                    throw std::runtime_error(std::string(label) + " expected zero initial GDN recurrent state");
                }
            }
        }
    }
}

void verify_snapshots_equal(const char* label,
                            const StateSnapshot& ref,
                            const StateSnapshot& cand,
                            double min_logit_cos,
                            double min_state_cos) {
    const auto lcmp = compare_vecs(cand.logits, ref.logits);
    const int top1_ref = argmax_bf16(ref.logits);
    const int top1_cand = argmax_bf16(cand.logits);
    if (lcmp.has_nonfinite || lcmp.cosine < min_logit_cos || top1_ref != top1_cand) {
        throw std::runtime_error(
            std::string(label) + " logit mismatch: cos=" + std::to_string(lcmp.cosine) +
            " max_abs=" + std::to_string(lcmp.max_abs) +
            " top1=" + std::to_string(top1_cand) + " vs " + std::to_string(top1_ref));
    }

    double min_conv_cos = 1.0;
    double min_rec_cos = 1.0;
    double min_k_cos = 1.0;
    double min_v_cos = 1.0;
    for (int r = 0; r < 2; ++r) {
        const auto sr = static_cast<std::size_t>(r);
        for (std::size_t i = 0; i < ref.gdn_conv[sr].size(); ++i) {
            const auto cc = compare_vecs(cand.gdn_conv[sr][i], ref.gdn_conv[sr][i]);
            const auto rc = compare_vecs(cand.gdn_rec[sr][i], ref.gdn_rec[sr][i]);
            if (cc.has_nonfinite || rc.has_nonfinite) {
                throw std::runtime_error(std::string(label) + " nonfinite GDN state");
            }
            min_conv_cos = std::min(min_conv_cos, cc.cosine);
            min_rec_cos = std::min(min_rec_cos, rc.cosine);
        }
        for (std::size_t i = 0; i < ref.k_caches[sr].size(); ++i) {
            const auto kc = compare_vecs(cand.k_caches[sr][i], ref.k_caches[sr][i]);
            const auto vc = compare_vecs(cand.v_caches[sr][i], ref.v_caches[sr][i]);
            if (kc.has_nonfinite || vc.has_nonfinite) {
                throw std::runtime_error(std::string(label) + " nonfinite KV cache");
            }
            min_k_cos = std::min(min_k_cos, kc.cosine);
            min_v_cos = std::min(min_v_cos, vc.cosine);
        }
    }
    if (min_conv_cos < min_state_cos || min_rec_cos < min_state_cos ||
        min_k_cos < min_state_cos || min_v_cos < min_state_cos) {
        throw std::runtime_error(
            std::string(label) + " state mismatch: conv_cos=" + std::to_string(min_conv_cos) +
            " rec_cos=" + std::to_string(min_rec_cos) +
            " k_cos=" + std::to_string(min_k_cos) +
            " v_cos=" + std::to_string(min_v_cos));
    }

    std::cout << "CHECK," << label
              << ",logit_cos=" << std::fixed << std::setprecision(6) << lcmp.cosine
              << ",logit_max_abs=" << lcmp.max_abs
              << ",top1=" << top1_cand << "/" << top1_ref
              << ",min_conv_cos=" << min_conv_cos
              << ",min_rec_cos=" << min_rec_cos
              << ",min_k_cos=" << min_k_cos
              << ",min_v_cos=" << min_v_cos << '\n';
}

std::vector<std::int32_t> make_prompt(const std::vector<std::int32_t>& seed, int len, int shift = 0) {
    std::vector<std::int32_t> out(static_cast<std::size_t>(len));
    for (int i = 0; i < len; ++i) {
        out[static_cast<std::size_t>(i)] =
            seed[static_cast<std::size_t>(i + shift) % seed.size()];
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path checkpoint;
        bool sanitizer_fast = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--checkpoint" && i + 1 < argc) {
                checkpoint = argv[++i];
            } else if (arg == "--sanitizer-fast") {
                sanitizer_fast = true;
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
        }
        if (checkpoint.empty()) {
            std::cout << "prefill_cuda_graph_test: skipped (pass --checkpoint or set HOMEENGINE_EXL3_MODEL_DIR)\n";
            return 0;
        }

        const auto info = runtime::inspect_qwen38_checkpoint(checkpoint);
        runtime::Qwen35DenseTextModelConfig cfg;
        cfg.model.checkpoint_dir = checkpoint;
        cfg.model.hidden_size = info.hidden_size;
        cfg.model.intermediate_size = info.intermediate_size;
        cfg.model.vocab_size = info.vocab_size;
        cfg.model.num_hidden_layers = info.num_hidden_layers;
        cfg.model.num_attention_heads = info.num_attention_heads;
        cfg.model.num_key_value_heads = info.num_key_value_heads;
        cfg.model.head_dim = info.head_dim;
        cfg.model.linear_num_key_heads = info.linear_num_key_heads;
        cfg.model.linear_key_head_dim = info.linear_key_head_dim;
        cfg.model.linear_num_value_heads = info.linear_num_value_heads;
        cfg.model.linear_value_head_dim = info.linear_value_head_dim;
        cfg.model.linear_conv_kernel_dim = info.linear_conv_kernel_dim;
        cfg.model.rms_norm_eps = info.rms_norm_eps;
        cfg.max_seq_len = sanitizer_fast ? 4096 : 8192;
        cfg.max_forward_tokens = 2048;
        cfg.max_batch_size = 1;
        cfg.device_id = 0;
        cfg.enable_tp2 = true;
        cfg.tp_devices = {0, 1};
        cfg.enable_w6a8_otf = true;
        cfg.enable_w6a8_temp_i8_prefill = false;
        cfg.force_w6a8_opt3a_prefill = true;
        cfg.enable_sage_sm86_prefill = true;
        cfg.enable_splitkv_decode = true;
        cfg.enable_concurrent_rope_profiles = true;
        cfg.enable_prefill_cuda_graph = false;

        void* d_logits = nullptr;
        cuda_ok(cudaSetDevice(0), "set device 0");
        cuda_ok(cudaMalloc(&d_logits, static_cast<std::size_t>(info.vocab_size) * sizeof(__nv_bfloat16)),
                "allocate d_logits");

        const std::vector<std::int32_t> seed_a{
            248045, 846, 198, 814, 20139, 2923, 539, 2923, 1204, 32449,
            25204, 9237, 8948, 23, 5979, 44896, 13771, 942, 3349, 3992,
            1558, 829, 7320, 13, 248046, 198, 248045, 74455, 198};
        const std::vector<std::int32_t> seed_b{
            128000, 791, 1893, 315, 279, 5780, 315, 11819, 374, 311,
            3488, 264, 4221, 311, 279, 3485, 13, 198, 128001, 40,
            649, 1505, 420, 1495, 11, 477, 539, 30, 198};

        const auto p2k_a = make_prompt(seed_a, 2048);
        StateSnapshot snap_wy_2k;
        {
            auto wy_cfg = cfg;
            wy_cfg.gdn_prefill_backend = runtime::GdnPrefillBackend::Auto;
            runtime::Qwen35DenseTextModel wy_model(std::move(wy_cfg));
            wy_model.load();
            if (!wy_model.using_gdn_wy_prefill() || !wy_model.using_sage_int8_sm86_prefill()) {
                throw std::runtime_error("expected eager auto dispatch to resolve GDN WY v4 and Sage INT8");
            }
            if (wy_model.resolved_kv_cache_backend() != runtime::KvCacheBackend::ContiguousBf16) {
                throw std::runtime_error("expected contiguous BF16 KV cache");
            }
            auto wy_state = wy_model.create_state(1, wy_model.config().max_seq_len);
            verify_zero_initial_gdn_state(wy_state, "eager WY");
            wy_model.forward_batched(p2k_a, 1, 2048, wy_state, d_logits, true, nullptr);
            const auto& calls = wy_model.last_stage_timings();
            if (calls.exl3_w6a8_opt3a_calls == 0 || calls.exl3_temp_i8_calls != 0 ||
                calls.exl3_fp16_fallback_calls != 0) {
                throw std::runtime_error("eager WY control did not execute EXL3 opt3a exclusively");
            }
            std::cout << "BACKENDS,eager_wy,gdn=wy_v4,exl3=opt3a,opt3a_calls="
                      << calls.exl3_w6a8_opt3a_calls << ",temp_i8_calls=" << calls.exl3_temp_i8_calls << '\n';
            snap_wy_2k = capture_snapshot(wy_state, d_logits, info.vocab_size, 2048);
        }

        cfg.gdn_prefill_backend = runtime::GdnPrefillBackend::RecurrenceFp32;
        runtime::Qwen35DenseTextModel model(std::move(cfg));
        model.load();
        if (model.prefill_cuda_graph_enabled()) {
            throw std::runtime_error("enable_prefill_cuda_graph must default to false");
        }
        if (!model.using_sage_int8_sm86_prefill()) {
            throw std::runtime_error("expected SageAttention INT8 SM86 active");
        }
        if (model.using_gdn_wy_prefill() ||
            model.resolved_gdn_prefill_backend() != runtime::GdnPrefillBackend::RecurrenceFp32) {
            throw std::runtime_error("eager/graph control must resolve GDN FP32 recurrence");
        }
        if (model.resolved_kv_cache_backend() != runtime::KvCacheBackend::ContiguousBf16) {
            throw std::runtime_error("expected contiguous BF16 KV cache");
        }
        std::cout << "CONFIG,tp=2,devices=0/1,kv=contiguous_bf16,attention=sage_int8_sm86"
                  << ",max_seq_len=" << model.config().max_seq_len
                  << ",max_forward_tokens=" << model.config().max_forward_tokens
                  << ",chunk_tokens=2048,rope=eager_native,graph_capture=per-test\n";

        if (sanitizer_fast) {
            auto st = model.create_state(1, 4096);
            model.warmup_prefill_cuda_graph(st);
            model.set_prefill_cuda_graph_enabled(true);
            const auto p4k = make_prompt(seed_a, 4096);
            model.forward_batched(p4k, 1, 4096, st, d_logits, true, nullptr);
            const auto logits_4k = copy_logits_d2h(d_logits, info.vocab_size);
            if (argmax_bf16(logits_4k) < 0) {
                throw std::runtime_error("sanitizer_fast: invalid argmax");
            }
            const auto p29 = make_prompt(seed_b, 29);
            st.reset();
            model.forward_batched(p29, 1, 29, st, d_logits, true, nullptr);
            const auto stats = model.prefill_cuda_graph_stats();
            if (stats.graph_captures != 1 || stats.graph_replays != 2 || stats.fallback_chunks != 1) {
                throw std::runtime_error("unexpected sanitizer_fast graph stats");
            }
            cudaFree(d_logits);
            std::cout << "PREFILL_CUDA_GRAPH_TEST_STATUS: PASS mode=sanitizer_fast"
                      << " captures=" << stats.graph_captures
                      << " replays=" << stats.graph_replays
                      << " fallbacks=" << stats.fallback_chunks
                      << " vram_delta_mib=" << std::fixed << std::setprecision(2)
                      << (stats.graph_vram_delta_bytes[0] / (1024.0 * 1024.0)) << "/"
                      << (stats.graph_vram_delta_bytes[1] / (1024.0 * 1024.0)) << '\n';
            return 0;
        }

        // 1. Classical reference snapshots.
        const auto p8k_a = make_prompt(seed_a, 8192);
        const auto p2k_b = make_prompt(seed_b, 2048, 3);
        const auto p29 = make_prompt(seed_a, 29);
        const auto p2500 = make_prompt(seed_b, 2500);

        auto st_ref_2k = model.create_state(1, 8192);
        verify_zero_initial_gdn_state(st_ref_2k, "eager recurrence");
        model.forward_batched(p2k_a, 1, 2048, st_ref_2k, d_logits, true, nullptr);
        const auto snap_ref_2k = capture_snapshot(st_ref_2k, d_logits, info.vocab_size, 2048);
        const auto& eager_calls = model.last_stage_timings();
        if (eager_calls.exl3_w6a8_opt3a_calls == 0 || eager_calls.exl3_temp_i8_calls != 0 ||
            eager_calls.exl3_fp16_fallback_calls != 0) {
            throw std::runtime_error("eager recurrence control did not execute EXL3 opt3a exclusively");
        }
        std::cout << "BACKENDS,eager_recurrence,gdn=recurrence_fp32,exl3=opt3a,opt3a_calls="
                  << eager_calls.exl3_w6a8_opt3a_calls << ",temp_i8_calls=" << eager_calls.exl3_temp_i8_calls << '\n';
        report_snapshot_metrics("eager_wy_v4_vs_recurrence_fp32", snap_ref_2k, snap_wy_2k);

        auto st_ref_8k = model.create_state(1, 8192);
        model.forward_batched(p8k_a, 1, 8192, st_ref_8k, d_logits, true, nullptr);
        const auto snap_ref_8k = capture_snapshot(st_ref_8k, d_logits, info.vocab_size, 8192);

        auto st_ref_b = model.create_state(1, 8192);
        model.forward_batched(p2k_b, 1, 2048, st_ref_b, d_logits, true, nullptr);
        const auto snap_ref_b = capture_snapshot(st_ref_b, d_logits, info.vocab_size, 2048);

        auto st_ref_yarn = model.create_state(1, 8192, runtime::RopeProfile::Yarn2);
        model.forward_batched(p2k_a, 1, 2048, st_ref_yarn, d_logits, true, nullptr);
        const auto snap_ref_yarn = capture_snapshot(st_ref_yarn, d_logits, info.vocab_size, 2048);

        auto st_ref_nz = model.create_state(1, 8192);
        model.forward_batched(p29, 1, 29, st_ref_nz, d_logits, true, nullptr);
        model.forward_batched(p2k_b, 1, 2048, st_ref_nz, d_logits, true, nullptr);
        const auto snap_ref_nz = capture_snapshot(st_ref_nz, d_logits, info.vocab_size, 2077);

        auto st_ref_2500 = model.create_state(1, 8192);
        model.forward_batched(p2500, 1, 2500, st_ref_2500, d_logits, true, nullptr);
        const auto snap_ref_2500 = capture_snapshot(st_ref_2500, d_logits, info.vocab_size, 2500);

        // 2. Capture & validate reusable Prefill CUDA Graph.
        auto st_graph = model.create_state(1, 8192);
        model.warmup_prefill_cuda_graph(st_graph);
        verify_zero_initial_gdn_state(st_graph, "CUDA Graph recurrence");
        model.set_prefill_cuda_graph_enabled(true);

        const auto cap_stats = model.prefill_cuda_graph_stats();
        std::cout << std::fixed << std::setprecision(2)
                  << "GRAPH_CAPTURE,nodes_per_rank=" << cap_stats.nodes_per_rank
                  << ",mutable_nodes_per_rank=" << cap_stats.mutable_nodes_per_rank
                  << ",capture_ms=" << cap_stats.capture_ms
                  << ",instantiate_ms=" << cap_stats.instantiate_ms
                  << ",vram_delta_mib=" << (cap_stats.graph_vram_delta_bytes[0] / (1024.0 * 1024.0))
                  << "/" << (cap_stats.graph_vram_delta_bytes[1] / (1024.0 * 1024.0)) << '\n';
        if (cap_stats.graph_vram_delta_bytes[0] > runtime::PrefillCudaGraphCache::kMaxVramBudgetBytesPerGpu ||
            cap_stats.graph_vram_delta_bytes[1] > runtime::PrefillCudaGraphCache::kMaxVramBudgetBytesPerGpu) {
            throw std::runtime_error("graph VRAM delta exceeded 256 MiB/GPU budget");
        }

        // 2K replay on st_graph.
        model.forward_batched(p2k_a, 1, 2048, st_graph, d_logits, true, nullptr);
        const auto snap_g_2k = capture_snapshot(st_graph, d_logits, info.vocab_size, 2048);
        const auto& graph_calls = model.last_stage_timings();
        if (graph_calls.exl3_w6a8_opt3a_calls == 0 || graph_calls.exl3_temp_i8_calls != 0 ||
            graph_calls.exl3_fp16_fallback_calls != 0) {
            throw std::runtime_error("CUDA Graph control did not execute EXL3 opt3a exclusively");
        }
        std::cout << "BACKENDS,graph_recurrence,gdn=recurrence_fp32,exl3=opt3a,opt3a_calls="
                  << graph_calls.exl3_w6a8_opt3a_calls << ",temp_i8_calls="
                  << graph_calls.exl3_temp_i8_calls << '\n';
        report_snapshot_metrics("graph_recurrence_fp32_vs_eager_recurrence_fp32", snap_ref_2k, snap_g_2k);
        verify_snapshots_equal("graph_2k", snap_ref_2k, snap_g_2k, 0.99999, 0.99999);

        // One eager decode step after graph replay must preserve recurrent and KV state.
        const std::vector<std::int32_t> decode_token{seed_b.front()};
        model.forward_batched(decode_token, 1, 1, st_ref_2k, d_logits, true, nullptr);
        const auto snap_decode_ref = capture_snapshot(st_ref_2k, d_logits, info.vocab_size, 2049);
        model.forward_batched(decode_token, 1, 1, st_graph, d_logits, true, nullptr);
        const auto snap_decode_graph = capture_snapshot(st_graph, d_logits, info.vocab_size, 2049);
        report_snapshot_metrics("decode_after_graph_replay", snap_decode_ref, snap_decode_graph);
        verify_snapshots_equal("decode_after_graph_replay", snap_decode_ref, snap_decode_graph,
                               0.99999, 0.99999);

        // 8K multi-chunk replay (4 chunks: past_len 0->2048->4096->6144) after reset.
        st_graph.reset();
        model.forward_batched(p8k_a, 1, 8192, st_graph, d_logits, true, nullptr);
        const auto snap_g_8k = capture_snapshot(st_graph, d_logits, info.vocab_size, 8192);
        verify_snapshots_equal("graph_8k_multichunk", snap_ref_8k, snap_g_8k, 0.99999, 0.99999);

        // Separate state instance & distinct prompt.
        auto st_graph_b = model.create_state(1, 8192);
        model.forward_batched(p2k_b, 1, 2048, st_graph_b, d_logits, true, nullptr);
        const auto snap_g_b = capture_snapshot(st_graph_b, d_logits, info.vocab_size, 2048);
        verify_snapshots_equal("graph_distinct_state_prompt", snap_ref_b, snap_g_b, 0.99999, 0.99999);

        // YaRN2 RoPE profile on the SAME captured graph.
        auto st_graph_yarn = model.create_state(1, 8192, runtime::RopeProfile::Yarn2);
        model.forward_batched(p2k_a, 1, 2048, st_graph_yarn, d_logits, true, nullptr);
        const auto snap_g_yarn = capture_snapshot(st_graph_yarn, d_logits, info.vocab_size, 2048);
        verify_snapshots_equal("graph_yarn2_rope", snap_ref_yarn, snap_g_yarn, 0.99999, 0.99999);

        // Non-zero past_len=29 + 2048-token graph replay (tests GlobalMean at non-aligned past_len).
        auto st_graph_nz = model.create_state(1, 8192);
        model.forward_batched(p29, 1, 29, st_graph_nz, d_logits, true, nullptr);
        model.forward_batched(p2k_b, 1, 2048, st_graph_nz, d_logits, true, nullptr);
        const auto snap_g_nz = capture_snapshot(st_graph_nz, d_logits, info.vocab_size, 2077);
        verify_snapshots_equal("graph_nonzero_past29", snap_ref_nz, snap_g_nz, 0.99999, 0.99999);

        // Mixed 2500-token prefill (2048 graph chunk + 452 fallback chunk).
        auto st_graph_2500 = model.create_state(1, 8192);
        model.forward_batched(p2500, 1, 2500, st_graph_2500, d_logits, true, nullptr);
        const auto snap_g_2500 = capture_snapshot(st_graph_2500, d_logits, info.vocab_size, 2500);
        verify_snapshots_equal("graph_2500_with_tail_fallback", snap_ref_2500, snap_g_2500, 0.99999, 0.99999);

        const auto end_stats = model.prefill_cuda_graph_stats();
        std::cout << "GRAPH_SUMMARY,captures=" << end_stats.graph_captures
                  << ",replays=" << end_stats.graph_replays
                  << ",fallbacks=" << end_stats.fallback_chunks
                  << ",total_node_updates=" << end_stats.total_node_updates
                  << ",last_prep_update_ms=" << end_stats.last_prep_update_ms << '\n';
        if (end_stats.graph_captures != 1) {
            throw std::runtime_error("expected exactly 1 reusable graph capture across all replays");
        }
        if (end_stats.graph_replays != 9 || end_stats.fallback_chunks != 4) {
            throw std::runtime_error("unexpected replay/fallback count");
        }

        cudaFree(d_logits);
        std::cout << "PREFILL_CUDA_GRAPH_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "PREFILL_CUDA_GRAPH_TEST_STATUS: FAIL: " << e.what() << '\n';
        return 1;
    }
}

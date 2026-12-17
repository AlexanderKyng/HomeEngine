#include "homeengine/qwen4_looped_backend.hpp"
#include "homeengine/state_row_exchange.hpp"

#include "homeengine/lora_adapter.hpp"
#include "homeengine/lora_forward.hpp"
#include "homeengine/lora_policy.hpp"

#include "homeengine/chat_worker.hpp"
#include "homeengine/gpu_readout_sampler.hpp"
#include "homeengine/json.hpp"
#include "homeengine/looped_qwen4.hpp"
#include "homeengine/looped_qwen4_runtime.hpp"
#include "homeengine/looped_qwen4_tp2.hpp"
#include "homeengine/model_loader.hpp"
#include "homeengine/nvlink_all_reduce.hpp"
#include "homeengine/nvtx_profile.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qwen38_checkpoint.hpp"
#include "homeengine/qwen38_flash_next_model.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace homeengine::server {

namespace {

using namespace homeengine;
using looped::ILoopRange;
using looped::LoopedQwen4Adapter;
using looped::LoopedQwen4LoopConfig;
using looped::LoopedQwen4Tp2Config;
using looped::LoopedQwen4Tp2Executor;
using runtime::CheckpointStore;
using runtime::MultiLayerConfig;

void cuda_check(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("qwen4_looped_backend CUDA error at ") + op + ": " +
                                 cudaGetErrorString(status));
}

// The decode graph can end on a device argmax instead of a full-vocabulary D2H.
// HOMEENGINE_GPU_READOUT=0 restores the host readout for A/B work.

bool gpu_readout_enabled() {
    const char* raw = std::getenv("HOMEENGINE_GPU_READOUT");
    if (raw == nullptr || *raw == '\0') return true;
    return std::string_view(raw) != "0";
}

// Ceiling on the candidate width the device sampler reserves; it matches the widest
// capture a request may ask for.
constexpr int kMaxCapturedCandidates = 64;

// Turns both ranks' sampler output into one token and the log-probability the actor
// contract asks for. `log_z` is the normaliser of the *retained* support, which is the
// whole row when no top-k is requested and the kept candidates otherwise -- exactly the
// set the host sampler renormalises over.
struct ResolvedSample {
    std::int32_t token_id = -1;
    double log_z = 0.0;
    int kept = 0;
    cuda::GpuReadoutCandidate candidates[2 * kMaxCapturedCandidates];
};

// `row` selects one logits row of a multi-row sampler; the single-sequence path is row 0.
bool resolve_sample(const cuda::GpuSampler& rank0,
                    const cuda::GpuSampler& rank1,
                    const IServingBackend::NextTokenRequest& req,
                    std::uint64_t draw_nonce,
                    IServingBackend::NextTokenResult& out,
                    int row = 0) {
    const int width = rank0.max_top_k();
    if (rank1.max_top_k() != width) return false;
    if (row < 0 || row >= rank0.max_rows() || row >= rank1.max_rows()) return false;
    const auto& info0 = rank0.host_sample_info(row);
    const auto& info1 = rank1.host_sample_info(row);
    const auto stats = cuda::merge_row_stats(&info0.stats, &info1.stats);
    if (!(stats.sum_exp > 0.0f)) return false;
    const double row_log_z =
        static_cast<double>(stats.max_score) + std::log(static_cast<double>(stats.sum_exp));

    ResolvedSample resolved;
    for (int rank = 0; rank < 2; ++rank) {
        const cuda::GpuSampler& sampler = rank == 0 ? rank0 : rank1;
        for (int i = 0; i < width; ++i) {
            const auto& item = sampler.host_result(row)[i];
            if (item.token_id < 0) continue;
            resolved.candidates[resolved.kept++] = item;
        }
    }
    std::stable_sort(resolved.candidates, resolved.candidates + resolved.kept,
                     [](const cuda::GpuReadoutCandidate& a, const cuda::GpuReadoutCandidate& b) {
                         if (a.value != b.value) return a.value > b.value;
                         return a.token_id < b.token_id;
                     });

    // Greedy is a point mass: the merged whole-row draw is the argmax, and neither the
    // support nor the normaliser changes that.
    const bool greedy = req.temperature <= 0.0f;
    if (greedy) {
        std::int32_t token = resolved.kept > 0 ? resolved.candidates[0].token_id : -1;
        if (info0.drawn_score > info1.drawn_score) token = info0.drawn_id;
        else if (info1.drawn_score > info0.drawn_score) token = info1.drawn_id;
        else token = std::min(info0.drawn_id, info1.drawn_id);
        if (token < 0) return false;
        out.token_id = token;
        out.processed_logprob = 0.0f;
        out.top.clear();
        if (req.capture_top_k > 0) out.top.push_back({token, 0.0f});
        return true;
    }

    const int keep = req.top_k > 0 ? std::min(req.top_k, resolved.kept) : resolved.kept;
    if (keep <= 0) return false;
    // Truncated support logs a normaliser over the kept candidates; an untruncated one
    // uses the whole-row reduction the device already produced.
    double log_z = row_log_z;
    if (req.top_k > 0) {
        const double peak = static_cast<double>(resolved.candidates[0].value) /
                            static_cast<double>(req.temperature);
        double sum = 0.0;
        for (int i = 0; i < keep; ++i) {
            sum += std::exp(static_cast<double>(resolved.candidates[i].value) /
                                static_cast<double>(req.temperature) -
                            peak);
        }
        log_z = peak + std::log(sum);
    }
    resolved.log_z = log_z;

    std::int32_t token = -1;
    if (req.top_k > 0) {
        // The retained support is the top-k, so the draw has to walk that set rather
        // than the whole row.
        cuda::GpuSamplerParams params{};
        params.temperature = req.temperature;
        params.top_k = req.top_k;
        params.top_p = 1.0f;
        params.mode = cuda::kGpuSamplerStochastic;
        std::uint64_t rng = draw_nonce | 1u;
        token = cuda::sample_from_candidates(resolved.candidates, resolved.kept, nullptr, 0, params,
                                             rng);
    } else {
        // Full support: the device draw over the perturbed row already is a categorical
        // sample of softmax(logits / T), so both ranks merge with one comparison.
        if (info0.drawn_score > info1.drawn_score) token = info0.drawn_id;
        else if (info1.drawn_score > info0.drawn_score) token = info1.drawn_id;
        else token = std::min(info0.drawn_id, info1.drawn_id);
    }
    if (token < 0) return false;

    out.token_id = token;
    out.top.clear();
    const float inv_temperature = 1.0f / req.temperature;
    if (req.capture_top_k > 0) {
        const int count = std::min(req.capture_top_k, resolved.kept);
        out.top.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            out.top.push_back({resolved.candidates[i].token_id,
                               static_cast<float>(
                                   static_cast<double>(resolved.candidates[i].value) * inv_temperature -
                                   log_z)});
        }
    }
    if (req.capture_logprob) {
        // The drawn token sits outside the candidate list whenever the whole row is in
        // the support, and its own logit travelled back with the draw.
        double logit = 0.0;
        bool found = false;
        if (req.top_k <= 0) {
            logit = static_cast<double>(token == info0.drawn_id ? info0.drawn_logit
                                                                : info1.drawn_logit);
            found = true;
        } else {
            for (int i = 0; i < resolved.kept; ++i) {
                if (resolved.candidates[i].token_id == token) {
                    logit = static_cast<double>(resolved.candidates[i].value);
                    found = true;
                    break;
                }
            }
        }
        if (!found) return false;
        out.processed_logprob = static_cast<float>(logit * inv_temperature - log_z);
    }
    return true;
}

bool resolve_scored_token(const cuda::GpuSampler& rank0,
                          const cuda::GpuSampler& rank1,
                          const IServingBackend::ScoreTokenRequest& req,
                          training::TokenScore& out,
                          int row = 0) {
    const int width = rank0.max_top_k();
    if (rank1.max_top_k() != width) return false;
    if (row < 0 || row >= rank0.max_rows() || row >= rank1.max_rows()) return false;
    const auto& info0 = rank0.host_sample_info(row);
    const auto& info1 = rank1.host_sample_info(row);
    if ((info0.target_found ^ info1.target_found) != 1) return false;

    const float target_logit = info0.target_found ? info0.target_logit : info1.target_logit;
    const auto raw_stats = cuda::merge_row_stats(&info0.raw_stats, &info1.raw_stats);
    if (!(raw_stats.sum_exp > 0.0f)) return false;
    const double raw_log_z =
        static_cast<double>(raw_stats.max_score) + std::log(static_cast<double>(raw_stats.sum_exp));

    ResolvedSample resolved;
    for (int rank = 0; rank < 2; ++rank) {
        const cuda::GpuSampler& sampler = rank == 0 ? rank0 : rank1;
        for (int i = 0; i < width; ++i) {
            const auto& item = sampler.host_result(row)[i];
            if (item.token_id < 0) continue;
            resolved.candidates[resolved.kept++] = item;
        }
    }
    std::stable_sort(resolved.candidates, resolved.candidates + resolved.kept,
                     [](const cuda::GpuReadoutCandidate& a, const cuda::GpuReadoutCandidate& b) {
                         if (a.value != b.value) return a.value > b.value;
                         return a.token_id < b.token_id;
                     });

    out.token_id = req.target_token_id;
    out.target_logit = target_logit;
    out.raw_logprob = static_cast<float>(static_cast<double>(target_logit) - raw_log_z);
    out.argmax_token_id = resolved.kept > 0 ? resolved.candidates[0].token_id : -1;
    out.top.clear();

    if (req.temperature <= 0.0f) {
        out.in_support = (req.target_token_id == out.argmax_token_id);
        out.processed_logprob =
            out.in_support ? 0.0f : -std::numeric_limits<float>::infinity();
        if (req.capture_top_k > 0 && out.argmax_token_id >= 0) {
            out.top.push_back({out.argmax_token_id, 0.0f});
        }
        return true;
    }

    const float inv_temperature = 1.0f / req.temperature;
    if (req.top_k > 0) {
        const int keep = std::min(req.top_k, resolved.kept);
        if (keep <= 0) return false;
        const double peak = static_cast<double>(resolved.candidates[0].value) * inv_temperature;
        double sum = 0.0;
        bool in_support = false;
        for (int i = 0; i < keep; ++i) {
            if (resolved.candidates[i].token_id == req.target_token_id) in_support = true;
            sum += std::exp(static_cast<double>(resolved.candidates[i].value) * inv_temperature -
                            peak);
        }
        const double log_z = peak + std::log(sum);
        out.in_support = in_support;
        out.processed_logprob =
            in_support ? static_cast<float>(static_cast<double>(target_logit) * inv_temperature -
                                            log_z)
                       : -std::numeric_limits<float>::infinity();
        if (req.capture_top_k > 0) {
            const int count = std::min(req.capture_top_k, keep);
            out.top.reserve(static_cast<std::size_t>(count));
            for (int i = 0; i < count; ++i) {
                out.top.push_back(
                    {resolved.candidates[i].token_id,
                     static_cast<float>(static_cast<double>(resolved.candidates[i].value) *
                                            inv_temperature -
                                        log_z)});
            }
        }
        return true;
    }

    const auto proc_stats = cuda::merge_row_stats(&info0.stats, &info1.stats);
    if (!(proc_stats.sum_exp > 0.0f)) return false;
    const double log_z =
        static_cast<double>(proc_stats.max_score) + std::log(static_cast<double>(proc_stats.sum_exp));
    out.in_support = true;
    out.processed_logprob =
        static_cast<float>(static_cast<double>(target_logit) * inv_temperature - log_z);
    if (req.capture_top_k > 0) {
        const int count = std::min(req.capture_top_k, resolved.kept);
        out.top.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            out.top.push_back(
                {resolved.candidates[i].token_id,
                 static_cast<float>(static_cast<double>(resolved.candidates[i].value) *
                                        inv_temperature -
                                    log_z)});
        }
    }
    return true;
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

__global__ void embedding_lookup_sharded_bf16_kernel(const __nv_bfloat16* __restrict__ embedding,
                                                     const std::int32_t* __restrict__ token_ids,
                                                     __nv_bfloat16* __restrict__ out,
                                                     int seq_len,
                                                     int hidden,
                                                     int vocab_begin,
                                                     int vocab_end) {
    const int row = blockIdx.y;
    if (row >= seq_len) return;
    const std::int32_t id = token_ids[row];
    __nv_bfloat16* dst = out + static_cast<std::size_t>(row) * hidden;
    if (id >= vocab_begin && id < vocab_end) {
        const __nv_bfloat16* src = embedding + static_cast<std::size_t>(id - vocab_begin) * hidden;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += blockDim.x * gridDim.x)
            dst[i] = src[i];
    } else {
        const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += blockDim.x * gridDim.x)
            dst[i] = zero;
    }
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

// ---------------------------------------------------------------------------
// Qwen4 INT8 PLE/Engram (layers.1.ple + ngram_embedding.safetensors)
// ---------------------------------------------------------------------------

int read_ple_eos_id(const std::filesystem::path& dir, int fallback) {
    std::ifstream in(dir / "config.json");
    if (!in) return fallback;
    try {
        const auto v = json::Value::parse(std::string(std::istreambuf_iterator<char>(in),
                                                      std::istreambuf_iterator<char>()));
        if (const auto* tc = v.find("text_config")) {
            if (const auto* e = tc->find("eos_token_id"); e && e->is_number()) {
                return static_cast<int>(e->as_integer());
            }
        }
        if (const auto* e = v.find("eos_token_id"); e && e->is_number()) {
            return static_cast<int>(e->as_integer());
        }
    } catch (...) {}
    return fallback;
}

struct PleNgramMeta {
    std::vector<std::int64_t> offsets;
    std::vector<std::int64_t> sizes;
    std::array<std::int64_t, 3> multipliers{};
    std::vector<std::string> shard_keys;
    std::uint64_t rows_per_shard = 0;
    int ngram_heads = 16;
    int heads_per_ngram = 8;
    int row_dim = 128;
    int record_bytes = 130;
};

PleNgramMeta load_ple_ngram_meta(const CheckpointStore& store, int hidden) {
    constexpr const char* base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    PleNgramMeta m;
    auto offsets = store.load_cpu(std::string(base) + "head_offsets");
    auto sizes = store.load_cpu(std::string(base) + "head_vocab_sizes");
    auto multipliers = store.load_cpu(std::string(base) + "layer_multipliers");
    if (offsets.size() % sizeof(std::int64_t) != 0 || offsets.size() != sizes.size() ||
        multipliers.size() != sizeof(m.multipliers)) {
        throw std::runtime_error("qwen4_looped_backend: invalid PLE hash metadata sizes");
    }
    m.ngram_heads = static_cast<int>(offsets.size() / sizeof(std::int64_t));
    if (m.ngram_heads <= 0 || (m.ngram_heads % 2) != 0 || (hidden % m.ngram_heads) != 0) {
        throw std::runtime_error("qwen4_looped_backend: invalid PLE ngram_heads geometry");
    }
    m.heads_per_ngram = m.ngram_heads / 2;
    m.row_dim = hidden / m.ngram_heads;
    m.record_bytes = m.row_dim + 2;
    m.offsets.resize(static_cast<std::size_t>(m.ngram_heads));
    m.sizes.resize(static_cast<std::size_t>(m.ngram_heads));
    std::memcpy(m.offsets.data(), offsets.data(), offsets.size());
    std::memcpy(m.sizes.data(), sizes.data(), sizes.size());
    std::memcpy(m.multipliers.data(), multipliers.data(), multipliers.size());
    for (int h = 0; h < m.ngram_heads; ++h) {
        if (m.sizes[static_cast<std::size_t>(h)] <= 0 || m.offsets[static_cast<std::size_t>(h)] < 0 ||
            (h > 0 && m.offsets[static_cast<std::size_t>(h)] <= m.offsets[static_cast<std::size_t>(h - 1)])) {
            throw std::runtime_error("qwen4_looped_backend: invalid PLE ngram head offsets/sizes");
        }
    }
    for (int shard = 0; ; ++shard) {
        const std::string key = std::string(base) + "shard_" + std::to_string(shard) + ".int8";
        if (!store.contains(key)) break;
        const auto& info = store.info(key);
        if (info.dtype != safetensors::DType::I8 || info.shape.size() != 2 ||
            info.shape[1] != static_cast<std::uint64_t>(m.record_bytes)) {
            throw std::runtime_error("qwen4_looped_backend: invalid INT8 PLE shard shape for " + key);
        }
        if (shard == 0) m.rows_per_shard = info.shape[0];
        if (info.shape[0] != m.rows_per_shard) {
            throw std::runtime_error("qwen4_looped_backend: inconsistent PLE shard row counts");
        }
        m.shard_keys.push_back(key);
    }
    if (m.shard_keys.empty() || m.rows_per_shard == 0) {
        throw std::runtime_error("qwen4_looped_backend: missing INT8 PLE shards in ngram_embedding.safetensors");
    }
    return m;
}

void hash_ngram_rows_qwen4(std::span<const std::int32_t> ids,
                           int seq_len,
                           const std::array<std::int64_t, 2>& history,
                           bool history_initialized,
                           int eos,
                           const PleNgramMeta& meta,
                           std::vector<std::uint64_t>& rows) {
    rows.resize(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(meta.ngram_heads));
    const auto token_at = [&](int p) -> std::int64_t {
        if (p < 0) {
            const int h = p + 2;
            return history_initialized && h >= 0 ? history[static_cast<std::size_t>(h)] : eos;
        }
        return ids[static_cast<std::size_t>(p)];
    };
    for (int p = 0; p < seq_len; ++p) {
        int seg_start = p - 2;
        for (int j = p - 1; j >= 0; --j) {
            if (ids[static_cast<std::size_t>(j)] == eos) { seg_start = j + 1; break; }
        }
        if (history_initialized && seg_start == p - 2) {
            for (int j = -1; j >= -2; --j) {
                if (token_at(j) == eos) { seg_start = j + 1; break; }
            }
        }
        std::uint64_t mixed = static_cast<std::uint64_t>(token_at(p)) * static_cast<std::uint64_t>(meta.multipliers[0]);
        const auto previous = [&](int shift) {
            const int q = p - shift;
            if (q < seg_start) return static_cast<std::int64_t>(eos);
            return token_at(q);
        };
        mixed ^= static_cast<std::uint64_t>(previous(1)) * static_cast<std::uint64_t>(meta.multipliers[1]);
        const std::int64_t signed_bigram = std::bit_cast<std::int64_t>(mixed);
        for (int h = 0; h < meta.heads_per_ngram; ++h) {
            const std::int64_t sz = meta.sizes[static_cast<std::size_t>(h)];
            std::int64_t rem = signed_bigram % sz;
            if (rem < 0) rem += sz;
            rows[static_cast<std::size_t>(p) * meta.ngram_heads + h] =
                static_cast<std::uint64_t>(rem + meta.offsets[static_cast<std::size_t>(h)]);
        }
        mixed ^= static_cast<std::uint64_t>(previous(2)) * static_cast<std::uint64_t>(meta.multipliers[2]);
        const std::int64_t signed_trigram = std::bit_cast<std::int64_t>(mixed);
        for (int h = meta.heads_per_ngram; h < meta.ngram_heads; ++h) {
            const std::int64_t sz = meta.sizes[static_cast<std::size_t>(h)];
            std::int64_t rem = signed_trigram % sz;
            if (rem < 0) rem += sz;
            rows[static_cast<std::size_t>(p) * meta.ngram_heads + h] =
                static_cast<std::uint64_t>(rem + meta.offsets[static_cast<std::size_t>(h)]);
        }
    }
}

__device__ __forceinline__ float ple_warp_sum(float x) {
    for (int d = 16; d > 0; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

__global__ __launch_bounds__(128)
void ngram_dequant_int8_rows_kernel(const std::int8_t* __restrict__ records,
                                    __half* __restrict__ output,
                                    int row_count,
                                    int row_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    if (row >= row_count || c >= row_dim) return;
    const std::int8_t* rec = records + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_dim + 2);
    const std::uint16_t scale_bits =
        static_cast<std::uint16_t>(static_cast<std::uint8_t>(rec[row_dim])) |
        (static_cast<std::uint16_t>(static_cast<std::uint8_t>(rec[row_dim + 1])) << 8);
    const float scale = __half2float(__ushort_as_half(scale_bits));
    output[static_cast<std::size_t>(row) * row_dim + c] =
        __float2half_rn(static_cast<float>(rec[c]) * scale);
}

__global__ __launch_bounds__(256)
void ple_q4_norm_f16_kernel(const __half* __restrict__ input,
                            const __nv_bfloat16* __restrict__ norm_weight,
                            float* __restrict__ output,
                            int rows,
                            int hc_count,
                            int hidden,
                            float eps) {
    const int row_group = static_cast<int>(blockIdx.x);
    const int row = row_group / hc_count;
    const int group = row_group - row * hc_count;
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const int hc_dim = hc_count * hidden;
    const std::size_t base = static_cast<std::size_t>(row) * hc_dim + static_cast<std::size_t>(group) * hidden;
    float sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = __half2float(input[base + i]);
        sum += v * v;
    }
    sum = ple_warp_sum(sum);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_sums[w];
        inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float w = 1.0f + __bfloat162float(norm_weight[group * hidden + i]);
        output[base + i] = __half2float(input[base + i]) * inv_rms * w;
    }
}

__global__ __launch_bounds__(256)
void ple_q4_norm_bf16_kernel(const __nv_bfloat16* __restrict__ input,
                             const __nv_bfloat16* __restrict__ norm_weight,
                             float* __restrict__ output,
                             int rows,
                             int hc_count,
                             int hidden,
                             float eps) {
    const int row_group = static_cast<int>(blockIdx.x);
    const int row = row_group / hc_count;
    const int group = row_group - row * hc_count;
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const int hc_dim = hc_count * hidden;
    const std::size_t base = static_cast<std::size_t>(row) * hc_dim + static_cast<std::size_t>(group) * hidden;
    float sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = __bfloat162float(input[base + i]);
        sum += v * v;
    }
    sum = ple_warp_sum(sum);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_sums[w];
        inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float w = 1.0f + __bfloat162float(norm_weight[group * hidden + i]);
        output[base + i] = __bfloat162float(input[base + i]) * inv_rms * w;
    }
}

__global__ __launch_bounds__(256)
void ple_q4_gate_values_kernel(const float* __restrict__ query,
                               const float* __restrict__ key,
                               const __half* __restrict__ value,
                               float* __restrict__ gated,
                               int rows,
                               int hc_count,
                               int hidden,
                               float inv_sqrt_hidden) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const std::size_t base = static_cast<std::size_t>(row) * hidden;
    float sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        sum += query[base + i] * key[base + i];
    }
    sum = ple_warp_sum(sum);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_sums[w];
        const float v = total * inv_sqrt_hidden;
        const float signed_root = v == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(v), 1e-6f)), v);
        warp_sums[0] = 1.0f / (1.0f + expf(-signed_root));
    }
    __syncthreads();
    const float gate = warp_sums[0];
    const int token_row = row / hc_count;
    for (int i = tid; i < hidden; i += blockDim.x) {
        gated[base + i] = __half2float(value[static_cast<std::size_t>(token_row) * hidden + i]) * gate;
    }
}

__global__ __launch_bounds__(256)
void ple_q4_norm_conv_input_kernel(const float* __restrict__ gated,
                                   const __nv_bfloat16* __restrict__ norm_weight,
                                   __half* __restrict__ normed,
                                   int rows,
                                   int hc_count,
                                   int hidden,
                                   float eps) {
    const int row_group = static_cast<int>(blockIdx.x);
    const int row = row_group / hc_count;
    const int group = row_group - row * hc_count;
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const int hc_dim = hc_count * hidden;
    const std::size_t base = static_cast<std::size_t>(row) * hc_dim + static_cast<std::size_t>(group) * hidden;
    float sum = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float v = gated[base + i];
        sum += v * v;
    }
    sum = ple_warp_sum(sum);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_sums[w];
        inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float w = 1.0f + __bfloat162float(norm_weight[group * hidden + i]);
        normed[base + i] = __float2half_rn(gated[base + i] * inv_rms * w);
    }
}

__global__ __launch_bounds__(256)
void ple_q4_conv_add_kernel(const float* __restrict__ gated,
                            const __half* __restrict__ normed,
                            const __half* __restrict__ conv_weight,
                            const __half* __restrict__ prev_state,
                            const __nv_bfloat16* __restrict__ streams,
                            __nv_bfloat16* __restrict__ out,
                            int rows,
                            int hc_dim,
                            int conv_hist,
                            int dilation) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = rows * hc_dim;
    if (idx >= total) return;
    const int t = idx / hc_dim;
    const int c = idx - t * hc_dim;
    const std::size_t hist_base = static_cast<std::size_t>(c) * conv_hist;
    float conv = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int source = t + tap * dilation;
        const float x = source < conv_hist
            ? __half2float(prev_state[hist_base + source])
            : __half2float(normed[static_cast<std::size_t>(source - conv_hist) * hc_dim + c]);
        conv += x * __half2float(conv_weight[static_cast<std::size_t>(c) * 4 + tap]);
    }
    const float silu = conv / (1.0f + expf(-conv));
    const float delta = gated[idx] + silu;
    out[idx] = __float2bfloat16_rn(__bfloat162float(streams[idx]) + delta);
}

__global__ __launch_bounds__(256)
void ple_q4_update_conv_state_kernel(const __half* __restrict__ old_state,
                                     const __half* __restrict__ normed,
                                     __half* __restrict__ new_state,
                                     int seq_len,
                                     int hc_dim,
                                     int conv_hist) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = hc_dim * conv_hist;
    if (idx >= total) return;
    const int c = idx / conv_hist;
    const int j = idx - c * conv_hist;
    if (seq_len >= conv_hist) {
        const int t = seq_len - conv_hist + j;
        new_state[idx] = normed[static_cast<std::size_t>(t) * hc_dim + c];
    } else {
        const int old_len = conv_hist - seq_len;
        if (j < old_len) new_state[idx] = old_state[static_cast<std::size_t>(c) * conv_hist + j + seq_len];
        else new_state[idx] = normed[static_cast<std::size_t>(j - old_len) * hc_dim + c];
    }
}

// Batched-decode variants: every row is an independent sequence contributing exactly one
// token, so each row reads its own conv history slab and the sequential `normed` lookahead
// of `ple_q4_conv_add_kernel` collapses to the row's own value. The math per row is
// identical to the single-row kernel with t == 0, which is what keeps a batched step
// bit-comparable with the mono path.
__global__ __launch_bounds__(256)
void ple_q4_conv_add_rows_kernel(const float* __restrict__ gated,
                                 const __half* __restrict__ normed,
                                 const __half* __restrict__ conv_weight,
                                 const __half* __restrict__ prev_state,
                                 const __nv_bfloat16* __restrict__ streams,
                                 __nv_bfloat16* __restrict__ out,
                                 int rows,
                                 int hc_dim,
                                 int conv_hist,
                                 int dilation,
                                 std::size_t state_row_stride) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = rows * hc_dim;
    if (idx >= total) return;
    const int t = idx / hc_dim;
    const int c = idx - t * hc_dim;
    const __half* row_state = prev_state + static_cast<std::size_t>(t) * state_row_stride;
    float conv = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int source = tap * dilation;
        const float x = source < conv_hist
            ? __half2float(row_state[static_cast<std::size_t>(c) * conv_hist + source])
            : __half2float(normed[static_cast<std::size_t>(t) * hc_dim + c]);
        conv += x * __half2float(conv_weight[static_cast<std::size_t>(c) * 4 + tap]);
    }
    const float silu = conv / (1.0f + expf(-conv));
    const float delta = gated[idx] + silu;
    out[idx] = __float2bfloat16_rn(__bfloat162float(streams[idx]) + delta);
}

__global__ __launch_bounds__(256)
void ple_q4_update_conv_state_rows_kernel(const __half* __restrict__ old_state,
                                          const __half* __restrict__ normed,
                                          __half* __restrict__ new_state,
                                          int rows,
                                          int hc_dim,
                                          int conv_hist,
                                          std::size_t state_row_stride) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = rows * hc_dim * conv_hist;
    if (idx >= total) return;
    const int t = idx / (hc_dim * conv_hist);
    const int rem = idx - t * (hc_dim * conv_hist);
    const int c = rem / conv_hist;
    const int j = rem - c * conv_hist;
    // One token per row: the history shifts by one and the tail is this token's normed value.
    if (j + 1 < conv_hist) {
        new_state[idx] = old_state[static_cast<std::size_t>(t) * state_row_stride +
                                   static_cast<std::size_t>(c) * conv_hist + j + 1];
    } else {
        new_state[idx] = normed[static_cast<std::size_t>(t) * hc_dim + c];
    }
}

class Qwen4PleModule {
public:
    Qwen4PleModule(const std::filesystem::path& ckpt_dir,
                   const std::shared_ptr<CheckpointStore>& store,
                   cuda::CublasBf16Gemm* gemm,
                   int device,
                   int hidden,
                   int hc_count,
                   int ngram_size,
                   int ple_eos_id,
                   float rms_norm_eps,
                   int max_m,
                   int max_decode_rows = 1)
        : gemm_(gemm),
          device_(device),
          hidden_(hidden),
          hc_count_(hc_count),
          hc_dim_(hc_count * hidden),
          dilation_(std::max(1, ngram_size)),
          conv_hist_(3 * std::max(1, ngram_size)),
          ple_eos_id_(ple_eos_id),
          eps_(rms_norm_eps),
          max_m_(max_m),
          max_decode_rows_(std::max(1, max_decode_rows)) {
        const std::filesystem::path ngram_path = ckpt_dir / "ngram_embedding.safetensors";
        if (!std::filesystem::exists(ngram_path)) {
            throw std::runtime_error("qwen4_looped_backend: missing PLE table: " + ngram_path.string());
        }
        ngram_store_ = std::make_unique<CheckpointStore>(ckpt_dir, std::vector<std::string>{"ngram_embedding.safetensors"});
        meta_ = load_ple_ngram_meta(*ngram_store_, hidden_);
        staging_ = cuda::PinnedHostBuffer(
            static_cast<std::size_t>(max_m_) * meta_.ngram_heads * meta_.record_bytes);

        cuda_check(cudaSetDevice(device_), "ple setDevice");

        const std::size_t M = static_cast<std::size_t>(max_m_);
        const std::size_t H = static_cast<std::size_t>(hidden_);
        const std::size_t HC = static_cast<std::size_t>(hc_dim_);
        const std::size_t NH = static_cast<std::size_t>(meta_.ngram_heads);
        std::vector<std::size_t> caps{
            HC * H * 2,                          // ple_key_proj (F16)
            H * H * 2,                           // ple_value_proj (F16)
            HC * 2, HC * 2, HC * 2,              // ple_norm_key / query / conv (BF16)
            HC * 4 * 2,                          // ple_conv1d (F16)
            M * NH * meta_.record_bytes,         // ngram_rows_i8
            M * NH * meta_.row_dim * 2,          // ngram_emb (F16)
            M * HC * 2,                          // ple_key_f16
            M * H * 2,                           // ple_value_f16
            M * HC * 4,                          // ple_norm_key_f32
            M * HC * 4,                          // ple_norm_query_f32
            M * HC * 4,                          // ple_gated_f32
            M * HC * 2,                          // ple_normed_f16
            HC * static_cast<std::size_t>(conv_hist_) * 2,  // ple_state_scratch
            static_cast<std::size_t>(max_decode_rows_) * HC * static_cast<std::size_t>(conv_hist_) * 2,
        };
        pool_.emplace(device_, caps);
        auto& pool = *pool_;
        auto lp = [](int layer, const char* s) {
            return "model.language_model.layers." + std::to_string(layer) + "." + s;
        };
        store->validate_tensor(lp(1, "ple.key_proj.weight"), safetensors::DType::F16,
                               {static_cast<std::uint64_t>(hc_dim_), static_cast<std::uint64_t>(hidden_)});
        store->validate_tensor(lp(1, "ple.value_proj.weight"), safetensors::DType::F16,
                               {static_cast<std::uint64_t>(hidden_), static_cast<std::uint64_t>(hidden_)});
        store->validate_tensor(lp(1, "ple.norm_key.weight"), safetensors::DType::BF16,
                               {static_cast<std::uint64_t>(hc_dim_)});
        store->validate_tensor(lp(1, "ple.norm_query.weight"), safetensors::DType::BF16,
                               {static_cast<std::uint64_t>(hc_dim_)});
        store->validate_tensor(lp(1, "ple.norm_conv.weight"), safetensors::DType::BF16,
                               {static_cast<std::uint64_t>(hc_dim_)});
        store->validate_tensor(lp(1, "ple.conv1d.weight"), safetensors::DType::F16,
                               {static_cast<std::uint64_t>(hc_dim_), 1, 4});
        key_proj_ = store->load_device(lp(1, "ple.key_proj.weight"), pool);
        value_proj_ = store->load_device(lp(1, "ple.value_proj.weight"), pool);
        norm_key_ = store->load_device(lp(1, "ple.norm_key.weight"), pool);
        norm_query_ = store->load_device(lp(1, "ple.norm_query.weight"), pool);
        norm_conv_ = store->load_device(lp(1, "ple.norm_conv.weight"), pool);
        conv_w_ = store->load_device(lp(1, "ple.conv1d.weight"), pool);

        ngram_rows_i8_ = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::I8, {static_cast<std::int64_t>(M * NH), meta_.record_bytes});
        ngram_emb_ = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F16, {static_cast<std::int64_t>(M * NH), meta_.row_dim});
        key_f16_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {max_m_, hc_dim_});
        value_f16_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {max_m_, hidden_});
        norm_key_f32_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {max_m_, hc_dim_});
        norm_query_f32_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {max_m_, hc_dim_});
        gated_f32_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {max_m_, hc_dim_});
        normed_f16_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {max_m_, hc_dim_});
        state_scratch_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {hc_dim_, conv_hist_});
        state_rows_scratch_ = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F16, {max_decode_rows_, hc_dim_, conv_hist_});
    }

    [[nodiscard]] int hc_dim() const noexcept { return hc_dim_; }
    [[nodiscard]] int conv_hist() const noexcept { return conv_hist_; }
    [[nodiscard]] int ple_eos_id() const noexcept { return ple_eos_id_; }
    [[nodiscard]] int max_decode_rows() const noexcept { return max_decode_rows_; }
    [[nodiscard]] std::size_t conv_row_stride() const noexcept {
        return static_cast<std::size_t>(hc_dim_) * static_cast<std::size_t>(conv_hist_);
    }

    void upload_rows(int seq_len,
                     std::span<const std::int32_t> token_ids,
                     std::array<std::int64_t, 2>& token_history,
                     bool& history_initialized,
                     cudaStream_t stream) {
        if (static_cast<int>(token_ids.size()) != seq_len || seq_len <= 0 || seq_len > max_m_) {
            throw std::invalid_argument("Qwen4PleModule::upload_rows: invalid token span");
        }
        cuda_check(cudaSetDevice(device_), "ple upload setDevice");
        hash_ngram_rows_qwen4(token_ids, seq_len, token_history, history_initialized, ple_eos_id_, meta_, row_ids_);

        const std::size_t raw_bytes = row_ids_.size() * static_cast<std::size_t>(meta_.record_bytes);
        if (raw_bytes > staging_.capacity_bytes()) {
            throw std::runtime_error("Qwen4PleModule: PLE staging capacity exceeded");
        }
        if (staging_busy_) {
            // The staged rows are read by whatever ran on the previous stream. Draining that
            // stream is a superset of waiting on the copy and, unlike an event handle kept
            // across two devices, cannot be used after the context moved.
            if (staging_stream_ != nullptr) {
                cuda_check(cudaStreamSynchronize(staging_stream_), "ple staging drain");
            }
            staging_busy_ = false;
        }
        auto* dst = staging_.as<std::int8_t>();
        for (std::size_t i = 0; i < row_ids_.size(); ++i) {
            const std::uint64_t row = row_ids_[i];
            const std::size_t shard = static_cast<std::size_t>(row / meta_.rows_per_shard);
            const std::uint64_t row_in_shard = row % meta_.rows_per_shard;
            if (shard >= meta_.shard_keys.size()) {
                throw std::runtime_error("Qwen4PleModule: PLE row id exceeds table rows");
            }
            ngram_store_->load_cpu_range(
                meta_.shard_keys[shard],
                row_in_shard * static_cast<std::uint64_t>(meta_.record_bytes),
                static_cast<std::size_t>(meta_.record_bytes),
                dst + i * static_cast<std::size_t>(meta_.record_bytes));
        }
        cuda_check(cudaMemcpyAsync(ngram_rows_i8_.data(), dst, raw_bytes, cudaMemcpyHostToDevice, stream),
                   "ple h2d ngram rows");
        staging_busy_ = true;
        staging_stream_ = stream;
        token_history = {
            seq_len > 1 ? token_ids[static_cast<std::size_t>(seq_len - 2)]
                        : (history_initialized ? token_history[1] : ple_eos_id_),
            token_ids.back(),
        };
        history_initialized = true;
    }

    // Batched decode: one token per row, each row carrying its own n-gram history. The hash
    // is the single-token case of `hash_ngram_rows_qwen4`, run per row, so a row's row ids
    // are exactly what the mono path would produce for the same two-token history.
    void upload_rows_per_row(int rows,
                             const std::int32_t* token_ids,
                             std::int32_t* history,       // [rows][2]
                             std::uint8_t* initialized,   // [rows]
                             cudaStream_t stream) {
        if (rows <= 0 || rows > max_decode_rows_ || rows > max_m_) {
            throw std::invalid_argument("Qwen4PleModule::upload_rows_per_row: invalid row count");
        }
        cuda_check(cudaSetDevice(device_), "ple rows setDevice");
        row_ids_.clear();
        for (int r = 0; r < rows; ++r) {
            const std::array<std::int64_t, 2> hist{history[2 * r], history[2 * r + 1]};
            std::vector<std::uint64_t> row_rows;
            hash_ngram_rows_qwen4(std::span<const std::int32_t>(&token_ids[r], 1), 1, hist,
                                  initialized[r] != 0u, ple_eos_id_, meta_, row_rows);
            row_ids_.insert(row_ids_.end(), row_rows.begin(), row_rows.end());
            history[2 * r] = initialized[r] != 0u ? static_cast<std::int32_t>(hist[1]) : ple_eos_id_;
            history[2 * r + 1] = token_ids[r];
            initialized[r] = 1u;
        }

        const std::size_t raw_bytes = row_ids_.size() * static_cast<std::size_t>(meta_.record_bytes);
        if (raw_bytes > staging_.capacity_bytes()) {
            throw std::runtime_error("Qwen4PleModule: PLE staging capacity exceeded");
        }
        if (staging_busy_) {
            // The staged rows are read by whatever ran on the previous stream. Draining that
            // stream is a superset of waiting on the copy and, unlike an event handle kept
            // across two devices, cannot be used after the context moved.
            if (staging_stream_ != nullptr) {
                cuda_check(cudaStreamSynchronize(staging_stream_), "ple staging drain");
            }
            staging_busy_ = false;
        }
        auto* dst = staging_.as<std::int8_t>();
        for (std::size_t i = 0; i < row_ids_.size(); ++i) {
            const std::uint64_t row = row_ids_[i];
            const std::size_t shard = static_cast<std::size_t>(row / meta_.rows_per_shard);
            const std::uint64_t row_in_shard = row % meta_.rows_per_shard;
            if (shard >= meta_.shard_keys.size()) {
                throw std::runtime_error("Qwen4PleModule: PLE row id exceeds table rows");
            }
            ngram_store_->load_cpu_range(
                meta_.shard_keys[shard],
                row_in_shard * static_cast<std::uint64_t>(meta_.record_bytes),
                static_cast<std::size_t>(meta_.record_bytes),
                dst + i * static_cast<std::size_t>(meta_.record_bytes));
        }
        cuda_check(cudaMemcpyAsync(ngram_rows_i8_.data(), dst, raw_bytes, cudaMemcpyHostToDevice, stream),
                   "ple h2d ngram rows");
        staging_busy_ = true;
        staging_stream_ = stream;
    }

    // `conv_state_row0` is the first row of a [rows][hc_dim][conv_hist] slab; the sequential
    // form below always uses row 0 because it keeps one history for the whole token span.
    void apply_preuploaded_gpu(void* streams_bf16,
                               int seq_len,
                               __half* conv_state_row0,
                               cudaStream_t stream) {
        upload_ngram_embeddings(streams_bf16, seq_len, stream);
        ple_q4_conv_add_kernel<<<(seq_len * hc_dim_ + 255) / 256, 256, 0, stream>>>(
            gated_f32_.data_as<const float>(), normed_f16_.data_as<const __half>(),
            conv_w_.data_as<const __half>(), conv_state_row0,
            static_cast<const __nv_bfloat16*>(streams_bf16), static_cast<__nv_bfloat16*>(streams_bf16),
            seq_len, hc_dim_, conv_hist_, dilation_);
        ple_q4_update_conv_state_kernel<<<(hc_dim_ * conv_hist_ + 255) / 256, 256, 0, stream>>>(
            conv_state_row0, normed_f16_.data_as<const __half>(),
            state_scratch_.data_as<__half>(), seq_len, hc_dim_, conv_hist_);
        cuda_check(cudaGetLastError(), "ple kernels");
        cuda_check(cudaMemcpyAsync(conv_state_row0, state_scratch_.data(),
                                   static_cast<std::size_t>(hc_dim_) * conv_hist_ * sizeof(__half),
                                   cudaMemcpyDeviceToDevice, stream),
                   "ple commit conv state");
    }

    // Batched-decode application: `rows` independent sequences, one token each, with the
    // conv history of each row at `conv_state_rows[row * row_stride_elems]`. Only the conv
    // stage differs from the single-row path; the n-gram gather and the projection/gate
    // stages are the same kernels indexed by row, so a row computes exactly what it would
    // compute alone.
    void apply_preuploaded_rows_gpu(void* streams_bf16,
                                    int rows,
                                    __half* conv_state_rows,
                                    std::size_t state_row_stride,
                                    cudaStream_t stream) {
        upload_ngram_embeddings(streams_bf16, rows, stream);
        __half* scratch_rows = state_rows_scratch_.data_as<__half>();
        ple_q4_conv_add_rows_kernel<<<(rows * hc_dim_ + 255) / 256, 256, 0, stream>>>(
            gated_f32_.data_as<const float>(), normed_f16_.data_as<const __half>(),
            conv_w_.data_as<const __half>(), conv_state_rows,
            static_cast<const __nv_bfloat16*>(streams_bf16), static_cast<__nv_bfloat16*>(streams_bf16),
            rows, hc_dim_, conv_hist_, dilation_, state_row_stride);
        ple_q4_update_conv_state_rows_kernel<<<
            (static_cast<int>(static_cast<std::size_t>(rows) * hc_dim_ * conv_hist_) + 255) / 256,
            256, 0, stream>>>(
            conv_state_rows, normed_f16_.data_as<const __half>(), scratch_rows,
            rows, hc_dim_, conv_hist_, state_row_stride);
        cuda_check(cudaGetLastError(), "ple row kernels");
        cuda_check(cudaMemcpyAsync(conv_state_rows, scratch_rows,
                                   static_cast<std::size_t>(rows) * state_row_stride * sizeof(__half),
                                   cudaMemcpyDeviceToDevice, stream),
                   "ple commit row conv state");
    }

    void apply(void* streams_bf16,
               int seq_len,
               std::span<const std::int32_t> token_ids,
               __half* conv_state_row0,
               std::array<std::int64_t, 2>& token_history,
               bool& history_initialized,
               cudaStream_t stream) {
        upload_rows(seq_len, token_ids, token_history, history_initialized, stream);
        apply_preuploaded_gpu(streams_bf16, seq_len, conv_state_row0, stream);
    }

private:
    // Everything the PLE contributes before the causal conv: the n-gram row dequantisation
    // and the projection/norm/gate stages. Both entry points share it because these kernels
    // already carry a row index, so batching changes nothing about them.
    void upload_ngram_embeddings(void* streams_bf16, int rows, cudaStream_t stream) {
        const int row_count = rows * meta_.ngram_heads;
        ngram_dequant_int8_rows_kernel<<<static_cast<unsigned int>(row_count), 128, 0, stream>>>(
            ngram_rows_i8_.data_as<const std::int8_t>(), ngram_emb_.data_as<__half>(),
            row_count, meta_.row_dim);
        cuda_check(cudaGetLastError(), "ngram_dequant_int8_rows_kernel");

        gemm_->linear_f16(ngram_emb_.data(), key_proj_.data(), key_f16_.data(), rows, hc_dim_, hidden_, stream);
        gemm_->linear_f16(ngram_emb_.data(), value_proj_.data(), value_f16_.data(), rows, hidden_, hidden_, stream);

        ple_q4_norm_f16_kernel<<<rows * hc_count_, 256, 0, stream>>>(
            key_f16_.data_as<const __half>(), norm_key_.data_as<const __nv_bfloat16>(),
            norm_key_f32_.data_as<float>(), rows, hc_count_, hidden_, eps_);
        ple_q4_norm_bf16_kernel<<<rows * hc_count_, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(streams_bf16), norm_query_.data_as<const __nv_bfloat16>(),
            norm_query_f32_.data_as<float>(), rows, hc_count_, hidden_, eps_);
        ple_q4_gate_values_kernel<<<rows * hc_count_, 256, 0, stream>>>(
            norm_query_f32_.data_as<const float>(), norm_key_f32_.data_as<const float>(),
            value_f16_.data_as<const __half>(), gated_f32_.data_as<float>(),
            rows * hc_count_, hc_count_, hidden_, 1.0f / std::sqrt(static_cast<float>(hidden_)));
        ple_q4_norm_conv_input_kernel<<<rows * hc_count_, 256, 0, stream>>>(
            gated_f32_.data_as<const float>(), norm_conv_.data_as<const __nv_bfloat16>(),
            normed_f16_.data_as<__half>(), rows, hc_count_, hidden_, eps_);
        cuda_check(cudaGetLastError(), "ple projection kernels");
    }

    cuda::CublasBf16Gemm* gemm_ = nullptr;
    int device_ = 0;
    int hidden_ = 2048;
    int hc_count_ = 4;
    int hc_dim_ = 8192;
    int dilation_ = 3;
    int conv_hist_ = 9;
    int ple_eos_id_ = 248044;
    float eps_ = 1e-6f;
    int max_m_ = 256;
    std::unique_ptr<CheckpointStore> ngram_store_;
    PleNgramMeta meta_;
    cuda::PinnedHostBuffer staging_;
    bool staging_busy_ = false;
    cudaStream_t staging_stream_ = nullptr;  // stream the last staging upload was enqueued on
    std::vector<std::uint64_t> row_ids_;
    // One conv-history slab per batch row for the batched-decode path; the single-row path
    // keeps using state_scratch_. Sized at construction because a stream capture cannot
    // allocate.
    int max_decode_rows_ = 1;
    std::optional<cuda::DeviceBufferPool> pool_;
    cuda::DeviceTensor key_proj_, value_proj_, norm_key_, norm_query_, norm_conv_, conv_w_;
    cuda::DeviceTensor ngram_rows_i8_, ngram_emb_, key_f16_, value_f16_, norm_key_f32_, norm_query_f32_,
        gated_f32_, normed_f16_, state_scratch_, state_rows_scratch_;
};


// The PLE hyper stream is one row per batch row, which outgrows the low-latency mailbox in
// a single call. Chunking keeps every broadcast inside the mailbox capacity and keeps the
// two ranks issuing the same number of collectives, which is what a stream capture requires.
constexpr int kPleBroadcastChunkElements = 32768;


// A PLE handshake that desynchronises shows up as one rank spinning in the NVLink mailbox with
// no error and no progress. The progression of each rank's half of the exchange is therefore
// traceable, which is the only host-visible evidence of where the pair parted company.
bool ple_trace_on() {
    static const bool enabled = std::getenv("HOMEENGINE_PLE_TRACE") != nullptr;
    return enabled;
}

void ple_trace(const char* rank, const char* what, int elements, const char* detail) {
    if (!ple_trace_on()) return;
    std::fprintf(stderr, "[ple] rank%s %s elements=%d %s\n", rank, what, elements,
                 detail != nullptr ? detail : "");
    std::fflush(stderr);
}

// Which transport the PLE hyper-stream replica uses. A capturing stream forbids host
// handshakes, so a captured step must use the device mailbox; an eager step keeps whichever
// form it already used. Both ranks see the same stream state during a paired capture.
bool ple_transport_is_device(cuda::NvlinkAllReduceBf16* all_reduce,
                            int hc_dim,
                            int elements,
                            cudaStream_t stream) {
    if (all_reduce == nullptr || (hc_dim % 128) != 0 || elements <= 0) return false;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
        status != cudaStreamCaptureStatusNone) {
        return true;
    }
    return elements <= kPleBroadcastChunkElements;
}

void ple_broadcast(cuda::NvlinkAllReduceBf16& all_reduce,
                   int rank,
                   void* buffer_bf16,
                   int elements,
                   cudaStream_t stream) {
    auto* base = static_cast<__nv_bfloat16*>(buffer_bf16);
    for (int off = 0; off < elements; off += kPleBroadcastChunkElements) {
        const int take = std::min(kPleBroadcastChunkElements, elements - off);
        all_reduce.broadcast_from_rank0(rank, base + off, take, stream);
    }
}

struct PlePeerSync {
    PlePeerSync(int src_dev, int dst_dev) : src_device(src_dev), dst_device(dst_dev) {
        int prev = -1;
        (void)cudaGetDevice(&prev);
        cuda_check(cudaSetDevice(src_device), "PlePeerSync setDevice");
        cuda_check(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming), "PlePeerSync ev_ready");
        if (prev >= 0) (void)cudaSetDevice(prev);
    }

    ~PlePeerSync() {
        if (ev_ready) {
            int prev = -1;
            (void)cudaGetDevice(&prev);
            (void)cudaSetDevice(src_device);
            (void)cudaEventDestroy(ev_ready);
            if (prev >= 0) (void)cudaSetDevice(prev);
        }
    }

    PlePeerSync(const PlePeerSync&) = delete;
    PlePeerSync& operator=(const PlePeerSync&) = delete;

    void publish_ready(const void* ptr, std::size_t bytes_ready, cudaStream_t stream) {
        cuda_check(cudaEventRecord(ev_ready, stream), "PlePeerSync record ev_ready");
        {
            std::lock_guard<std::mutex> lk(mu);
            src_ptr = ptr;
            bytes = bytes_ready;
            ++seq;
        }
        cv.notify_all();
    }

    void abort(std::exception_ptr eptr) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (!err) err = std::move(eptr);
        }
        cv.notify_all();
    }

    void wait_ready(std::uint64_t expected_seq, const void** ptr_out, std::size_t* bytes_out) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return err != nullptr || seq >= expected_seq; });
        if (err) std::rethrow_exception(err);
        *ptr_out = src_ptr;
        *bytes_out = bytes;
    }

    int src_device = 0;
    int dst_device = 1;
    cudaEvent_t ev_ready = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    std::uint64_t seq = 0;
    const void* src_ptr = nullptr;
    std::size_t bytes = 0;
    std::exception_ptr err;
};

// Wraps prelude layers [0, count) on rank 0, injecting layers.1.ple between layer 0 and layer 1.
class PlePreludeRange : public ILoopRange {
public:
    PlePreludeRange(std::unique_ptr<ILoopRange> layer0,
                    std::unique_ptr<ILoopRange> rest,
                    std::unique_ptr<Qwen4PleModule> ple,
                    int device,
                    int max_m,
                    int hc_dim,
                    int max_state_slots,
                    int total_layers,
                    std::shared_ptr<PlePeerSync> peer_sync = nullptr,
                    std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce = nullptr)
        : layer0_(std::move(layer0)),
          rest_(std::move(rest)),
          ple_(std::move(ple)),
          device_(device),
          hc_dim_(hc_dim),
          total_layers_(total_layers),
          peer_sync_(std::move(peer_sync)),
          nvlink_all_reduce_(std::move(nvlink_all_reduce)),
          scratch_pool_(device, {static_cast<std::size_t>(max_m) * hc_dim * 2}),
          state_pool_(device, [&] {
              // One conv history per batch row: the prelude state is per sequence, and a
              // multi-sequence state holds `multi_sequence_batch` of them.
              const std::size_t slot_bytes = static_cast<std::size_t>(ple_->max_decode_rows()) *
                                             static_cast<std::size_t>(ple_->hc_dim()) *
                                             static_cast<std::size_t>(ple_->conv_hist()) *
                                             sizeof(std::uint16_t);
              return std::vector<std::size_t>(static_cast<std::size_t>(std::max(1, max_state_slots)), slot_bytes);
          }()) {
        mid_buf_ = cuda::DeviceTensor::allocate(scratch_pool_, safetensors::DType::BF16, {max_m, hc_dim});
    }

    void set_active_tokens(const std::int32_t* ids, int count) {
        active_tokens_.assign(ids, ids + count);
        discard_prefetch();
    }

    void prepare_m1_token(int state_id, std::int32_t token_id, cudaStream_t upload_stream) {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)]) {
            throw std::runtime_error("PlePreludeRange::prepare_m1_token: invalid state id");
        }
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        active_tokens_.assign(1, token_id);
        std::array<std::int64_t, 2> history{};
        bool initialized = false;
        st.load_history(0, history, initialized);
        ple_->upload_rows(1, active_tokens_, history, initialized, upload_stream);
        st.store_history(0, history, initialized);
        pre_uploaded_state_id_ = state_id;
        // The width is part of the staging contract: `forward` only consumes the staged rows
        // when the step it is about to run covers exactly that many. Without this the mono
        // decode step fell through to `apply()`, which gathers the same token a second time on
        // a history that had already advanced -- see the note on `forward`.
        pre_uploaded_rows_ = 1;
    }

    [[nodiscard]] int start_layer() const override { return 0; }
    [[nodiscard]] int layer_count() const override { return total_layers_; }

    [[nodiscard]] int create_state(
        int batch_size, const std::shared_ptr<runtime::QsaRopeTables>& rope = nullptr) override {
        auto st = std::make_unique<State>();
        st->s0 = layer0_->create_state(batch_size, rope);
        st->s1 = rest_->create_state(batch_size, rope);
        st->rows = batch_size;
        st->conv_row_elems = ple_->conv_row_stride();
        st->conv_state = cuda::DeviceTensor::allocate(
            state_pool_, safetensors::DType::F16, {batch_size, ple_->hc_dim(), ple_->conv_hist()});
        cuda_check(cudaSetDevice(device_), "ple create_state setDevice");
        cuda_check(cudaMemset(st->conv_state.data(), 0, st->conv_state.byte_size()), "zero ple conv_state");
        st->row_history.assign(static_cast<std::size_t>(batch_size) * 2, ple_->ple_eos_id());
        st->row_initialized.assign(static_cast<std::size_t>(batch_size), 0u);
        for (int i = 0; i < static_cast<int>(states_.size()); ++i) {
            if (!states_[static_cast<std::size_t>(i)]) {
                states_[static_cast<std::size_t>(i)] = std::move(st);
                return i;
            }
        }
        states_.push_back(std::move(st));
        return static_cast<int>(states_.size()) - 1;
    }

    void destroy_state(int state_id) override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)])
            throw std::runtime_error("PlePreludeRange: invalid state id");
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        layer0_->destroy_state(st.s0);
        rest_->destroy_state(st.s1);
        states_[static_cast<std::size_t>(state_id)].reset();
    }

    void reset_state(int state_id, cudaStream_t stream) override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)])
            throw std::runtime_error("PlePreludeRange: invalid state id");
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        layer0_->reset_state(st.s0, stream);
        rest_->reset_state(st.s1, stream);
        cuda_check(cudaSetDevice(device_), "ple reset_state setDevice");
        cuda_check(cudaMemsetAsync(st.conv_state.data(), 0, st.conv_state.byte_size(), stream), "reset ple conv_state");
        std::fill(st.row_history.begin(), st.row_history.end(), ple_->ple_eos_id());
        std::fill(st.row_initialized.begin(), st.row_initialized.end(), std::uint8_t{0});
        discard_prefetch();
    }

    // Moves one sequence's conv history and n-gram history between batch rows, so a
    // prefilled sequence can be placed into a slot and an arriving one can take the freed
    // row. Without this a multi-sequence batch would lose the PLE context of every row that
    // changes slot -- the reason multi-sequence used to require --no-ple.
    void copy_row(int dst_state, int dst_row, int src_state, int src_row,
                  cudaStream_t stream) override {
        if (dst_state == src_state && dst_row == src_row) return;
        if (dst_state < 0 || dst_state >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(dst_state)]) return;
        if (src_state < 0 || src_state >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(src_state)]) return;
        auto& dst = *states_[static_cast<std::size_t>(dst_state)];
        auto& src = *states_[static_cast<std::size_t>(src_state)];
        if (dst_row < 0 || dst_row >= dst.rows || src_row < 0 || src_row >= src.rows) return;
        cuda_check(cudaSetDevice(device_), "ple copy_row setDevice");
        const std::size_t row_bytes =
            static_cast<std::size_t>(ple_->hc_dim()) * static_cast<std::size_t>(ple_->conv_hist()) *
            sizeof(std::uint16_t);
        cuda_check(cudaMemcpyAsync(static_cast<std::uint8_t*>(dst.conv_state.data()) +
                                       static_cast<std::size_t>(dst_row) * row_bytes,
                                   static_cast<const std::uint8_t*>(src.conv_state.data()) +
                                       static_cast<std::size_t>(src_row) * row_bytes,
                                   row_bytes, cudaMemcpyDeviceToDevice, stream),
                   "ple copy_row conv_state");
        for (int i = 0; i < 2; ++i) {
            dst.row_history[static_cast<std::size_t>(dst_row) * 2 + i] =
                src.row_history[static_cast<std::size_t>(src_row) * 2 + i];
        }
        dst.row_initialized[static_cast<std::size_t>(dst_row)] =
            src.row_initialized[static_cast<std::size_t>(src_row)];
        // The PLE is injected between two layer ranges this prelude owns, so the sequence's
        // layer state has to move with its PLE state. Forwarding only the PLE half left every
        // slot holding whichever prompt had been prefilled last, which is invisible with one
        // sequence and corrupts every row of a batch.
        layer0_->copy_row(dst.s0, dst_row, src.s0, src_row, stream);
        rest_->copy_row(dst.s1, dst_row, src.s1, src_row, stream);
        discard_prefetch();
    }

    // The PLE half of an admission move. The conv window is one row of a plain allocation, so it
    // is copied; the layer ranges behind it hand their QSA pages over. A layer that refuses leaves
    // the PLE row already copied, which is harmless: the destination row is dropped with the
    // admission, and the source keeps the only copy that is read.
    void move_row(int dst_state, int dst_row, int src_state, int src_row,
                  cudaStream_t stream) override {
        if (dst_state == src_state && dst_row == src_row) return;
        if (dst_state < 0 || dst_state >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(dst_state)]) return;
        if (src_state < 0 || src_state >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(src_state)]) return;
        auto& dst = *states_[static_cast<std::size_t>(dst_state)];
        auto& src = *states_[static_cast<std::size_t>(src_state)];
        if (dst_row < 0 || dst_row >= dst.rows || src_row < 0 || src_row >= src.rows) return;
        cuda_check(cudaSetDevice(device_), "ple move_row setDevice");
        const std::size_t row_bytes =
            static_cast<std::size_t>(ple_->hc_dim()) * static_cast<std::size_t>(ple_->conv_hist()) *
            sizeof(std::uint16_t);
        cuda_check(cudaMemcpyAsync(static_cast<std::uint8_t*>(dst.conv_state.data()) +
                                       static_cast<std::size_t>(dst_row) * row_bytes,
                                   static_cast<const std::uint8_t*>(src.conv_state.data()) +
                                       static_cast<std::size_t>(src_row) * row_bytes,
                                   row_bytes, cudaMemcpyDeviceToDevice, stream),
                   "ple move_row conv_state");
        for (int i = 0; i < 2; ++i) {
            dst.row_history[static_cast<std::size_t>(dst_row) * 2 + i] =
                src.row_history[static_cast<std::size_t>(src_row) * 2 + i];
        }
        dst.row_initialized[static_cast<std::size_t>(dst_row)] =
            src.row_initialized[static_cast<std::size_t>(src_row)];
        layer0_->move_row(dst.s0, dst_row, src.s0, src_row, stream);
        rest_->move_row(dst.s1, dst_row, src.s1, src_row, stream);
        discard_prefetch();
    }

    // Trades two rows of the PLE state, conv history and n-gram history included. A scheduler
    // that moves an idle sequence out of the way of a decoding one needs both sides to survive,
    // so this is an exchange and not a copy, and it needs no row of its own.
    void swap_row(int state_id, int row_a, int row_b, cudaStream_t stream) override {
        if (row_a == row_b) return;
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(state_id)]) return;
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        if (row_a < 0 || row_a >= st.rows || row_b < 0 || row_b >= st.rows) return;
        cuda_check(cudaSetDevice(device_), "ple swap_row setDevice");
        const std::size_t row_bytes =
            static_cast<std::size_t>(ple_->hc_dim()) * static_cast<std::size_t>(ple_->conv_hist()) *
            sizeof(std::uint16_t);
        runtime::exchange_state_rows(st.conv_state.data(), row_bytes, row_a, row_b, stream,
                                     "ple swap_row conv_state");
        for (int i = 0; i < 2; ++i) {
            std::swap(st.row_history[static_cast<std::size_t>(row_a) * 2 + i],
                      st.row_history[static_cast<std::size_t>(row_b) * 2 + i]);
        }
        std::swap(st.row_initialized[static_cast<std::size_t>(row_a)],
                  st.row_initialized[static_cast<std::size_t>(row_b)]);
        layer0_->swap_row(st.s0, row_a, row_b, stream);
        rest_->swap_row(st.s1, row_a, row_b, stream);
        discard_prefetch();
    }

    void reset_row(int state_id, int row, cudaStream_t stream) override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(state_id)]) return;
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        if (row < 0 || row >= st.rows) return;
        cuda_check(cudaSetDevice(device_), "ple reset_row setDevice");
        const std::size_t row_bytes =
            static_cast<std::size_t>(ple_->hc_dim()) * static_cast<std::size_t>(ple_->conv_hist()) *
            sizeof(std::uint16_t);
        cuda_check(cudaMemsetAsync(static_cast<std::uint8_t*>(st.conv_state.data()) +
                                       static_cast<std::size_t>(row) * row_bytes,
                                   0, row_bytes, stream),
                   "ple reset_row conv_state");
        st.row_history[static_cast<std::size_t>(row) * 2] = ple_->ple_eos_id();
        st.row_history[static_cast<std::size_t>(row) * 2 + 1] = ple_->ple_eos_id();
        st.row_initialized[static_cast<std::size_t>(row)] = 0u;
        layer0_->reset_row(st.s0, row, stream);
        rest_->reset_row(st.s1, row, stream);
        discard_prefetch();
    }

    // Host side of a replayed batched decode step: the captured graph carries the PLE kernels
    // but not the n-gram gather, so the gather and its H2D copy run here, immediately before
    // the launch, on the same stream. Histories advance exactly as the eager path would.
    void prefetch_decode_rows(int state_id,
                              const std::int32_t* token_ids,
                              int rows,
                              cudaStream_t stream) override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(state_id)]) {
            throw std::runtime_error("PlePreludeRange::prefetch_decode_rows: invalid state id");
        }
        if (rows <= 0) return;
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        if (rows > st.rows) {
            throw std::runtime_error("PlePreludeRange::prefetch_decode_rows: more rows than the state holds");
        }
        ple_->upload_rows_per_row(rows, token_ids, st.row_history.data(),
                                  st.row_initialized.data(), stream);
        pre_uploaded_state_id_ = state_id;
        pre_uploaded_rows_ = rows;
    }

    void advance_replayed_state(int state_id, int delta, int rows) override {
        if (delta <= 0 || state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)]) {
            return;
        }
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        layer0_->advance_replayed_state(st.s0, delta, rows);
        rest_->advance_replayed_state(st.s1, delta, rows);
    }

    void grow_for_step(int state_id, int tokens_per_row, int rows, cudaStream_t stream) override {
        if (tokens_per_row <= 0 || state_id < 0 ||
            state_id >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(state_id)]) {
            return;
        }
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        cuda_check(cudaSetDevice(device_), "ple grow_for_step setDevice");
        layer0_->grow_for_step(st.s0, tokens_per_row, rows, stream);
        rest_->grow_for_step(st.s1, tokens_per_row, rows, stream);
    }

    [[nodiscard]] std::size_t state_bytes(int state_id) const override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)])
            return 0;
        const auto& st = *states_[static_cast<std::size_t>(state_id)];
        return layer0_->state_bytes(st.s0) + rest_->state_bytes(st.s1) + st.conv_state.byte_size();
    }

    void forward(int state_id,
                 const void* input_hyper_bf16,
                 void* output_hyper_bf16,
                 int batch_size,
                 int seq_len,
                 cudaStream_t stream) override {
        // Set by whichever branch below hands this step's hyper stream to the peer. A step that
        // fails before that point must still push, or the peer spins in the NVLink mailbox while
        // this rank unwinds -- see the catch block.
        bool peer_released = false;
        try {
            if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)])
                throw std::runtime_error("PlePreludeRange: invalid state id");
            if (batch_size < 1 || batch_size > ple_->max_decode_rows()) {
                throw std::runtime_error("PlePreludeRange::forward: batch_size exceeds the row capacity");
            }
            const bool pre_uploaded = pre_uploaded_state_id_ == state_id &&
                                      pre_uploaded_rows_ == batch_size;
            // `active_tokens_` is the sequential lane's token span. Only the branches that hash
            // it themselves consume it; a pre-uploaded step carries its own tokens from
            // `prepare_m1_token`/`prefetch_decode_rows`, and demanding a match here rejected the
            // mono-case of a batched decode (span still holding the prefill chunk, seq_len 1),
            // which left one rank unwinding while the other waited for a push that never came.
            if (!pre_uploaded) {
                const int span = batch_size == 1 ? seq_len : batch_size;
                if (static_cast<int>(active_tokens_.size()) != span) {
                    throw std::runtime_error("PlePreludeRange::forward: active_tokens mismatch");
                }
            }
            auto& st = *states_[static_cast<std::size_t>(state_id)];
            // Note: in TP=2, mid_buf_ on rank 0 is only written at the end of layer0_ after
            // two bidirectional NVLink AllReduce barriers, so rank 1 has completed pulling step
            // t's mid_buf_ before rank 0 overwrites it on step t+1.
            ple_trace("0", "prelude enter", batch_size * seq_len * hc_dim_, "");
            layer0_->forward(st.s0, input_hyper_bf16, mid_buf_.data(), batch_size, seq_len, stream);
            ple_trace("0", "layer0 done", batch_size * seq_len * hc_dim_, "");
            if (pre_uploaded) {
                // One token per row, at every width. `prepare_m1_token` (mono) and
                // `prefetch_decode_rows` (batched) have already gathered the n-gram rows and
                // advanced each row's history, so a mono decode step is the one-row case of the
                // same call. Gathering again here instead used to hash the token against itself
                // -- the history already read {previous, token}, so a second hash shifted the
                // two-token window by one position and the step consumed the wrong Engram rows;
                // it also re-entered the staging drain, which capture forbids.
                ple_->apply_preuploaded_rows_gpu(
                    mid_buf_.data(), batch_size, st.conv_row(0), ple_->conv_row_stride(), stream);
            } else if (batch_size == 1) {
                std::array<std::int64_t, 2> history{};
                bool initialized = false;
                st.load_history(0, history, initialized);
                ple_->apply(mid_buf_.data(), seq_len, active_tokens_, st.conv_row(0),
                            history, initialized, stream);
                st.store_history(0, history, initialized);
            } else {
                std::vector<std::int32_t> ids(active_tokens_);
                ple_->upload_rows_per_row(batch_size, ids.data(), st.row_history.data(),
                                          st.row_initialized.data(), stream);
                ple_->apply_preuploaded_rows_gpu(
                    mid_buf_.data(), batch_size, st.conv_row(0), ple_->conv_row_stride(), stream);
            }
            discard_prefetch();
            ple_trace("0", "prelude applied", batch_size * seq_len * hc_dim_, "");
            // A captured step cannot run a host handshake, so it takes the mailbox broadcast
            // (chunked to the mailbox capacity); an eager step keeps the transport it was
            // qualified with. Both ranks evaluate the same predicate on their own stream, so
            // the two graphs still agree on the number of collectives.
            const int ple_elements = batch_size * seq_len * hc_dim_;
            if (ple_transport_is_device(nvlink_all_reduce_.get(), hc_dim_, ple_elements, stream)) {
                ple_broadcast(*nvlink_all_reduce_, 0, mid_buf_.data(), ple_elements, stream);
                peer_released = true;
                ple_trace("0", "mailbox push", ple_elements, "device");
            } else if (peer_sync_) {
                const std::size_t bytes = static_cast<std::size_t>(batch_size) *
                                          static_cast<std::size_t>(seq_len) *
                                          static_cast<std::size_t>(hc_dim_) * sizeof(std::uint16_t);
                peer_sync_->publish_ready(mid_buf_.data(), bytes, stream);
                peer_released = true;
            }
            rest_->forward(st.s1, mid_buf_.data(), output_hyper_bf16, batch_size, seq_len, stream);
        } catch (...) {
            // The peer has already been told to wait for this step's hyper stream, and a rank
            // that waits on the NVLink mailbox cannot be cancelled from the host: it spins in
            // the pull kernel indefinitely. Release it with a push of the same width so both
            // ranks fail the step instead of one deadlocking the other. The peer's output for
            // the step is discarded with the error, so stale contents are harmless here.
            if (!peer_released) {
                const int ple_elements = batch_size * seq_len * hc_dim_;
                if (ple_transport_is_device(nvlink_all_reduce_.get(), hc_dim_, ple_elements, stream)) {
                    try {
                        ple_broadcast(*nvlink_all_reduce_, 0, mid_buf_.data(), ple_elements, stream);
                    } catch (...) {
                    }
                }
            }
            if (peer_sync_) {
                peer_sync_->abort(std::current_exception());
            }
            throw;
        }
    }

private:
    struct State {
        int s0 = -1;
        int s1 = -1;
        int rows = 1;
        std::size_t conv_row_elems = 0;  // hc_dim * conv_hist, fixed per module
        cuda::DeviceTensor conv_state;   // [rows][hc_dim][conv_hist]
        // One two-token n-gram history per batch row, {previous, last}. Row 0 is also the
        // sequential prefill lane's history: there is exactly one copy of the state per row,
        // so admission (`copy_row` 0 -> slot) and clearing (`reset_row`) cannot leave a
        // second mirror behind. A scalar pair alongside these arrays used to drift from them
        // whenever a prefilled sequence was admitted.
        std::vector<std::int32_t> row_history;      // [rows][2]
        std::vector<std::uint8_t> row_initialized;  // [rows], bool-packed vectors are not addressable

        void load_history(int row, std::array<std::int64_t, 2>& hist, bool& initialized) const {
            hist = {row_history[static_cast<std::size_t>(row) * 2],
                    row_history[static_cast<std::size_t>(row) * 2 + 1]};
            initialized = row_initialized[static_cast<std::size_t>(row)] != 0u;
        }
        void store_history(int row, const std::array<std::int64_t, 2>& hist, bool initialized) {
            row_history[static_cast<std::size_t>(row) * 2] = static_cast<std::int32_t>(hist[0]);
            row_history[static_cast<std::size_t>(row) * 2 + 1] = static_cast<std::int32_t>(hist[1]);
            row_initialized[static_cast<std::size_t>(row)] = initialized ? std::uint8_t{1} : std::uint8_t{0};
        }

        [[nodiscard]] __half* conv_row(int row) {
            auto* base = static_cast<__half*>(conv_state.data());
            return base + static_cast<std::size_t>(row) * conv_row_elems;
        }
    };

    std::unique_ptr<ILoopRange> layer0_;
    std::unique_ptr<ILoopRange> rest_;
    std::unique_ptr<Qwen4PleModule> ple_;
    int device_ = 0;
    int hc_dim_ = 0;
    int total_layers_ = 0;
    int pre_uploaded_state_id_ = -1;
    int pre_uploaded_rows_ = 0;
    std::shared_ptr<PlePeerSync> peer_sync_;
    std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce_;
    cuda::DeviceBufferPool scratch_pool_;
    cuda::DeviceBufferPool state_pool_;
    cuda::DeviceTensor mid_buf_;
    std::vector<std::int32_t> active_tokens_;
    std::vector<std::unique_ptr<State>> states_;

    // The staged n-gram rows are bound to the (state, row, history) they were gathered for.
    // Anything that moves or clears a row makes them stale, so drop the staging instead of
    // letting a later step consume another sequence's Engram rows.
    void discard_prefetch() {
        pre_uploaded_state_id_ = -1;
        pre_uploaded_rows_ = 0;
    }
};

// Companion prelude range on rank 1 for TP=2: runs layer 0 in lockstep over NVLink,
// pulls the PLE-modulated hyper stream from rank 0, then runs layers [1, count).
class PlePeerPreludeRange : public ILoopRange {
public:
    PlePeerPreludeRange(std::unique_ptr<ILoopRange> layer0,
                        std::unique_ptr<ILoopRange> rest,
                        int device,
                        int max_m,
                        int hc_dim,
                        int total_layers,
                        std::shared_ptr<PlePeerSync> peer_sync,
                        std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce = nullptr)
        : layer0_(std::move(layer0)),
          rest_(std::move(rest)),
          device_(device),
          hc_dim_(hc_dim),
          total_layers_(total_layers),
          peer_sync_(std::move(peer_sync)),
          nvlink_all_reduce_(std::move(nvlink_all_reduce)),
          scratch_pool_(device, {static_cast<std::size_t>(max_m) * hc_dim * 2}) {
        mid_buf_ = cuda::DeviceTensor::allocate(scratch_pool_, safetensors::DType::BF16, {max_m, hc_dim});
    }

    [[nodiscard]] int start_layer() const override { return 0; }
    [[nodiscard]] int layer_count() const override { return total_layers_; }

    [[nodiscard]] int create_state(
        int batch_size, const std::shared_ptr<runtime::QsaRopeTables>& rope = nullptr) override {
        auto st = std::make_unique<State>();
        st->s0 = layer0_->create_state(batch_size, rope);
        st->s1 = rest_->create_state(batch_size, rope);
        for (int i = 0; i < static_cast<int>(states_.size()); ++i) {
            if (!states_[static_cast<std::size_t>(i)]) {
                states_[static_cast<std::size_t>(i)] = std::move(st);
                return i;
            }
        }
        states_.push_back(std::move(st));
        return static_cast<int>(states_.size()) - 1;
    }

    void destroy_state(int state_id) override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)])
            throw std::runtime_error("PlePeerPreludeRange: invalid state id");
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        layer0_->destroy_state(st.s0);
        rest_->destroy_state(st.s1);
        states_[static_cast<std::size_t>(state_id)].reset();
    }

    void reset_state(int state_id, cudaStream_t stream) override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)])
            throw std::runtime_error("PlePeerPreludeRange: invalid state id");
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        layer0_->reset_state(st.s0, stream);
        rest_->reset_state(st.s1, stream);
    }

    void advance_replayed_state(int state_id, int delta, int rows) override {
        if (delta <= 0 || state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)]) {
            return;
        }
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        layer0_->advance_replayed_state(st.s0, delta, rows);
        rest_->advance_replayed_state(st.s1, delta, rows);
    }

    void grow_for_step(int state_id, int tokens_per_row, int rows, cudaStream_t stream) override {
        if (tokens_per_row <= 0 || state_id < 0 ||
            state_id >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(state_id)]) {
            return;
        }
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        cuda_check(cudaSetDevice(device_), "ple peer grow_for_step setDevice");
        layer0_->grow_for_step(st.s0, tokens_per_row, rows, stream);
        rest_->grow_for_step(st.s1, tokens_per_row, rows, stream);
    }

    // Rank 0's prelude moves and clears its PLE row on admission and retirement, so rank 1 has
    // to move the matching layer state or the two halves of the same sequence disagree from the
    // first batched step. Nothing on this side owns a PLE conv/CV, so the copy is layer state.
    void copy_row(int dst_state, int dst_row, int src_state, int src_row,
                  cudaStream_t stream) override {
        if (dst_row < 0 || src_row < 0) return;
        if (dst_state < 0 || dst_state >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(dst_state)]) return;
        if (src_state < 0 || src_state >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(src_state)]) return;
        auto& dst = *states_[static_cast<std::size_t>(dst_state)];
        auto& src = *states_[static_cast<std::size_t>(src_state)];
        cuda_check(cudaSetDevice(device_), "ple peer copy_row setDevice");
        layer0_->copy_row(dst.s0, dst_row, src.s0, src_row, stream);
        rest_->copy_row(dst.s1, dst_row, src.s1, src_row, stream);
    }

    void swap_row(int state_id, int row_a, int row_b, cudaStream_t stream) override {
        if (row_a == row_b) return;
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(state_id)]) return;
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        cuda_check(cudaSetDevice(device_), "ple peer swap_row setDevice");
        layer0_->swap_row(st.s0, row_a, row_b, stream);
        rest_->swap_row(st.s1, row_a, row_b, stream);
    }

    void reset_row(int state_id, int row, cudaStream_t stream) override {
        if (row < 0 || state_id < 0 || state_id >= static_cast<int>(states_.size()) ||
            !states_[static_cast<std::size_t>(state_id)]) return;
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        cuda_check(cudaSetDevice(device_), "ple peer reset_row setDevice");
        layer0_->reset_row(st.s0, row, stream);
        rest_->reset_row(st.s1, row, stream);
    }

    [[nodiscard]] std::size_t state_bytes(int state_id) const override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)])
            return 0;
        const auto& st = *states_[static_cast<std::size_t>(state_id)];
        return layer0_->state_bytes(st.s0) + rest_->state_bytes(st.s1);
    }

    void forward(int state_id,
                 const void* input_hyper_bf16,
                 void* output_hyper_bf16,
                 int batch_size,
                 int seq_len,
                 cudaStream_t stream) override {
        if (state_id < 0 || state_id >= static_cast<int>(states_.size()) || !states_[static_cast<std::size_t>(state_id)])
            throw std::runtime_error("PlePeerPreludeRange: invalid state id");
        auto& st = *states_[static_cast<std::size_t>(state_id)];
        ple_trace("1", "prelude enter", batch_size * seq_len * hc_dim_, "");
        layer0_->forward(st.s0, input_hyper_bf16, mid_buf_.data(), batch_size, seq_len, stream);
        // Same predicate and the same chunk count as rank 0, otherwise a captured pair
        // disagrees on how many collectives each rank owes and the replay deadlocks.
        const int ple_elements = batch_size * seq_len * hc_dim_;
        ple_trace("1", "layer0 done", ple_elements, "");
        if (ple_transport_is_device(nvlink_all_reduce_.get(), hc_dim_, ple_elements, stream)) {
            ple_broadcast(*nvlink_all_reduce_, 1, mid_buf_.data(), ple_elements, stream);
            ple_trace("1", "mailbox pull", ple_elements, "device");
        } else {
            ple_trace("1", "host pull", ple_elements, "peer_sync");
            const void* peer_src = nullptr;
            std::size_t bytes = 0;
            peer_sync_->wait_ready(++expected_seq_, &peer_src, &bytes);
            cuda_check(cudaSetDevice(device_), "PlePeerPreludeRange setDevice");
            cuda_check(cudaStreamWaitEvent(stream, peer_sync_->ev_ready, 0), "PlePeerPreludeRange wait ev_ready");
            cuda_check(cudaMemcpyPeerAsync(mid_buf_.data(), device_, peer_src, peer_sync_->src_device, bytes, stream),
                       "PlePeerPreludeRange pull ple mid_buf");
        }
        rest_->forward(st.s1, mid_buf_.data(), output_hyper_bf16, batch_size, seq_len, stream);
    }

private:
    struct State {
        int s0 = -1;
        int s1 = -1;
    };

    std::unique_ptr<ILoopRange> layer0_;
    std::unique_ptr<ILoopRange> rest_;
    int device_ = 0;
    int hc_dim_ = 0;
    int total_layers_ = 0;
    std::shared_ptr<PlePeerSync> peer_sync_;
    std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce_;
    std::uint64_t expected_seq_ = 0;
    cuda::DeviceBufferPool scratch_pool_;
    cuda::DeviceTensor mid_buf_;
    std::vector<std::unique_ptr<State>> states_;
};

class Qwen4LoopedBackend : public IServingBackend, private IPolicyControl {
public:
    explicit Qwen4LoopedBackend(Qwen4LoopedBackendConfig cfg)
        : cfg_(std::move(cfg)),
          gpu_readout_enabled_(gpu_readout_enabled()),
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

        // A missing adapter selects the stock single-pass layer schedule. The
        // extra workspace-entry and cross-pass weights are only used for T > 1.
        if (cfg_.adapter_path.empty()) {
            if (!cfg_.adapter_json.empty())
                throw std::invalid_argument("qwen4_looped_backend: adapter_json requires adapter_path");
            if (cfg_.loop_passes > 1)
                throw std::invalid_argument("qwen4_looped_backend: recurrent passes require an adapter");
            loop_config_.num_hidden_layers = info.num_hidden_layers;
            loop_config_.hidden_size = info.hidden_size;
            loop_config_.hc_count = info.hc_count;
            loop_config_.num_passes = 1;
            loop_config_.max_passes = 1;
            loop_config_.max_trained_passes = 1;
            loop_config_.per_pass_conditioning = false;
            loop_config_.loop_cd_omega = 0.0;
        } else {
            adapter_ = std::make_shared<LoopedQwen4Adapter>(
                LoopedQwen4Adapter::load(cfg_.adapter_path, cfg_.adapter_json));
            loop_config_ = adapter_->loop_config();
        }
        const auto& loop = loop_config_;
        if (loop.hidden_size != info.hidden_size || loop.hc_count != info.hc_count)
            throw std::runtime_error("qwen4_looped_backend: loop/checkpoint HC geometry mismatch");
        // ---- optional policy adapter ----
        // The harnesses take the adapter from the environment so the existing qualification
        // binaries can A/B a policy on the same build without a new entry point.
        if (cfg_.lora_dir.empty()) {
            if (const char* env = std::getenv("HOMEENGINE_LORA_DIR"); env != nullptr && *env != '\0')
                cfg_.lora_dir = env;
        }
        // A policy *set*, not a single adapter: the forward reads its contribution from a
        // descriptor per (layer, projection), so loading, replacing or clearing a policy at
        // runtime rebuilds no layer and recaptures no graph. Loading goes through the strict
        // PEFT loader, so a factor this forward cannot execute is an error rather than a drop,
        // and only the attention family is selected: the Qwen4 EXL3 path has no additive
        // consumer for GDN or shared-expert projections.
        //
        // The price is that the delta launch stays in the graph while base is served. A server
        // started without `--lora` and without `--lora-swap` therefore keeps no registry and
        // pays nothing at all.
        if (!cfg_.lora_dir.empty() || cfg_.lora_hot_swap) {
            lora::AttentionGeometry geometry;
            geometry.hidden_size = info.hidden_size;
            geometry.num_attention_heads = info.num_attention_heads;
            geometry.num_key_value_heads = info.num_key_value_heads;
            geometry.head_dim = info.head_dim;
            geometry.tp_size = 2;  // the executor is TP=2 over NVLink
            if (static_cast<int>(info.layer_kinds.size()) == info.num_hidden_layers) {
                for (int layer = 0; layer < info.num_hidden_layers; ++layer)
                    if (info.layer_kinds[static_cast<std::size_t>(layer)] ==
                        runtime::Qwen38CheckpointLayerKind::FullAttention)
                        geometry.full_attention_layers.push_back(layer);
            } else {
                const int period = std::max(1, info.full_attention_interval);
                for (int layer = 0; layer < info.num_hidden_layers; ++layer)
                    if ((layer % period) == (period - 1)) geometry.full_attention_layers.push_back(layer);
            }
            policy_registry_ = std::make_shared<lora::PolicyRegistry>(
                info.num_hidden_layers,
                std::vector<int>{cfg_.devices[0], cfg_.devices[1]}, geometry,
                std::max(1, cfg_.lora_resident));
            if (!cfg_.lora_dir.empty()) {
                const std::string identity = policy_registry_->load(cfg_.lora_dir);
                std::string reason;
                if (!policy_registry_->activate(identity, reason))
                    throw std::runtime_error(
                        "qwen4_looped_backend: startup policy could not be activated: " + reason);
            }
        }

        if (cfg_.model_id.empty())
            cfg_.model_id = adapter_ ? "Qwen4-35B-A3B-looped" : "Qwen4-35B-A3B";
        if (policy_registry_) {
            const auto status = policy_registry_->status();
            if (!status.active.empty()) cfg_.model_id += "+lora:" + status.active_name;
        }

        // ---- model-level weights & per-rank sharded lm_head ----
        const int hidden = info.hidden_size;
        const int hc = info.hc_count;
        const int hc_dim = hidden * hc;
        const int hc_lowrank = info.hc_lowrank;
        const int max_m = cfg_.prefill_chunk;
        multi_sequence_ = cfg_.multi_sequence;
        rows_ = multi_sequence_ ? std::max(1, cfg_.multi_sequence_batch) : 1;
        // A session that asks for no window gets this one: the configured default, or the
        // ceiling when that is unset.
        default_context_limit_ =
            cfg_.default_context_limit > 0
                ? std::min(cfg_.default_context_limit, std::max(1, cfg_.max_context))
                : std::max(1, cfg_.max_context);

        const int head_rows = std::max(rows_, 8);
        head_rows_ = head_rows;
        if (vocab_ <= 0 || (vocab_ % 256) != 0) {
            throw std::runtime_error("qwen4_looped_backend: vocab_size must be positive and divisible by 256 for TP=2");
        }
        const int half_vocab = vocab_ / 2;
        store_ = std::make_shared<CheckpointStore>(probe.resolved_dir);
        const std::size_t mib = 1024ull * 1024ull;

        // Rebalance GPU0/GPU1 VRAM: PLE + hyper_in/out live on GPU0 (~42 MiB + ~180 KiB/max_m).
        // Shift embedding rows onto GPU1 so both GPUs stay within ~20-50 MiB across chunk sizes.
        const std::size_t ple_gpu0_bytes = (cfg_.enable_ple && info.has_ple)
            ? (42ull * mib + static_cast<std::size_t>(max_m) * 180ull * 1024ull)
            : 0ull;
        const int extra_rows_gpu1 = static_cast<int>(ple_gpu0_bytes / (static_cast<std::size_t>(hidden) * 2));
        embed_split_0_ = std::clamp(((vocab_ - extra_rows_gpu1) / 2) & ~255, 0, vocab_);
        const int embed_count_0 = embed_split_0_;
        const int embed_count_1 = vocab_ - embed_split_0_;

        cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice");
        std::vector<std::size_t> caps{
            static_cast<std::size_t>(std::max(1, embed_count_0)) * hidden * 2,  // embedding shard 0
            static_cast<std::size_t>(max_m) * sizeof(std::int32_t),             // token ids
            static_cast<std::size_t>(max_m) * hidden * 2,                       // embed out
            static_cast<std::size_t>(max_m) * hc_dim * 2,                       // hyper in
            static_cast<std::size_t>(max_m) * hc_dim * 2,                       // hyper out
        };
        pool_.emplace(cfg_.devices[0], caps);
        auto& pool = *pool_;

        cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice rank 1 embed");
        std::vector<std::size_t> caps1{
            static_cast<std::size_t>(std::max(1, embed_count_1)) * hidden * 2,  // embedding shard 1
            static_cast<std::size_t>(max_m) * sizeof(std::int32_t),             // token ids rank 1
            static_cast<std::size_t>(max_m) * hidden * 2,                       // embed out rank 1
            static_cast<std::size_t>(multi_sequence_ ? max_m : 1) *
                static_cast<std::size_t>(hc_dim) * 2,                           // hyper in rank 1
        };
        pool1_.emplace(cfg_.devices[1], caps1);
        auto& pool1 = *pool1_;
        cuda_check(cudaSetDevice(cfg_.devices[0]), "restoreDevice rank 0");

        const std::string lm = "model.language_model.";
        if (store_->contains(lm + "embed_tokens.weight")) {
            store_->validate_tensor(lm + "embed_tokens.weight", safetensors::DType::BF16,
                                    {static_cast<std::uint64_t>(vocab_), static_cast<std::uint64_t>(hidden)});
            const std::size_t row_bytes = static_cast<std::size_t>(hidden) * 2;
            if (embed_count_0 > 0) {
                embedding_ = store_->load_device_range(
                    lm + "embed_tokens.weight", safetensors::DType::BF16,
                    {static_cast<std::int64_t>(embed_count_0), hidden},
                    0, static_cast<std::uint64_t>(embed_count_0) * row_bytes, pool);
            }
            if (embed_count_1 > 0) {
                cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice rank 1 load embed");
                embedding_1_ = store_->load_device_range(
                    lm + "embed_tokens.weight", safetensors::DType::BF16,
                    {static_cast<std::int64_t>(embed_count_1), hidden},
                    static_cast<std::uint64_t>(embed_count_0) * row_bytes,
                    static_cast<std::uint64_t>(embed_count_1) * row_bytes, pool1);
                cuda_check(cudaSetDevice(cfg_.devices[0]), "restoreDevice rank 0");
            }
        } else {
            // EXL3 ring-codec embedding: dequant the full table to BF16 on the host once,
            // then upload sharded slices across GPU0 and GPU1 for balanced VRAM.
            int groups = 0, k = 0;
            auto bf16 = dequant_exl3_embedding(*store_, vocab_, hidden, &groups, &k);
            const std::size_t elems_0 = static_cast<std::size_t>(embed_count_0) * hidden;
            const std::size_t elems_1 = static_cast<std::size_t>(embed_count_1) * hidden;
            if (embed_count_0 > 0) {
                embedding_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16,
                                                         {static_cast<std::int64_t>(embed_count_0), hidden});
                cuda_check(cudaMemcpy(embedding_.data(), bf16.data(), elems_0 * 2, cudaMemcpyHostToDevice),
                           "upload dequantized embedding rank 0");
            }
            if (embed_count_1 > 0) {
                cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice rank 1 upload embed");
                embedding_1_ = cuda::DeviceTensor::allocate(pool1, safetensors::DType::BF16,
                                                           {static_cast<std::int64_t>(embed_count_1), hidden});
                cuda_check(cudaMemcpy(embedding_1_.data(), bf16.data() + elems_0, elems_1 * 2, cudaMemcpyHostToDevice),
                           "upload dequantized embedding rank 1");
                cuda_check(cudaSetDevice(cfg_.devices[0]), "restoreDevice rank 0");
            }
        }
        token_ids_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::I32, {max_m});
        embed_out_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hidden});
        hyper_in_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hc_dim});
        hyper_out_ = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {max_m, hc_dim});
        cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice rank 1 io");
        token_ids_1_ = cuda::DeviceTensor::allocate(pool1, safetensors::DType::I32, {max_m});
        embed_out_1_ = cuda::DeviceTensor::allocate(pool1, safetensors::DType::BF16, {max_m, hidden});
        if (multi_sequence_) {
            // The batched decode builds the hyper input on both ranks from the reduced
            // embedding, so rank 1 needs its own buffer instead of receiving a broadcast.
            hyper_in_1_ = cuda::DeviceTensor::allocate(pool1, safetensors::DType::BF16,
                                                       {max_m, hc_dim});
        }
        cuda_check(cudaSetDevice(cfg_.devices[0]), "restoreDevice rank 0");

        store_->validate_tensor(lm + "hyper_connection_mixer.hc_norm.weight", safetensors::DType::F16,
                                {static_cast<std::uint64_t>(hc_dim)});
        store_->validate_tensor(lm + "hyper_connection_mixer.input_mix_weight_down.weight", safetensors::DType::F16,
                                {static_cast<std::uint64_t>(hc_lowrank), static_cast<std::uint64_t>(hc_dim)});
        store_->validate_tensor(lm + "hyper_connection_mixer.input_mix_weight_up.weight", safetensors::DType::F16,
                                {static_cast<std::uint64_t>(hc_dim), static_cast<std::uint64_t>(hc_lowrank)});

        for (int rank = 0; rank < 2; ++rank) {
            auto& hr = head_ranks_[static_cast<std::size_t>(rank)];
            hr.device = cfg_.devices[static_cast<std::size_t>(rank)];
            hr.vocab_offset = rank * half_vocab;
            hr.vocab_count = (rank == 0) ? half_vocab : (vocab_ - half_vocab);
            cuda_check(cudaSetDevice(hr.device), "setDevice head rank");
            const std::size_t v_local = static_cast<std::size_t>(hr.vocab_count);
            const std::size_t cap_rows = static_cast<std::size_t>(head_rows);
            std::vector<std::size_t> head_caps{
                static_cast<std::size_t>(hc_dim) * 2,                      // hc_norm
                static_cast<std::size_t>(hc_lowrank) * hc_dim * 2,         // final down
                static_cast<std::size_t>(hc_dim) * hc_lowrank * 2,         // final up
                cap_rows * static_cast<std::size_t>(hc_dim) * 2,                 // final normed
                cap_rows * static_cast<std::size_t>(hc_dim) * 2,                 // proj_in (f16)
                cap_rows * static_cast<std::size_t>(hc_lowrank) * 2,             // final down out (f16)
                cap_rows * static_cast<std::size_t>(hc_lowrank) * 2,             // final down act (bf16)
                cap_rows * static_cast<std::size_t>(hc_dim) * 2,                 // final up out (f16)
                cap_rows * static_cast<std::size_t>(hc_dim) * 2,                 // final up out (bf16)
                cap_rows * static_cast<std::size_t>(hidden) * 2,                 // collapsed
                cap_rows * v_local * 2,                                          // logits bf16
                cap_rows * static_cast<std::size_t>(hidden) * 2,                 // head hadamard
                cap_rows * static_cast<std::size_t>(hidden),                     // head act i8
                cap_rows * sizeof(float),                                        // head act scales
                cap_rows * v_local * sizeof(std::int32_t),                       // head accum
                32ull * mib,                                               // w8a8 workspace
                v_local * hidden,                                          // lm_head prepared i8
                v_local * sizeof(float),                                   // lm_head scales
                static_cast<std::size_t>(hidden) * 2,                      // lm_head suh
                v_local * 2,                                               // lm_head svh
            };
            hr.pool.emplace(hr.device, head_caps);
            auto& hp = *hr.pool;
            hr.final_norm = store_->load_device(lm + "hyper_connection_mixer.hc_norm.weight", hp);
            auto load_f16_as_bf16_head = [&](const std::string& name, std::vector<std::int64_t> shape) {
                const auto raw = store_->load_cpu(name);
                const std::size_t elems = raw.size() / sizeof(std::uint16_t);
                const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
                std::vector<std::uint16_t> bf16(elems);
                for (std::size_t i = 0; i < elems; ++i) {
                    const std::uint16_t h = src[i];
                    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
                    std::uint32_t exp = (h >> 10) & 0x1fu;
                    std::uint32_t mant = h & 0x03ffu;
                    std::uint32_t bits = 0;
                    if (exp == 0) {
                        if (mant == 0) {
                            bits = sign;
                        } else {
                            exp = 1;
                            while ((mant & 0x0400u) == 0) {
                                mant <<= 1;
                                --exp;
                            }
                            mant &= 0x03ffu;
                            bits = sign | ((exp + 112u) << 23) | (mant << 13);
                        }
                    } else if (exp == 31) {
                        bits = sign | 0x7f800000u | (mant << 13);
                    } else {
                        bits = sign | ((exp + 112u) << 23) | (mant << 13);
                    }
                    bits += 0x7fffu + ((bits >> 16) & 1u);
                    bf16[i] = static_cast<std::uint16_t>(bits >> 16);
                }
                auto t = cuda::DeviceTensor::allocate(hp, safetensors::DType::BF16, std::move(shape));
                cuda_check(cudaMemcpy(t.data(), bf16.data(), elems * sizeof(std::uint16_t),
                                      cudaMemcpyHostToDevice),
                           "upload head F16->BF16 weight");
                return t;
            };
            hr.final_down = load_f16_as_bf16_head(
                lm + "hyper_connection_mixer.input_mix_weight_down.weight",
                {hc_lowrank, hc_dim});
            hr.final_up = load_f16_as_bf16_head(
                lm + "hyper_connection_mixer.input_mix_weight_up.weight",
                {hc_dim, hc_lowrank});
            hr.lm_head = runtime::load_exl3_projection_sliced(
                *store_, "lm_head", hidden, vocab_, hr.vocab_offset, hr.vocab_count, hp);

            hr.final_normed = cuda::DeviceTensor::allocate(hp, safetensors::DType::BF16, {head_rows, hc_dim});
            hr.proj_in = cuda::DeviceTensor::allocate(hp, safetensors::DType::F16, {head_rows, hc_dim});
            hr.down_out = cuda::DeviceTensor::allocate(hp, safetensors::DType::F16, {head_rows, hc_lowrank});
            hr.down_act = cuda::DeviceTensor::allocate(hp, safetensors::DType::BF16, {head_rows, hc_lowrank});
            hr.up_out_f16 = cuda::DeviceTensor::allocate(hp, safetensors::DType::F16, {head_rows, hc_dim});
            hr.up_out = cuda::DeviceTensor::allocate(hp, safetensors::DType::BF16, {head_rows, hc_dim});
            hr.collapsed = cuda::DeviceTensor::allocate(hp, safetensors::DType::BF16, {head_rows, hidden});
            hr.logits = cuda::DeviceTensor::allocate(hp, safetensors::DType::BF16, {head_rows, hr.vocab_count});
            hr.head_had = cuda::DeviceTensor::allocate(hp, safetensors::DType::BF16, {head_rows, hidden});
            hr.head_act_i8 = cuda::DeviceTensor::allocate(hp, safetensors::DType::I8, {head_rows, hidden});
            hr.head_scales = cuda::DeviceTensor::allocate(hp, safetensors::DType::F32, {head_rows});
            hr.head_accum = cuda::DeviceTensor::allocate(hp, safetensors::DType::I32, {head_rows, hr.vocab_count});
            hr.head_ws = cuda::DeviceTensor::allocate(hp, safetensors::DType::U8, {32ull * mib});
            hr.gemm = std::make_unique<cuda::CublasBf16Gemm>(hr.device, 32ull * mib);
            hr.head_gemm = std::make_unique<cuda::W8A8Gemm>(hr.head_ws.lease());
            if (gpu_readout_enabled_) {
                // The candidate width is fixed at construction because the launch shapes
                // are baked into the decode graph; a wider capture request falls back to
                // the host sampler instead of being silently truncated.
                hr.sampler = std::make_unique<cuda::GpuSampler>(
                    hr.device, hr.vocab_count, hr.vocab_offset,
                    cuda::GpuSamplerConfig{
                        std::clamp(cfg_.capture_top_k, 1, kMaxCapturedCandidates), true,
                        head_rows});
            }
        }
        cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice rank 0");
        head_logits_host_.reserve(static_cast<std::size_t>(vocab_) * sizeof(std::uint16_t));

        nvlink_all_reduce_ = std::make_shared<cuda::NvlinkAllReduceBf16>(
            cuda::NvlinkAllReduceConfig{
                cfg_.devices,
                hidden,
                0,
                max_m,
                128,
            });

        // ---- layer ranges + looped TP2 executor (true tensor parallel over NVLink) ----
        MultiLayerConfig base;
        base.checkpoint_dir = probe.resolved_dir;
        base.checkpoint_store = store_;
        base.nvlink_all_reduce = nvlink_all_reduce_;
        base.precision_mode = runtime::LayerPrecisionMode::Exl3;
        base.enable_exl3_w8a8_dense = true;
        base.gpu_memory_limit_bytes = cfg_.gpu_memory_limit_mib * mib;
        // Factors, descriptors and the reduction scratch live outside the layer pools, so the
        // memory policy has to know about them or it plans against VRAM that is already gone.
        base.additional_gpu_reserve_bytes =
            policy_registry_ ? policy_registry_->device_bytes(0) : 0;
        // The batch state holds exactly the rows the batch hands out. A sequence that stops
        // decoding is moved out of the way by exchanging it with a decoding one, and an exchange
        // trades the two rows in place, so it needs no row of its own: the extra row this
        // scheduler used to reserve was a whole extra context of KV, indexer keys and recurrent
        // state, which is the largest block a long-context batch could not afford.
        const int batch_rows = rows_;
        base.max_batch_size = batch_rows;
        base.max_seq_len = std::max(cfg_.max_context, max_m);
        base.max_forward_seq_len = max_m;
        // Multi-sequence keeps two state sets: the shared batch and the single-row prefill lane.
        // Single-sequence keeps the historical per-session slots.
        const int max_sessions = multi_sequence_ ? 2 : std::max(1, cfg_.max_sessions);
        const int requested_passes = cfg_.loop_passes > 0 ? cfg_.loop_passes : loop.num_passes;
        if (!adapter_ && requested_passes != 1)
            throw std::invalid_argument("qwen4_looped_backend: recurrent passes require an adapter");
        const int effective_passes = std::clamp(requested_passes, 1, loop.max_passes);
        base.max_state_slots = effective_passes * max_sessions;
        // Widths of the states this backend actually creates, in creation order: each session
        // set is the shared batch followed by the single-row prefill lane. Sizing every slot as
        // a full batch reserved an entire extra batch of per-row QSA and GDN state that nothing
        // ever occupies, which is the largest avoidable block at long context.
        if (multi_sequence_) {
            base.state_slot_batch_sizes.reserve(static_cast<std::size_t>(base.max_state_slots));
            for (int slot = 0; slot < base.max_state_slots; ++slot) {
                base.state_slot_batch_sizes.push_back(slot % 2 == 0 ? batch_rows : 1);
            }
        }
        base.tp_size = 2;
        base.policy = policy_registry_;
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
        base.attn.partial_rotary_factor = info.partial_rotary_factor;
        base.attn.rope_theta = info.rope_theta;
        base.attn.indexer_num_heads = info.indexer_n_heads;
        base.attn.indexer_head_dim = info.indexer_head_dim;
        base.attn.indexer_block_size = std::max(1, info.indexer_compress_ratio);
        base.attn.indexer_topk_blocks = std::max(1, info.indexer_budget / std::max(1, info.indexer_compress_ratio));
        base.num_experts = info.num_experts;
        base.num_experts_per_tok = info.num_experts_per_tok;
        base.moe_intermediate_size = info.moe_intermediate_size;
        base.shared_expert_intermediate_size = info.shared_expert_intermediate_size;
        base.full_attention_period = info.full_attention_interval;

        for (int rank = 0; rank < 2; ++rank) {
            MultiLayerConfig ctx_cfg = base;
            ctx_cfg.device_id = cfg_.devices[static_cast<std::size_t>(rank)];
            ctx_cfg.tp_rank = rank;
            ctx_cfg.tp_size = 2;
            shared_exec_ctxs_[static_cast<std::size_t>(rank)] =
                runtime::create_shared_layer_execution_context(ctx_cfg);
        }

        if (cfg_.enable_ple && info.has_ple) {
            ple_sync_ = std::make_shared<PlePeerSync>(cfg_.devices[0], cfg_.devices[1]);
        }

        // All ranges are resident and sharded TP=2 across both GPUs. Each layer
        // owns a private 1/2 weight pool and its persistent 1/2 state slots while
        // sharing one per-device transient execution context across all layers on that GPU.
        LoopedQwen4Tp2Config tcfg;
        tcfg.loop = loop;
        tcfg.requested_passes = cfg_.loop_passes;
        tcfg.loop_cd_omega_override = cfg_.loop_cd_omega;
        tcfg.devices = cfg_.devices;
        tcfg.split_layer = cfg_.split_layer;
        tcfg.max_tokens = max_m;
        tcfg.tensor_parallel = true;
        tcfg.nvlink_all_reduce = nvlink_all_reduce_;
        // One set of M-RoPE tables per rank. The ten QSA layers live in ten ranges because the
        // executor starts a range at every mixer, so the tables have to belong to the rank; owned
        // per layer they were ten copies of bytes that only differ by position.
        std::array<std::shared_ptr<runtime::SharedRopeTables>, 2> rank_ropes{};
        for (int rank = 0; rank < 2; ++rank) {
            MultiLayerConfig rc = base;
            rc.device_id = cfg_.devices[static_cast<std::size_t>(rank)];
            rank_ropes[static_cast<std::size_t>(rank)] =
                std::make_shared<runtime::SharedRopeTables>(rc.device_id, rc);
        }
        tcfg.shared_rope = rank_ropes;
        const int ple_eos_id = read_ple_eos_id(probe.resolved_dir, 248044);
        tcfg.range_factory = [&, base, rank_ropes, ple_eos_id, max_sessions, effective_passes](
                                 int rank, int start, int count) -> std::unique_ptr<ILoopRange> {
            MultiLayerConfig rc = base;
            rc.device_id = cfg_.devices[static_cast<std::size_t>(rank)];
            rc.shared_exec_ctx = shared_exec_ctxs_[static_cast<std::size_t>(rank)];
            rc.shared_rope = rank_ropes[static_cast<std::size_t>(rank)];
            rc.nvlink_all_reduce = nvlink_all_reduce_;
            rc.tp_rank = rank;
            rc.tp_size = 2;
            const bool is_core = (start >= loop.core_start && start < loop.core_end);
            rc.max_state_slots = is_core ? (effective_passes * max_sessions) : max_sessions;
            if (cfg_.enable_ple && info.has_ple && start == 0 && count >= 2) {
                MultiLayerConfig c0 = rc;
                c0.start_layer = 0;
                c0.num_layers = 1;
                auto layer0 = looped::make_multilayer_range_factory(c0, /*resident=*/true)(0, 1);

                MultiLayerConfig c1 = rc;
                c1.start_layer = 1;
                c1.num_layers = count - 1;
                auto rest = looped::make_multilayer_range_factory(c1, /*resident=*/true)(1, count - 1);

                if (rank == 0) {
                    auto ple = std::make_unique<Qwen4PleModule>(
                        probe.resolved_dir, store_, head_ranks_[0].gemm.get(), cfg_.devices[0],
                        info.hidden_size, info.hc_count, info.ngram_size, ple_eos_id,
                        info.rms_norm_eps, max_m, batch_rows);
                    auto wrapped = std::make_unique<PlePreludeRange>(
                        std::move(layer0), std::move(rest), std::move(ple),
                        cfg_.devices[0], max_m, hc_dim, rc.max_state_slots, count,
                        ple_sync_, nvlink_all_reduce_);
                    ple_prelude_ = wrapped.get();
                    return wrapped;
                }
                return std::make_unique<PlePeerPreludeRange>(
                    std::move(layer0), std::move(rest),
                    cfg_.devices[1], max_m, hc_dim, count, ple_sync_, nvlink_all_reduce_);
            }
            rc.start_layer = start;
            rc.num_layers = count;
            return looped::make_multilayer_range_factory(rc, /*resident=*/true)(start, count);
        };
        executor_ = std::make_unique<LoopedQwen4Tp2Executor>(tcfg, adapter_);
        passes_ = executor_->effective_passes();
        rank1_launcher_ = std::make_unique<Rank1GraphLauncher>(cfg_.devices[1]);
        if (multi_sequence_) {
            ms_batch_ = executor_->create_state(batch_rows);
            ms_slots_.assign(static_cast<std::size_t>(rows_), nullptr);
            // A qualification control: a negative window turns parking off, which reproduces
            // what the engine did before the scheduler had it, on the same build.
            if (const char* park = std::getenv("HOMEENGINE_MULTISEQ_PARK_US"); park && *park) {
                ms_park_window_ = std::chrono::microseconds(std::atoi(park));
            }
            ms_prefill_session_ = std::make_unique<Qwen4Session>();
            ms_prefill_session_->state = executor_->create_state(1);
        }
    }

    [[nodiscard]] std::string model_id() const override { return cfg_.model_id; }
    [[nodiscard]] std::string lora_identity() const {
        return policy_registry_ ? policy_registry_->status().active : std::string{};
    }
    [[nodiscard]] std::size_t lora_bytes() const {
        // Both ranks hold the same slice width for this adapter, so one rank's figure is the
        // per-GPU cost; the two are reported separately where they differ. This counts the
        // descriptors and the reduction scratch as well as the factors.
        return policy_registry_ ? policy_registry_->device_bytes(0) : 0;
    }
    [[nodiscard]] IPolicyControl* policy_control() override {
        return policy_registry_ ? this : nullptr;
    }

   private:
    [[nodiscard]] IPolicyControl::Status status() const override {
        IPolicyControl::Status out;
        if (!policy_registry_) return out;
        const auto registry = policy_registry_->status();
        out.active = registry.active;
        out.active_name = registry.active_name;
        out.generation = registry.generation;
        out.resident = registry.resident;
        out.pending = registry.pending;
        out.rollouts_in_flight = registry.rollouts_in_flight;
        out.device_bytes = registry.device_bytes;
        return out;
    }
    std::string load(const std::string& directory, bool activate_now, std::string& reason) override {
        if (!policy_registry_)
            throw std::runtime_error("this backend was started without a policy set");
        if (directory.empty()) throw std::runtime_error("'path' must name a PEFT adapter directory");
        const std::string identity = policy_registry_->load(std::filesystem::path(directory));
        if (activate_now) policy_registry_->activate(identity, reason);
        return identity;
    }
    bool activate(const std::string& identity, std::string& reason) override {
        if (!policy_registry_)
            throw std::runtime_error("this backend was started without a policy set");
        return policy_registry_->activate(identity, reason);
    }
    void unload(const std::string& identity) override {
        if (!policy_registry_)
            throw std::runtime_error("this backend was started without a policy set");
        policy_registry_->unload(identity);
    }

   public:
    [[nodiscard]] std::string backend_name() const override {
        std::string name = adapter_ ? "qwen4-moe-loop37-tp2-nvlink-T" + std::to_string(passes_)
                                    : "qwen4-moe-tp2-nvlink-vanilla-T1";
        if (policy_registry_ && !policy_registry_->status().active.empty()) name += "+lora";
        return name;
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
        ~Qwen4Session() override { destroy_graphs(); }
        void destroy_graphs() noexcept {
            for (auto& exec : decode_graph_exec) {
                if (exec) {
                    (void)cudaGraphExecDestroy(exec);
                    exec = nullptr;
                }
            }
        }
        LoopedQwen4Tp2Executor::State state;
        cudaGraphExec_t decode_graph_exec[2] = {nullptr, nullptr};
        // A graph bakes its readout in: one is captured with the device sampler, the other
        // with the full-row copy. Replaying the wrong one silently reads a stale buffer.
        bool decode_graph_device_readout = false;
        bool decode_graph_has_readout = false;
        bool decode_warmup_done = false;
        int max_seen_m = 1;
        int sequence_len = 0;
        // Multi-sequence: a row of the shared batch, or -1 while still prefilling.
        int slot = -1;
        // Result of the step this session is currently waiting for.
        bool step_ready = false;
        NextTokenResult step_result;
        training::TokenScore score_result;
        std::vector<float> step_full_logits;
        // Policy version pinned at create_session() for the whole rollout/scoring trajectory.
        std::string policy_id_val;
        std::string policy_name_val;
        std::uint64_t policy_generation_val = 0;
        [[nodiscard]] std::string policy_id() const override { return policy_id_val; }
        [[nodiscard]] std::string policy_name() const override { return policy_name_val; }
        [[nodiscard]] std::uint64_t policy_generation() const override {
            return policy_generation_val;
        }
        // When this sequence last handed the engine a token, and whether the scheduler has
        // parked it. A parked sequence still owns a row but has no work in this step: it sits
        // above the pending rows so it cannot block them, and the next submission clears both.
        std::chrono::steady_clock::time_point last_submit{};
        bool parked = false;
        // This sequence's own logical capacity. The batch is provisioned for the widest window it
        // can hold; this is what this one may occupy, and it is enforced against this sequence
        // alone, so a 128K subagent and a 512K main sequence share a step without either deciding
        // what the other may hold.
        int limit = 0;
        [[nodiscard]] int context_limit() const override { return limit; }
        // Set when the device refused the pages this sequence needed. Nothing ran for it, so the
        // request unwinds on this message while the rest of the batch keeps decoding.
        std::string denied;
    };

    [[nodiscard]] std::unique_ptr<Session> create_session(int context_limit) override {
        auto s = std::make_unique<Qwen4Session>();
        // The ceiling is what the batch reserved; a session may ask for less and is held to it.
        // Asking for more is refused rather than clamped: a caller that sized a prompt against
        // 512K must not silently receive a 16K sequence.
        const int ceiling = std::max(1, cfg_.max_context);
        const int asked = context_limit > 0 ? context_limit : default_context_limit_;
        if (asked > ceiling) {
            throw std::invalid_argument("qwen4: context limit " + std::to_string(asked) +
                                        " exceeds the engine's context window (" +
                                        std::to_string(ceiling) + ")");
        }
        s->limit = asked > 0 ? asked : ceiling;
        if (!multi_sequence_) s->state = executor_->create_state(1);
        // One request is one rollout: it must be served by a single policy version from its
        // first token to its last, so the registry counts it and refuses to swap under it.
        if (policy_registry_) {
            const auto snap = policy_registry_->rollout_begin();
            s->policy_id_val = snap.identity;
            s->policy_name_val = snap.name;
            s->policy_generation_val = snap.generation;
        }
        return s;
    }
    void destroy_session(Session& s) override {
        auto& qs = static_cast<Qwen4Session&>(s);
        // Released first: whatever the teardown below does, the batch must not stay marked as
        // in flight, or a parked activation would never land.
        if (policy_registry_) policy_registry_->rollout_end();
        qs.destroy_graphs();
        if (multi_sequence_) {
            release_batch_slot(qs);
            return;
        }
        executor_->destroy_state(qs.state);
    }

    // The batched path serializes its own steps, so the server must not wrap a call in a
    // process-wide lock: several request threads have to be inside the backend at once for
    // a batch to form.
    [[nodiscard]] bool concurrent_forward() const override { return multi_sequence_; }

    std::vector<float> forward_last_logits(Session& session,
                                           const std::vector<std::int32_t>& tokens) override {
        if (multi_sequence_) return run_multi_prefill(session, tokens);
        // The single-sequence path is one row with the whole device to itself, but a session that
        // declared a limit still gets that limit: it is a promise to the caller, and the only way
        // a caller can rely on it is if it holds on every route.
        auto& qs = static_cast<Qwen4Session&>(session);
        if (qs.sequence_len + static_cast<int>(tokens.size()) + 1 > qs.limit) {
            throw std::length_error(
                "qwen4: this session's context limit is " + std::to_string(qs.limit) +
                " tokens and the forward would reach " +
                std::to_string(qs.sequence_len + static_cast<int>(tokens.size()) + 1));
        }
        return run_forward(session, tokens, false, nullptr);
    }

    bool forward_next_token(Session& session,
                            const std::vector<std::int32_t>& tokens,
                            std::int32_t& token_out) override {
        if (!gpu_readout_enabled_) return false;
        if (!decode_graph_applicable(tokens)) return false;
        run_forward(session, tokens, true, &token_out);
        return true;
    }

    bool forward_next_token_ex(Session& session,
                               const std::vector<std::int32_t>& tokens,
                               const NextTokenRequest& request,
                               NextTokenResult& result) override {
        if (!gpu_readout_enabled_) return false;
        if (!decode_graph_applicable(tokens)) return false;
        if (!device_sampling_applicable(request)) return false;
        if (multi_sequence_) return run_multi_decode(session, tokens, request, result);
        run_forward(session, tokens, true, nullptr, &request, &result);
        return true;
    }

    bool forward_score_token(Session& session,
                             const std::vector<std::int32_t>& tokens,
                             const ScoreTokenRequest& request,
                             training::TokenScore& score_out,
                             std::vector<float>* full_logits_out = nullptr) override {
        if (!gpu_readout_enabled_) return false;
        if (!decode_graph_applicable(tokens)) return false;
        if (!request.require_full_logits && !device_score_applicable(request)) return false;
        if (request.require_full_logits && full_logits_out == nullptr) return false;
        if (multi_sequence_) {
            return run_multi_score(session, tokens, request, score_out, full_logits_out);
        }
        run_forward(session, tokens, true, nullptr, nullptr, nullptr, &request, &score_out,
                    full_logits_out);
        return true;
    }

    [[nodiscard]] training::TrajectoryScoreResult score_trajectory(
        const training::TrajectoryScoreRequest& request) override {
        if (request.prompt_token_ids.empty()) {
            throw std::invalid_argument("score_trajectory: prompt_token_ids must be non-empty");
        }
        if (request.target_token_ids.empty()) {
            throw std::invalid_argument("score_trajectory: target_token_ids must be non-empty");
        }
        for (std::int32_t tok : request.prompt_token_ids) {
            if (tok < 0 || tok >= vocab_) {
                throw std::out_of_range("score_trajectory: prompt token id out of range");
            }
        }
        for (std::int32_t tok : request.target_token_ids) {
            if (tok < 0 || tok >= vocab_) {
                throw std::out_of_range("score_trajectory: target token id out of range");
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto session = create_session(request.context_limit);
        struct SessionGuard {
            Qwen4LoopedBackend* b;
            std::unique_ptr<Session> s;
            ~SessionGuard() {
                if (s) {
                    b->destroy_session(*s);
                    s.release();
                }
            }
        } guard{this, std::move(session)};

        auto& qs = static_cast<Qwen4Session&>(*guard.s);
        training::TrajectoryScoreResult result;
        result.policy_id = qs.policy_id_val;
        result.policy_name = qs.policy_name_val;
        result.policy_generation = qs.policy_generation_val;
        result.mode_used = request.mode;
        if (request.require_policy && result.policy_id != request.expected_policy_id) {
            throw training::PolicyMismatchError(
                "policy mismatch: expected '" + request.expected_policy_id + "', active '" +
                result.policy_id + "'");
        }

        const std::size_t total_tokens =
            request.prompt_token_ids.size() + request.target_token_ids.size();
        if (total_tokens > static_cast<std::size_t>(qs.limit)) {
            throw std::length_error(
                "qwen4 score_trajectory: trajectory length " + std::to_string(total_tokens) +
                " exceeds this session's context limit (" + std::to_string(qs.limit) + ")");
        }

        SamplingParams sp;
        sp.temperature = request.temperature;
        sp.top_k = request.top_k > 0 ? request.top_k : 0;
        sp.top_p = request.top_p;
        sp.presence_penalty = request.presence_penalty;
        sp.frequency_penalty = request.frequency_penalty;
        sp.top_logprobs = std::clamp(request.top_logprobs, 0,
                                     training::CaptureOptions::kMaxTopLogprobs);
        const bool need_counts = (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f);
        std::vector<int> counts(need_counts ? static_cast<std::size_t>(vocab_) : 0, 0);

        ScoreTokenRequest base_req;
        base_req.temperature = sp.temperature;
        base_req.top_k = sp.top_k;
        base_req.top_p = sp.top_p;
        base_req.capture_top_k = sp.top_logprobs;
        const bool gpu_ok = gpu_readout_enabled_ && !need_counts && device_score_applicable(base_req);
        base_req.require_full_logits = !gpu_ok;

        const std::size_t n_targets = request.target_token_ids.size();
        result.scores.reserve(n_targets);

        if (request.mode == training::TeacherForcingMode::DecodeExact) {
            if (multi_sequence_ && n_targets == 1) {
                const auto prefill_start = std::chrono::steady_clock::now();
                const std::vector<float> logits0 =
                    run_multi_prefill_only(request.prompt_token_ids);
                const auto prefill_end = std::chrono::steady_clock::now();
                result.prefill_ms =
                    std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();
                const auto score_start = std::chrono::steady_clock::now();
                result.scores.push_back(
                    score_token_from_logits(logits0, request.target_token_ids[0], sp, counts));
                const auto end = std::chrono::steady_clock::now();
                result.score_ms =
                    std::chrono::duration<double, std::milli>(end - score_start).count();
                result.total_ms = std::chrono::duration<double, std::milli>(end - t0).count();
                return result;
            }

            const auto prefill_start = std::chrono::steady_clock::now();
            const std::vector<float> logits0 =
                forward_last_logits(*guard.s, request.prompt_token_ids);
            const auto prefill_end = std::chrono::steady_clock::now();
            result.prefill_ms =
                std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();

            const auto score_start = std::chrono::steady_clock::now();
            result.scores.push_back(
                score_token_from_logits(logits0, request.target_token_ids[0], sp, counts));
            if (need_counts) ++counts[static_cast<std::size_t>(request.target_token_ids[0])];

            std::vector<float> full_logits;
            for (std::size_t t = 1; t < n_targets; ++t) {
                ScoreTokenRequest sreq = base_req;
                sreq.target_token_id = request.target_token_ids[t];
                training::TokenScore sc;
                if (gpu_ok) {
                    if (!forward_score_token(*guard.s, {request.target_token_ids[t - 1]}, sreq,
                                             sc, nullptr)) {
                        throw std::runtime_error(
                            "qwen4 score_trajectory: device scoring failed");
                    }
                } else if (gpu_readout_enabled_ &&
                           forward_score_token(*guard.s, {request.target_token_ids[t - 1]}, sreq,
                                               sc, &full_logits)) {
                    sc = score_token_from_logits(full_logits, sreq.target_token_id, sp, counts);
                } else {
                    full_logits =
                        forward_last_logits(*guard.s, {request.target_token_ids[t - 1]});
                    sc = score_token_from_logits(full_logits, sreq.target_token_id, sp, counts);
                }
                result.scores.push_back(std::move(sc));
                if (need_counts) ++counts[static_cast<std::size_t>(request.target_token_ids[t])];
            }
            const auto end = std::chrono::steady_clock::now();
            result.score_ms = std::chrono::duration<double, std::milli>(end - score_start).count();
            result.total_ms = std::chrono::duration<double, std::milli>(end - t0).count();
            return result;
        }

        // PrefillChunked mode
        return score_trajectory_prefill_chunked(qs, request, sp, base_req, gpu_ok, need_counts,
                                               counts, t0, result);
    }

    // Qualification hook: the FP32 logits row of one batch row from the last batched
    // step. Only populated when HOMEENGINE_MULTISEQ_LOGITS_DUMP=1, which copies each
    // rank's shard of the step's logits back to the host.
    // [step][row], appended once per batched step while the dump is enabled.
    [[nodiscard]] std::vector<float> take_step_logits(int step, int row) {
        std::lock_guard<std::mutex> lk(ms_logits_mu_);
        if (step < 0 || step >= static_cast<int>(ms_step_logits_.size())) return {};
        const auto& rows = ms_step_logits_[static_cast<std::size_t>(step)];
        if (row < 0 || row >= static_cast<int>(rows.size())) return {};
        return rows[static_cast<std::size_t>(row)];
    }
    [[nodiscard]] int step_logits_count() const {
        std::lock_guard<std::mutex> lk(ms_logits_mu_);
        return static_cast<int>(ms_step_logits_.size());
    }
    // A row's session for one dumped step. The scheduler moves sessions between rows, so the
    // row a session occupies cannot be derived from the order it was admitted in.
    [[nodiscard]] const Session* step_row_session(int step, int row) const {
        std::lock_guard<std::mutex> lk(ms_logits_mu_);
        if (step < 0 || step >= static_cast<int>(ms_step_row_sessions_.size())) return nullptr;
        const auto& rows = ms_step_row_sessions_[static_cast<std::size_t>(step)];
        if (row < 0 || row >= static_cast<int>(rows.size())) return nullptr;
        return rows[static_cast<std::size_t>(row)];
    }
    [[nodiscard]] bool step_logits_enabled() const noexcept { return logits_dump_enabled(); }
    [[nodiscard]] bool multi_sequence_mode() const noexcept { return multi_sequence_; }
    [[nodiscard]] int multi_sequence_rows() const noexcept { return rows_; }
    [[nodiscard]] int multi_sequence_active() const noexcept { return ms_active_; }
    // Qualification counters: how often the scheduler had to move rows to keep a sequence
    // that is not decoding out of the way, and what those moves cost.
    [[nodiscard]] std::size_t multi_sequence_parks() const noexcept { return ms_parks_; }
    [[nodiscard]] std::size_t multi_sequence_denials() const noexcept { return ms_denials_; }
    [[nodiscard]] long long multi_sequence_park_micros() const noexcept {
        return static_cast<long long>(ms_park_time_.count());
    }
    // The page-mapped caches of both ranks: the address space the declared windows hold, the
    // device bytes behind them now, and what the pool has had to buy to keep up.
    [[nodiscard]] std::array<Qwen4PageMemory, 2> page_memory() const {
        std::array<Qwen4PageMemory, 2> out{};
        for (std::size_t rank = 0; rank < out.size(); ++rank) {
            const auto& stats =
                cuda::DevicePagePool::for_device(cfg_.devices[rank]).stats();
            out[rank].reserved_bytes = stats.reserved_bytes;
            out[rank].mapped_bytes = stats.mapped_bytes;
            out[rank].idle_bytes = stats.idle_bytes;
            out[rank].peak_bytes = stats.peak_live_bytes;
            out[rank].chunks_created = stats.chunks_created;
            out[rank].chunks_reused = stats.chunks_reused;
            out[rank].pages_mapped = stats.pages_mapped;
            out[rank].chunks_denied = stats.chunks_denied;
        }
        return out;
    }

    [[nodiscard]] int prefill_lane_tokens() const {
        return ms_prefill_session_ ? ms_prefill_session_->sequence_len : 0;
    }

    // Hands every idle chunk back to the driver. Mapped pages belong to a live reservation and are
    // not touched.
    std::size_t release_idle_pages() {
        std::size_t released = 0;
        for (int rank = 0; rank < 2; ++rank) {
            cuda::DeviceGuard guard(cfg_.devices[static_cast<std::size_t>(rank)]);
            auto& pool = cuda::DevicePagePool::for_device(cfg_.devices[static_cast<std::size_t>(rank)]);
            const std::size_t before = pool.stats().idle_bytes;
            pool.trim();
            released += before - pool.stats().idle_bytes;
        }
        return released;
    }
    void set_mono_decode_graph_disabled(bool disabled) noexcept {
        mono_graph_override_disabled_ = disabled;
    }

private:
    static bool logits_dump_enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("HOMEENGINE_MULTISEQ_LOGITS_DUMP");
            return value && value[0] == '1' && value[1] == '\0';
        }();
        return enabled;
    }

    void capture_step_logits(int n, std::vector<const Session*> sessions) {
        const int vocab = vocab_;
        const int half = vocab / 2;
        std::vector<std::vector<float>> step_rows(static_cast<std::size_t>(n));
        std::vector<std::uint16_t> shard0(static_cast<std::size_t>(n) * static_cast<std::size_t>(half));
        std::vector<std::uint16_t> shard1(static_cast<std::size_t>(n) *
                                          static_cast<std::size_t>(vocab - half));
        for (int rank = 0; rank < 2; ++rank) {
            auto& hr = head_ranks_[static_cast<std::size_t>(rank)];
            cuda_check(cudaSetDevice(hr.device), "dump logits setDevice");
            if (rank == 0) {
                cuda_check(cudaStreamSynchronize(executor_->stream(0)), "dump logits drain rank0");
                cuda_check(cudaMemcpy(shard0.data(), hr.logits.data(),
                                      shard0.size() * sizeof(std::uint16_t),
                                      cudaMemcpyDeviceToHost),
                           "dump logits rank0");
            } else {
                cuda_check(cudaStreamSynchronize(executor_->stream(1)), "dump logits drain rank1");
                cuda_check(cudaMemcpy(shard1.data(), hr.logits.data(),
                                      shard1.size() * sizeof(std::uint16_t),
                                      cudaMemcpyDeviceToHost),
                           "dump logits rank1");
            }
        }
        cuda_check(cudaSetDevice(cfg_.devices[0]), "dump logits restore rank0");
        auto to_float = [](std::uint16_t bits) {
            const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
            float value = 0.0f;
            std::memcpy(&value, &widened, sizeof(value));
            return value;
        };
        std::lock_guard<std::mutex> lk(ms_logits_mu_);
        for (int row = 0; row < n; ++row) {
            auto& out = step_rows[static_cast<std::size_t>(row)];
            out.resize(static_cast<std::size_t>(vocab));
            const std::uint16_t* r0 = shard0.data() + static_cast<std::size_t>(row) * half;
            const std::uint16_t* r1 = shard1.data() +
                                      static_cast<std::size_t>(row) * (vocab - half);
            for (int i = 0; i < half; ++i) out[static_cast<std::size_t>(i)] = to_float(r0[i]);
            for (int i = 0; i < vocab - half; ++i) {
                out[static_cast<std::size_t>(half + i)] = to_float(r1[i]);
            }
        }
        ms_step_logits_.push_back(std::move(step_rows));
        ms_step_row_sessions_.push_back(std::move(sessions));
    }

    // ------------------------------------------------------------------------------
    // Native multi-sequence execution
    //
    // One shared batch state holds `rows_` sequences, one per row. Rows advance together
    // (one token per step, or one equal-width prefill chunk) but each keeps its own QSA
    // cursor, KV prefix and GDN recurrent state, so their context lengths differ freely.
    //
    // A decode step batches whatever sessions submitted a token, so no background thread
    // is needed: the first arriving request becomes the step leader, takes the whole
    // pending list, runs one batched forward and publishes every row's result. Requests
    // that arrive while the leader runs are picked up by the next step.
    // ------------------------------------------------------------------------------

    struct PendingStep {
        Qwen4Session* session = nullptr;
        std::int32_t token = -1;
        NextTokenRequest request;
        NextTokenResult done;
        bool is_score = false;
        ScoreTokenRequest score_request;
        training::TokenScore score_done;
        std::vector<float> full_logits;
    };

    std::mutex ms_mu_;               // pending list and per-session results
    std::mutex ms_gpu_mu_;           // every multi-sequence GPU operation, one at a time
    std::condition_variable ms_done_cv_;
    // Ownership of the single prefill lane. Separate from `ms_gpu_mu_` because the lane is held
    // across a whole prompt while the device lock is released between chunks.
    std::mutex ms_lane_mu_;
    std::condition_variable ms_lane_cv_;
    bool ms_lane_busy_ = false;
    // Logical capacity a session gets when it asks for none. 0 means the batch ceiling.
    int default_context_limit_ = 0;
    std::vector<PendingStep> ms_pending_;
    bool ms_stepping_ = false;
    int ms_active_ = 0;
    LoopedQwen4Tp2Executor::State ms_batch_;
    std::unique_ptr<Qwen4Session> ms_prefill_session_;
    std::vector<Qwen4Session*> ms_slots_;
    std::map<int, std::array<cudaGraphExec_t, 2>> ms_graphs_;
    std::set<int> ms_warmed_;  // widths that ran one eager step before being captured
    // Widths whose capture could not be instantiated on this device. They stay on the eager path
    // for the life of the backend rather than retrying a capture the device has already refused.
    std::set<int> ms_eager_widths_;
    // How long a step leader waits for the rest of the active rows to submit a token.
    // Upper bound on how long a leader waits for a straggler to complete the batch. With
    // the wakeup on submission this is only paid when a sequence really is late, so the
    // window trades a little latency at low concurrency for a wider step.
    int ms_batch_window_us_ = 500;
    // How long a resident row may stay silent before the leader stops waiting for it. One
    // batch window covers a straggler; past this, the sequence is not coming back this step
    // (a tool call is in flight, or the client is thinking) and every other sequence would
    // be paying for it on every step.
    std::chrono::microseconds ms_park_window_{2000};
    std::size_t ms_parks_ = 0;
    std::chrono::microseconds ms_park_time_{0};
    // Steps the device cut short because it had no page for the next row. Non-zero is how a
    // qualification run tells an admission that ran out of VRAM from one that was merely slow.
    std::size_t ms_denials_ = 0;
    mutable std::mutex ms_logits_mu_;
    std::vector<std::vector<std::vector<float>>> ms_step_logits_;
    // Which session each row of a dumped step belonged to, parallel to `ms_step_logits_`.
    std::vector<std::vector<const Session*>> ms_step_row_sessions_;

    void admit_locked(Qwen4Session& session) {
        // Prefill already wrote this sequence into row 0 of the prefill lane.
        int slot = -1;
        for (int i = 0; i < rows_; ++i) {
            if (ms_slots_[static_cast<std::size_t>(i)] == nullptr) {
                slot = i;
                break;
            }
        }
        if (slot < 0) throw std::runtime_error("qwen4 multi-sequence: no free batch row");
        cuda::DeviceGuard guard(cfg_.devices[0]);
        // The prompt is on the lane until the row it becomes holds it. A device that refuses the
        // copy leaves the row as it found it -- grow_row unwinds what it mapped -- but it also
        // leaves the lane holding a whole prompt, and the next sequence to prefill would build on
        // top of a prefix that belongs to nobody. The lane is dropped before the failure travels.
        try {
            // The lane's pages become the row's: the caches are not duplicated, and the row reads
            // them at the addresses a captured graph already holds. A state that cannot trade
            // pages -- an eager allocation, a recurrent layer, two geometries whose pages cover
            // different tokens -- is copied, which is the whole of the previous behaviour.
            executor_->move_row(ms_batch_, slot, ms_prefill_session_->state, 0);
            executor_->reset_row(ms_prefill_session_->state, 0);
        } catch (...) {
            reset_prefill_lane_locked();
            throw;
        }
        ms_slots_[static_cast<std::size_t>(slot)] = &session;
        session.slot = slot;
        // A freshly admitted row counts as decoding from this instant: the batching window
        // should wait for its first token like it waits for any other.
        session.last_submit = std::chrono::steady_clock::now();
        session.parked = false;
        session.sequence_len = ms_prefill_session_->sequence_len;
        ms_prefill_session_->sequence_len = 0;
        ms_prefill_session_->decode_warmup_done = false;
        ms_prefill_session_->max_seen_m = 1;
        ms_active_ = std::max(ms_active_, slot + 1);
    }

    void release_batch_slot(Qwen4Session& session) {
        std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
        std::lock_guard<std::mutex> lk(ms_mu_);
        const int slot = session.slot;
        if (slot < 0) return;
        session.slot = -1;
        // Highest occupied row with `slot` still counted: that is the row this release leaves
        // vacant, either because it is the retiring row itself or because it moves down into
        // the hole. Reading the highest row *after* clearing `slot` reported one row too few
        // whenever the last row retired, so the active count dropped by two and `reset_row`
        // zeroed a row that was still decoding.
        int last = slot;
        for (int i = rows_ - 1; i > slot; --i) {
            if (ms_slots_[static_cast<std::size_t>(i)] != nullptr) { last = i; break; }
        }
        ms_slots_[static_cast<std::size_t>(slot)] = nullptr;
        // Keep the active rows contiguous: the last active row moves down into the hole.
        //
        // This runs from a session destructor, so it cannot let an exception out, and the move is
        // the one thing here that can fail: it needs the destination to hold everything the source
        // holds, and a device that just refused this sequence's pages may refuse that too. When it
        // does, nothing moves and the batch is cut back to the prefix below the hole instead --
        // the sequences above it keep their state but can no longer advance, so they fail their
        // own requests rather than reading a neighbour's caches.
        bool compacted = true;
        if (slot < last) {
            try {
                cuda::DeviceGuard guard(cfg_.devices[0]);
                executor_->copy_row(ms_batch_, slot, ms_batch_, last);
            } catch (...) {
                compacted = false;
            }
        }
        if (compacted) {
            if (slot < last) {
                Qwen4Session* moved = ms_slots_[static_cast<std::size_t>(last)];
                ms_slots_[static_cast<std::size_t>(slot)] = moved;
                ms_slots_[static_cast<std::size_t>(last)] = nullptr;
                if (moved != nullptr) moved->slot = slot;
            }
            try {
                cuda::DeviceGuard guard(cfg_.devices[0]);
                executor_->reset_row(ms_batch_, last);
            } catch (...) {
                // A row that could not be cleared still holds its pages; the next sequence
                // admitted to it resets it before writing, so nothing reads stale state.
            }
            ms_active_ = last;
        } else {
            ms_active_ = slot;
            for (int row = slot; row < static_cast<int>(ms_slots_.size()); ++row) {
                if (auto* stranded = ms_slots_[static_cast<std::size_t>(row)]) {
                    stranded->denied =
                        "qwen4 multi-sequence: no device memory to compact the batch after a "
                        "retirement";
                    stranded->parked = true;
                }
            }
        }
        ms_done_cv_.notify_all();
    }

    // Prefill runs on the historical single-row path and is copied into a batch row when
    // the prompt is exhausted, which keeps prefill bit-identical to the mono-sequence path.
    std::vector<float> run_multi_prefill(Session& session, const std::vector<std::int32_t>& tokens) {
        auto& qs = static_cast<Qwen4Session&>(session);
        if (qs.slot >= 0) {
            throw std::logic_error("qwen4 multi-sequence: forward_last_logits on an admitted session");
        }
        // Checked before a single chunk runs, so an oversized prompt costs nothing and leaves
        // nothing behind. The +1 is the token the request needs room to draw.
        if (static_cast<int>(tokens.size()) + 1 > qs.limit) {
            throw std::length_error(
                "qwen4 multi-sequence: prompt of " + std::to_string(tokens.size()) +
                " tokens exceeds this session's context limit (" + std::to_string(qs.limit) + ")");
        }
        // One lane holds one cursor, so two admissions cannot share it: interleaved chunks would
        // build a prefix that belongs to neither sequence. The lane is therefore held for the
        // whole prompt, while the device lock is still released between chunks -- a 512K prefill
        // is minutes of work and the sequences already decoding must keep advancing through it.
        std::unique_lock<std::mutex> lane(ms_lane_mu_);
        ms_lane_cv_.wait(lane, [&] { return !ms_lane_busy_; });
        ms_lane_busy_ = true;
        lane.unlock();
        struct LaneRelease {
            std::mutex& mu;
            std::condition_variable& cv;
            bool& busy;
            ~LaneRelease() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv.notify_all();
            }
        } lane_release{ms_lane_mu_, ms_lane_cv_, ms_lane_busy_};

        const int chunk = std::max(1, cfg_.prefill_chunk);
        std::vector<float> logits;
        try {
            for (std::size_t off = 0; off < tokens.size(); off += static_cast<std::size_t>(chunk)) {
                const std::size_t take = std::min<std::size_t>(chunk, tokens.size() - off);
                std::vector<std::int32_t> piece(tokens.begin() + static_cast<std::ptrdiff_t>(off),
                                                tokens.begin() + static_cast<std::ptrdiff_t>(off + take));
                std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
                logits = run_forward(*ms_prefill_session_, piece, false, nullptr);
            }
        } catch (...) {
            // Whatever stopped the prompt -- a device that ran out of pages, an oversized chunk --
            // the lane must not keep half of it. The next admission starts at cursor 0, and a
            // leftover prefix would be state from a sequence that was never admitted.
            std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
            reset_prefill_lane_locked();
            throw;
        }
        {
            std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
            std::lock_guard<std::mutex> lk(ms_mu_);
            admit_locked(qs);
        }
        return logits;
    }

    // Runs prefill on the single-row prefill lane without admitting to the batch, then
    // resets the lane so it is clean for the next request.
    std::vector<float> run_multi_prefill_only(const std::vector<std::int32_t>& tokens) {
        std::unique_lock<std::mutex> lane(ms_lane_mu_);
        ms_lane_cv_.wait(lane, [&] { return !ms_lane_busy_; });
        ms_lane_busy_ = true;
        lane.unlock();
        struct LaneRelease {
            std::mutex& mu;
            std::condition_variable& cv;
            bool& busy;
            ~LaneRelease() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv.notify_all();
            }
        } lane_release{ms_lane_mu_, ms_lane_cv_, ms_lane_busy_};

        const int chunk = std::max(1, cfg_.prefill_chunk);
        std::vector<float> logits;
        try {
            for (std::size_t off = 0; off < tokens.size(); off += static_cast<std::size_t>(chunk)) {
                const std::size_t take = std::min<std::size_t>(chunk, tokens.size() - off);
                std::vector<std::int32_t> piece(
                    tokens.begin() + static_cast<std::ptrdiff_t>(off),
                    tokens.begin() + static_cast<std::ptrdiff_t>(off + take));
                std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
                logits = run_forward(*ms_prefill_session_, piece, false, nullptr);
            }
        } catch (...) {
            std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
            reset_prefill_lane_locked();
            throw;
        }
        {
            std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
            reset_prefill_lane_locked();
        }
        return logits;
    }

    // Clearing the lane has to drop its cursor, not just its caches: `sequence_len` is the host
    // mirror the next chunk's growth and RoPE positions are computed from.
    void reset_prefill_lane_locked() {
        cuda::DeviceGuard guard(cfg_.devices[0]);
        executor_->reset_state(ms_prefill_session_->state);
        ms_prefill_session_->sequence_len = 0;
        ms_prefill_session_->decode_warmup_done = false;
        ms_prefill_session_->max_seen_m = 1;
    }

    bool run_multi_decode(Session& session,
                          const std::vector<std::int32_t>& tokens,
                          const NextTokenRequest& request,
                          NextTokenResult& result) {
        auto& qs = static_cast<Qwen4Session&>(session);
        std::unique_lock<std::mutex> lk(ms_mu_);
        if (qs.slot < 0) return false;
        // This sequence's own limit, not the batch's: a subagent stops at 128K while the agent
        // that shares its step keeps going to 512K.
        if (qs.sequence_len + 1 > qs.limit) {
            throw std::length_error("qwen4 multi-sequence: this sequence reached its context limit (" +
                                    std::to_string(qs.limit) + " tokens)");
        }
        qs.step_ready = false;
        // The sequence has work for this step: it is not parked any more, whatever the last
        // park decided, and it counts toward the batch the leader waits for.
        qs.last_submit = std::chrono::steady_clock::now();
        qs.parked = false;
        ms_pending_.push_back(PendingStep{&qs, tokens[0], request});
        // Wake a leader that is sitting in the batching window: it waits for the window to
        // end *or* for the batch to fill, and a predicate is only re-checked on a wakeup, so
        // without this notify a leader would always burn the whole window.
        ms_done_cv_.notify_all();
        if (!ms_stepping_) {
            ms_stepping_ = true;
            lk.unlock();
            drain_decode_steps();
            lk.lock();
        }
        ms_done_cv_.wait(lk, [&] { return qs.step_ready; });
        result = qs.step_result;
        qs.step_ready = false;
        const std::string denied = std::move(qs.denied);
        qs.denied.clear();
        lk.unlock();
        if (!denied.empty()) {
            // The device had no pages for this sequence. Nothing of this step ran for it, so its
            // caches, cursor and recurrence are exactly where the last step left them: the
            // failure belongs to this request and the batch keeps the state it earned.
            throw cuda::DeviceOutOfMemory(denied);
        }
        return result.token_id >= 0;
    }

    bool run_multi_score(Session& session,
                         const std::vector<std::int32_t>& tokens,
                         const ScoreTokenRequest& request,
                         training::TokenScore& score_out,
                         std::vector<float>* full_logits_out) {
        auto& qs = static_cast<Qwen4Session&>(session);
        std::unique_lock<std::mutex> lk(ms_mu_);
        if (qs.slot < 0) return false;
        if (qs.sequence_len + 1 > qs.limit) {
            throw std::length_error("qwen4 multi-sequence: this sequence reached its context limit (" +
                                    std::to_string(qs.limit) + " tokens)");
        }
        qs.step_ready = false;
        qs.last_submit = std::chrono::steady_clock::now();
        qs.parked = false;
        PendingStep ps;
        ps.session = &qs;
        ps.token = tokens[0];
        ps.is_score = true;
        ps.score_request = request;
        ms_pending_.push_back(std::move(ps));
        ms_done_cv_.notify_all();
        if (!ms_stepping_) {
            ms_stepping_ = true;
            lk.unlock();
            drain_decode_steps();
            lk.lock();
        }
        ms_done_cv_.wait(lk, [&] { return qs.step_ready; });
        score_out = std::move(qs.score_result);
        if (full_logits_out != nullptr) *full_logits_out = std::move(qs.step_full_logits);
        qs.step_ready = false;
        const std::string denied = std::move(qs.denied);
        qs.denied.clear();
        lk.unlock();
        if (!denied.empty()) {
            throw cuda::DeviceOutOfMemory(denied);
        }
        return true;
    }

    // Row `r` of a step addresses row `r` of the persistent state: the QSA cursor, the KV slab,
    // the GDN recurrence and the PLE conv/history are all indexed by batch row. A step may
    // therefore only cover rows 0..n-1 of the batch, in that order. Submissions arrive in
    // arbitrary order, so the pending list is sorted by slot and only the run that starts at
    // row 0 is taken; anything past a gap goes back to the front of the list for the next step.
    // Without this a token belonging to one sequence advanced another sequence's state, which
    // is invisible when every prompt is identical and ruins a heterogeneous batch.
    //
    // A row that is not pending is not necessarily a row that is coming: a request waiting on
    // a tool result, or a client still reading, holds its row and submits nothing. The prefix
    // is what makes that a problem -- a parked row below a pending one leaves no runnable
    // prefix at all -- so `park_idle_rows_locked` moves the pending rows down instead of
    // waiting for the idle one.
    std::size_t take_runnable_prefix_locked() {
        std::stable_sort(ms_pending_.begin(), ms_pending_.end(),
                         [](const PendingStep& a, const PendingStep& b) {
                             return a.session->slot < b.session->slot;
                         });
        std::size_t take = 0;
        while (take < ms_pending_.size() &&
               ms_pending_[take].session->slot == static_cast<int>(take)) {
            ++take;
        }
        return take;
    }

    // Resident sequences the leader should wait for: every row that is still decoding. A
    // parked one is excluded, otherwise the batching window would expire on every step and
    // the whole batch would pay the window for a sequence that is not coming. Before the
    // first park nothing is parked, so this is `ms_active_` -- the batch keeps filling the
    // way it did.
    std::size_t expected_rows_locked() const {
        std::size_t expected = 0;
        for (int row = 0; row < ms_active_; ++row) {
            const Qwen4Session* session = ms_slots_[static_cast<std::size_t>(row)];
            if (session != nullptr && !session->parked) ++expected;
        }
        return expected;
    }

    // Row-for-row exchange of two sequences. Both states are live and neither may be lost, so
    // this is an exchange and not a copy; it is done in place, one element at a time, which is
    // what lets it run without a row that belongs to no sequence. The state travels whole --
    // caches, cursors, recurrent state, host length mirror -- which is what lets a parked
    // sequence come back on exactly the state it left, and what keeps a row's numbers
    // independent of its index.
    void swap_rows_locked(int a, int b) {
        if (a == b) return;
        executor_->swap_row(ms_batch_, a, b);
        std::swap(ms_slots_[static_cast<std::size_t>(a)], ms_slots_[static_cast<std::size_t>(b)]);
        if (auto* moved = ms_slots_[static_cast<std::size_t>(a)]) moved->slot = a;
        if (auto* moved = ms_slots_[static_cast<std::size_t>(b)]) moved->slot = b;
    }

    // Restores the contiguous prefix a step needs without waiting for the sequences that have
    // no work: the pending ones are placed on rows 0..n-1 in slot order and the idle ones move
    // above them. The obstacle is only ever an idle row below a pending one -- every lower row
    // is already filled by a lower pending sequence, and slots are unique -- so each step of
    // the placement is an exchange with an idle row and never disturbs a pending sequence.
    bool park_idle_rows_locked() {
        if (ms_pending_.empty()) return false;
        // A negative window is the qualification control: parking off, which is exactly the
        // behaviour the engine had when an idle row could block the whole batch.
        if (ms_park_window_.count() < 0) return false;
        const std::size_t runnable = take_runnable_prefix_locked();
        if (runnable >= ms_pending_.size()) return false;
        const Qwen4Session* blocker = ms_slots_[runnable];
        const auto now = std::chrono::steady_clock::now();
        if (blocker == nullptr || now - blocker->last_submit < ms_park_window_) return false;
        std::vector<Qwen4Session*> pending;
        pending.reserve(ms_pending_.size());
        for (const auto& entry : ms_pending_) pending.push_back(entry.session);
        const auto started = std::chrono::steady_clock::now();
        for (std::size_t target = 0; target < pending.size(); ++target) {
            bool in_place = false;
            int highest = -1;
            for (const auto* session : pending) {
                if (session->slot < static_cast<int>(target)) continue;  // already placed
                in_place = in_place || session->slot == static_cast<int>(target);
                highest = std::max(highest, session->slot);
            }
            if (highest < 0) break;
            if (!in_place) swap_rows_locked(static_cast<int>(target), highest);
        }
        ms_park_time_ += std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started);
        ++ms_parks_;
        // Rows above the pending prefix hold the sequences that have no work this step, so the
        // window stops waiting for them until they submit again.
        for (std::size_t row = 0; row < ms_slots_.size(); ++row) {
            if (auto* session = ms_slots_[row]) {
                session->parked = row >= ms_pending_.size();
            }
        }
        ms_trace("parked idle rows", static_cast<int>(ms_pending_.size()));
        return true;
    }

    void drain_decode_steps() {
        for (;;) {
            std::vector<PendingStep> batch;
            {
                std::unique_lock<std::mutex> lk(ms_mu_);
                bool window_paid = false;
                for (;;) {
                    if (ms_pending_.empty()) {
                        ms_stepping_ = false;
                        return;
                    }
                    // Give the other decoding sequences a moment to submit, otherwise the leader
                    // would run a batch of one on every step and nothing would ever be shared.
                    // The window is only opened when a wider batch is actually possible, and
                    // only once per step: a parked sequence must not re-open it on every pass.
                    if (!window_paid && ms_batch_window_us_ > 0 &&
                        static_cast<std::size_t>(ms_pending_.size()) < expected_rows_locked()) {
                        window_paid = true;
                        const auto deadline = std::chrono::steady_clock::now() +
                                              std::chrono::microseconds(ms_batch_window_us_);
                        ms_done_cv_.wait_until(lk, deadline, [&] {
                            return static_cast<std::size_t>(ms_pending_.size()) >=
                                   expected_rows_locked();
                        });
                    }
                    std::size_t take = take_runnable_prefix_locked();
                    if (take < ms_pending_.size()) {
                        // A resident row below a pending one has not submitted. Give it the
                        // park window -- a straggler still deserves its chance -- then move it
                        // above the pending rows so the step covers the rows that have work.
                        const auto park_wait = ms_park_window_.count() > 0
                                                   ? ms_park_window_
                                                   : std::chrono::microseconds(0);
                        const auto deadline = std::chrono::steady_clock::now() + park_wait;
                        ms_done_cv_.wait_until(lk, deadline, [&] {
                            return take_runnable_prefix_locked() >= ms_pending_.size();
                        });
                        take = take_runnable_prefix_locked();
                        if (take < ms_pending_.size()) {
                            // Park under the device lock, which every GPU path takes before the
                            // scheduling lock, so the row move cannot interleave with a step.
                            lk.unlock();
                            bool parked = false;
                            {
                                std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
                                std::unique_lock<std::mutex> relock(ms_mu_);
                                parked = park_idle_rows_locked();
                            }
                            lk.lock();
                            if (parked) continue;
                            take = take_runnable_prefix_locked();
                        }
                        if (take == 0) {
                            ms_done_cv_.wait(lk);
                            continue;
                        }
                    }
                    batch.assign(ms_pending_.begin(),
                                 ms_pending_.begin() + static_cast<std::ptrdiff_t>(take));
                    ms_pending_.erase(ms_pending_.begin(),
                                      ms_pending_.begin() + static_cast<std::ptrdiff_t>(take));
                    break;
                }
            }
            {
                std::lock_guard<std::mutex> gpu(ms_gpu_mu_);
                try {
                    const StepOutcome outcome = run_batched_decode_step(batch);
                    if (outcome.rows < static_cast<int>(batch.size())) {
                        // Growth stopped at row `outcome.rows`: the device had no page for it. The
                        // rows below it ran, the rows from it up did not, and a step may only cover
                        // a contiguous prefix, so the rest go back as failed rather than reordered.
                        for (std::size_t i = static_cast<std::size_t>(outcome.rows); i < batch.size();
                             ++i) {
                            batch[i].session->denied = outcome.denial;
                            batch[i].session->parked = true;
                        }
                        ++ms_denials_;
                    }
                } catch (...) {
                    // A step can also fail for a reason no row can be blamed for: a graph capture
                    // whose workspace the device will not back, a kernel fault, a sampler that drew
                    // nothing. Letting that out of the leader would leave the other rows of the
                    // step -- and every row that submits afterwards, because `ms_stepping_` would
                    // stay set -- waiting on a completion that is never signalled. The failure is
                    // recorded on the rows this step took and on nothing else, and each of them
                    // learns about it from its own call.
                    const std::string reason = describe_failure();
                    for (auto& row : batch) {
                        row.session->denied = reason;
                        row.session->parked = true;
                    }
                    ms_trace("batched step failed", static_cast<int>(batch.size()));
                }
            }
            {
                std::lock_guard<std::mutex> lk(ms_mu_);
                for (auto& row : batch) {
                    row.session->step_result = row.done;
                    if (row.is_score) {
                        row.session->score_result = std::move(row.score_done);
                        row.session->step_full_logits = std::move(row.full_logits);
                    }
                    row.session->step_ready = true;
                }
            }
            ms_done_cv_.notify_all();
        }
    }

    struct StepOutcome {
        int rows = 0;          // rows whose tokens this step produced
        std::string denial;    // why the rows above `rows` could not run; empty otherwise
    };

    StepOutcome run_batched_decode_step(std::vector<PendingStep>& batch) {
        const int requested_rows = static_cast<int>(batch.size());
        int n = requested_rows;
        // Unconditional: a replayed graph has no host-side seam, so a trace can only
        // attribute kernels to a step width if the range is always emitted, and the width
        // has to be in the label because a run covers several widths. NVTX3 costs a
        // global-flag test when no profiler is attached.
        char nvtx_label[64];
        std::snprintf(nvtx_label, sizeof(nvtx_label), "multiseq decode step/%d", n);
        runtime::NvtxRange nvtx_step(nvtx_label);
        ms_trace("batched step", n);
        // Qualification trace: a step is the unit whose width can move under a sequence, so the
        // rows it covered, their slots and their lengths are what makes a run's widths readable
        // after the fact. One line per step, only under HOMEENGINE_MULTISEQ_DEBUG.
        if (ms_debug()) {
            std::fprintf(stderr, "[multiseq] step rows=%d", n);
            for (int row = 0; row < n; ++row) {
                const auto& entry = batch[static_cast<std::size_t>(row)];
                std::fprintf(stderr, " | r%d slot=%d kind=%s len=%d", row, entry.session->slot,
                             entry.is_score ? "score" : "gen", entry.session->sequence_len);
            }
            std::fprintf(stderr, "\n");
        }
        if (n <= 0) return StepOutcome{};
        if (n > rows_) throw std::logic_error("qwen4 multi-sequence: step wider than the batch");

        // A row's caches are backed as the row fills, so the tokens this step is about to write
        // have to exist before the launch. This is also the only place that can do it for a
        // replayed graph: a replay re-runs kernels and never re-enters the layer's host code, so
        // growth cannot live inside the forward.
        //
        // Rows are grown one at a time even though the executor can grow a prefix at once, because
        // the device can refuse: `grow_for_step(1, r + 1)` re-checks the rows below `r` (they are
        // already mapped, so it is a comparison each) and asks the device only for row `r`'s next
        // page. A refusal then names the row instead of the batch, and since nothing has been
        // launched the rows above it can be dropped without unwinding any state.
        int runnable = n;
        std::string denial;
        for (int row = 0; row < n; ++row) {
            try {
                executor_->grow_for_step(ms_batch_, 1, row + 1);
            } catch (const cuda::DeviceOutOfMemory& denied) {
                runnable = row;
                denial = std::string("qwen4 multi-sequence: no device memory for row ") +
                         std::to_string(row) + " of a " + std::to_string(n) + "-row step (" +
                         denied.what() + ")";
                break;
            }
        }
        if (runnable == 0) return StepOutcome{0, denial};
        n = runnable;
        const int hc_dim = loop_config_.hc_hidden();
        const int hc = loop_config_.hc_count;
        const int hidden = loop_config_.hidden_size;
        const int hc_lowrank = probe_hc_lowrank_;
        cudaStream_t stream = executor_->stream(0);
        cudaStream_t stream1 = executor_->stream(1);

        std::vector<std::int32_t> ids(static_cast<std::size_t>(n));
        for (int row = 0; row < n; ++row) ids[static_cast<std::size_t>(row)] = batch[static_cast<std::size_t>(row)].token;
        cuda_check(cudaSetDevice(cfg_.devices[0]), "multi decode setDevice rank0");
        cuda_check(cudaMemcpyAsync(token_ids_.data(), ids.data(),
                                   static_cast<std::size_t>(n) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "multi decode token ids rank0");
        cuda_check(cudaSetDevice(cfg_.devices[1]), "multi decode setDevice rank1");
        cuda_check(cudaMemcpyAsync(token_ids_1_.data(), ids.data(),
                                   static_cast<std::size_t>(n) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream1),
                   "multi decode token ids rank1");

        for (int row = 0; row < n; ++row) {
            const auto& entry = batch[static_cast<std::size_t>(row)];
            for (int rank = 0; rank < 2; ++rank) {
                auto& sampler = *head_ranks_[static_cast<std::size_t>(rank)].sampler;
                auto& staged = sampler.staged_params(row);
                if (entry.is_score) {
                    const auto& sreq = entry.score_request;
                    staged.temperature = sreq.temperature;
                    staged.top_k = sreq.top_k;
                    staged.top_p = sreq.top_p;
                    staged.mode = cuda::kGpuSamplerTeacherForcing;
                    staged.target_token_id = sreq.target_token_id;
                } else {
                    const auto& request = entry.request;
                    staged.temperature = request.temperature;
                    staged.top_k = request.top_k;
                    staged.top_p = request.top_p;
                    staged.mode = request.temperature > 0.0f ? cuda::kGpuSamplerStochastic
                                                             : cuda::kGpuSamplerGreedy;
                    staged.target_token_id = -1;
                }
            }
        }
        for (int rank = 0; rank < 2; ++rank) {
            auto& sampler = *head_ranks_[static_cast<std::size_t>(rank)].sampler;
            cuda_check(cudaSetDevice(cfg_.devices[static_cast<std::size_t>(rank)]),
                       "multi decode sampler setDevice");
            cudaStream_t s = rank == 0 ? stream : stream1;
            // Every row draws at its own request's step, so a row taking the sequence that
            // follows another one -- shorter or longer -- draws the same stream that sequence
            // would have drawn alone. The staged seed was the raw one until here.
            for (int row = 0; row < n; ++row) {
                const auto& entry = batch[static_cast<std::size_t>(row)];
                const std::uint64_t seed = entry.is_score || entry.request.seed < 0
                                               ? 0u
                                               : static_cast<std::uint64_t>(entry.request.seed);
                sampler.stage_draw_stream(row, seed,
                                          static_cast<std::uint64_t>(entry.session->sequence_len), s);
            }
            sampler.upload_params(s);
        }

        // The first step at a given width runs eagerly: pool growth and workspace
        // allocation are illegal inside a stream capture, and the capture must record a
        // graph whose buffers already exist. That eager step is a real step, exactly like
        // the single-sequence path's decode warm-up.
        ms_trace("decode step begin", n);
        // A replayed graph re-runs kernels but not host code, so the PLE's n-gram gather is
        // done here for every step, eager or replayed, on the executor stream that the launch
        // is ordered against. It also advances each row's two-token history, which is what the
        // capture recorded at capture time and what the eager path would have done itself.
        if (ple_prelude_) {
            executor_->prefetch_decode_rows(ms_batch_, ids.data(), n);
        }
        // The captured graph is the production route; the eager step is the reference it has
        // to reproduce. Pinning the engine to the eager path is what makes the two
        // comparable on one build at one width, which is the only way to tell a replay
        // defect from an eager one.
        const bool eager_only = ms_graph_disabled();
        const bool captured = !eager_only && ms_graphs_.find(n) != ms_graphs_.end();
        const bool warmed = !eager_only && ms_warmed_.find(n) != ms_warmed_.end();
        if (!captured && !warmed) {
            run_eager_batched_step(n, stream, stream1);
            ms_warmed_.insert(n);
        } else {
            const bool captured_now = !captured;
            std::array<cudaGraphExec_t, 2> graphs{nullptr, nullptr};
            bool replay = false;
            if (captured) {
                // The width already has a graph: the lookup is a map read, and it is what makes this
                // a replay rather than a capture.
                graphs = decode_graph_for(n);
                replay = true;
            } else if (ms_eager_widths_.count(n) == 0) {
                ms_trace("capturing width", n);
                try {
                    graphs = decode_graph_for(n);
                    replay = true;
                } catch (const std::exception& e) {
                    // A graph is an optimisation, and instantiating one allocates an executable
                    // graph per rank: a device that has just refused a page for this row has nothing
                    // to give it. Failing to build one must not fail the sequences that asked for
                    // the step, so the width runs eagerly for the rest of the run -- the same
                    // arithmetic, one launch per kernel instead of one replay.
                    ms_eager_widths_.insert(n);
                    ms_trace("graph capture failed, width stays eager", n);
                    std::printf("qwen4 multi-sequence: width %d runs eagerly (%s)\n", n, e.what());
                    std::fflush(stdout);
                }
            }
            if (replay) {
                ms_trace("graph ready", n);
                cuda_check(cudaSetDevice(cfg_.devices[1]), "multi decode launch rank1");
                rank1_launcher_->launch_async(graphs[1], stream1);
                cuda_check(cudaSetDevice(cfg_.devices[0]), "multi decode launch rank0");
                cuda_check(cudaGraphLaunch(graphs[0], stream), "launch multi decode graph rank0");
                ms_trace("graphs launched", n);
                rank1_launcher_->wait();
                ms_trace("rank1 launch returned", n);
                cuda_check(cudaSetDevice(cfg_.devices[1]), "multi decode sync setDevice rank1");
                cuda_check(cudaStreamSynchronize(stream1), "drain multi decode rank1");
                cuda_check(cudaSetDevice(cfg_.devices[0]), "multi decode sync setDevice rank0");
                ms_trace("rank0 stream drain begin", n);
                cuda_check(cudaStreamSynchronize(stream), "drain multi decode rank0");
                ms_trace("rank0 stream drain done", n);
                cuda_check(cudaSetDevice(cfg_.devices[0]), "multi decode restore rank0");
                // A replay never runs the layer's host code, so the per-row host cursors of the
                // rows this step covered are advanced here instead. The eager path, and the capture
                // itself, advance them from the host code they do run.
                if (!captured_now) executor_->advance_replayed_state(ms_batch_, 1, n);
            } else {
                run_eager_batched_step(n, stream, stream1);
                ms_trace("eager complete", n);
            }
        }

        ms_trace("decode step readout", n);
        if (logits_dump_enabled()) {
            std::vector<const Session*> step_sessions(static_cast<std::size_t>(n));
            for (int row = 0; row < n; ++row) {
                step_sessions[static_cast<std::size_t>(row)] =
                    batch[static_cast<std::size_t>(row)].session;
            }
            capture_step_logits(n, std::move(step_sessions));
        }
        for (int row = 0; row < n; ++row) {
            auto& entry = batch[static_cast<std::size_t>(row)];
            if (entry.is_score) {
                if (entry.score_request.require_full_logits) {
                    entry.full_logits = read_row_logits_from_device(row);
                } else if (!resolve_scored_token(*head_ranks_[0].sampler, *head_ranks_[1].sampler,
                                                 entry.score_request, entry.score_done, row)) {
                    throw std::runtime_error(
                        "qwen4 multi-sequence: device scorer produced no usable score");
                }
            } else {
                const std::uint64_t nonce =
                    static_cast<std::uint64_t>(entry.request.seed >= 0 ? entry.request.seed : 0) *
                        0x9E3779B97F4A7C15ull +
                    static_cast<std::uint64_t>(entry.session->sequence_len) * 0xD1B54A32D192ED03ull;
                if (!resolve_sample(*head_ranks_[0].sampler, *head_ranks_[1].sampler, entry.request,
                                    nonce, entry.done, row)) {
                    throw std::runtime_error("qwen4 multi-sequence: device sampler produced no usable draw");
                }
            }
            entry.session->sequence_len += 1;
        }
        return StepOutcome{n, n < requested_rows ? denial : std::string{}};
    }

    static bool ms_debug() {
        static const bool enabled = std::getenv("HOMEENGINE_MULTISEQ_DEBUG") != nullptr;
        return enabled;
    }
    // HOMEENGINE_MULTISEQ_NO_GRAPH=1 keeps the batched decode on the eager path at every
    // width. Nothing in production sets it: it exists so a qualification run can compare
    // what a replay produces against the same step computed without a capture.
    static bool ms_graph_disabled() {
        static const bool disabled = std::getenv("HOMEENGINE_MULTISEQ_NO_GRAPH") != nullptr;
        return disabled;
    }
    // The same control for the single-sequence decode. The two routes capture their own
    // graphs, so a divergence between a batched step and a mono step can come from either
    // side; this is what rules the mono side in or out.
    static bool mono_graph_disabled() {
        static const bool disabled = std::getenv("HOMEENGINE_MONO_NO_GRAPH") != nullptr;
        return disabled;
    }
    // What the step threw, as the message the rows of that step report.
    static std::string describe_failure() {
        try {
            throw;
        } catch (const std::exception& e) {
            return std::string("qwen4 multi-sequence: the step failed (") + e.what() + ")";
        } catch (...) {
            return std::string("qwen4 multi-sequence: the step failed (unknown reason)");
        }
    }

    static void ms_trace(const char* what, int n = -1) {
        if (!ms_debug()) return;
        std::fprintf(stderr, "[multiseq] %s (%d)\n", what, n);
        std::fflush(stderr);
    }

    // A capture freezes the kernels and therefore how many collectives a rank performs.
    // Two ranks that disagree on that count deadlock on the first replay that outlives
    // the shorter graph, and the profiler shows only spinning SM warps, so a debug run
    // prints both node sequences and lets the asymmetry speak for itself.
    static void ms_dump_graph(const char* tag, cudaGraph_t graph) {
        if (!ms_debug()) return;
        // A node dump is read-only in intent only. `cudaGraphKernelNodeGetParams` rejects a
        // kernel node that a library launched -- the decode graph captures the HC projections
        // through cuBLASLt -- with `cudaErrorInvalidDeviceFunction`, and leaves that error
        // latched in this thread, where the next checked launch is blamed for it. The replay
        // path and the batched step check return codes rather than the sticky slot, so the
        // error can outlive hundreds of steps and land on whichever collective is checked
        // next. Consume what this dump produced; leave an error that was already pending.
        struct ErrorNeutral {
            const bool already_failed = cudaPeekAtLastError() != cudaSuccess;
            ~ErrorNeutral() {
                if (!already_failed) (void)cudaGetLastError();
            }
        } error_neutral;
        std::size_t count = 0;
        if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess || count == 0) return;
        std::vector<cudaGraphNode_t> nodes(count);
        if (cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) return;
        std::fprintf(stderr, "[multiseq] %s nodes=%zu\n", tag, count);
        for (std::size_t i = 0; i < count; ++i) {
            cudaGraphNodeType type{};
            if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess) continue;
            const char* kind = "other";
            const char* name = "";
            if (type == cudaGraphNodeTypeKernel) {
                kind = "kernel";
                cudaKernelNodeParams params{};
                if (cudaGraphKernelNodeGetParams(nodes[i], &params) == cudaSuccess) {
                    const char* func_name = nullptr;
                    if (cudaFuncGetName(&func_name, params.func) == cudaSuccess && func_name) {
                        name = func_name;
                    }
                }
            } else if (type == cudaGraphNodeTypeMemcpy) {
                kind = "memcpy";
            } else if (type == cudaGraphNodeTypeMemset) {
                kind = "memset";
            } else if (type == cudaGraphNodeTypeHost) {
                kind = "host";
            }
            std::fprintf(stderr, "[multiseq] %s node %zu %s %s\n", tag, i, kind, name);
        }
        std::fflush(stderr);
    }

    void run_eager_batched_step(int n, cudaStream_t stream, cudaStream_t stream1) {
        (void)stream;
        (void)stream1;
        const int hc_dim = loop_config_.hc_hidden();
        const int hc = loop_config_.hc_count;
        const int hidden = loop_config_.hidden_size;
        const int hc_lowrank = probe_hc_lowrank_;
        // The executor's own two-worker dispatch is the validated single-thread entry point
        // (it is what prefill uses), so the first step at a new width reuses it.
        ms_trace("eager begin", n);
        // Each rank looks up only its own vocabulary shard and writes zeros outside it, so the
        // embedding a rank holds is a half until the two shards are summed. Every other route
        // that walks this path -- prefill, mono decode, the captured batch step -- reduces here;
        // without it a token outside rank 0's shard enters the model as a zero row, which is
        // silent because it only happens when the drawn token lands in the other shard.
        cuda_check(cudaSetDevice(cfg_.devices[0]), "multi eager setDevice");
        embedding_lookup_sharded_bf16_kernel<<<dim3(32, n), 256, 0, executor_->stream(0)>>>(
            embedding_ ? embedding_.data_as<const __nv_bfloat16>() : nullptr,
            token_ids_.data_as<const std::int32_t>(), embed_out_.data_as<__nv_bfloat16>(), n,
            hidden, 0, embed_split_0_);
        cuda_check(cudaGetLastError(), "multi eager embed rank0");
        nvlink_all_reduce_->all_reduce_rank(0, embed_out_.data(), embed_out_.data(), n,
                                            executor_->stream(0));
        cuda_check(cudaSetDevice(cfg_.devices[1]), "multi eager setDevice rank1");
        embedding_lookup_sharded_bf16_kernel<<<dim3(32, n), 256, 0, executor_->stream(1)>>>(
            embedding_1_ ? embedding_1_.data_as<const __nv_bfloat16>() : nullptr,
            token_ids_1_.data_as<const std::int32_t>(), embed_out_1_.data_as<__nv_bfloat16>(), n,
            hidden, embed_split_0_, vocab_);
        cuda_check(cudaGetLastError(), "multi eager embed rank1");
        nvlink_all_reduce_->all_reduce_rank(1, embed_out_1_.data(), embed_out_1_.data(), n,
                                            executor_->stream(1));
        cuda_check(cudaSetDevice(cfg_.devices[0]), "multi eager restore setDevice");
        ms_trace("eager embed launched", n);
        // The executor's entry point takes the repeated Hyper-Connection streams, not the
        // embedding: `run_hc_pre` reads hc_count streams per token. Feeding it the [m, hidden]
        // embedding computes a different model, silently, because both are BF16 rows.
        cuda::repeat_streams_bf16(embed_out_.data(), hyper_in_.data(), n, hc, hidden,
                                  executor_->stream(0));
        // `forward` replicates the streams to rank 1 itself and reduces both shards.
        executor_->forward(hyper_in_.data(), hyper_out_.data(), n, 1, ms_batch_);
        ms_trace("eager forward done", n);
        cuda_check(cudaSetDevice(cfg_.devices[0]), "multi eager head setDevice");
        launch_final_hc_and_head(0, executor_->rank_output_bf16(0), 0, n, hc_dim, hc, hc_lowrank,
                                 hidden,
                                 head_logits_host_.as<std::uint16_t>() +
                                     head_ranks_[0].vocab_offset,
                                 HeadReadoutMode::GpuSampler, executor_->stream(0));
        cuda_check(cudaSetDevice(cfg_.devices[1]), "multi eager head setDevice rank1");
        launch_final_hc_and_head(1, executor_->rank_output_bf16(1), 0, n, hc_dim, hc, hc_lowrank,
                                 hidden,
                                 head_logits_host_.as<std::uint16_t>() +
                                     head_ranks_[1].vocab_offset,
                                 HeadReadoutMode::GpuSampler, executor_->stream(1));
        ms_trace("eager head launched", n);
        cuda_check(cudaSetDevice(cfg_.devices[1]), "multi eager sync rank1");
        cuda_check(cudaStreamSynchronize(executor_->stream(1)), "multi eager drain rank1");
        ms_trace("eager rank1 drained", n);
        cuda_check(cudaSetDevice(cfg_.devices[0]), "multi eager sync rank0");
        cuda_check(cudaStreamSynchronize(executor_->stream(0)), "multi eager drain rank0");
        ms_trace("eager complete", n);
    }

    // One captured graph pair per batch width: a graph freezes the grid and every kernel
    // argument, so admitting or retiring a sequence changes the width and needs a new one.
    std::array<cudaGraphExec_t, 2> decode_graph_for(int n) {
        auto it = ms_graphs_.find(n);
        if (it != ms_graphs_.end()) return it->second;
        std::array<cudaGraphExec_t, 2> exec{nullptr, nullptr};
        const int hc_dim = loop_config_.hc_hidden();
        const int hc = loop_config_.hc_count;
        const int hidden = loop_config_.hidden_size;
        const int hc_lowrank = probe_hc_lowrank_;
        cudaStream_t stream = executor_->stream(0);
        cudaStream_t stream1 = executor_->stream(1);
        auto launch_embed = [&](int rank, cudaStream_t s) {
            const int dev = cfg_.devices[static_cast<std::size_t>(rank)];
            cuda_check(cudaSetDevice(dev), "multi capture setDevice embed");
            if (rank == 0) {
                embedding_lookup_sharded_bf16_kernel<<<dim3(32, n), 256, 0, s>>>(
                    embedding_ ? embedding_.data_as<const __nv_bfloat16>() : nullptr,
                    token_ids_.data_as<const std::int32_t>(), embed_out_.data_as<__nv_bfloat16>(),
                    n, hidden, 0, embed_split_0_);
                cuda_check(cudaGetLastError(), "capture embed rank0");
                nvlink_all_reduce_->all_reduce_rank(0, embed_out_.data(), embed_out_.data(), n, s);
            } else {
                embedding_lookup_sharded_bf16_kernel<<<dim3(32, n), 256, 0, s>>>(
                    embedding_1_ ? embedding_1_.data_as<const __nv_bfloat16>() : nullptr,
                    token_ids_1_.data_as<const std::int32_t>(), embed_out_1_.data_as<__nv_bfloat16>(),
                    n, hidden, embed_split_0_, vocab_);
                cuda_check(cudaGetLastError(), "capture embed rank1");
                nvlink_all_reduce_->all_reduce_rank(1, embed_out_1_.data(), embed_out_1_.data(), n, s);
                cuda::repeat_streams_bf16(embed_out_1_.data(), hyper_in_1_.data(), n, hc, hidden, s);
            }
        };

        cudaGraph_t g0 = nullptr;
        cudaGraph_t g1 = nullptr;
        try {
            cuda_check(cudaSetDevice(cfg_.devices[0]), "multi capture rank0 setDevice");
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                       "multi capture begin rank0");
            launch_embed(0, stream);
            cuda::repeat_streams_bf16(embed_out_.data(), hyper_in_.data(), n, hc, hidden, stream);
            // `launch_embed` already replicated the embedding with a paired all-reduce, so
            // both ranks declare the input replicated. Letting rank 0 ask forward_rank for
            // the rank0->rank1 broadcast instead would capture a push that no pull ever
            // answers, and the push blocks once its two-deep ack window runs dry.
            executor_->forward_rank(0, hyper_in_.data(), hyper_out_.data(), n, 1, ms_batch_, true);
            launch_final_hc_and_head(0, executor_->rank_output_bf16(0), 0, n, hc_dim, hc, hc_lowrank,
                                     hidden,
                                     head_logits_host_.as<std::uint16_t>() +
                                         head_ranks_[0].vocab_offset,
                                     HeadReadoutMode::GpuSampler, stream);
            cuda_check(cudaStreamEndCapture(stream, &g0), "multi capture end rank0");

            cuda_check(cudaSetDevice(cfg_.devices[1]), "multi capture rank1 setDevice");
            cuda_check(cudaStreamBeginCapture(stream1, cudaStreamCaptureModeThreadLocal),
                       "multi capture begin rank1");
            launch_embed(1, stream1);
            executor_->forward_rank(1, hyper_in_1_.data(), nullptr, n, 1, ms_batch_, true);
            launch_final_hc_and_head(1, executor_->rank_output_bf16(1), 0, n, hc_dim, hc, hc_lowrank,
                                     hidden,
                                     head_logits_host_.as<std::uint16_t>() +
                                         head_ranks_[1].vocab_offset,
                                     HeadReadoutMode::GpuSampler, stream1);
            cuda_check(cudaStreamEndCapture(stream1, &g1), "multi capture end rank1");

            cuda_check(cudaSetDevice(cfg_.devices[0]), "multi instantiate rank0");
            cuda_check(cudaGraphInstantiate(&exec[0], g0, nullptr, nullptr, 0),
                       "multi instantiate rank0");
            cuda_check(cudaGraphUpload(exec[0], stream), "multi upload rank0");
            cuda_check(cudaSetDevice(cfg_.devices[1]), "multi instantiate rank1");
            cuda_check(cudaGraphInstantiate(&exec[1], g1, nullptr, nullptr, 0),
                       "multi instantiate rank1");
            cuda_check(cudaGraphUpload(exec[1], stream1), "multi upload rank1");
            ms_dump_graph("rank0", g0);
            ms_dump_graph("rank1", g1);
            (void)cudaGraphDestroy(g0);
            (void)cudaGraphDestroy(g1);
        } catch (...) {
            // A capture that failed after `cudaStreamBeginCapture` leaves its stream recording, and
            // every later call on that stream that is illegal inside a capture fails -- a row swap,
            // an allocation, a plain kernel launch -- long after this frame is gone. The half-built
            // capture is closed here whether or not there is anything to keep.
            cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
            for (cudaStream_t each : {stream, stream1}) {
                if (cudaStreamIsCapturing(each, &capturing) == cudaSuccess &&
                    capturing != cudaStreamCaptureStatusNone) {
                    cudaGraph_t discarded = nullptr;
                    (void)cudaStreamEndCapture(each, &discarded);
                    if (discarded) (void)cudaGraphDestroy(discarded);
                }
            }
            cudaGetLastError();
            if (g0) (void)cudaGraphDestroy(g0);
            if (g1) (void)cudaGraphDestroy(g1);
            for (auto* e : exec) {
                if (e) (void)cudaGraphExecDestroy(e);
            }
            throw;
        }
        // Capture records rather than executes, but the layer's host code inside the
        // recorded region already bumped the per-row host cursors for rows [0, n). The
        // first launch completes that step, so it must not be advanced a second time.
        ms_graphs_.emplace(n, exec);
        return exec;
    }

    [[nodiscard]] bool device_score_applicable(const ScoreTokenRequest& request) const {
        if (!(request.top_p >= 1.0f)) return false;
        if (request.top_k < 0) return false;
        const int width = head_ranks_[0].sampler ? head_ranks_[0].sampler->max_top_k() : 0;
        if (request.top_k > width) return false;
        if (request.capture_top_k > width) return false;
        return true;
    }

    // Reads one already-computed row of BF16 logits from both rank head buffers into FP32.
    std::vector<float> read_row_logits_from_device(int row) {
        std::vector<float> out(static_cast<std::size_t>(vocab_), 0.0f);
        for (int rank = 0; rank < 2; ++rank) {
            auto& hr = head_ranks_[static_cast<std::size_t>(rank)];
            cuda_check(cudaSetDevice(hr.device), "read_row_logits setDevice");
            const std::size_t count = static_cast<std::size_t>(hr.vocab_count);
            std::vector<std::uint16_t> shard(count);
            const auto* src = hr.logits.data_as<const std::uint16_t>() +
                              static_cast<std::size_t>(row) * count;
            cuda_check(cudaMemcpy(shard.data(), src, count * sizeof(std::uint16_t),
                                  cudaMemcpyDeviceToHost),
                       "read_row_logits d2h");
            for (std::size_t i = 0; i < count; ++i) {
                const std::uint32_t bits = static_cast<std::uint32_t>(shard[i]) << 16;
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                out[static_cast<std::size_t>(hr.vocab_offset) + i] = f;
            }
        }
        cuda_check(cudaSetDevice(cfg_.devices[0]), "read_row_logits restoreDevice");
        return out;
    }

    // Helper for run_forward / PrefillChunked: executes the prefill embedding + executor
    // forward for `m` tokens on `target` (which may be a mono session or ms_prefill_session_).
    void run_prefill_chunk_forward(Qwen4Session& target,
                                   const std::int32_t* tokens,
                                   int m) {
        const int hidden = loop_config_.hidden_size;
        const int hc = loop_config_.hc_count;
        cudaStream_t stream = executor_->stream(0);
        cudaStream_t stream1 = executor_->stream(1);
        if (m > target.max_seen_m) {
            target.destroy_graphs();
            target.decode_warmup_done = false;
            target.max_seen_m = m;
        }
        cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice prefill chunk rank0");
        cuda_check(cudaMemcpyAsync(token_ids_.data(), tokens,
                                   static_cast<std::size_t>(m) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "h2d prefill chunk rank0");
        embedding_lookup_sharded_bf16_kernel<<<dim3(32, m), 256, 0, stream>>>(
            embedding_ ? embedding_.data_as<const __nv_bfloat16>() : nullptr,
            token_ids_.data_as<const std::int32_t>(), embed_out_.data_as<__nv_bfloat16>(), m,
            hidden, 0, embed_split_0_);
        cuda_check(cudaGetLastError(), "prefill chunk embed rank0");
        nvlink_all_reduce_->all_reduce_rank(0, embed_out_.data(), embed_out_.data(), m, stream);

        cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice prefill chunk rank1");
        cuda_check(cudaMemcpyAsync(token_ids_1_.data(), tokens,
                                   static_cast<std::size_t>(m) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream1),
                   "h2d prefill chunk rank1");
        embedding_lookup_sharded_bf16_kernel<<<dim3(32, m), 256, 0, stream1>>>(
            embedding_1_ ? embedding_1_.data_as<const __nv_bfloat16>() : nullptr,
            token_ids_1_.data_as<const std::int32_t>(), embed_out_1_.data_as<__nv_bfloat16>(), m,
            hidden, embed_split_0_, vocab_);
        cuda_check(cudaGetLastError(), "prefill chunk embed rank1");
        nvlink_all_reduce_->all_reduce_rank(1, embed_out_1_.data(), embed_out_1_.data(), m, stream1);

        cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice prefill chunk repeat");
        cuda::repeat_streams_bf16(embed_out_.data(), hyper_in_.data(), m, hc, hidden, stream);
        if (ple_prelude_) {
            ple_prelude_->set_active_tokens(tokens, m);
        }
        executor_->grow_for_step(target.state, m, 1);
        executor_->forward(hyper_in_.data(), hyper_out_.data(), 1, m, target.state);
        target.sequence_len += m;
    }

    training::TrajectoryScoreResult score_trajectory_prefill_chunked(
        Qwen4Session& mono_session,
        const training::TrajectoryScoreRequest& request,
        const SamplingParams& sp,
        const ScoreTokenRequest& base_req,
        bool gpu_ok,
        bool need_counts,
        std::vector<int>& counts,
        std::chrono::steady_clock::time_point t0,
        training::TrajectoryScoreResult result) {
        std::unique_lock<std::mutex> lane(ms_lane_mu_, std::defer_lock);
        if (multi_sequence_) {
            lane.lock();
            ms_lane_cv_.wait(lane, [&] { return !ms_lane_busy_; });
            ms_lane_busy_ = true;
            lane.unlock();
        }
        struct LaneResetGuard {
            Qwen4LoopedBackend* b;
            bool multi;
            ~LaneResetGuard() {
                if (multi) {
                    {
                        std::lock_guard<std::mutex> gpu(b->ms_gpu_mu_);
                        b->reset_prefill_lane_locked();
                    }
                    {
                        std::lock_guard<std::mutex> lk(b->ms_lane_mu_);
                        b->ms_lane_busy_ = false;
                    }
                    b->ms_lane_cv_.notify_all();
                }
            }
        } lane_guard{this, multi_sequence_};

        Qwen4Session& target = multi_sequence_ ? *ms_prefill_session_ : mono_session;
        const int chunk = std::max(1, cfg_.prefill_chunk);
        const int hidden = loop_config_.hidden_size;
        const int hc_dim = loop_config_.hc_hidden();
        const int hc = loop_config_.hc_count;
        const int hc_lowrank = probe_hc_lowrank_;
        cudaStream_t stream = executor_->stream(0);
        cudaStream_t stream1 = executor_->stream(1);

        auto score_tile_locked = [&](int tile_off, int tile,
                                     const std::int32_t* target_ids) {
            if (gpu_ok) {
                for (int r = 0; r < tile; ++r) {
                    for (int rank = 0; rank < 2; ++rank) {
                        auto& sampler = *head_ranks_[static_cast<std::size_t>(rank)].sampler;
                        auto& staged = sampler.staged_params(r);
                        staged.temperature = base_req.temperature;
                        staged.top_k = base_req.top_k;
                        staged.top_p = base_req.top_p;
                        staged.mode = cuda::kGpuSamplerTeacherForcing;
                        staged.rng_seed = 0u;
                        staged.target_token_id = target_ids[r];
                    }
                }
                for (int rank = 0; rank < 2; ++rank) {
                    auto& sampler = *head_ranks_[static_cast<std::size_t>(rank)].sampler;
                    cuda_check(cudaSetDevice(cfg_.devices[static_cast<std::size_t>(rank)]),
                               "prefill score sampler setDevice");
                    sampler.upload_params(rank == 0 ? stream : stream1);
                }
            }
            const HeadReadoutMode hmode =
                gpu_ok ? HeadReadoutMode::GpuSampler : HeadReadoutMode::DeviceLogitsOnly;
            for (int rank = 0; rank < 2; ++rank) {
                launch_final_hc_and_head(
                    rank, executor_->rank_output_bf16(rank), tile_off, tile, hc_dim, hc,
                    hc_lowrank, hidden, nullptr, hmode, rank == 0 ? stream : stream1);
            }
            cuda_check(cudaSetDevice(cfg_.devices[1]), "prefill score sync rank1");
            cuda_check(cudaStreamSynchronize(stream1), "prefill score drain rank1");
            cuda_check(cudaSetDevice(cfg_.devices[0]), "prefill score sync rank0");
            cuda_check(cudaStreamSynchronize(stream), "prefill score drain rank0");

            for (int r = 0; r < tile; ++r) {
                ScoreTokenRequest sreq = base_req;
                sreq.target_token_id = target_ids[r];
                training::TokenScore sc;
                if (gpu_ok) {
                    if (!resolve_scored_token(*head_ranks_[0].sampler, *head_ranks_[1].sampler,
                                              sreq, sc, r)) {
                        throw std::runtime_error(
                            "qwen4 PrefillChunked: device scorer produced no usable score");
                    }
                } else {
                    const auto full_logits = read_row_logits_from_device(r);
                    sc = score_token_from_logits(full_logits, sreq.target_token_id, sp, counts);
                }
                result.scores.push_back(std::move(sc));
                if (need_counts) ++counts[static_cast<std::size_t>(sreq.target_token_id)];
            }
        };

        // Phase 1: Prompt prefill; only the final position (m - 1) of the final prompt chunk
        // scores target[0], preserving exact prompt boundary parity with rollout Step 0.
        const auto prefill_start = std::chrono::steady_clock::now();
        const std::size_t prompt_len = request.prompt_token_ids.size();
        for (std::size_t off = 0; off < prompt_len; off += static_cast<std::size_t>(chunk)) {
            const int m = static_cast<int>(std::min<std::size_t>(chunk, prompt_len - off));
            const bool is_last = (off + static_cast<std::size_t>(m) == prompt_len);
            std::unique_lock<std::mutex> gpu(ms_gpu_mu_, std::defer_lock);
            if (multi_sequence_) gpu.lock();
            run_prefill_chunk_forward(target, request.prompt_token_ids.data() + off, m);
            if (is_last) {
                const std::int32_t t0_id = request.target_token_ids[0];
                score_tile_locked(m - 1, 1, &t0_id);
            }
        }
        const auto prefill_end = std::chrono::steady_clock::now();
        result.prefill_ms =
            std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();

        // Phase 2: Feed imposed target[0 .. L - 2] in chunks and score target[1 .. L - 1]
        // in head tiles of up to `head_rows_`.
        const auto score_start = std::chrono::steady_clock::now();
        const std::size_t fed_targets = request.target_token_ids.size() - 1;
        for (std::size_t off = 0; off < fed_targets; off += static_cast<std::size_t>(chunk)) {
            const int m = static_cast<int>(std::min<std::size_t>(chunk, fed_targets - off));
            std::unique_lock<std::mutex> gpu(ms_gpu_mu_, std::defer_lock);
            if (multi_sequence_) gpu.lock();
            run_prefill_chunk_forward(target, request.target_token_ids.data() + off, m);
            for (int tile_off = 0; tile_off < m; tile_off += head_rows_) {
                const int tile = std::min(head_rows_, m - tile_off);
                score_tile_locked(tile_off, tile,
                                  request.target_token_ids.data() + off + tile_off + 1);
            }
        }
        const auto end = std::chrono::steady_clock::now();
        result.score_ms = std::chrono::duration<double, std::milli>(end - score_start).count();
        result.total_ms = std::chrono::duration<double, std::milli>(end - t0).count();
        return result;
    }

    // The device draw covers the whole row, which is the untruncated support. A top-k
    // inside the reserved candidate width is also exact, because the retained set is
    // reproducible from the merged candidates. Nucleus truncation, penalties and a raw
    // pre-transform log-probability all need the row itself, so they stay on the host
    // sampler rather than being approximated here.
    [[nodiscard]] bool device_sampling_applicable(const NextTokenRequest& request) const {
        if (!(request.top_p >= 1.0f)) return false;
        if (request.top_k < 0) return false;
        const int width = head_ranks_[0].sampler ? head_ranks_[0].sampler->max_top_k() : 0;
        if (request.top_k > width) return false;
        if (request.capture_top_k > width) return false;
        // A greedy capture is a point mass, which resolve_sample reports without needing
        // anything else from the row -- exactly as the host sampler does.
        return true;
    }
    // The M=1 replays are the only steps whose readout can stay on the device; the
    // prefill path needs the full logits row on the host.
    [[nodiscard]] bool decode_graph_applicable(const std::vector<std::int32_t>& tokens) const {
        if (tokens.size() != 1 || nvlink_all_reduce_ == nullptr) return false;
        const int hc_dim = loop_config_.hc_hidden();
        return (hc_dim % 128) == 0 && hc_dim <= 32768;
    }

    enum class HeadReadoutMode {
        HostSingleRow,
        GpuSampler,
        DeviceLogitsOnly,
    };

    // With `gpu_readout` the trailing readout runs inside the capture and only a fixed
    // record leaves the device per rank; the returned logits stay empty. When a sampler
    // request is supplied the record is resolved here into the token and its exact
    // log-probability, so the vocabulary row never reaches the host.
    std::vector<float> run_forward(Session& session,
                                   const std::vector<std::int32_t>& tokens,
                                   bool gpu_readout,
                                   std::int32_t* token_out,
                                   const NextTokenRequest* sampler_request = nullptr,
                                   NextTokenResult* sampler_result = nullptr,
                                   const ScoreTokenRequest* score_request = nullptr,
                                   training::TokenScore* score_result = nullptr,
                                   std::vector<float>* score_full_logits = nullptr) {
        auto& qs = static_cast<Qwen4Session&>(session);
        const int hidden = loop_config_.hidden_size;
        const int hc_dim = loop_config_.hc_hidden();
        const int hc = loop_config_.hc_count;
        const int hc_lowrank = probe_hc_lowrank_;
        const int chunk = cfg_.prefill_chunk;
        cudaStream_t stream = executor_->stream(0);
        cudaStream_t stream1 = executor_->stream(1);
        cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice");

        auto launch_final_all_ranks = [&](int token_index, bool use_gpu) {
            for (int rank = 0; rank < 2; ++rank) {
                launch_final_hc_and_head(
                    rank,
                    executor_->rank_output_bf16(rank),
                    token_index,
                    1,
                    hc_dim,
                    hc,
                    hc_lowrank,
                    hidden,
                    head_logits_host_.as<std::uint16_t>() +
                        head_ranks_[static_cast<std::size_t>(rank)].vocab_offset,
                    use_gpu ? HeadReadoutMode::GpuSampler : HeadReadoutMode::HostSingleRow,
                    executor_->stream(rank));
            }
        };

        auto decode_host_logits = [&]() {
            cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice rank 1");
            cuda_check(cudaStreamSynchronize(stream1), "sync logits rank 1");
            cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice rank 0");
            cuda_check(cudaStreamSynchronize(stream), "sync logits rank 0");
            std::vector<float> logits(static_cast<std::size_t>(vocab_), 0.0f);
            const auto* raw = head_logits_host_.as<const std::uint16_t>();
            for (std::size_t i = 0; i < static_cast<std::size_t>(vocab_); ++i) {
                const std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) << 16;
                float f;
                std::memcpy(&f, &bits, 4);
                logits[i] = f;
            }
            return logits;
        };

        // Both ranks' sampler records are already in pinned host memory; the merge is the
        // one-comparison rule that reproduces a single argmax over the concatenated row.
        auto decode_gpu_token = [&]() -> std::int32_t {
            cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice readout rank 1");
            cuda_check(cudaStreamSynchronize(stream1), "sync readout rank 1");
            cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice readout rank 0");
            cuda_check(cudaStreamSynchronize(stream), "sync readout rank 0");
            const auto& first = head_ranks_[0].sampler->host_result()[0];
            const auto& second = head_ranks_[1].sampler->host_result()[0];
            if (second.value > first.value) return second.token_id;
            if (first.value > second.value) return first.token_id;
            return std::min(first.token_id, second.token_id);
        };

        // Publish this step's sampling or teacher-forcing knobs on both ranks.
        auto upload_sampler_params = [&](const NextTokenRequest& request, Qwen4Session& target) {
            auto& staged = head_ranks_[0].sampler->staged_params();
            staged.temperature = request.temperature;
            staged.top_k = request.top_k;
            staged.top_p = request.top_p;
            staged.mode = request.temperature > 0.0f ? cuda::kGpuSamplerStochastic
                                                     : cuda::kGpuSamplerGreedy;
            staged.target_token_id = -1;
            head_ranks_[1].sampler->staged_params() = staged;
            const std::uint64_t seed =
                request.seed >= 0 ? static_cast<std::uint64_t>(request.seed) : 0u;
            for (int rank = 0; rank < 2; ++rank) {
                auto& sampler = *head_ranks_[static_cast<std::size_t>(rank)].sampler;
                cudaStream_t s = rank == 0 ? stream : stream1;
                // The stream belongs to the request: the mono decode and the batched step
                // derive the same stream for the same seed at the same step.
                sampler.stage_draw_stream(0, seed, static_cast<std::uint64_t>(target.sequence_len),
                                          s);
                sampler.upload_params(s);
            }
        };

        auto upload_score_params = [&](const ScoreTokenRequest& request) {
            auto& staged = head_ranks_[0].sampler->staged_params();
            staged.temperature = request.temperature;
            staged.top_k = request.top_k;
            staged.top_p = request.top_p;
            staged.mode = cuda::kGpuSamplerTeacherForcing;
            staged.target_token_id = request.target_token_id;
            head_ranks_[1].sampler->staged_params() = staged;
            for (int rank = 0; rank < 2; ++rank) {
                auto& sampler = *head_ranks_[static_cast<std::size_t>(rank)].sampler;
                sampler.upload_params(rank == 0 ? stream : stream1);
            }
        };

        auto finish_readout = [&](bool gpu, std::int32_t* out_token) {
            std::int32_t scratch_token = -1;
            std::int32_t* target = out_token != nullptr ? out_token : &scratch_token;
            if (gpu) {
                if (score_request != nullptr) {
                    cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice score rank 1");
                    cuda_check(cudaStreamSynchronize(stream1), "sync score rank 1");
                    cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice score rank 0");
                    cuda_check(cudaStreamSynchronize(stream), "sync score rank 0");
                    if (score_request->require_full_logits && score_full_logits != nullptr) {
                        *score_full_logits = read_row_logits_from_device(0);
                        return std::vector<float>{};
                    }
                    if (score_result == nullptr ||
                        !resolve_scored_token(*head_ranks_[0].sampler, *head_ranks_[1].sampler,
                                              *score_request, *score_result, 0)) {
                        throw std::runtime_error(
                            "qwen4_looped_backend: device scorer produced no usable score");
                    }
                    return std::vector<float>{};
                }
                if (sampler_request != nullptr && sampler_result != nullptr) {
                    cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice sample rank 1");
                    cuda_check(cudaStreamSynchronize(stream1), "sync sample rank 1");
                    cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice sample rank 0");
                    cuda_check(cudaStreamSynchronize(stream), "sync sample rank 0");
                    // The step counter keeps the host draw from replaying one uniform value
                    // for a truncated support across a whole request.
                    const std::uint64_t nonce =
                        static_cast<std::uint64_t>(sampler_request->seed >= 0
                                                       ? sampler_request->seed
                                                       : 0) *
                            0x9E3779B97F4A7C15ull +
                        static_cast<std::uint64_t>(qs.sequence_len) * 0xD1B54A32D192ED03ull;
                    if (!resolve_sample(*head_ranks_[0].sampler, *head_ranks_[1].sampler,
                                        *sampler_request, nonce, *sampler_result)) {
                        throw std::runtime_error(
                            "qwen4_looped_backend: device sampler produced no usable draw");
                    }
                    *target = sampler_result->token_id;
                    return std::vector<float>{};
                }
                *target = decode_gpu_token();
                return std::vector<float>{};
            }
            return decode_host_logits();
        };

        if (tokens.size() == 1 && nvlink_all_reduce_ != nullptr &&
            (hc_dim % 128) == 0 && hc_dim <= 32768) {
            cuda_check(cudaMemcpyAsync(token_ids_.data(), tokens.data(), sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream), "h2d decode token rank0");
            cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice h2d decode rank1");
            cuda_check(cudaMemcpyAsync(token_ids_1_.data(), tokens.data(), sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream1), "h2d decode token rank1");
            cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice decode rank0");
            executor_->grow_for_step(qs.state, 1, 1);
            if (ple_prelude_) {
                ple_prelude_->prepare_m1_token(qs.state.rank[0].prelude_state, tokens[0], stream);
            }
            auto launch_sharded_embed_rank = [&](int rank, int m_tok, cudaStream_t s) {
                const int dev = cfg_.devices[static_cast<std::size_t>(rank)];
                cuda_check(cudaSetDevice(dev), "setDevice sharded embed");
                if (rank == 0) {
                    embedding_lookup_sharded_bf16_kernel<<<dim3(32, m_tok), 256, 0, s>>>(
                        embedding_ ? embedding_.data_as<const __nv_bfloat16>() : nullptr,
                        token_ids_.data_as<const std::int32_t>(),
                        embed_out_.data_as<__nv_bfloat16>(),
                        m_tok, hidden, 0, embed_split_0_);
                    cuda_check(cudaGetLastError(), "sharded embed rank0");
                    nvlink_all_reduce_->all_reduce_rank(0, embed_out_.data(), embed_out_.data(), m_tok, s);
                } else {
                    embedding_lookup_sharded_bf16_kernel<<<dim3(32, m_tok), 256, 0, s>>>(
                        embedding_1_ ? embedding_1_.data_as<const __nv_bfloat16>() : nullptr,
                        token_ids_1_.data_as<const std::int32_t>(),
                        embed_out_1_.data_as<__nv_bfloat16>(),
                        m_tok, hidden, embed_split_0_, vocab_);
                    cuda_check(cudaGetLastError(), "sharded embed rank1");
                    nvlink_all_reduce_->all_reduce_rank(1, embed_out_1_.data(), embed_out_1_.data(), m_tok, s);
                }
            };
            // A request keeps one readout mode for its whole lifetime, but a session is
            // cheap to reuse across modes; drop the graph rather than replay the wrong one.
            if (qs.decode_graph_has_readout &&
                qs.decode_graph_device_readout != gpu_readout) {
                qs.destroy_graphs();
                qs.decode_graph_has_readout = false;
                qs.decode_warmup_done = false;
            }
            if (score_request != nullptr) upload_score_params(*score_request);
            else if (sampler_request != nullptr) upload_sampler_params(*sampler_request, qs);
            if (mono_graph_disabled() || mono_graph_override_disabled_ || !qs.decode_warmup_done) {
                launch_sharded_embed_rank(0, 1, stream);
                launch_sharded_embed_rank(1, 1, stream1);
                cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice warmup repeat");
                cuda::repeat_streams_bf16(embed_out_.data(), hyper_in_.data(), 1, hc, hidden, stream);
                executor_->forward(hyper_in_.data(), hyper_out_.data(), 1, 1, qs.state);
                launch_final_all_ranks(0, gpu_readout);
                qs.decode_warmup_done = true;
                ++qs.sequence_len;
                return finish_readout(gpu_readout, token_out);
            }

            if (qs.decode_graph_exec[0] == nullptr) {
                cudaGraph_t g0 = nullptr;
                cudaGraph_t g1 = nullptr;
                try {
                    cuda_check(cudaSetDevice(cfg_.devices[0]), "capture rank0 setDevice");
                    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                               "begin capture rank0");
                    launch_sharded_embed_rank(0, 1, stream);
                    cuda::repeat_streams_bf16(embed_out_.data(), hyper_in_.data(), 1, hc, hidden, stream);
                    executor_->forward_rank(0, hyper_in_.data(), hyper_out_.data(), 1, 1, qs.state);
                    launch_final_hc_and_head(
                        0, executor_->rank_output_bf16(0), 0, 1, hc_dim, hc, hc_lowrank, hidden,
                        head_logits_host_.as<std::uint16_t>() + head_ranks_[0].vocab_offset,
                        gpu_readout ? HeadReadoutMode::GpuSampler : HeadReadoutMode::HostSingleRow,
                        stream);
                    cuda_check(cudaStreamEndCapture(stream, &g0), "end capture rank0");

                    cuda_check(cudaSetDevice(cfg_.devices[1]), "capture rank1 setDevice");
                    cuda_check(cudaStreamBeginCapture(stream1, cudaStreamCaptureModeThreadLocal),
                               "begin capture rank1");
                    launch_sharded_embed_rank(1, 1, stream1);
                    executor_->forward_rank(1, nullptr, nullptr, 1, 1, qs.state);
                    launch_final_hc_and_head(
                        1, executor_->rank_output_bf16(1), 0, 1, hc_dim, hc, hc_lowrank, hidden,
                        head_logits_host_.as<std::uint16_t>() + head_ranks_[1].vocab_offset,
                        gpu_readout ? HeadReadoutMode::GpuSampler : HeadReadoutMode::HostSingleRow,
                        stream1);
                    cuda_check(cudaStreamEndCapture(stream1, &g1), "end capture rank1");

                    cuda_check(cudaSetDevice(cfg_.devices[0]), "instantiate rank0 setDevice");
                    cuda_check(cudaGraphInstantiate(&qs.decode_graph_exec[0], g0, nullptr, nullptr, 0),
                               "instantiate rank0 decode graph");
                    cuda_check(cudaGraphUpload(qs.decode_graph_exec[0], stream),
                               "upload rank0 decode graph");
                    cuda_check(cudaSetDevice(cfg_.devices[1]), "instantiate rank1 setDevice");
                    cuda_check(cudaGraphInstantiate(&qs.decode_graph_exec[1], g1, nullptr, nullptr, 0),
                               "instantiate rank1 decode graph");
                    cuda_check(cudaGraphUpload(qs.decode_graph_exec[1], stream1),
                               "upload rank1 decode graph");
                    (void)cudaGraphDestroy(g0);
                    (void)cudaGraphDestroy(g1);
                } catch (...) {
                    if (g0) (void)cudaGraphDestroy(g0);
                    if (g1) (void)cudaGraphDestroy(g1);
                    qs.destroy_graphs();
                    throw;
                }
                qs.decode_graph_device_readout = gpu_readout;
                qs.decode_graph_has_readout = true;
                // Note: capture already advanced host QSA current_seq_len by +1 for this step.
                rank1_launcher_->launch_async(qs.decode_graph_exec[1], stream1);
                cuda_check(cudaSetDevice(cfg_.devices[0]), "launch rank0 setDevice");
                cuda_check(cudaGraphLaunch(qs.decode_graph_exec[0], stream), "launch rank0 decode graph");
                rank1_launcher_->wait();
                auto logits = finish_readout(gpu_readout, token_out);
                ++qs.sequence_len;
                if (qs.sequence_len == 256 && runtime::qsa_kv_k8v8_enabled()) qs.destroy_graphs();
                return logits;
            }

            rank1_launcher_->launch_async(qs.decode_graph_exec[1], stream1);
            cuda_check(cudaSetDevice(cfg_.devices[0]), "replay rank0 setDevice");
            cuda_check(cudaGraphLaunch(qs.decode_graph_exec[0], stream), "replay rank0 decode graph");
            rank1_launcher_->wait();
            auto logits = finish_readout(gpu_readout, token_out);
            executor_->advance_replayed_state(qs.state, 1);
            ++qs.sequence_len;
            if (qs.sequence_len == 256 && runtime::qsa_kv_k8v8_enabled()) qs.destroy_graphs();
            return logits;
        }

        std::vector<float> last_logits;
        for (std::size_t off = 0; off < tokens.size(); off += static_cast<std::size_t>(chunk)) {
            const int m = static_cast<int>(std::min<std::size_t>(chunk, tokens.size() - off));
            if (m > qs.max_seen_m) {
                qs.destroy_graphs();
                qs.decode_warmup_done = false;
                qs.max_seen_m = m;
            }
            cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice prefill embed rank0");
            cuda_check(cudaMemcpyAsync(token_ids_.data(), tokens.data() + off, m * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream), "h2d tokens rank0");
            embedding_lookup_sharded_bf16_kernel<<<dim3(32, m), 256, 0, stream>>>(
                embedding_ ? embedding_.data_as<const __nv_bfloat16>() : nullptr,
                token_ids_.data_as<const std::int32_t>(),
                embed_out_.data_as<__nv_bfloat16>(), m, hidden, 0, embed_split_0_);
            cuda_check(cudaGetLastError(), "prefill embed rank0");
            nvlink_all_reduce_->all_reduce_rank(0, embed_out_.data(), embed_out_.data(), m, stream);

            cuda_check(cudaSetDevice(cfg_.devices[1]), "setDevice prefill embed rank1");
            cuda_check(cudaMemcpyAsync(token_ids_1_.data(), tokens.data() + off, m * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream1), "h2d tokens rank1");
            embedding_lookup_sharded_bf16_kernel<<<dim3(32, m), 256, 0, stream1>>>(
                embedding_1_ ? embedding_1_.data_as<const __nv_bfloat16>() : nullptr,
                token_ids_1_.data_as<const std::int32_t>(),
                embed_out_1_.data_as<__nv_bfloat16>(), m, hidden, embed_split_0_, vocab_);
            cuda_check(cudaGetLastError(), "prefill embed rank1");
            nvlink_all_reduce_->all_reduce_rank(1, embed_out_1_.data(), embed_out_1_.data(), m, stream1);

            cuda_check(cudaSetDevice(cfg_.devices[0]), "setDevice prefill repeat");
            cuda::repeat_streams_bf16(embed_out_.data(), hyper_in_.data(), m, hc, hidden, stream);
            if (ple_prelude_) {
                ple_prelude_->set_active_tokens(tokens.data() + off, m);
            }
            executor_->grow_for_step(qs.state, m, 1);
            executor_->forward(hyper_in_.data(), hyper_out_.data(), 1, m, qs.state);

            if (off + static_cast<std::size_t>(m) == tokens.size()) {
                launch_final_all_ranks(m - 1, false);
                last_logits = decode_host_logits();
            }
            qs.sequence_len += m;
        }
        return last_logits;
    }

private:
    struct HeadRankState {
        int device = 0;
        int vocab_offset = 0;
        int vocab_count = 0;
        std::optional<cuda::DeviceBufferPool> pool;
        cuda::DeviceTensor final_norm, final_down, final_up;
        cuda::LoadedExl3Projection lm_head{};
        cuda::DeviceTensor final_normed, proj_in, down_out, down_act, up_out_f16, up_out, collapsed, logits,
            head_had, head_act_i8, head_scales, head_accum, head_ws;
        // Device readout: the argmax runs on this rank's shard and only the
        // (value, token id) pair leaves the GPU.
        std::unique_ptr<cuda::GpuSampler> sampler;
        std::unique_ptr<cuda::CublasBf16Gemm> gemm;
        std::unique_ptr<cuda::W8A8Gemm> head_gemm;
    };

    struct Rank1GraphLauncher {
        explicit Rank1GraphLauncher(int device) : device_(device) {
            thread_ = std::thread([this]() {
                cudaSetDevice(device_);
                for (;;) {
                    cudaGraphExec_t exec = nullptr;
                    cudaStream_t stream = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_req_.wait(lk, [&]() { return stop_ || has_work_; });
                        if (stop_ && !has_work_) return;
                        exec = exec_;
                        stream = stream_;
                        has_work_ = false;
                    }
                    cudaError_t err = cudaGraphLaunch(exec, stream);
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        last_err_ = err;
                        busy_ = false;
                    }
                    cv_done_.notify_one();
                }
            });
        }
        ~Rank1GraphLauncher() {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_req_.notify_all();
            if (thread_.joinable()) thread_.join();
        }
        Rank1GraphLauncher(const Rank1GraphLauncher&) = delete;
        Rank1GraphLauncher& operator=(const Rank1GraphLauncher&) = delete;

        void launch_async(cudaGraphExec_t exec, cudaStream_t stream) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                exec_ = exec;
                stream_ = stream;
                last_err_ = cudaSuccess;
                has_work_ = true;
                busy_ = true;
            }
            cv_req_.notify_one();
        }
        void wait() {
            cudaError_t err = cudaSuccess;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_done_.wait(lk, [&]() { return !busy_; });
                err = last_err_;
            }
            cuda_check(err, "concurrent rank1 cudaGraphLaunch");
        }

        int device_ = 1;
        std::mutex mu_;
        std::condition_variable cv_req_;
        std::condition_variable cv_done_;
        bool stop_ = false;
        bool has_work_ = false;
        bool busy_ = false;
        cudaGraphExec_t exec_ = nullptr;
        cudaStream_t stream_ = nullptr;
        cudaError_t last_err_ = cudaSuccess;
        std::thread thread_;
    };

    // `gpu_readout` swaps the 248,320-element logits D2H for an on-device argmax over
    // this rank's vocabulary shard plus an 8-byte pair copy.
    // `rows` consecutive positions starting at `token_row`; one batch row per sequence.
    void launch_final_hc_and_head(int rank,
                                  const void* coda_out_bf16,
                                  int token_row,
                                  int rows,
                                  int hc_dim,
                                  int hc,
                                  int hc_lowrank,
                                  int hidden,
                                  std::uint16_t* host_dst,
                                  HeadReadoutMode readout_mode,
                                  cudaStream_t stream) {
        auto& hr = head_ranks_[static_cast<std::size_t>(rank)];
        cuda_check(cudaSetDevice(hr.device), "final head setDevice");
        const int m = rows;
        const __nv_bfloat16* streams = static_cast<const __nv_bfloat16*>(coda_out_bf16) +
                                       static_cast<std::size_t>(token_row) * hc_dim;
        cuda::grouped_rms_norm_zero_centered_f16w_bf16(
            streams, hr.final_norm.data(), hr.final_normed.data(), m, hc_dim, hidden, 1e-6f, stream);
        hr.gemm->linear(hr.final_normed.data(), hr.final_down.data(), hr.down_act.data(), m,
                        hc_lowrank, hc_dim, stream);
        cuda::scale_silu_bf16(hr.down_act.data(), hr.down_act.data(),
                              static_cast<std::size_t>(m) * static_cast<std::size_t>(hc_lowrank),
                              1.0f / hc, stream);
        hr.gemm->linear(hr.down_act.data(), hr.final_up.data(), hr.up_out.data(), m, hc_dim,
                        hc_lowrank, stream);
        cuda::hc_mix_streams_bf16(
            hr.up_out.data(), hr.final_normed.data(), hr.collapsed.data(), m, hc, hidden, stream);
        // The skinny DP4A GEMV is M=1 only; every batched readout takes the generic W8A8 path.
        if (m == 1 && (hr.vocab_count % 128) == 0 && (hidden % 128) == 0) {
            cuda::exl3_w8a8_skinny_linear_m1_bf16(
                hr.collapsed.data(), hr.lm_head.suh.data(), hr.lm_head.svh.data(),
                hr.lm_head.w8a8_prepared_i8.data_as<const std::int8_t>(),
                hr.lm_head.w8a8_scale_f32.data_as<const float>(),
                hr.head_act_i8.data_as<std::int8_t>(), hr.head_scales.data_as<float>(),
                hr.logits.data(), hr.vocab_count, hidden, stream);
        } else {
            cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                hr.collapsed.data(), hr.lm_head.suh.data(),
                hr.head_act_i8.data_as<std::int8_t>(), hr.head_scales.data_as<float>(),
                m, hidden, stream);
            hr.head_gemm->matmul_prepared_raw(
                hr.head_act_i8.data(),
                hr.lm_head.w8a8_prepared_i8.data(),
                hr.head_accum.data(),
                m, hr.vocab_count, hidden, stream);
            cuda::exl3_w8a8_dequant_output_transform_bf16(
                hr.head_accum.data_as<const std::int32_t>(),
                hr.head_scales.data_as<const float>(),
                hr.lm_head.w8a8_scale_f32.data_as<const float>(),
                hr.lm_head.svh.data(),
                hr.logits.data(),
                m, hr.vocab_count, stream);
        }
        if (readout_mode == HeadReadoutMode::GpuSampler) {
            hr.sampler->sample_rows(hr.logits.data(), m,
                                    static_cast<std::size_t>(hr.vocab_count) * sizeof(std::uint16_t),
                                    cuda::GpuReadoutDType::Bf16, nullptr, stream);
            return;
        }
        if (readout_mode == HeadReadoutMode::DeviceLogitsOnly) {
            return;
        }
        if (m != 1) {
            throw std::logic_error(
                "qwen4_looped_backend: the host readout serves one row; use the device readout");
        }
        const std::size_t logits_bytes = static_cast<std::size_t>(hr.vocab_count) * sizeof(std::uint16_t);
        cuda_check(cudaMemcpyAsync(host_dst, hr.logits.data(), logits_bytes, cudaMemcpyDeviceToHost, stream),
                   "d2h sharded logits");
    }

    Qwen4LoopedBackendConfig cfg_;
    bool gpu_readout_enabled_ = true;
    // Native multi-sequence execution: one shared batch state of `rows_` rows, one
    // single-row scratch state for prefill, and one captured graph per batch width.
    bool multi_sequence_ = false;
    int rows_ = 1;
    int head_rows_ = 1;
    ChatWorker worker_;
    std::shared_ptr<LoopedQwen4Adapter> adapter_;
    // Policy set the attention projections read their contribution from; null keeps the
    // forward exactly as it was before the adapter path existed, and keeps the delta launch
    // out of every graph.
    std::shared_ptr<lora::PolicyRegistry> policy_registry_;
    LoopedQwen4LoopConfig loop_config_;
    std::shared_ptr<CheckpointStore> store_;
    std::shared_ptr<cuda::NvlinkAllReduceBf16> nvlink_all_reduce_;
    std::shared_ptr<PlePeerSync> ple_sync_;
    std::optional<cuda::DeviceBufferPool> pool_;
    std::optional<cuda::DeviceBufferPool> pool1_;
    std::array<HeadRankState, 2> head_ranks_;
    std::array<std::shared_ptr<runtime::SharedLayerExecutionContext>, 2> shared_exec_ctxs_;
    cuda::PinnedHostBuffer head_logits_host_;
    PlePreludeRange* ple_prelude_ = nullptr;
    int vocab_ = 248320;
    int embed_split_0_ = 124160;
    int probe_hc_lowrank_ = 256;
    int passes_ = 1;
    std::vector<std::int32_t> eos_;
    cuda::DeviceTensor embedding_, embedding_1_;
    cuda::DeviceTensor token_ids_, token_ids_1_, embed_out_, embed_out_1_, hyper_in_, hyper_out_;
    // Multi-sequence only: rank 1 builds the hyper input from its own reduced embedding.
    cuda::DeviceTensor hyper_in_1_;
    std::unique_ptr<LoopedQwen4Tp2Executor> executor_;
    std::unique_ptr<Rank1GraphLauncher> rank1_launcher_;
    bool mono_graph_override_disabled_ = false;
};

}  // namespace

std::unique_ptr<IServingBackend> create_qwen4_looped_backend(Qwen4LoopedBackendConfig config) {
    return std::make_unique<Qwen4LoopedBackend>(std::move(config));
}

namespace {

[[nodiscard]] Qwen4LoopedBackend* as_qwen4(IServingBackend& backend) {
    return dynamic_cast<Qwen4LoopedBackend*>(&backend);
}

}  // namespace

std::string qwen4_lora_identity(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? std::string{} : qwen4->lora_identity();
}

std::size_t qwen4_lora_bytes(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? 0 : qwen4->lora_bytes();
}

bool qwen4_multi_sequence_enabled(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 != nullptr && qwen4->multi_sequence_mode();
}

bool qwen4_multi_sequence_logits_enabled(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 != nullptr && qwen4->step_logits_enabled();
}

int qwen4_multi_sequence_rows(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? 0 : qwen4->multi_sequence_rows();
}

int qwen4_multi_sequence_active(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? 0 : qwen4->multi_sequence_active();
}

int qwen4_multi_sequence_parks(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? 0 : static_cast<int>(qwen4->multi_sequence_parks());
}

long long qwen4_multi_sequence_park_micros(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? 0 : qwen4->multi_sequence_park_micros();
}

int qwen4_multi_sequence_denials(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? 0 : static_cast<int>(qwen4->multi_sequence_denials());
}

int qwen4_session_context_limit(const IServingBackend::Session& session) {
    return session.context_limit();
}

std::array<Qwen4PageMemory, 2> qwen4_multi_sequence_memory(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? std::array<Qwen4PageMemory, 2>{} : qwen4->page_memory();
}

int qwen4_prefill_lane_tokens(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? 0 : qwen4->prefill_lane_tokens();
}

std::size_t qwen4_release_idle_pages(IServingBackend& backend) {
    auto* qwen4 = as_qwen4(backend);
    return qwen4 == nullptr ? 0 : qwen4->release_idle_pages();
}

std::vector<float> qwen4_multi_sequence_take_step_logits(IServingBackend& backend, int step,
                                                         int row) {
    auto* qwen4 = as_qwen4(backend);
    return qwen4 == nullptr ? std::vector<float>{} : qwen4->take_step_logits(step, row);
}

int qwen4_multi_sequence_step_logits_count(const IServingBackend& backend) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? 0 : qwen4->step_logits_count();
}

const IServingBackend::Session* qwen4_multi_sequence_step_row_session(
    const IServingBackend& backend, int step, int row) {
    const auto* qwen4 = dynamic_cast<const Qwen4LoopedBackend*>(&backend);
    return qwen4 == nullptr ? nullptr : qwen4->step_row_session(step, row);
}

void qwen4_set_mono_decode_graph_disabled(IServingBackend& backend, bool disabled) {
    if (auto* qwen4 = as_qwen4(backend)) {
        qwen4->set_mono_decode_graph_disabled(disabled);
    }
}

}  // namespace homeengine::server

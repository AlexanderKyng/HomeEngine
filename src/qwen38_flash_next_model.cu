#include "homeengine/qwen38_flash_next_model.hpp"

#include "homeengine/cpu_exl3_expert.hpp"
#include "homeengine/exl3_kernel.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/qsa_k8v8.hpp"
#include "homeengine/runtime_profile.hpp"
#include "homeengine/w8a8_gemm.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unistd.h>

namespace homeengine::runtime {
namespace {

constexpr int kHidden = 2560;
constexpr int kHcCount = 4;
constexpr int kHcDim = kHidden * kHcCount;
constexpr int kHcLowrank = 320;
constexpr int kNgramHeads = 16;
constexpr int kNgramRowDim = 160;
constexpr int kNgramWords = 61;
constexpr int kNgramK = 6;
constexpr int kPleConvHistory = 9;
constexpr int kExpertCount = 512;
constexpr std::uint32_t kMul1 = 0x83DCD12Du;
constexpr std::size_t kW8A8WorkspaceBytes = 32u * 1024u * 1024u;

void write_profile_sample(std::uint64_t call, int seq_len, int layer, const char* phase,
                           std::chrono::steady_clock::duration duration) {
    const char* path = std::getenv("HOMEENGINE_DECODE_PROFILE_CSV");
    if (path == nullptr || *path == '\0') return;
    static std::ofstream out(path, std::ios::out | std::ios::trunc);
    static bool header = false;
    if (!out) return;
    if (!header) {
        out << "call,seq_len,layer,phase,host_us\n";
        header = true;
    }
    const auto us = std::chrono::duration<double, std::micro>(duration).count();
    out << call << ',' << seq_len << ',' << layer << ',' << phase << ',' << us << '\n';
    out.flush();
}

std::string text_key(const char* suffix) {
    return std::string("model.language_model.") + suffix;
}

std::string layer_key(int layer, const std::string& suffix) {
    return "model.language_model.layers." + std::to_string(layer) + "." + suffix;
}

std::filesystem::path resolve_checkpoint_dir(const std::filesystem::path& path) {
    if (std::filesystem::exists(path / "model.safetensors.index.json")) return path;
    if (std::filesystem::exists(path / "checkpoint" / "model.safetensors.index.json")) {
        return path / "checkpoint";
    }
    throw std::runtime_error("Qwen3.8-Flash-Next checkpoint index not found under " + path.string());
}

std::uint64_t read_rss_bytes() {
    std::ifstream in("/proc/self/statm");
    std::uint64_t pages = 0, resident = 0;
    in >> pages >> resident;
    return resident * static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
}

std::uint64_t read_peak_rss_bytes() {
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
    return static_cast<std::uint64_t>(ru.ru_maxrss) * 1024ull;
}

std::uint64_t read_mem_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string key, unit;
    std::uint64_t value = 0;
    while (in >> key >> value >> unit) {
        if (key == "MemAvailable:") return value * 1024ull;
    }
    throw std::runtime_error("cannot read MemAvailable from /proc/meminfo for CPU MoE memory preflight");
}

__global__ void embedding_lookup_bf16_kernel(const __nv_bfloat16* weight,
                                             const std::int32_t* ids,
                                             __nv_bfloat16* out,
                                             int rows,
                                             int hidden) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = rows * hidden;
    if (idx >= total) return;
    const int r = idx / hidden;
    const int c = idx - r * hidden;
    out[idx] = weight[static_cast<std::size_t>(ids[r]) * hidden + c];
}

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d > 0; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

__global__ __launch_bounds__(256)
void ngram_dequant_rows_kernel(const std::uint16_t* packed,
                               const __half* bias,
                               __half* output,
                               int row_count) {
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    if (row >= row_count || c >= kNgramRowDim) return;
    const std::uint16_t* src = packed + static_cast<std::size_t>(row) * kNgramWords;
    const float scale = __half2float(__ushort_as_half(src[0]));
    std::uint32_t state = 0;
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        int pos = c - m / kNgramK;
        if (pos < 0) pos += kNgramRowDim;
        const int bit = pos * kNgramK + (m % kNgramK);
        state |= static_cast<std::uint32_t>((src[1 + (bit >> 4)] >> (bit & 15)) & 1u) << m;
    }
    const std::uint32_t prod = state * kMul1;
    const float h = 1024.0f + static_cast<float>((prod & 255u) + ((prod >> 8) & 255u) +
                                                 ((prod >> 16) & 255u) + ((prod >> 24) & 255u));
    const float k_inv = __half2float(__ushort_as_half(0x1eee));
    const float k_bias = __half2float(__ushort_as_half(0xc931));
    const float q = __half2float(__float2half_rn(h * k_inv + k_bias)) * scale;
    const int head = row % kNgramHeads;
    output[static_cast<std::size_t>(row) * kNgramRowDim + c] =
        __float2half_rn(q + __half2float(bias[head * kNgramRowDim + c]));
}

__global__ __launch_bounds__(256)
void ple_norm_f16_kernel(const __half* input,
                         const __nv_bfloat16* norm_weight,
                         float* output,
                         int rows,
                         int group_size,
                         float eps) {
    const int row_group = static_cast<int>(blockIdx.x);
    const int row = row_group / kHcCount;
    const int group = row_group - row * kHcCount;
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const std::size_t base = static_cast<std::size_t>(row) * kHcDim + group * group_size;
    float sum = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float v = __half2float(input[base + i]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_sums[w];
        inv_rms = rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float w = 1.0f + __bfloat162float(norm_weight[group * group_size + i]);
        output[base + i] = __half2float(input[base + i]) * inv_rms * w;
    }
}

__global__ __launch_bounds__(256)
void ple_norm_bf16_kernel(const __nv_bfloat16* input,
                          const __nv_bfloat16* norm_weight,
                          float* output,
                          int rows,
                          int group_size,
                          float eps) {
    const int row_group = static_cast<int>(blockIdx.x);
    const int row = row_group / kHcCount;
    const int group = row_group - row * kHcCount;
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const std::size_t base = static_cast<std::size_t>(row) * kHcDim + group * group_size;
    float sum = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float v = __bfloat162float(input[base + i]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_sums[w];
        inv_rms = rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float w = 1.0f + __bfloat162float(norm_weight[group * group_size + i]);
        output[base + i] = __bfloat162float(input[base + i]) * inv_rms * w;
    }
}

__global__ __launch_bounds__(256)
void ple_gate_values_kernel(const float* query,
                            const float* key,
                            const __half* value,
                            float* gated,
                            int rows,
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
    sum = warp_sum(sum);
    __shared__ float warp_sums[8];
    const int warp = tid >> 5;
    if ((tid & 31) == 0) warp_sums[warp] = sum;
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
    for (int i = tid; i < hidden; i += blockDim.x) {
        const int token_row = row / kHcCount;
        gated[base + i] = __half2float(value[static_cast<std::size_t>(token_row) * kHidden + i]) * gate;
    }
}

__global__ __launch_bounds__(256)
void ple_norm_conv_input_kernel(const float* gated,
                               const __nv_bfloat16* norm_weight,
                               __half* normed,
                               int rows,
                               int group_size,
                               float eps) {
    const int row_group = static_cast<int>(blockIdx.x);
    const int row = row_group / kHcCount;
    const int group = row_group - row * kHcCount;
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const std::size_t base = static_cast<std::size_t>(row) * kHcDim + group * group_size;
    float sum = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float v = gated[base + i];
        sum += v * v;
    }
    sum = warp_sum(sum);
    __shared__ float warp_sums[8];
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_sums[w];
        inv_rms = rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    for (int i = tid; i < group_size; i += blockDim.x) {
        const float w = 1.0f + __bfloat162float(norm_weight[group * group_size + i]);
        normed[base + i] = __float2half_rn(gated[base + i] * inv_rms * w);
    }
}

__global__ __launch_bounds__(256)
void ple_conv_add_kernel(const float* gated,
                         const __half* normed,
                         const __half* conv_weight,
                         const __half* prev_state,
                         const __nv_bfloat16* streams,
                         __nv_bfloat16* out,
                         int rows,
                         int seq_len,
                         float eps_unused) {
    (void)eps_unused;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = rows * kHcDim;
    if (idx >= total) return;
    const int t = idx / kHcDim;
    const int c = idx - t * kHcDim;
    const std::size_t hist_base = static_cast<std::size_t>(c) * kPleConvHistory;
    float conv = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int source = t + tap * 3;
        const float x = source < kPleConvHistory
            ? __half2float(prev_state[hist_base + source])
            : __half2float(normed[static_cast<std::size_t>(source - kPleConvHistory) * kHcDim + c]);
        conv += x * __half2float(conv_weight[static_cast<std::size_t>(c) * 4 + tap]);
    }
    const float silu = conv / (1.0f + expf(-conv));
    const float delta = gated[idx] + silu;
    out[idx] = __float2bfloat16_rn(__bfloat162float(streams[idx]) + delta);
    (void)seq_len;
}

__global__ __launch_bounds__(256)
void ple_update_conv_state_kernel(const __half* old_state,
                                 const __half* normed,
                                 __half* new_state,
                                 int seq_len) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = kHcDim * kPleConvHistory;
    if (idx >= total) return;
    const int c = idx / kPleConvHistory;
    const int j = idx - c * kPleConvHistory;
    if (seq_len >= kPleConvHistory) {
        const int t = seq_len - kPleConvHistory + j;
        new_state[idx] = normed[static_cast<std::size_t>(t) * kHcDim + c];
    } else {
        const int old_len = kPleConvHistory - seq_len;
        if (j < old_len) new_state[idx] = old_state[static_cast<std::size_t>(c) * kPleConvHistory + j + seq_len];
        else new_state[idx] = normed[static_cast<std::size_t>(j - old_len) * kHcDim + c];
    }
}


bool cpu_exl3_compatible(const safetensors::TensorInfo& info) {
    if (info.dtype != safetensors::DType::I16 || info.shape.size() != 3) return false;
    const auto tile_u16 = info.shape[2];
    return tile_u16 == 32 || tile_u16 == 48 || tile_u16 == 56 || tile_u16 == 64 || tile_u16 == 80;
}

std::vector<int> cpu_expert_ids_for_layer(const CheckpointStore& store, int layer, int n_cpu_moe) {
    std::vector<int> ids;
    if (layer >= n_cpu_moe) return ids;
    ids.reserve(kExpertCount);
    for (int e = 0; e < kExpertCount; ++e) {
        const std::string prefix = "mlp.experts." + std::to_string(e) + ".";
        for (const auto& projection : {std::string("gate_proj"), std::string("up_proj"), std::string("down_proj")}) {
            const std::string key = layer_key(layer, prefix + projection + ".trellis");
            const auto& info = store.info(key);
            if (!cpu_exl3_compatible(info)) {
                const auto tile_u16 = info.shape.size() == 3 ? info.shape[2] : 0;
                throw std::runtime_error("--n-cpu-moe " + std::to_string(n_cpu_moe) +
                    " requires CPU EXL3 for layer " + std::to_string(layer) + ", expert " +
                    std::to_string(e) + ", projection " + projection +
                    "; unsupported trellis dtype/width (tile_u16=" + std::to_string(tile_u16) + ")");
            }
        }
        ids.push_back(e);
    }
    return ids;
}

std::size_t cpu_expert_layer_payload_bytes(const CheckpointStore& store, int layer) {
    std::size_t bytes = 0;
    for (int e = 0; e < kExpertCount; ++e) {
        const std::string prefix = "mlp.experts." + std::to_string(e) + ".";
        for (const auto& projection : {std::string("gate_proj"), std::string("up_proj"), std::string("down_proj")}) {
            const std::string base = layer_key(layer, prefix + projection);
            for (const char* suffix : {".trellis", ".suh", ".svh"}) {
                const auto tensor_bytes = store.info(base + suffix).byte_size;
                if (tensor_bytes > std::numeric_limits<std::size_t>::max() - bytes)
                    throw std::overflow_error("CPU MoE checkpoint payload size overflows size_t");
                bytes += static_cast<std::size_t>(tensor_bytes);
            }
        }
    }
    return bytes;
}

std::vector<std::size_t> model_pool_caps(int max_m, int vocab) {
    const std::size_t M = static_cast<std::size_t>(max_m);
    const std::size_t H = kHidden;
    const std::size_t HC = kHcDim;
    const std::size_t V = static_cast<std::size_t>(vocab);
    return {
        V * H * 2,                                      // embedding table
        H * H * 2,                                      // PLE value projection
        HC * H * 2,                                     // PLE key projection
        HC * 2, HC * 2, HC * 2,                         // PLE norm vectors
        HC * 4 * 2,                                     // PLE convolution weights
        kNgramHeads * kNgramRowDim * 2,                 // PLE hash-head bias
        HC * 2,                                         // final mixer norm
        static_cast<std::size_t>(kHcLowrank) * HC * 2,  // final mixer down
        HC * static_cast<std::size_t>(kHcLowrank) * 2,  // final mixer up
        M * H * 2,                                      // token embedding activations
        M * HC * 2, M * HC * 2,                         // stream ping/pong
        M * 4,                                          // token IDs on device
        M * H * 2,                                      // ngram embeddings
        M * 16 * kNgramWords * 2,                       // staged packed ngram rows
        M * HC * 2, M * HC * 2,                         // PLE projection input/output
        M * HC * 2, M * H * 2,                          // PLE projected key/value
        M * HC * 4, M * HC * 4,                         // PLE normalized key/query (FP32)
        M * HC * 4, M * HC * 2,                         // PLE gated float and conv-normalized FP16
        M * HC * 2,                                     // final mixer normalized streams
        M * static_cast<std::size_t>(kHcLowrank) * 2,   // final mixer down
        M * static_cast<std::size_t>(kHcLowrank) * 2,   // final mixer down activation
        M * HC * 2,                                     // final mixer up logits
        M * H * 2,                                      // collapsed output
        M * V * 2,                                      // logits
        M * H * 2,                                      // W8A8 head Hadamard input scratch
        M * H,                                          // INT8 head activation
        M * sizeof(float),                              // head activation scales
        M * V * sizeof(std::int32_t),                   // INT32 head accumulators
        V * 2,                                          // last-token BF16 logits for greedy argmax
        V * H,                                          // prepared INT8 head weights [N,K]
        V * sizeof(float),                              // head per-column scales
        kW8A8WorkspaceBytes,                            // cuBLASLt IMMA workspace
        H * 2,                                          // head SUH
        V * 2,                                          // head SVH
        HC * kPleConvHistory * 2,                       // PLE conv-state update scratch
    };
}

void read_model_config(const Qwen38FlashNextTextModelConfig& cfg, const CheckpointStore& store) {
    store.validate_tensor(text_key("embed_tokens.weight"), safetensors::DType::BF16,
                          {static_cast<std::uint64_t>(cfg.vocab_size), kHidden});
    store.validate_tensor("lm_head.trellis", safetensors::DType::I16,
                          {static_cast<std::uint64_t>(kHidden / 16), static_cast<std::uint64_t>(cfg.vocab_size / 16), store.info("lm_head.trellis").shape.at(2)});
    if (!store.contains(layer_key(1, "ple.key_proj.weight")) ||
        !store.contains(layer_key(1, "ple.value_proj.weight"))) {
        throw std::runtime_error("checkpoint lacks the mandatory layer-1 PLE projections");
    }
}

struct NgramHashMetadata {
    std::array<std::int64_t, kNgramHeads> offsets{};
    std::array<std::int64_t, kNgramHeads> sizes{};
    std::array<std::int64_t, 3> multipliers{};
    std::vector<std::string> shard_keys;
    std::uint64_t rows_per_shard = 0;
};

NgramHashMetadata load_ngram_metadata(const CheckpointStore& store) {
    constexpr const char* base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    NgramHashMetadata m;
    auto offsets = store.load_cpu(std::string(base) + "head_offsets");
    auto sizes = store.load_cpu(std::string(base) + "head_vocab_sizes");
    auto multipliers = store.load_cpu(std::string(base) + "layer_multipliers");
    if (offsets.size() != sizeof(m.offsets) || sizes.size() != sizeof(m.sizes) ||
        multipliers.size() != sizeof(m.multipliers)) throw std::runtime_error("invalid PLE hash metadata sizes");
    std::memcpy(m.offsets.data(), offsets.data(), offsets.size());
    std::memcpy(m.sizes.data(), sizes.data(), sizes.size());
    std::memcpy(m.multipliers.data(), multipliers.data(), multipliers.size());
    for (int h = 0; h < kNgramHeads; ++h) {
        if (m.sizes[h] <= 0 || m.offsets[h] < 0 || (h && m.offsets[h] <= m.offsets[h - 1])) {
            throw std::runtime_error("invalid PLE ngram head offsets/sizes");
        }
    }
    for (int shard = 0; shard < 128; ++shard) {
        const std::string key = std::string(base) + "shard_" + std::to_string(shard) + ".trellis";
        if (!store.contains(key)) throw std::runtime_error("PLE table is missing shard " + std::to_string(shard));
        const auto& info = store.info(key);
        if (info.dtype != safetensors::DType::I16 || info.shape.size() != 2 || info.shape[1] != kNgramWords) {
            throw std::runtime_error("invalid PLE EXL3 ngram shard shape: " + key);
        }
        if (shard == 0) m.rows_per_shard = info.shape[0];
        if (info.shape[0] != m.rows_per_shard) throw std::runtime_error("inconsistent PLE shard row counts");
        m.shard_keys.push_back(key);
    }
    return m;
}

void hash_ngram_rows(std::span<const std::int32_t> ids,
                     int seq_len,
                     const std::array<std::int64_t, 2>& history,
                     bool history_initialized,
                     int eos,
                     const NgramHashMetadata& meta,
                     std::vector<std::uint64_t>& rows) {
    rows.resize(static_cast<std::size_t>(seq_len) * kNgramHeads);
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
        for (int h = 0; h < 8; ++h) {
            std::int64_t rem = signed_bigram % meta.sizes[h];
            if (rem < 0) rem += meta.sizes[h];
            rows[static_cast<std::size_t>(p) * kNgramHeads + h] =
                static_cast<std::uint64_t>(rem + meta.offsets[h]);
        }
        mixed ^= static_cast<std::uint64_t>(previous(2)) * static_cast<std::uint64_t>(meta.multipliers[2]);
        const std::int64_t signed_trigram = std::bit_cast<std::int64_t>(mixed);
        for (int h = 8; h < 16; ++h) {
            std::int64_t rem = signed_trigram % meta.sizes[h];
            if (rem < 0) rem += meta.sizes[h];
            rows[static_cast<std::size_t>(p) * kNgramHeads + h] =
                static_cast<std::uint64_t>(rem + meta.offsets[h]);
        }
    }
}

__global__ void bf16_greedy_argmax_kernel(const __nv_bfloat16* logits,
                                         int vocab_size,
                                         int* token_id) {
    __shared__ float best_values[1024];
    __shared__ int best_indices[1024];
    const int tid = static_cast<int>(threadIdx.x);
    float best_value = __bfloat162float(logits[tid]);
    int best_index = tid;
    for (int i = tid + blockDim.x; i < vocab_size; i += blockDim.x) {
        const float value = __bfloat162float(logits[i]);
        if (value > best_value || (value == best_value && i < best_index)) {
            best_value = value;
            best_index = i;
        }
    }
    best_values[tid] = best_value;
    best_indices[tid] = best_index;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float other = best_values[tid + stride];
            const int other_index = best_indices[tid + stride];
            if (other > best_values[tid] ||
                (other == best_values[tid] && other_index < best_indices[tid])) {
                best_values[tid] = other;
                best_indices[tid] = other_index;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *token_id = best_indices[0];
}

}  // namespace

// External linkage: shared with the Qwen4-MoE looped serving backend.
cuda::LoadedExl3Projection load_exl3_projection_sliced(const CheckpointStore& store,
                                                       const std::string& base,
                                                       int full_k,
                                                       int full_n,
                                                       int n_begin,
                                                       int n_len,
                                                       cuda::DeviceBufferPool& pool) {
    const std::string mul_key = base + ".mul1";
    store.validate_tensor(mul_key, safetensors::DType::I32, {});
    const auto mul = store.load_cpu(mul_key);
    if (mul.size() != sizeof(std::uint32_t)) throw std::runtime_error("invalid EXL3 mul1 tensor: " + mul_key);
    std::uint32_t value = 0;
    std::memcpy(&value, mul.data(), sizeof(value));
    if (value != cuda::kExl3Mul1Constant) throw std::runtime_error("unsupported EXL3 codebook for " + base);
    const std::string tkey = base + ".trellis";
    const auto& ti = store.info(tkey);
    if (ti.dtype != safetensors::DType::I16 || ti.shape.size() != 3 ||
        ti.shape[0] != static_cast<std::uint64_t>(full_k / 16) ||
        ti.shape[1] != static_cast<std::uint64_t>(full_n / 16)) {
        throw std::runtime_error("invalid EXL3 trellis geometry for " + tkey);
    }
    const int tile_u16 = static_cast<int>(ti.shape[2]);
    const int k2 = cuda::exl3_k2_from_tile_width(tile_u16);
    const std::string skey = base + ".suh";
    const std::string vkey = base + ".svh";
    store.validate_tensor(skey, safetensors::DType::F16, {static_cast<std::uint64_t>(full_k)});
    store.validate_tensor(vkey, safetensors::DType::F16, {static_cast<std::uint64_t>(full_n)});

    const auto trellis = store.load_cpu(tkey);
    if ((trellis.size() % sizeof(std::uint16_t)) != 0) {
        throw std::runtime_error("invalid EXL3 trellis byte size for " + tkey);
    }
    const bool half_bpw = tile_u16 == 56;
    const int bpw = half_bpw ? 3 : (k2 / 2);
    std::vector<std::int8_t> prepared_host(static_cast<std::size_t>(n_len) * full_k);
    std::vector<float> scales_host(static_cast<std::size_t>(n_len));
    const cpu::Exl3ProjectionView cpu_proj{
        reinterpret_cast<const std::uint16_t*>(trellis.data()), nullptr, nullptr,
        full_k, full_n, bpw, half_bpw};
    const std::pair<int, int> range{n_begin, n_len};
    cpu::exl3_prepare_w8a8_prepared_sliced(
        cpu_proj, 0, full_k, std::span<const std::pair<int, int>>(&range, 1),
        prepared_host.data(), scales_host.data());

    cuda::LoadedExl3Projection p;
    p.suh = store.load_device(skey, pool);
    if (n_begin == 0 && n_len == full_n) {
        p.svh = store.load_device(vkey, pool);
    } else {
        p.svh = store.load_device_range(
            vkey, safetensors::DType::F16, {static_cast<std::int64_t>(n_len)},
            static_cast<std::uint64_t>(n_begin) * sizeof(std::uint16_t),
            static_cast<std::size_t>(n_len) * sizeof(std::uint16_t), pool);
    }
    p.w8a8_prepared_i8 = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::I8, {n_len, full_k});
    p.w8a8_scale_f32 = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::F32, {n_len});
    cuda::cuda_check(cudaMemcpy(p.w8a8_prepared_i8.data(), prepared_host.data(),
                                prepared_host.size(), cudaMemcpyHostToDevice),
                     "copy prepared INT8 lm_head weights");
    cuda::cuda_check(cudaMemcpy(p.w8a8_scale_f32.data(), scales_host.data(),
                                scales_host.size() * sizeof(float), cudaMemcpyHostToDevice),
                     "copy INT8 lm_head scales");
    p.ptrs = {nullptr, p.suh.data(), p.svh.data(), full_k, n_len, k2};
    return p;
}

cuda::LoadedExl3Projection load_exl3_projection(const CheckpointStore& store,
                                          const std::string& base,
                                          int k,
                                          int n,
                                          cuda::DeviceBufferPool& pool) {
    return load_exl3_projection_sliced(store, base, k, n, 0, n, pool);
}

struct Qwen38FlashNextTextModel::Impl {
    explicit Impl(const Qwen38FlashNextTextModelConfig& cfg)
        : config(cfg), device(cfg.layers.device_id), shared_gemm(std::make_shared<cuda::CublasBf16Gemm>(device, 0)) {}

    Qwen38FlashNextTextModelConfig config;
    int device;
    int secondary_device = -1;
    int split_layer = 48;
    bool loaded = false;
    int max_m = 1;
    std::optional<cuda::DeviceBufferPool> model_pool;
    std::shared_ptr<cuda::CublasBf16Gemm> shared_gemm;
    std::shared_ptr<CheckpointStore> model_store;
    std::unique_ptr<CheckpointStore> ngram_store;
    std::array<Qwen38FlashNextTextLayerPools, 2> layer_pools;
    std::vector<std::unique_ptr<Qwen38FlashNextMultiLayer>> layer_contexts;
    std::shared_ptr<HybridMoeWorkspace> cpu_moe_workspace;
    std::vector<int> layer_devices;
    std::array<std::unique_ptr<cuda::DeviceBufferPool>, 2> activation_pools;
    cuda::DeviceTensor remote_ping;
    cuda::DeviceTensor remote_pong;
    std::unique_ptr<cuda::CudaStream> secondary_stream;
    std::array<std::unique_ptr<cuda::CudaEvent>, 2> layer_events;
    std::size_t inter_gpu_activation_bytes = 0;
    NgramHashMetadata ngram_meta;
    cuda::DeviceTensor embedding;
    cuda::DeviceTensor final_norm;
    cuda::DeviceTensor final_down;
    cuda::DeviceTensor final_up;
    cuda::DeviceTensor ple_key_proj;
    cuda::DeviceTensor ple_value_proj;
    cuda::DeviceTensor ple_norm_key;
    cuda::DeviceTensor ple_norm_query;
    cuda::DeviceTensor ple_norm_conv;
    cuda::DeviceTensor ple_conv_weight;
    cuda::DeviceTensor ple_head_bias;
    cuda::LoadedExl3Projection lm_head;
    cuda::DeviceTensor head_a_had_bf16;
    cuda::DeviceTensor head_act_i8;
    cuda::DeviceTensor head_act_scales_f32;
    cuda::DeviceTensor head_accum_i32;
    cuda::DeviceTensor head_w8a8_workspace;
    cuda::DeviceTensor greedy_logits;
    std::unique_ptr<cuda::W8A8Gemm> head_w8a8_gemm;
    cuda::DeviceTensor token_ids;
    cuda::DeviceTensor embed_out;
    cuda::DeviceTensor ping;
    cuda::DeviceTensor pong;
    cuda::DeviceTensor ngram_rows;
    cuda::DeviceTensor ngram_emb;
    cuda::DeviceTensor ple_proj_in;
    cuda::DeviceTensor ple_key_f16;
    cuda::DeviceTensor ple_value_f16;
    cuda::DeviceTensor ple_query_f16;
    cuda::DeviceTensor ple_norm_key_f32;
    cuda::DeviceTensor ple_norm_query_f32;
    cuda::DeviceTensor ple_gated_f32;
    cuda::DeviceTensor ple_normed_f16;
    cuda::DeviceTensor ple_state_scratch;
    cuda::DeviceTensor final_normed;
    cuda::DeviceTensor final_down_out;
    cuda::DeviceTensor final_down_act;
    cuda::DeviceTensor final_up_out;
    cuda::DeviceTensor collapsed;
    cuda::DeviceTensor logits;
    cuda::PinnedHostBuffer ngram_staging;
    std::vector<std::vector<int>> cpu_ids_by_layer;
    std::vector<std::size_t> cpu_layer_payload_bytes;
    std::vector<bool> cpu_layer_loaded;
    std::chrono::microseconds last_latency{0};
    std::uint64_t profile_call = 0;
    std::size_t active_layer_peak_bytes = 0;
    std::size_t resident_bytes = 0;

    MultiLayerConfig one_layer_config(int layer) const {
        MultiLayerConfig c = config.layers;
        c.checkpoint_dir = resolve_checkpoint_dir(c.checkpoint_dir);
        c.checkpoint_store = model_store;
        const int device_slot = layer < split_layer ? 0 : 1;
        c.device_id = device_slot == 0 ? device : secondary_device;
        const auto& pools = layer_pools[static_cast<std::size_t>(device_slot)];
        const auto& resident_pool = pools.resident_layer_pools.at(static_cast<std::size_t>(layer));
        c.shared_weight_pool = resident_pool ? resident_pool : pools.weight_pool;
        c.shared_scratch_pool.reset();
        c.shared_cpu_moe_workspace = cpu_moe_workspace;
        c.start_layer = layer;
        c.num_layers = 1;
        c.max_forward_seq_len = max_m;
        c.max_seq_len = std::max(c.max_seq_len, 2);
        c.max_batch_size = 1;
        c.max_state_slots = 1;
        c.tp_rank = 0;
        c.tp_size = 1;
        c.cpu_exl3_expert_ids_by_layer.clear();
        c.cpu_exl3_experts_by_layer.clear();
        c.cpu_exl3_expert_ids_by_layer[layer] = cpu_ids_by_layer.at(static_cast<std::size_t>(layer));
        return c;
    }

    void apply_ple(void* streams, int seq_len, Qwen38FlashNextTextState& state, cudaStream_t stream) {
        std::vector<std::uint64_t> row_ids;
        // The caller supplies current IDs through this scratch buffer, which is still the device-side
        // copy; copy it back once for the exact signed-64 hash semantics used by ExLlamaV3.
        std::vector<std::int32_t> host_ids(static_cast<std::size_t>(seq_len));
        cuda::cuda_check(cudaMemcpyAsync(host_ids.data(), token_ids.data(),
                                         static_cast<std::size_t>(seq_len) * sizeof(std::int32_t),
                                         cudaMemcpyDeviceToHost, stream), "copy PLE token IDs to host");
        cuda::cuda_check(cudaStreamSynchronize(stream), "synchronize PLE token IDs");
        hash_ngram_rows(host_ids, seq_len, state.ple_token_history,
                        state.ple_history_initialized, config.eos_token_id, ngram_meta, row_ids);

        const std::size_t raw_bytes = row_ids.size() * kNgramWords * sizeof(std::uint16_t);
        if (raw_bytes > ngram_staging.capacity_bytes()) throw std::runtime_error("PLE row staging capacity exceeded");
        auto* staging = ngram_staging.as<std::uint16_t>();
        for (std::size_t i = 0; i < row_ids.size(); ++i) {
            const std::uint64_t row = row_ids[i];
            const std::size_t shard = static_cast<std::size_t>(row / ngram_meta.rows_per_shard);
            const std::uint64_t row_in_shard = row % ngram_meta.rows_per_shard;
            if (shard >= ngram_meta.shard_keys.size()) throw std::runtime_error("PLE row id exceeds table rows");
            ngram_store->load_cpu_range(ngram_meta.shard_keys[shard],
                row_in_shard * kNgramWords * sizeof(std::uint16_t),
                kNgramWords * sizeof(std::uint16_t),
                staging + i * kNgramWords);
        }
        cuda::cuda_check(cudaMemcpyAsync(ngram_rows.data(), staging, raw_bytes,
                                         cudaMemcpyHostToDevice, stream), "stage compressed PLE rows");
        ngram_dequant_rows_kernel<<<static_cast<unsigned int>(row_ids.size()), 256, 0, stream>>>(
            ngram_rows.data_as<const std::uint16_t>(), ple_head_bias.data_as<const __half>(),
            ngram_emb.data_as<__half>(), static_cast<int>(row_ids.size()));
        const int m = seq_len;
        // Flatten the four residual streams for grouped projections and their norms.
        cuda::bf16_to_f16(streams, ple_proj_in.data(), static_cast<std::size_t>(m) * kHcDim, stream);
        shared_gemm->linear_f16(ngram_emb.data(), ple_key_proj.data(), ple_key_f16.data(), m, kHcDim, kHidden, stream);
        shared_gemm->linear_f16(ngram_emb.data(), ple_value_proj.data(), ple_value_f16.data(), m, kHidden, kHidden, stream);
        ple_norm_f16_kernel<<<m * kHcCount, 256, 0, stream>>>(
            ple_key_f16.data_as<const __half>(), ple_norm_key.data_as<const __nv_bfloat16>(),
            ple_norm_key_f32.data_as<float>(), m, kHidden, 1e-6f);
        ple_norm_bf16_kernel<<<m * kHcCount, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(streams), ple_norm_query.data_as<const __nv_bfloat16>(),
            ple_norm_query_f32.data_as<float>(), m, kHidden, 1e-6f);
        ple_gate_values_kernel<<<m * kHcCount, 256, 0, stream>>>(
            ple_norm_query_f32.data_as<const float>(),
            ple_norm_key_f32.data_as<const float>(),
            ple_value_f16.data_as<const __half>(), ple_gated_f32.data_as<float>(),
            m * kHcCount, kHidden, 1.0f / std::sqrt(static_cast<float>(kHidden)));
        ple_norm_conv_input_kernel<<<m * kHcCount, 256, 0, stream>>>(
            ple_gated_f32.data_as<const float>(), ple_norm_conv.data_as<const __nv_bfloat16>(),
            ple_normed_f16.data_as<__half>(), m, kHidden, 1e-6f);
        ple_conv_add_kernel<<<(m * kHcDim + 255) / 256, 256, 0, stream>>>(
            ple_gated_f32.data_as<const float>(), ple_normed_f16.data_as<const __half>(),
            ple_conv_weight.data_as<const __half>(), state.ple_conv_state.data_as<const __half>(),
            static_cast<const __nv_bfloat16*>(streams), static_cast<__nv_bfloat16*>(streams), m, m, 0.0f);
        ple_update_conv_state_kernel<<<(kHcDim * kPleConvHistory + 255) / 256, 256, 0, stream>>>(
            state.ple_conv_state.data_as<const __half>(), ple_normed_f16.data_as<const __half>(),
            ple_state_scratch.data_as<__half>(), m);
        cuda::cuda_check(cudaMemcpyAsync(state.ple_conv_state.data(), ple_state_scratch.data(),
            state.ple_conv_state.byte_size(), cudaMemcpyDeviceToDevice, stream), "commit PLE convolution state");
        state.ple_token_history = {host_ids.size() > 1 ? host_ids[host_ids.size() - 2] :
                                  (state.ple_history_initialized ? state.ple_token_history[1] : config.eos_token_id),
                                  host_ids.back()};
        state.ple_history_initialized = true;
    }
};

Qwen38FlashNextTextModel::Qwen38FlashNextTextModel(Qwen38FlashNextTextModelConfig config)
    : config_(std::move(config)), impl_(std::make_unique<Impl>(config_)) {
    if (config_.max_batch_size != 1 || config_.layers.max_batch_size != 1) {
        throw std::invalid_argument("Qwen38FlashNextTextModel currently supports batch size 1 only");
    }
    if (config_.layers.precision_mode != LayerPrecisionMode::Exl3) {
        throw std::invalid_argument("full text model path requires the EXL3 checkpoint");
    }
    if (config_.n_cpu_moe < 0 || config_.n_cpu_moe > 48) {
        throw std::invalid_argument("--n-cpu-moe must be in [0, 48], got " + std::to_string(config_.n_cpu_moe));
    }
    if (config_.gpu_memory_limit_mib != 0 &&
        config_.gpu_memory_limit_mib > std::numeric_limits<std::size_t>::max() / (1024ull * 1024ull)) {
        throw std::invalid_argument("--gpu-memory-limit-mib is too large");
    }
    config_.layers.checkpoint_dir = resolve_checkpoint_dir(config_.layers.checkpoint_dir);
    if (config_.ngram_file.empty()) config_.ngram_file = config_.layers.checkpoint_dir / "ngram_embedding.safetensors";
    if (!std::filesystem::exists(config_.ngram_file)) throw std::runtime_error("missing PLE table: " + config_.ngram_file.string());
}

Qwen38FlashNextTextModel::~Qwen38FlashNextTextModel() = default;

void Qwen38FlashNextTextModel::load() {
    auto& p = *impl_;
    if (p.loaded) return;
    const auto load_start = std::chrono::steady_clock::now();
    cuda::DeviceGuard guard(p.device);
    p.max_m = config_.layers.effective_max_forward_seq_len();
    if (p.max_m <= 0) throw std::invalid_argument("max forward length must be positive");
    p.model_store = std::make_shared<CheckpointStore>(config_.layers.checkpoint_dir, config_.layers.shard_files);
    read_model_config(config_, *p.model_store);
    if (config_.n_cpu_moe > 0) {
        p.cpu_moe_workspace = std::make_shared<HybridMoeWorkspace>(
            p.max_m, config_.layers.num_experts_per_tok, config_.layers.num_experts,
            config_.layers.hidden_size, config_.layers.moe_intermediate_size);
    }
    p.cpu_layer_payload_bytes.assign(48, 0);
    p.cpu_layer_loaded.assign(48, false);
    p.cpu_ids_by_layer.resize(48);
    std::size_t required_cpu_bytes = 0;
    for (int l = 0; l < config_.n_cpu_moe; ++l) {
        p.cpu_ids_by_layer[static_cast<std::size_t>(l)] =
            cpu_expert_ids_for_layer(*p.model_store, l, config_.n_cpu_moe);
        p.cpu_layer_payload_bytes[static_cast<std::size_t>(l)] = cpu_expert_layer_payload_bytes(*p.model_store, l);
        const auto layer_bytes = p.cpu_layer_payload_bytes[static_cast<std::size_t>(l)];
        if (layer_bytes > std::numeric_limits<std::size_t>::max() - required_cpu_bytes)
            throw std::overflow_error("CPU MoE checkpoint payload size overflows size_t");
        required_cpu_bytes += layer_bytes;
    }
    if (required_cpu_bytes != 0) {
        constexpr std::size_t kHostMemoryReserve = 2ull * 1024ull * 1024ull * 1024ull;
        const auto available = read_mem_available_bytes();
        if (required_cpu_bytes > available || kHostMemoryReserve > available - required_cpu_bytes) {
            throw std::runtime_error("--n-cpu-moe " + std::to_string(config_.n_cpu_moe) +
                " requires " + std::to_string(required_cpu_bytes) +
                " bytes of persistent compressed CPU expert weights plus a 2147483648-byte runtime reserve; " +
                "MemAvailable is " + std::to_string(available) + " bytes. Refusing CPU MoE placement to avoid swapping.");
        }
    }
    p.ngram_store = std::make_unique<CheckpointStore>(config_.ngram_file.parent_path(),
                                                       std::vector<std::string>{config_.ngram_file.filename().string()});
    p.ngram_meta = load_ngram_metadata(*p.ngram_store);
    const std::size_t raw_cap = static_cast<std::size_t>(p.max_m) * kNgramHeads * kNgramWords * sizeof(std::uint16_t);
    p.ngram_staging = cuda::PinnedHostBuffer(raw_cap);
    const auto model_caps = model_pool_caps(p.max_m, config_.vocab_size);
    if (config_.gpu_memory_limit_mib != 0) {
        constexpr std::size_t mib = 1024ull * 1024ull;
        if (config_.gpu_memory_limit_mib > std::numeric_limits<std::size_t>::max() / mib)
            throw std::invalid_argument("--gpu-memory-limit-mib is too large");
        const std::size_t limit_bytes = config_.gpu_memory_limit_mib * mib;
        std::size_t model_pool_bytes = 0;
        for (const auto bytes : model_caps) {
            if (bytes > std::numeric_limits<std::size_t>::max() - model_pool_bytes)
                throw std::overflow_error("model pool size overflows size_t");
            model_pool_bytes += bytes;
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        cuda::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "check GPU memory before model-pool allocation");
        const std::size_t used_bytes = total_bytes - free_bytes;
        const std::size_t capped_free = used_bytes < limit_bytes ? limit_bytes - used_bytes : 0;
        if (model_pool_bytes > free_bytes || model_pool_bytes > capped_free) {
            throw std::runtime_error("--gpu-memory-limit-mib " + std::to_string(config_.gpu_memory_limit_mib) +
                " cannot fit the persistent model pool: requires " + std::to_string(model_pool_bytes) +
                " bytes, CUDA has " + std::to_string(free_bytes) + " free bytes and " +
                std::to_string(capped_free) + " bytes remain under the configured device-memory limit");
        }
    }
    p.model_pool.emplace(p.device, model_caps);

    auto load_bf16 = [&](const std::string& key, std::initializer_list<std::uint64_t> shape) {
        p.model_store->validate_tensor(key, safetensors::DType::BF16, shape);
        return p.model_store->load_device(key, *p.model_pool);
    };
    p.embedding = load_bf16(text_key("embed_tokens.weight"),
                            {static_cast<std::uint64_t>(config_.vocab_size), kHidden});
    p.model_store->validate_tensor(text_key("hyper_connection_mixer.hc_norm.weight"), safetensors::DType::F16, {kHcDim});
    p.final_norm = p.model_store->load_device(text_key("hyper_connection_mixer.hc_norm.weight"), *p.model_pool);
    p.model_store->validate_tensor(text_key("hyper_connection_mixer.input_mix_weight_down.weight"), safetensors::DType::F16, {kHcLowrank, kHcDim});
    p.model_store->validate_tensor(text_key("hyper_connection_mixer.input_mix_weight_up.weight"), safetensors::DType::F16, {kHcDim, kHcLowrank});
    p.final_down = p.model_store->load_device(text_key("hyper_connection_mixer.input_mix_weight_down.weight"), *p.model_pool);
    p.final_up = p.model_store->load_device(text_key("hyper_connection_mixer.input_mix_weight_up.weight"), *p.model_pool);
    p.ple_key_proj = p.model_store->load_device(layer_key(1, "ple.key_proj.weight"), *p.model_pool);
    p.ple_value_proj = p.model_store->load_device(layer_key(1, "ple.value_proj.weight"), *p.model_pool);
    p.model_store->validate_tensor(layer_key(1, "ple.key_proj.weight"), safetensors::DType::F16, {kHcDim, kHidden});
    p.model_store->validate_tensor(layer_key(1, "ple.value_proj.weight"), safetensors::DType::F16, {kHidden, kHidden});
    p.ple_norm_key = load_bf16(layer_key(1, "ple.norm_key.weight"), {kHcDim});
    p.ple_norm_query = load_bf16(layer_key(1, "ple.norm_query.weight"), {kHcDim});
    p.ple_norm_conv = load_bf16(layer_key(1, "ple.norm_conv.weight"), {kHcDim});
    p.model_store->validate_tensor(layer_key(1, "ple.conv1d.weight"), safetensors::DType::F16, {kHcDim, 1, 4});
    p.ple_conv_weight = p.model_store->load_device(layer_key(1, "ple.conv1d.weight"), *p.model_pool);
    constexpr const char* ngram_base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    const auto bias = p.ngram_store->load_cpu(std::string(ngram_base) + "head_bias");
    p.ple_head_bias = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {kNgramHeads, kNgramRowDim});
    cuda::cuda_check(cudaMemcpy(p.ple_head_bias.data(), bias.data(), bias.size(), cudaMemcpyHostToDevice), "copy PLE head bias");

    p.lm_head = load_exl3_projection(*p.model_store, "lm_head", kHidden, config_.vocab_size, *p.model_pool);
    const auto M = static_cast<std::int64_t>(p.max_m);
    p.token_ids = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::I32, {M});
    p.embed_out = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16, {M, kHidden});
    p.ping = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16, {M, kHcDim});
    p.pong = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16, {M, kHcDim});
    p.ngram_rows = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::I16, {M * kNgramHeads, kNgramWords});
    p.ngram_emb = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {M * kNgramHeads, kNgramRowDim});
    p.ple_proj_in = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {M, kHcDim});
    p.ple_key_f16 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {M, kHcDim});
    p.ple_value_f16 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {M, kHidden});
    p.ple_query_f16 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {M, kHcDim});
    p.ple_norm_key_f32 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F32, {M, kHcDim});
    p.ple_norm_query_f32 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F32, {M, kHcDim});
    p.ple_gated_f32 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F32, {M, kHcDim});
    p.ple_normed_f16 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {M, kHcDim});
    p.ple_state_scratch = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {kHcDim, kPleConvHistory});
    p.final_normed = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16, {M, kHcDim});
    p.final_down_out = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {M, kHcLowrank});
    p.final_down_act = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16, {M, kHcLowrank});
    p.final_up_out = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F16, {M, kHcDim});
    p.collapsed = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16, {M, kHidden});
    p.logits = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16, {M, config_.vocab_size});
    p.greedy_logits = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16,
                                                    {config_.vocab_size});
    p.head_a_had_bf16 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::BF16, {M, kHidden});
    p.head_act_i8 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::I8, {M, kHidden});
    p.head_act_scales_f32 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::F32, {M});
    p.head_accum_i32 = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::I32,
                                                     {M, config_.vocab_size});
    p.head_w8a8_workspace = cuda::DeviceTensor::allocate(*p.model_pool, safetensors::DType::U8,
                                                         {static_cast<std::int64_t>(kW8A8WorkspaceBytes)});
    p.head_w8a8_gemm = std::make_unique<cuda::W8A8Gemm>(p.head_w8a8_workspace.lease());

    MultiLayerConfig pool_cfg = config_.layers;
    pool_cfg.checkpoint_dir = resolve_checkpoint_dir(pool_cfg.checkpoint_dir);
    pool_cfg.checkpoint_store = p.model_store;
    pool_cfg.shared_cpu_moe_workspace = p.cpu_moe_workspace;
    constexpr std::size_t mib = 1024ull * 1024ull;
    constexpr std::size_t ple_state_bytes =
        static_cast<std::size_t>(kHcDim) * kPleConvHistory * sizeof(std::uint16_t);
    if (config_.caller_logits_buffer_bytes > std::numeric_limits<std::size_t>::max() - ple_state_bytes)
        throw std::overflow_error("caller GPU memory reservation overflows size_t");
    pool_cfg.additional_gpu_reserve_bytes = config_.caller_logits_buffer_bytes + ple_state_bytes;
    if (config_.gpu_memory_limit_mib != 0) {
        pool_cfg.gpu_memory_limit_bytes = config_.gpu_memory_limit_mib * mib;
        std::size_t free_bytes = 0, total_bytes = 0;
        cuda::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "check GPU memory limit after model pool allocation");
        const std::size_t used_bytes = total_bytes - free_bytes;
        if (used_bytes >= pool_cfg.gpu_memory_limit_bytes) {
            throw std::runtime_error("--gpu-memory-limit-mib " + std::to_string(config_.gpu_memory_limit_mib) +
                " is below the GPU memory already used after model-pool allocation (" +
                std::to_string(used_bytes / mib) + " MiB)");
        }
    }
    pool_cfg.max_forward_seq_len = p.max_m;
    pool_cfg.max_seq_len = std::max(pool_cfg.max_seq_len, 2);
    pool_cfg.max_batch_size = 1;
    pool_cfg.max_state_slots = 1;
    pool_cfg.tp_rank = 0;
    pool_cfg.tp_size = 1;
    pool_cfg.start_layer = 0;
    pool_cfg.num_layers = 48;
    pool_cfg.cpu_exl3_expert_ids_by_layer.clear();
    pool_cfg.cpu_exl3_experts_by_layer.clear();
    for (int l = 0; l < 48; ++l) {
        pool_cfg.cpu_exl3_expert_ids_by_layer[l] = p.cpu_ids_by_layer[static_cast<std::size_t>(l)];
    }

    int device_count = 0;
    cuda::cuda_check(cudaGetDeviceCount(&device_count), "query CUDA devices for layer residency");
    bool use_second_device = false;
    if (config_.layer_device_count >= 2 && device_count > 1) {
        for (int candidate = 0; candidate < device_count; ++candidate) {
            if (candidate == p.device) continue;
            int can_read_peer = 0, can_write_peer = 0;
            cuda::cuda_check(cudaDeviceCanAccessPeer(&can_read_peer, p.device, candidate),
                             "query forward peer access");
            cuda::cuda_check(cudaDeviceCanAccessPeer(&can_write_peer, candidate, p.device),
                             "query reverse peer access");
            if (can_read_peer != 0 && can_write_peer != 0) {
                p.secondary_device = candidate;
                use_second_device = true;
                break;
            }
        }
        if (use_second_device) {
            for (const auto [owner, peer] : {std::pair{p.device, p.secondary_device},
                                             std::pair{p.secondary_device, p.device}}) {
                cuda::DeviceGuard peer_guard(owner);
                const cudaError_t enabled = cudaDeviceEnablePeerAccess(peer, 0);
                if (enabled == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                } else {
                    cuda::cuda_check(enabled, "enable bidirectional CUDA peer access");
                }
            }
            p.secondary_stream = std::make_unique<cuda::CudaStream>(p.secondary_device);
            p.layer_events[0] = std::make_unique<cuda::CudaEvent>(p.device);
            p.layer_events[1] = std::make_unique<cuda::CudaEvent>(p.secondary_device);
            const std::size_t activation_bytes = static_cast<std::size_t>(p.max_m) * kHcDim * sizeof(std::uint16_t);
            p.activation_pools[1] = std::make_unique<cuda::DeviceBufferPool>(
                p.secondary_device, std::vector<std::size_t>{activation_bytes, activation_bytes});
            p.remote_ping = cuda::DeviceTensor::allocate(*p.activation_pools[1], safetensors::DType::BF16,
                {p.max_m, kHcDim});
            p.remote_pong = cuda::DeviceTensor::allocate(*p.activation_pools[1], safetensors::DType::BF16,
                {p.max_m, kHcDim});
        } else {
            p.secondary_device = -1;
        }
    }
    p.split_layer = 48;
    if (use_second_device) {
        std::size_t free_bytes[2]{}, total_bytes[2]{};
        for (int slot = 0; slot < 2; ++slot) {
            const int dev = slot == 0 ? p.device : p.secondary_device;
            cuda::DeviceGuard device_guard(dev);
            cuda::cuda_check(cudaMemGetInfo(&free_bytes[slot], &total_bytes[slot]),
                             "read per-device free VRAM for placement");
        }
        const auto footprints = estimate_qwen38_flash_next_text_layer_footprints(pool_cfg);
        auto sum_range = [](const std::vector<std::size_t>& values, int begin, int end) {
            std::size_t total = 0;
            for (int i = begin; i < end; ++i) total += values[static_cast<std::size_t>(i)];
            return total;
        };
        auto transient_range = [&](int begin, int end) {
            std::size_t max_count = 0;
            for (int i = begin; i < end; ++i)
                max_count = std::max(max_count, footprints.weight_pool_capacities[static_cast<std::size_t>(i)].size());
            std::vector<std::size_t> maxima(max_count, 0);
            for (int i = begin; i < end; ++i) {
                const auto& caps = footprints.weight_pool_capacities[static_cast<std::size_t>(i)];
                for (std::size_t j = 0; j < caps.size(); ++j) maxima[j] = std::max(maxima[j], caps[j]);
            }
            return sum_range(maxima, 0, static_cast<int>(maxima.size()));
        };
        constexpr std::size_t safety = 1536ull * 1024ull * 1024ull;
        std::size_t best_resident = 0;
        int best_split = 24;
        for (int split = 1; split < 48; ++split) {
            const std::size_t reserve0 = sum_range(footprints.context_bytes, 0, split) +
                transient_range(0, split) + safety;
            const std::size_t reserve1 = sum_range(footprints.context_bytes, split, 48) +
                transient_range(split, 48) + safety;
            const std::size_t budget0 = free_bytes[0] > reserve0 ? free_bytes[0] - reserve0 : 0;
            const std::size_t budget1 = free_bytes[1] > reserve1 ? free_bytes[1] - reserve1 : 0;
            std::size_t fit0 = 0, fit1 = 0;
            for (int i = 0; i < split; ++i) {
                const std::size_t bytes = footprints.weight_bytes[static_cast<std::size_t>(i)];
                if (bytes > budget0 - std::min(budget0, fit0)) break;
                fit0 += bytes;
            }
            for (int i = 47; i >= split; --i) {
                const std::size_t bytes = footprints.weight_bytes[static_cast<std::size_t>(i)];
                if (bytes > budget1 - std::min(budget1, fit1)) break;
                fit1 += bytes;
            }
            if (fit0 + fit1 > best_resident) {
                best_resident = fit0 + fit1;
                best_split = split;
            }
        }
        p.split_layer = best_split;
        p.layer_pools[0] = [&] {
            auto cfg = pool_cfg; cfg.device_id = p.device; cfg.start_layer = 0; cfg.num_layers = p.split_layer;
            return make_qwen38_flash_next_text_layer_pools(cfg);
        }();
        p.layer_pools[1] = [&] {
            auto cfg = pool_cfg; cfg.device_id = p.secondary_device; cfg.start_layer = p.split_layer;
            cfg.num_layers = 48 - p.split_layer;
            return make_qwen38_flash_next_text_layer_pools(cfg);
        }();
        std::cout << "dual_gpu_layer_assignment=gpu" << p.device << ":0-" << p.split_layer - 1
                  << ",gpu" << p.secondary_device << ':' << p.split_layer << "-47 p2p=enabled\n";
    } else {
        p.layer_pools[0] = make_qwen38_flash_next_text_layer_pools(pool_cfg);
        std::cout << "dual_gpu_layer_assignment=single_gpu:" << p.device << ":0-47 p2p=unavailable_or_disabled\n";
    }
    p.layer_devices.resize(48, p.device);
    if (use_second_device) {
        for (int l = p.split_layer; l < 48; ++l) p.layer_devices[static_cast<std::size_t>(l)] = p.secondary_device;
    }
    p.inter_gpu_activation_bytes = use_second_device
        ? 2 * static_cast<std::size_t>(p.max_m) * kHcDim * sizeof(std::uint16_t) : 0;
    p.layer_contexts.reserve(48);
    for (int l = 0; l < 48; ++l) {
        auto layer_cfg = p.one_layer_config(l);
        p.layer_contexts.push_back(std::make_unique<Qwen38FlashNextMultiLayer>(std::move(layer_cfg)));
    }
    if (config_.gpu_memory_limit_mib != 0) {
        constexpr std::size_t mib = 1024ull * 1024ull;
        constexpr std::size_t execution_safety_bytes = 1536ull * mib;
        if (pool_cfg.additional_gpu_reserve_bytes >
            std::numeric_limits<std::size_t>::max() - execution_safety_bytes)
            throw std::overflow_error("GPU execution safety reservation overflows size_t");
        std::size_t free_bytes = 0, total_bytes = 0;
        cuda::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "verify GPU memory limit after layer contexts");
        const std::size_t used_bytes = total_bytes - free_bytes;
        const std::size_t required_reserve = pool_cfg.additional_gpu_reserve_bytes + execution_safety_bytes;
        if (used_bytes > pool_cfg.gpu_memory_limit_bytes ||
            required_reserve > pool_cfg.gpu_memory_limit_bytes -
                std::min(pool_cfg.gpu_memory_limit_bytes, used_bytes)) {
            throw std::runtime_error("--gpu-memory-limit-mib " + std::to_string(config_.gpu_memory_limit_mib) +
                " cannot fit actual model and layer-context CUDA allocations: " +
                std::to_string(used_bytes) + " bytes allocated, plus " +
                std::to_string(required_reserve) + " bytes for caller logits, PLE state and execution safety");
        }
    }
    p.resident_bytes = p.embedding.byte_size() + p.final_norm.byte_size() + p.final_down.byte_size() +
        p.final_up.byte_size() + p.ple_key_proj.byte_size() + p.ple_value_proj.byte_size() +
        p.ple_norm_key.byte_size() + p.ple_norm_query.byte_size() + p.ple_norm_conv.byte_size() +
        p.ple_conv_weight.byte_size() + p.ple_head_bias.byte_size() +
        p.lm_head.w8a8_prepared_i8.byte_size() + p.lm_head.w8a8_scale_f32.byte_size() +
        p.lm_head.suh.byte_size() + p.lm_head.svh.byte_size();
    p.loaded = true;
    write_profile_sample(0, 0, -1, "model_load", std::chrono::steady_clock::now() - load_start);
}

Qwen38FlashNextTextState Qwen38FlashNextTextModel::create_state(int batch_size) const {
    if (!impl_->loaded) throw std::logic_error("text model must be loaded before create_state");
    if (batch_size != 1) throw std::invalid_argument("full text model state requires batch size 1");
    Qwen38FlashNextTextState state;
    state.batch_size = batch_size;
    state.layers.reserve(48);
    for (int l = 0; l < 48; ++l) {
        auto one = impl_->layer_contexts[static_cast<std::size_t>(l)]->create_state(batch_size);
        state.layers.push_back(std::move(one.layers.front()));
    }
    cuda::DeviceBufferPool ple_state_pool(impl_->device,
        {static_cast<std::size_t>(kHcDim) * kPleConvHistory * sizeof(std::uint16_t)});
    state.ple_conv_state = cuda::DeviceTensor::allocate(
        ple_state_pool, safetensors::DType::F16, {kHcDim, kPleConvHistory});
    cuda::cuda_check(cudaMemset(state.ple_conv_state.data(), 0, state.ple_conv_state.byte_size()), "zero PLE convolution state");
    state.ple_token_history = {config_.eos_token_id, config_.eos_token_id};
    return state;
}

void Qwen38FlashNextTextModel::forward(std::span<const std::int32_t> token_ids,
                                       int batch_size,
                                       int seq_len,
                                       Qwen38FlashNextTextState& state,
                                       void* logits_bf16,
                                       cudaStream_t stream,
                                       void* const* layer_outputs_dev,
                                       Qwen38FlashNextTextCaptures* captures) {
    forward_impl(token_ids, batch_size, seq_len, state, logits_bf16, stream,
                 layer_outputs_dev, captures, false, nullptr);
}

int Qwen38FlashNextTextModel::forward_greedy(std::span<const std::int32_t> token_ids,
                                             int batch_size,
                                             int seq_len,
                                             Qwen38FlashNextTextState& state,
                                             cudaStream_t stream) {
    int token = 0;
    forward_impl(token_ids, batch_size, seq_len, state, nullptr, stream,
                 nullptr, nullptr, true, &token);
    return token;
}

void Qwen38FlashNextTextModel::forward_impl(std::span<const std::int32_t> token_ids,
                                            int batch_size,
                                            int seq_len,
                                            Qwen38FlashNextTextState& state,
                                            void* logits_bf16,
                                            cudaStream_t stream,
                                            void* const* layer_outputs_dev,
                                            Qwen38FlashNextTextCaptures* captures,
                                            bool last_token_only,
                                            int* greedy_token) {
    auto& p = *impl_;
    if (!p.loaded) throw std::logic_error("text model forward called before load()");
    if (batch_size != 1 || state.batch_size != 1 || state.layers.size() != 48 ||
        token_ids.size() != static_cast<std::size_t>(seq_len) || seq_len <= 0 || seq_len > p.max_m) {
        throw std::invalid_argument("full text forward currently requires B=1 and a valid token chunk");
    }
    if ((last_token_only && greedy_token == nullptr) || (!last_token_only && logits_bf16 == nullptr))
        throw std::invalid_argument("text forward output pointer is null");
    for (const auto id : token_ids) if (id < 0 || id >= config_.vocab_size) throw std::out_of_range("token ID outside vocabulary");
    const auto start = std::chrono::steady_clock::now();
    const std::uint64_t profile_call = ++p.profile_call;
    p.inter_gpu_activation_bytes = 0;
    const auto input_start = std::chrono::steady_clock::now();
    cuda::DeviceGuard guard(p.device);
    cuda::cuda_check(cudaMemcpyAsync(p.token_ids.data(), token_ids.data(),
                                     token_ids.size_bytes(), cudaMemcpyHostToDevice, stream), "copy input token IDs");
    embedding_lookup_bf16_kernel<<<(seq_len * kHidden + 255) / 256, 256, 0, stream>>>(
        p.embedding.data_as<const __nv_bfloat16>(), p.token_ids.data_as<const std::int32_t>(),
        p.embed_out.data_as<__nv_bfloat16>(), seq_len, kHidden);
    if (captures && captures->token_embeddings_bf16) {
        cuda::cuda_check(cudaMemcpyAsync(captures->token_embeddings_bf16, p.embed_out.data(),
            static_cast<std::size_t>(seq_len) * kHidden * sizeof(std::uint16_t),
            cudaMemcpyDeviceToDevice, stream), "capture token embeddings");
    }
    cuda::repeat_streams_bf16(p.embed_out.data(), p.ping.data(), seq_len, kHcCount, kHidden, stream);
    if (captures && captures->expanded_streams_bf16) {
        cuda::cuda_check(cudaMemcpyAsync(captures->expanded_streams_bf16, p.ping.data(),
            static_cast<std::size_t>(seq_len) * kHcDim * sizeof(std::uint16_t),
            cudaMemcpyDeviceToDevice, stream), "capture expanded token streams");
    }
    void* current = p.ping.data();
    int current_device = p.device;
    int current_slot = 0;
    auto layer_stream = [&](int device_id) {
        return device_id == p.device ? stream : p.secondary_stream->get();
    };
    auto io_buffer = [&](int device_id, int slot) -> void* {
        if (device_id == p.device) return slot == 0 ? p.ping.data() : p.pong.data();
        return slot == 0 ? p.remote_ping.data() : p.remote_pong.data();
    };
    write_profile_sample(profile_call, seq_len, -1, "input_embedding", std::chrono::steady_clock::now() - input_start);

    for (int l = 0; l < 48; ++l) {
        const int target_device = p.layer_devices[static_cast<std::size_t>(l)];
        const cudaStream_t target_stream = layer_stream(target_device);
        std::size_t free_before = 0, total = 0;
        {
            cuda::DeviceGuard layer_guard(target_device);
            cuda::cuda_check(cudaMemGetInfo(&free_before, &total), "read pre-layer VRAM");
        }
        if (l == 1) {
            // PLE updates its input streams in place. When callers requested per-layer
            // boundaries, preserve Layer 0's output buffer and run PLE on the reusable
            // model scratch buffer instead; otherwise the later boundary read would
            // include PLE and would not represent the Layer 0 output.
            if (layer_outputs_dev && layer_outputs_dev[0] && current_slot != 0) {
                cuda::cuda_check(cudaMemcpyAsync(p.ping.data(), current,
                    static_cast<std::size_t>(seq_len) * kHcDim * sizeof(std::uint16_t),
                    cudaMemcpyDeviceToDevice, stream), "preserve Layer 0 boundary before PLE");
                current = p.ping.data();
                current_slot = 0;
            }
            if (captures && captures->ple_input_bf16) {
                cuda::cuda_check(cudaMemcpyAsync(captures->ple_input_bf16, current,
                    static_cast<std::size_t>(seq_len) * kHcDim * sizeof(std::uint16_t),
                    cudaMemcpyDeviceToDevice, stream), "capture PLE input");
            }
            const auto ple_start = std::chrono::steady_clock::now();
            p.apply_ple(current, seq_len, state, stream);
            write_profile_sample(profile_call, seq_len, l, "ple_host_enqueue_and_sync", std::chrono::steady_clock::now() - ple_start);
            if (captures && captures->ple_output_bf16) {
                cuda::cuda_check(cudaMemcpyAsync(captures->ple_output_bf16, current,
                    static_cast<std::size_t>(seq_len) * kHcDim * sizeof(std::uint16_t),
                    cudaMemcpyDeviceToDevice, stream), "capture PLE output");
            }
        }
        if (target_device != current_device) {
            const int source_slot = current_device == p.device ? 0 : 1;
            p.layer_events[static_cast<std::size_t>(source_slot)]->record(layer_stream(current_device));
            p.layer_events[static_cast<std::size_t>(source_slot)]->wait_on(target_stream);
            cuda::DeviceGuard destination_guard(target_device);
            void* destination = io_buffer(target_device, 0);
            const std::size_t bytes = static_cast<std::size_t>(seq_len) * kHcDim * sizeof(std::uint16_t);
            cuda::cuda_check(cudaMemcpyPeerAsync(destination, target_device, current, current_device,
                                                 bytes, target_stream),
                             "transfer layer-boundary activation over peer link");
            p.inter_gpu_activation_bytes += bytes;
            current = destination;
            current_device = target_device;
            current_slot = 0;
        }
        auto& layer = *p.layer_contexts[static_cast<std::size_t>(l)];
        write_profile_sample(profile_call, seq_len, l, "layer_context_reuse", std::chrono::steady_clock::duration::zero());
        MultiLayerState one_state;
        one_state.start_layer = l;
        one_state.batch_size = 1;
        one_state.layers.push_back(std::move(state.layers[static_cast<std::size_t>(l)]));
        const auto layer_load_start = std::chrono::steady_clock::now();
        void* out = nullptr;
        try {
            profile::set_context(profile_call, l);
            layer.load();
            profile::flush_safetensors_profile();
            profile::clear_context();
            write_profile_sample(profile_call, seq_len, l, "layer_weight_load_and_reconstruction", std::chrono::steady_clock::now() - layer_load_start);
            std::size_t free_loaded = 0;
            {
                cuda::DeviceGuard layer_guard(target_device);
                cuda::cuda_check(cudaMemGetInfo(&free_loaded, &total), "read active-layer VRAM");
            }
            p.active_layer_peak_bytes = std::max(p.active_layer_peak_bytes, free_before - free_loaded);
            out = io_buffer(target_device, current_slot == 0 ? 1 : 0);
            if (l == 0 && captures && captures->layer0_input_bf16) {
                cuda::cuda_check(cudaMemcpyAsync(captures->layer0_input_bf16, current,
                    static_cast<std::size_t>(seq_len) * kHcDim * sizeof(std::uint16_t),
                    cudaMemcpyDeviceToDevice, stream), "capture Layer 0 input");
            }
            const auto compute_start = std::chrono::steady_clock::now();
            profile::set_context(profile_call, l);
            layer.forward(current, out, 1, seq_len, one_state, nullptr, nullptr, target_stream, nullptr,
                          (l == 0 && captures) ? &captures->layer0 : nullptr);
            {
                cuda::DeviceGuard layer_guard(target_device);
                cuda::cuda_check(cudaStreamSynchronize(target_stream), "complete streamed transformer layer");
            }
            profile::clear_context();
            write_profile_sample(profile_call, seq_len, l, "layer_forward_and_stream_sync", std::chrono::steady_clock::now() - compute_start);
        } catch (...) {
            profile::clear_context();
            // Keep the caller's device-buffer handles intact on load/forward failure.
            // A failed in-flight forward may have partially mutated their contents.
            state.layers[static_cast<std::size_t>(l)] = std::move(one_state.layers.front());
            throw;
        }
        state.layers[static_cast<std::size_t>(l)] = std::move(one_state.layers.front());
        if (l < config_.n_cpu_moe) p.cpu_layer_loaded[static_cast<std::size_t>(l)] = true;
        const int pool_slot = target_device == p.device ? 0 : 1;
        const bool resident = l == 0 && p.layer_pools[0].layer0_resident;
        const bool dedicated_resident = p.layer_pools[static_cast<std::size_t>(pool_slot)]
            .resident_layer_pools.at(static_cast<std::size_t>(l)) != nullptr;
        if (!resident && !dedicated_resident) layer.release_execution_buffers();
        if (layer_outputs_dev && layer_outputs_dev[l]) {
            const std::size_t bytes = static_cast<std::size_t>(seq_len) * kHcDim * sizeof(std::uint16_t);
            if (target_device == p.device) {
                cuda::cuda_check(cudaMemcpyAsync(layer_outputs_dev[l], out, bytes, cudaMemcpyDeviceToDevice, stream),
                                 "capture transformer layer output");
            } else {
                cuda::DeviceGuard source_guard(target_device);
                cuda::cuda_check(cudaMemcpyPeer(static_cast<void*>(layer_outputs_dev[l]), p.device,
                                                out, target_device, bytes),
                                 "copy captured layer output to model device");
            }
        }
        current = out;
        current_device = target_device;
        current_slot = current_slot == 0 ? 1 : 0;
    }

    if (current_device != p.device) {
        const int source_slot = 1;
        p.layer_events[static_cast<std::size_t>(source_slot)]->record(layer_stream(current_device));
        p.layer_events[static_cast<std::size_t>(source_slot)]->wait_on(stream);
        void* destination = p.pong.data();
        const std::size_t bytes = static_cast<std::size_t>(seq_len) * kHcDim * sizeof(std::uint16_t);
        cuda::cuda_check(cudaMemcpyPeerAsync(destination, p.device, current, current_device, bytes, stream),
                         "return final layer activation to model device");
        p.inter_gpu_activation_bytes += bytes;
        current = destination;
        current_device = p.device;
    }

    const auto readout_start = std::chrono::steady_clock::now();
    const int readout_m = last_token_only ? 1 : seq_len;
    const std::size_t readout_input_offset = last_token_only
        ? static_cast<std::size_t>(seq_len - 1) * kHcDim : 0;
    const auto* readout_streams = static_cast<const __nv_bfloat16*>(current) + readout_input_offset;
    cuda::grouped_rms_norm_zero_centered_f16w_bf16(
        readout_streams, p.final_norm.data(), p.final_normed.data(), readout_m, kHcDim, kHidden, 1e-6f, stream);
    cuda::bf16_to_f16(p.final_normed.data(), p.ple_proj_in.data(), static_cast<std::size_t>(readout_m) * kHcDim, stream);
    p.shared_gemm->linear_f16(p.ple_proj_in.data(), p.final_down.data(), p.final_down_out.data(),
                               readout_m, kHcLowrank, kHcDim, stream);
    cuda::f16_to_bf16(p.final_down_out.data(), p.final_down_act.data(), static_cast<std::size_t>(readout_m) * kHcLowrank, stream);
    cuda::scale_silu_bf16(p.final_down_act.data(), p.final_down_act.data(), readout_m * kHcLowrank,
                          1.0f / static_cast<float>(kHcCount), stream);
    cuda::bf16_to_f16(p.final_down_act.data(), p.ple_value_f16.data(), static_cast<std::size_t>(readout_m) * kHcLowrank, stream);
    p.shared_gemm->linear_f16(p.ple_value_f16.data(), p.final_up.data(), p.final_up_out.data(),
                              readout_m, kHcDim, kHcLowrank, stream);
    cuda::f16_to_bf16(p.final_up_out.data(), p.ple_normed_f16.data(), static_cast<std::size_t>(readout_m) * kHcDim, stream);
    cuda::hc_mix_streams_bf16(p.ple_normed_f16.data(), p.final_normed.data(), p.collapsed.data(),
                              readout_m, kHcCount, kHidden, stream);
    cuda::exl3_w8a8_input_transform_bf16(
        p.collapsed.data(), p.lm_head.suh.data(), p.head_a_had_bf16.data(),
        readout_m, kHidden, stream);
    p.collapsed.lease().record_use(stream);
    p.lm_head.suh.lease().record_use(stream);
    p.head_a_had_bf16.lease().record_use(stream);
    cuda::w8a8_linear_prepared(
        *p.head_w8a8_gemm,
        p.head_a_had_bf16.lease(),
        p.head_act_i8.lease(),
        p.head_act_scales_f32.lease(),
        p.lm_head.w8a8_prepared_i8.lease(),
        p.lm_head.w8a8_scale_f32.lease(),
        p.head_accum_i32.lease(),
        p.logits.lease(),
        readout_m,
        config_.vocab_size,
        kHidden,
        stream);
    void* final_logits = last_token_only ? p.greedy_logits.data() : logits_bf16;
    cuda::exl3_w8a8_output_transform_bf16(
        p.logits.data(), p.lm_head.svh.data(), final_logits,
        readout_m, config_.vocab_size, stream);
    p.logits.lease().record_use(stream);
    p.lm_head.svh.lease().record_use(stream);
    if (last_token_only) p.greedy_logits.lease().record_use(stream);
    if (last_token_only) {
        bf16_greedy_argmax_kernel<<<1, 1024, 0, stream>>>(
            p.greedy_logits.data_as<const __nv_bfloat16>(), config_.vocab_size,
            p.token_ids.data_as<int>());
        cuda::cuda_check(cudaGetLastError(), "bf16_greedy_argmax_kernel");
        cuda::cuda_check(cudaMemcpyAsync(greedy_token, p.token_ids.data(), sizeof(int),
                                         cudaMemcpyDeviceToHost, stream), "copy greedy token ID");
    }
    cuda::cuda_check(cudaStreamSynchronize(stream), "complete full text-model forward");
    write_profile_sample(profile_call, seq_len, -1, "final_readout_and_logits", std::chrono::steady_clock::now() - readout_start);
    write_profile_sample(profile_call, seq_len, -1, "forward_total", std::chrono::steady_clock::now() - start);
    p.last_latency = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start);
}

Qwen38FlashNextTextModelConfig Qwen38FlashNextTextModel::config() const { return config_; }

Qwen38FlashNextTextMemoryReport Qwen38FlashNextTextModel::memory_report(
    const Qwen38FlashNextTextState* state) const {
    Qwen38FlashNextTextMemoryReport report{};
    report.model_resident_bytes = impl_->resident_bytes;
    if (impl_->cpu_moe_workspace) {
        report.cpu_moe_workspace_bytes = impl_->cpu_moe_workspace->cpu.transient_bytes();
        report.cpu_moe_pinned_workspace_bytes = impl_->cpu_moe_workspace->pinned_bytes();
    }
    report.layer_weight_pool_bytes = 0;
    for (int slot = 0; slot < 2; ++slot) {
        const int dev = slot == 0 ? impl_->device : impl_->secondary_device;
        if (dev < 0) continue;
        report.gpu_device_ids[static_cast<std::size_t>(slot)] = dev;
        report.gpu_layer_weight_pool_bytes[static_cast<std::size_t>(slot)] =
            impl_->layer_pools[static_cast<std::size_t>(slot)].weight_pool
                ? impl_->layer_pools[static_cast<std::size_t>(slot)].weight_pool->reserved_bytes() : 0;
        report.gpu_resident_weight_bytes[static_cast<std::size_t>(slot)] =
            impl_->layer_pools[static_cast<std::size_t>(slot)].resident_weight_bytes;
        report.resident_layer_weight_bytes += report.gpu_resident_weight_bytes[static_cast<std::size_t>(slot)];
        for (const auto& pool : impl_->layer_pools[static_cast<std::size_t>(slot)].resident_layer_pools) {
            if (pool) {
                ++report.gpu_resident_layer_counts[static_cast<std::size_t>(slot)];
                report.gpu_layer_weight_pool_bytes[static_cast<std::size_t>(slot)] += pool->reserved_bytes();
            }
        }
        if (slot == 0 && impl_->layer_pools[0].layer0_resident)
            ++report.gpu_resident_layer_counts[0];
        report.layer_weight_pool_bytes += report.gpu_layer_weight_pool_bytes[static_cast<std::size_t>(slot)];
        for (const int layer_dev : impl_->layer_devices) {
            if (layer_dev == dev) ++report.gpu_layer_counts[static_cast<std::size_t>(slot)];
        }
        cuda::DeviceGuard guard(dev);
        std::size_t free = 0, total = 0;
        cuda::cuda_check(cudaMemGetInfo(&free, &total), "read per-device text-model VRAM use");
        report.gpu_used_bytes[static_cast<std::size_t>(slot)] = total - free;
        report.gpu_total_bytes[static_cast<std::size_t>(slot)] = total;
        report.cuda_used_bytes += total - free;
        report.cuda_total_bytes += total;
    }
    report.persistent_layer_contexts = impl_->layer_contexts.size();
    report.gpu_resident_layers = report.gpu_resident_layer_counts[0] + report.gpu_resident_layer_counts[1];
    report.active_layer_bytes = impl_->active_layer_peak_bytes;
    report.host_rss_bytes = read_rss_bytes();
    report.host_peak_rss_bytes = read_peak_rss_bytes();
    report.n_cpu_moe = config_.n_cpu_moe;
    for (int l = 0; l < config_.n_cpu_moe; ++l) {
        if (impl_->cpu_layer_loaded[static_cast<std::size_t>(l)])
            report.cpu_moe_expert_bytes += impl_->cpu_layer_payload_bytes[static_cast<std::size_t>(l)];
    }
    report.inter_gpu_activation_bytes = impl_->inter_gpu_activation_bytes;
    report.layer_device_ids = impl_->layer_devices;
    if (state) {
        report.ple_state_bytes = state->ple_conv_state.byte_size();
        std::set<const QsaRopeTables*> shared_rope;
        for (const auto& layer : state->layers) {
            if (layer.kind == LayerKind::Gdn) {
                report.recurrent_state_bytes += layer.gdn.conv_state.byte_size() +
                                                layer.gdn.recurrent_state.byte_size();
            } else {
                report.qsa_state_bytes += layer.qsa.k_cache.byte_size() + layer.qsa.v_cache.byte_size() +
                    layer.qsa.k8_cache.byte_size() + layer.qsa.k8_scales.byte_size() +
                    layer.qsa.v8_cache.byte_size() + layer.qsa.v8_scales.byte_size() +
                    layer.qsa.k_bf16_prefix.byte_size() + layer.qsa.v_bf16_prefix.byte_size() +
                    layer.qsa.indexer_k_cache.byte_size() + layer.qsa.block_keys.byte_size() +
                    layer.qsa.valid_mask.byte_size() + layer.qsa.d_past_len.byte_size();
                // One table serves every QSA layer of a state set, so counting it per layer would
                // bill the same bytes ten times.
                if (layer.qsa.rope && shared_rope.insert(layer.qsa.rope.get()).second) {
                    report.qsa_state_bytes +=
                        layer.qsa.pos_cos().byte_size() + layer.qsa.pos_sin().byte_size();
                }
            }
        }
    }
    return report;
}

std::chrono::microseconds Qwen38FlashNextTextModel::last_prefill_latency() const noexcept { return impl_->last_latency; }
std::size_t Qwen38FlashNextTextModel::last_active_layer_peak_bytes() const noexcept { return impl_->active_layer_peak_bytes; }

}  // namespace homeengine::runtime

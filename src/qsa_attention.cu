#include "homeengine/qsa_attention.hpp"
#include "homeengine/qsa_k8v8.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <mma.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace homeengine::runtime {
namespace {

#ifndef HOMEENGINE_ENABLE_QSA_BF16_TC
#define HOMEENGINE_ENABLE_QSA_BF16_TC 1
#endif

constexpr int kMaxQsaSelected = 2051;
constexpr int kQsaTcTileKeys = 16;
constexpr int kQsaTcTargetCtas = 512;
#if HOMEENGINE_ENABLE_QSA_BF16_TC
constexpr int kQsaTcHeadsPerKv = 8;
constexpr int kQsaTcMmaRows = 16;
constexpr std::size_t kQsaTcSharedBytes =
    (kQsaTcTileKeys * 256 + kQsaTcTileKeys * 256 + 16 * kQsaTcTileKeys) *
        sizeof(__nv_bfloat16) +
    (4 * 16 * 16 + kQsaTcHeadsPerKv * kQsaTcTileKeys + 6 * kQsaTcHeadsPerKv) *
        sizeof(float);
#endif

#if defined(HOMEENGINE_QSA_PHASE0_CAPTURE)
thread_local int g_qsa_phase0_pass = -1;
std::atomic<std::uint64_t> g_qsa_phase0_call{0};

int env_int(const char* name, int fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') {
        return fallback;
    }
    std::size_t consumed = 0;
    const int value = std::stoi(raw, &consumed);
    if (raw[consumed] != '\0') {
        throw std::invalid_argument(std::string("invalid integer in ") + name);
    }
    return value;
}

std::string json_string(const std::string& value) {
    std::ostringstream escaped;
    escaped << '"';
    for (const unsigned char ch : value) {
        switch (ch) {
        case '"': escaped << "\\\""; break;
        case '\\': escaped << "\\\\"; break;
        case '\b': escaped << "\\b"; break;
        case '\f': escaped << "\\f"; break;
        case '\n': escaped << "\\n"; break;
        case '\r': escaped << "\\r"; break;
        case '\t': escaped << "\\t"; break;
        default:
            if (ch < 0x20) {
                escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(ch) << std::dec;
            } else {
                escaped << static_cast<char>(ch);
            }
        }
    }
    escaped << '"';
    return escaped.str();
}

template <typename T>
std::vector<T> copy_device_values(const T* device_ptr, std::size_t count, const char* label) {
    std::vector<T> values(count);
    if (count != 0) {
        cuda::cuda_check(cudaMemcpy(values.data(), device_ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                         label);
    }
    return values;
}

template <typename T>
void write_capture_array(std::ofstream& payload,
                         std::ofstream& metadata,
                         const char* name,
                         const char* dtype,
                         const std::vector<std::size_t>& shape,
                         const std::vector<T>& values,
                         std::uint64_t& offset,
                         bool final) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto bytes = static_cast<std::uint64_t>(values.size() * sizeof(T));
    if (bytes != 0) {
        payload.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(bytes));
    }
    metadata << "    " << json_string(name) << ": {\"offset\": " << offset << ", \"dtype\": "
             << json_string(dtype) << ", \"shape\": [";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) metadata << ", ";
        metadata << shape[i];
    }
    metadata << "]}" << (final ? "\n" : ",\n");
    offset += bytes;
}

void capture_qsa_phase0(const void* q_bf16,
                        const void* gate_bf16,
                        const void* k_cache_bf16,
                        const void* v_cache_bf16,
                        const std::int32_t* selected_indices_i32,
                        const std::int32_t* selected_counts_i32,
                        const void* attn_out_bf16,
                        int batch_size,
                        int seq_len,
                        int max_seq_len,
                        int max_selected,
                        int num_q_heads,
                        int num_kv_heads,
                        int head_dim,
                        int past_len,
                        int layer_idx,
                        cudaStream_t stream) {
    const char* directory_env = std::getenv("QSA_PHASE0_CAPTURE_DIR");
    if (directory_env == nullptr || *directory_env == '\0') {
        return;
    }
    const int context_tokens = past_len + seq_len;
    const int min_cache_len = env_int("QSA_PHASE0_MIN_CACHE_LEN", 0);
    const int decode_every = env_int("QSA_PHASE0_DECODE_EVERY", 1);
    const char* mode_filter = std::getenv("QSA_PHASE0_CAPTURE_MODE");
    if (min_cache_len < 0 || decode_every < 1) {
        throw std::invalid_argument("QSA phase-0 capture filters must be nonnegative and decode interval positive");
    }
    if (mode_filter != nullptr && std::string(mode_filter) != "all" &&
        std::string(mode_filter) != "prefill" && std::string(mode_filter) != "decode") {
        throw std::invalid_argument("QSA_PHASE0_CAPTURE_MODE must be all, prefill, or decode");
    }
    if (mode_filter != nullptr && std::string(mode_filter) != "all" &&
        ((seq_len == 1) != (std::string(mode_filter) == "decode"))) {
        return;
    }
    if (context_tokens < min_cache_len || (seq_len == 1 && past_len % decode_every != 0)) {
        return;
    }

    cuda::cuda_check(cudaStreamSynchronize(stream), "QSA phase-0 capture stream sync");
    int device = -1;
    cuda::cuda_check(cudaGetDevice(&device), "QSA phase-0 capture device query");
    const auto call = g_qsa_phase0_call.fetch_add(1, std::memory_order_relaxed);
    const std::size_t rows = static_cast<std::size_t>(batch_size) * seq_len;
    const std::size_t q_width = static_cast<std::size_t>(num_q_heads) * head_dim;
    const std::size_t cache_width = static_cast<std::size_t>(num_kv_heads) * head_dim;
    auto q = copy_device_values(static_cast<const std::uint16_t*>(q_bf16), rows * q_width,
                                "QSA phase-0 copy Q");
    auto gate = copy_device_values(static_cast<const std::uint16_t*>(gate_bf16), rows * q_width,
                                   "QSA phase-0 copy gate");
    auto output = copy_device_values(static_cast<const std::uint16_t*>(attn_out_bf16), rows * q_width,
                                     "QSA phase-0 copy output");
    auto selected = copy_device_values(selected_indices_i32, rows * static_cast<std::size_t>(max_selected),
                                       "QSA phase-0 copy selected indices");
    auto counts = copy_device_values(selected_counts_i32, rows, "QSA phase-0 copy selected counts");

    std::vector<std::int32_t> cache_positions;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto count = counts[row];
        if (count < 0 || count > max_selected) {
            throw std::runtime_error("QSA phase-0 capture saw selected_count outside configured bounds");
        }
        for (int i = 0; i < count; ++i) {
            const auto position = selected[row * static_cast<std::size_t>(max_selected) + i];
            if (position < 0 || position >= context_tokens) {
                throw std::runtime_error("QSA phase-0 capture saw selected index outside the current cache");
            }
            cache_positions.push_back(position);
        }
    }
    std::sort(cache_positions.begin(), cache_positions.end());
    cache_positions.erase(std::unique(cache_positions.begin(), cache_positions.end()), cache_positions.end());

    std::vector<std::uint16_t> k_cache(rows == 0 ? 0 :
        static_cast<std::size_t>(batch_size) * cache_positions.size() * cache_width);
    std::vector<std::uint16_t> v_cache(k_cache.size());
    const auto full_cache_count = static_cast<std::size_t>(context_tokens) * cache_width;
    for (int batch = 0; batch < batch_size; ++batch) {
        const auto* batch_k = static_cast<const std::uint16_t*>(k_cache_bf16) +
            static_cast<std::size_t>(batch) * max_seq_len * cache_width;
        const auto* batch_v = static_cast<const std::uint16_t*>(v_cache_bf16) +
            static_cast<std::size_t>(batch) * max_seq_len * cache_width;
        auto full_k = copy_device_values(batch_k, full_cache_count, "QSA phase-0 copy K cache");
        auto full_v = copy_device_values(batch_v, full_cache_count, "QSA phase-0 copy V cache");
        for (std::size_t slot = 0; slot < cache_positions.size(); ++slot) {
            const auto source = static_cast<std::size_t>(cache_positions[slot]) * cache_width;
            const auto target = (static_cast<std::size_t>(batch) * cache_positions.size() + slot) * cache_width;
            std::copy_n(full_k.begin() + static_cast<std::ptrdiff_t>(source), cache_width,
                        k_cache.begin() + static_cast<std::ptrdiff_t>(target));
            std::copy_n(full_v.begin() + static_cast<std::ptrdiff_t>(source), cache_width,
                        v_cache.begin() + static_cast<std::ptrdiff_t>(target));
        }
    }

    const std::filesystem::path directory(directory_env);
    std::filesystem::create_directories(directory);
    const char* scenario_env = std::getenv("QSA_PHASE0_SCENARIO");
    const char* run_env = std::getenv("QSA_PHASE0_RUN_ID");
    const std::string scenario = scenario_env != nullptr ? scenario_env : (run_env != nullptr ? run_env : "unspecified");
    const std::string run_id = run_env != nullptr ? run_env : "unspecified";
    const char* mode = seq_len == 1 ? "decode" : "prefill";
    std::ostringstream stem;
    stem << "device" << device << "_call" << call << "_layer" << layer_idx
         << "_pass" << g_qsa_phase0_pass << "_" << mode << "_ctx" << context_tokens;
    std::ofstream payload(directory / (stem.str() + ".bin"), std::ios::binary);
    std::ofstream metadata(directory / (stem.str() + ".json"));
    if (!payload || !metadata) {
        throw std::runtime_error("cannot create QSA phase-0 capture files under " + directory.string());
    }
    metadata << "{\n  \"format\": \"homeengine-qsa-phase0-v1\",\n"
             << "  \"device\": " << device << ",\n  \"call\": " << call
             << ",\n  \"layer\": " << layer_idx << ",\n  \"pass\": " << g_qsa_phase0_pass
             << ",\n  \"mode\": " << json_string(mode)
             << ",\n  \"scenario\": " << json_string(scenario)
             << ",\n  \"run_id\": " << json_string(run_id)
             << ",\n  \"context_tokens\": " << context_tokens
             << ",\n  \"batch_size\": " << batch_size << ",\n  \"seq_len\": " << seq_len
             << ",\n  \"cache_len\": " << context_tokens
             << ",\n  \"cache_positions\": [";
    for (std::size_t i = 0; i < cache_positions.size(); ++i) {
        if (i != 0) metadata << ", ";
        metadata << cache_positions[i];
    }
    metadata << "],\n  \"max_selected\": " << max_selected
             << ",\n  \"num_q_heads\": " << num_q_heads
             << ",\n  \"num_kv_heads\": " << num_kv_heads
             << ",\n  \"head_dim\": " << head_dim << ",\n  \"arrays\": {\n";
    std::uint64_t offset = 0;
    write_capture_array(payload, metadata, "q", "bf16", {rows, static_cast<std::size_t>(num_q_heads),
                        static_cast<std::size_t>(head_dim)}, q, offset, false);
    write_capture_array(payload, metadata, "gate", "bf16", {rows, static_cast<std::size_t>(num_q_heads),
                        static_cast<std::size_t>(head_dim)}, gate, offset, false);
    write_capture_array(payload, metadata, "selected_indices", "i32", {rows, static_cast<std::size_t>(max_selected)},
                        selected, offset, false);
    write_capture_array(payload, metadata, "selected_counts", "i32", {rows}, counts, offset, false);
    write_capture_array(payload, metadata, "k_cache", "bf16", {static_cast<std::size_t>(batch_size),
                        cache_positions.size(), static_cast<std::size_t>(num_kv_heads),
                        static_cast<std::size_t>(head_dim)}, k_cache, offset, false);
    write_capture_array(payload, metadata, "v_cache", "bf16", {static_cast<std::size_t>(batch_size),
                        cache_positions.size(), static_cast<std::size_t>(num_kv_heads),
                        static_cast<std::size_t>(head_dim)}, v_cache, offset, false);
    write_capture_array(payload, metadata, "output", "bf16", {rows, static_cast<std::size_t>(num_q_heads),
                        static_cast<std::size_t>(head_dim)}, output, offset, true);
    metadata << "  }\n}\n";
    if (!payload || !metadata) {
        throw std::runtime_error("failed while writing QSA phase-0 capture files");
    }
    std::fprintf(stderr, "QSA phase-0 capture: %s (%zu selected cache slots)\n",
                 (directory / (stem.str() + ".json")).c_str(), cache_positions.size());
}
#endif

template <int kBlockThreads>
__device__ __forceinline__ float block_sum(float val, float* sh_reduce) {
    constexpr int kNumWarps = kBlockThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) {
        sh_reduce[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kNumWarps) ? sh_reduce[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            wv += __shfl_xor_sync(0xffffffffu, wv, offset);
        }
        if (lane == 0) {
            sh_reduce[0] = wv;
        }
    }
    __syncthreads();
    const float total = sh_reduce[0];
    __syncthreads();
    return total;
}

template <int kBlockThreads>
__device__ __forceinline__ float block_max(float val, float* sh_reduce) {
    constexpr int kNumWarps = kBlockThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    if (lane == 0) {
        sh_reduce[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kNumWarps) ? sh_reduce[lane] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, offset));
        }
        if (lane == 0) {
            sh_reduce[0] = wv;
        }
    }
    __syncthreads();
    const float total = sh_reduce[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float yarn_find_correction_dim(
    float num_rotations, int dim, double base, int max_position_embeddings) {
    return static_cast<float>(
        (static_cast<double>(dim) *
         log(static_cast<double>(max_position_embeddings) /
             (static_cast<double>(num_rotations) * 2.0 * 3.14159265358979323846))) /
        (2.0 * log(base)));
}

__global__ __launch_bounds__(64)
void compute_mrope_cos_sin_kernel(const std::int64_t* __restrict__ position_ids_3bt,
                                  __nv_bfloat16* __restrict__ pos_cos,
                                  __nv_bfloat16* __restrict__ pos_sin,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int rotary_dim,
                                  RopeScalingParams rope_params,
                                  const int* __restrict__ d_past_len = nullptr,
                                  int rewind_positions = 0) {
    const int j = static_cast<int>(threadIdx.x);
    const int half_rotary = rotary_dim / 2;
    // A block pooler rounds a block down to its first position, so it reads up to
    // `rewind_positions` entries behind the cursor of the step that completes the block. Those
    // entries are a pure function of the position, so writing them again costs a few dozen bytes
    // and is what makes a row whose history came from another state copy itself correct.
    const int t = static_cast<int>(blockIdx.x) - rewind_positions;
    const int b = static_cast<int>(blockIdx.y);
    if (j >= half_rotary || t >= seq_len || b >= batch_size) return;
    const int eff_past = (d_past_len != nullptr) ? d_past_len[b] : past_len;
    if (eff_past + t < 0) return;

    const float pos_freq = powf(static_cast<float>(rope_params.rope_theta),
                                static_cast<float>(2 * j) / static_cast<float>(rotary_dim));
    float inv_freq = 1.0f / pos_freq;
    float attn_scale = 1.0f;

    if (rope_params.rope_type == RopeType::Yarn) {
        const float factor = rope_params.factor;
        const float inv_freq_extrap = inv_freq;
        const float inv_freq_interp = 1.0f / (factor * pos_freq);

        float low = yarn_find_correction_dim(
            rope_params.beta_fast, rotary_dim, rope_params.rope_theta,
            rope_params.original_max_position_embeddings);
        float high = yarn_find_correction_dim(
            rope_params.beta_slow, rotary_dim, rope_params.rope_theta,
            rope_params.original_max_position_embeddings);
        if (rope_params.truncate) {
            low = floorf(low);
            high = ceilf(high);
        }
        low = fmaxf(low, 0.0f);
        high = fminf(high, static_cast<float>(rotary_dim - 1));
        if (low == high) {
            high += 0.001f;
        }
        const float linear = (static_cast<float>(j) - low) / (high - low);
        const float ramp = fminf(fmaxf(linear, 0.0f), 1.0f);
        const float extrap_factor = 1.0f - ramp;
        inv_freq = inv_freq_interp * (1.0f - extrap_factor) + inv_freq_extrap * extrap_factor;

        if (rope_params.attention_factor_override > 0.0f) {
            attn_scale = rope_params.attention_factor_override;
        } else if (factor > 1.0f) {
            attn_scale = 0.1f * logf(factor) + 1.0f;
        }
    }

    // mrope_section = [11, 11, 10] interleaved T/H/W across half_rotary=32:
    // j % 3 == 1 && j < section[1]*3 -> H, j % 3 == 2 && j < section[2]*3 -> W, else -> T.
    std::int64_t pos = static_cast<std::int64_t>(eff_past + t);
    if (position_ids_3bt != nullptr) {
        int modal = 0;
        const int mod3 = j % 3;
        if (mod3 == 1 && j < rope_params.mrope_section[1] * 3) {
            modal = 1;
        } else if (mod3 == 2 && j < rope_params.mrope_section[2] * 3) {
            modal = 2;
        }
        const std::size_t pos_idx =
            (static_cast<std::size_t>(modal) * batch_size + b) * seq_len + t;
        pos = position_ids_3bt[pos_idx];
    }

    const float angle = static_cast<float>(pos) * inv_freq;
    const std::size_t out_idx =
        (static_cast<std::size_t>(b) * max_seq_len + (eff_past + t)) * half_rotary + j;
    pos_cos[out_idx] = __float2bfloat16(cosf(angle) * attn_scale);
    pos_sin[out_idx] = __float2bfloat16(sinf(angle) * attn_scale);
}

__global__ __launch_bounds__(256)
void update_valid_mask_kernel(std::uint8_t* __restrict__ valid_mask,
                              const std::uint8_t* __restrict__ step_valid_mask,
                              int batch_size,
                              int seq_len,
                              int past_len,
                              int max_seq_len,
                              const int* __restrict__ d_past_len = nullptr) {
    const int t = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    if (t >= seq_len || b >= batch_size) return;

    const int eff_past = (d_past_len != nullptr) ? d_past_len[b] : past_len;
    const std::uint8_t val =
        (step_valid_mask != nullptr)
            ? static_cast<std::uint8_t>(step_valid_mask[static_cast<std::size_t>(b) * seq_len + t] != 0)
            : static_cast<std::uint8_t>(1);
    valid_mask[static_cast<std::size_t>(b) * max_seq_len + (eff_past + t)] = val;
}

__global__ __launch_bounds__(128)
void qsa_indexer_prep_q_cache_k_kernel(const __nv_bfloat16* __restrict__ index_qk,
                                       const __nv_bfloat16* __restrict__ q_layernorm_w,
                                       const __nv_bfloat16* __restrict__ pos_cos,
                                       const __nv_bfloat16* __restrict__ pos_sin,
                                       __nv_bfloat16* __restrict__ idx_q_out,
                                       __nv_bfloat16* __restrict__ indexer_k_cache,
                                       int seq_len,
                                       int past_len,
                                       int max_seq_len,
                                       int num_idx_heads,
                                       int idx_head_dim,
                                       int rotary_dim,
                                       float eps,
                                       const int* __restrict__ d_past_len = nullptr) {
    const int head = static_cast<int>(blockIdx.x);  // 0..num_idx_heads (last = raw key)
    const int row = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (d >= idx_head_dim) return;

    const int b = row / seq_len;
    const int t = row % seq_len;
    const int eff_past = (d_past_len != nullptr) ? d_past_len[b] : past_len;
    const int kv_pos = eff_past + t;
    const int row_stride = (num_idx_heads + 1) * idx_head_dim;

    if (head == num_idx_heads) {
        const std::size_t dst_off =
            (static_cast<std::size_t>(b) * max_seq_len + kv_pos) * idx_head_dim + d;
        indexer_k_cache[dst_off] =
            index_qk[static_cast<std::size_t>(row) * row_stride + head * idx_head_dim + d];
        return;
    }

    __shared__ float sh_norm[128];
    __shared__ float sh_reduce[4];

    const float x = __bfloat162float(
        index_qk[static_cast<std::size_t>(row) * row_stride + head * idx_head_dim + d]);
    const float sum_sq = block_sum<128>(x * x, sh_reduce);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(idx_head_dim) + eps);
    const float w = 1.0f + __bfloat162float(q_layernorm_w[d]);
    sh_norm[d] = __bfloat162float(__float2bfloat16(x * inv_rms * w));
    __syncthreads();

    float out_val = sh_norm[d];
    if (d < rotary_dim) {
        const int half_rot = rotary_dim / 2;
        const int j = (d < half_rot) ? d : (d - half_rot);
        const std::size_t pos_off =
            (static_cast<std::size_t>(b) * max_seq_len + kv_pos) * half_rot + j;
        const float c = __bfloat162float(pos_cos[pos_off]);
        const float s = __bfloat162float(pos_sin[pos_off]);
        const float mate = (d < half_rot) ? -sh_norm[d + half_rot] : sh_norm[d - half_rot];
        out_val = sh_norm[d] * c + mate * s;
    }

    idx_q_out[(static_cast<std::size_t>(row) * num_idx_heads + head) * idx_head_dim + d] =
        __float2bfloat16(out_val);
}

__global__ __launch_bounds__(256)
void qsa_compact_valid_positions_kernel(const std::uint8_t* __restrict__ valid_mask,
                                        std::int32_t* __restrict__ vis_pos,
                                        std::int32_t* __restrict__ vis_prefix,
                                        std::int32_t* __restrict__ total_vis_per_batch,
                                        int total_kv_len,
                                        int max_seq_len) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ std::int32_t sh_scan[256];
    __shared__ std::int32_t sh_running;
    if (tid == 0) {
        sh_running = 0;
    }
    __syncthreads();

    const std::size_t row_off = static_cast<std::size_t>(b) * max_seq_len;
    for (int base = 0; base < total_kv_len; base += 256) {
        const int p = base + tid;
        const std::int32_t is_valid =
            (p < total_kv_len) ? ((valid_mask == nullptr || valid_mask[row_off + p] != 0) ? 1 : 0) : 0;
        sh_scan[tid] = is_valid;
        __syncthreads();

        for (int offset = 1; offset < 256; offset <<= 1) {
            const std::int32_t add = (tid >= offset) ? sh_scan[tid - offset] : 0;
            __syncthreads();
            sh_scan[tid] += add;
            __syncthreads();
        }

        const std::int32_t prefix_p = sh_running + sh_scan[tid];
        if (p < total_kv_len) {
            vis_prefix[row_off + p] = prefix_p;
            if (is_valid != 0) {
                vis_pos[row_off + (prefix_p - 1)] = p;
            }
        }
        __syncthreads();
        if (tid == 0) {
            sh_running += sh_scan[255];
        }
        __syncthreads();
    }

    if (tid == 0) {
        total_vis_per_batch[b] = sh_running;
    }
}

__device__ __forceinline__ void qsa_pool_single_block_impl(
    const __nv_bfloat16* __restrict__ indexer_k_cache,
    const __nv_bfloat16* __restrict__ k_layernorm_w,
    const __nv_bfloat16* __restrict__ pos_cos,
    const __nv_bfloat16* __restrict__ pos_sin,
    const std::int32_t* __restrict__ blk_vis,
    __nv_bfloat16* __restrict__ block_keys,
    int b,
    int blk,
    int d,
    int max_seq_len,
    int max_blocks,
    int idx_head_dim,
    int rotary_dim,
    int block_size,
    float eps) {
    __shared__ float sh_norm[128];
    __shared__ float sh_reduce[4];

    const std::size_t cache_row_base = static_cast<std::size_t>(b) * max_seq_len;
    float sum = 0.0f;
    for (int r = 0; r < block_size; ++r) {
        const std::int32_t pos = blk_vis ? blk_vis[r] : (blk * block_size + r);
        sum += __bfloat162float(
            indexer_k_cache[(cache_row_base + pos) * idx_head_dim + d]);
    }
    const float pooled = __bfloat162float(__float2bfloat16(sum / static_cast<float>(block_size)));

    const float sum_sq = block_sum<128>(pooled * pooled, sh_reduce);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(idx_head_dim) + eps);
    const float w = 1.0f + __bfloat162float(k_layernorm_w[d]);
    sh_norm[d] = __bfloat162float(__float2bfloat16(pooled * inv_rms * w));
    __syncthreads();

    float out_val = sh_norm[d];
    if (d < rotary_dim) {
        const int half_rot = rotary_dim / 2;
        const int j = (d < half_rot) ? d : (d - half_rot);
        const std::int32_t p0 = blk_vis ? blk_vis[0] : (blk * block_size);
        const std::size_t pos_off = (cache_row_base + p0) * half_rot + j;
        const float c = __bfloat162float(pos_cos[pos_off]);
        const float s = __bfloat162float(pos_sin[pos_off]);
        const float mate = (d < half_rot) ? -sh_norm[d + half_rot] : sh_norm[d - half_rot];
        out_val = sh_norm[d] * c + mate * s;
    }

    block_keys[(static_cast<std::size_t>(b) * max_blocks + blk) * idx_head_dim + d] =
        __float2bfloat16(out_val);
}

__global__ __launch_bounds__(128)
void qsa_pool_blocks_kernel(const __nv_bfloat16* __restrict__ indexer_k_cache,
                            const __nv_bfloat16* __restrict__ k_layernorm_w,
                            const __nv_bfloat16* __restrict__ pos_cos,
                            const __nv_bfloat16* __restrict__ pos_sin,
                            const std::int32_t* __restrict__ vis_pos,
                            const std::int32_t* __restrict__ total_vis_per_batch,
                            __nv_bfloat16* __restrict__ block_keys,
                            int total_kv_len,
                            int start_block,
                            int max_seq_len,
                            int max_blocks,
                            int idx_head_dim,
                            int rotary_dim,
                            int block_size,
                            float eps) {
    const int blk = start_block + static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (d >= idx_head_dim) return;

    const int total_vis = (total_vis_per_batch != nullptr) ? total_vis_per_batch[b] : total_kv_len;
    const int total_blocks = total_vis / block_size;
    if (blk >= total_blocks) return;

    const std::size_t cache_row_base = static_cast<std::size_t>(b) * max_seq_len;
    const std::int32_t* blk_vis = (vis_pos != nullptr)
        ? (vis_pos + cache_row_base + static_cast<std::size_t>(blk) * block_size)
        : nullptr;
    qsa_pool_single_block_impl(
        indexer_k_cache, k_layernorm_w, pos_cos, pos_sin, blk_vis, block_keys,
        b, blk, d, max_seq_len, max_blocks, idx_head_dim, rotary_dim, block_size, eps);
}

// Pools the indexer blocks that this step completed, from the row's own cursor. A row
// whose cursor did not cross a block boundary contributes nothing, which is what lets a
// batch of independently sized sequences share one launch.
__global__ __launch_bounds__(128)
void qsa_pool_block_m1_kernel(const __nv_bfloat16* __restrict__ indexer_k_cache,
                              const __nv_bfloat16* __restrict__ k_layernorm_w,
                              const __nv_bfloat16* __restrict__ pos_cos,
                              const __nv_bfloat16* __restrict__ pos_sin,
                              __nv_bfloat16* __restrict__ block_keys,
                              const int* __restrict__ d_past_len,
                              int max_seq_len,
                              int max_blocks,
                              int idx_head_dim,
                              int rotary_dim,
                              int block_size,
                              float eps,
                              int seq_len) {
    const int d = static_cast<int>(threadIdx.x);
    if (d >= idx_head_dim) return;
    const int b = static_cast<int>(blockIdx.y);
    const int past = d_past_len[b];
    const int blk = past / block_size + static_cast<int>(blockIdx.x);
    // A block is complete only once every one of its positions is cached.
    if (blk >= (past + seq_len) / block_size) return;
    qsa_pool_single_block_impl(
        indexer_k_cache, k_layernorm_w, pos_cos, pos_sin, nullptr, block_keys,
        b, blk, d, max_seq_len, max_blocks, idx_head_dim, rotary_dim, block_size, eps);
}

__global__ __launch_bounds__(1)
void qsa_set_past_len_kernel(int* __restrict__ d_past_len, int value) {
    *d_past_len = value;
}

// `d_ce_row` already points at the row being reset, so the body is the single-value store.
__global__ __launch_bounds__(1)
void qsa_set_row_past_len_kernel(int* __restrict__ d_ce_row, int value) {
    *d_ce_row = value;
}

__global__ __launch_bounds__(1)
void qsa_read_max_row_past_kernel(const int* __restrict__ d_past_len, int* __restrict__ out, int rows) {
    int m = 0;
    for (int i = 0; i < rows; ++i) m = max(m, d_past_len[i]);
    *out = m;
}

__global__ __launch_bounds__(1)
void qsa_advance_past_len_kernel(int* __restrict__ d_past_len, int delta, int rows) {
    for (int i = 0; i < rows; ++i) d_past_len[i] += delta;
}

__global__ __launch_bounds__(256)
void qsa_score_select_blocks_kernel(const __nv_bfloat16* __restrict__ idx_q,
                                    const __nv_bfloat16* __restrict__ block_keys,
                                    const std::int32_t* __restrict__ vis_pos,
                                    const std::int32_t* __restrict__ vis_prefix,
                                    std::uint32_t* __restrict__ block_scores_u32,
                                    std::int32_t* __restrict__ selected_indices,
                                    std::int32_t* __restrict__ selected_counts,
                                    int seq_len,
                                    int past_len,
                                    int max_seq_len,
                                    int max_blocks,
                                    int max_selected,
                                    int num_idx_heads,
                                    int idx_head_dim,
                                    int block_size,
                                    int topk_blocks,
                                    const int* __restrict__ d_past_len = nullptr,
                                    bool scores_ready = false,
                                    const std::int32_t* candidates = nullptr,
                                    int query_offset = 0,
                                    int scratch_rows = 0) {
    const int t = static_cast<int>(blockIdx.x) + query_offset;
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = b * seq_len + t;

    const int eff_past = (d_past_len != nullptr) ? d_past_len[b] : past_len;
    const std::size_t cache_row_base = static_cast<std::size_t>(b) * max_seq_len;
    const std::int32_t* vis_pos_b = (vis_pos != nullptr) ? (vis_pos + cache_row_base) : nullptr;
    const int num_vis = (vis_prefix != nullptr) ? vis_prefix[cache_row_base + (eff_past + t)] : (eff_past + t + 1);
    const int num_blocks = num_vis / block_size;
    const bool use_candidates = candidates && num_blocks > 4096;
    const int nb = use_candidates ? (num_blocks / 2048) * 512 + min(num_blocks % 2048, 512) : num_blocks;
    const std::int32_t* candidate_row = use_candidates
        ? candidates + static_cast<std::size_t>(b) * ((max_blocks + 2047) / 2048) * 512
        : nullptr;
    const int rem = num_vis % block_size;
    std::int32_t* sel_out = selected_indices + static_cast<std::size_t>(row) * max_selected;

    // Exact fast path when visible blocks fit within topk_blocks budget.
    if (num_blocks <= topk_blocks) {
        for (int i = tid; i < num_vis; i += 256) {
            sel_out[i] = vis_pos_b ? vis_pos_b[i] : i;
        }
        if (tid == 0) {
            selected_counts[row] = num_vis;
        }
        return;
    }

    // Score all nb blocks using 8 warps across 128 dims of 4 heads.
    __shared__ float sh_q[4 * 128];
    const int q_elems = num_idx_heads * idx_head_dim;
    const __nv_bfloat16* q_row = idx_q + static_cast<std::size_t>(row) * q_elems;
    for (int i = tid; i < q_elems; i += 256) {
        sh_q[i] = __bfloat162float(q_row[i]);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(idx_head_dim));
    const __nv_bfloat16* bk_base = block_keys + static_cast<std::size_t>(b) * max_blocks * idx_head_dim;
    const int score_row = scratch_rows ? b * scratch_rows + static_cast<int>(blockIdx.x) : row;
    std::uint32_t* scores_row = block_scores_u32 + static_cast<std::size_t>(score_row) * max_blocks;

    for (int blk = warp_id; !scores_ready && blk < nb; blk += 8) {
        const __nv_bfloat16* bk = bk_base + static_cast<std::size_t>(blk) * idx_head_dim;
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(bk + lane * 4);
        const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&k_u2);
        const float k0 = __bfloat162float(kb[0]);
        const float k1 = __bfloat162float(kb[1]);
        const float k2 = __bfloat162float(kb[2]);
        const float k3 = __bfloat162float(kb[3]);

        float blk_score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(sh_q + h * 128 + lane * 4);
            float dot = q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3;
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            const float s = dot * inv_sqrt_d;
            if (s > 0.0f) {
                blk_score += s;
            }
        }
        if (lane == 0) {
            scores_row[blk] = (blk_score > 0.0f) ? __float_as_uint(blk_score) : 0u;
        }
    }
    __syncthreads();

    // Deterministic 4-pass MSB 8-bit radix Top-K threshold search over non-negative IEEE-754 floats.
    __shared__ unsigned int sh_hist[256];
    __shared__ unsigned int sh_prefix;
    __shared__ unsigned int sh_prefix_mask;
    __shared__ int sh_k_rem;
    __shared__ int sh_strict_gt;
    __shared__ int sh_running_eq;
    __shared__ int sh_running_sel;
    __shared__ int sh_eq_scan[256];
    __shared__ int sh_sel_scan[256];

    if (tid == 0) {
        sh_prefix = 0u;
        sh_prefix_mask = 0u;
        sh_k_rem = topk_blocks;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        sh_hist[tid] = 0u;
        __syncthreads();

        const unsigned int prefix = sh_prefix;
        const unsigned int mask = sh_prefix_mask;
        for (int blk = tid; blk < nb; blk += 256) {
            const int src_blk = use_candidates ? candidate_row[blk] : blk;
            const std::uint32_t v = scores_row[src_blk];
            if ((v & mask) == prefix) {
                atomicAdd(&sh_hist[(v >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            int gt_in_pass = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const int cnt = static_cast<int>(sh_hist[bin]);
                if (acc + cnt >= sh_k_rem) {
                    chosen = bin;
                    gt_in_pass = acc;
                    break;
                }
                acc += cnt;
            }
            sh_k_rem -= gt_in_pass;
            sh_prefix |= (static_cast<unsigned int>(chosen) << shift);
            sh_prefix_mask |= (0xFFu << shift);
        }
        __syncthreads();
    }

    const std::uint32_t threshold = sh_prefix;

    // Count blocks strictly greater than threshold so tie budget = topk_blocks - strict_gt.
    int local_gt = 0;
    for (int blk = tid; blk < nb; blk += 256) {
        const int src_blk = use_candidates ? candidate_row[blk] : blk;
        if (scores_row[src_blk] > threshold) {
            ++local_gt;
        }
    }
    sh_eq_scan[tid] = local_gt;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sh_eq_scan[tid] += sh_eq_scan[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        sh_strict_gt = sh_eq_scan[0];
        sh_running_eq = 0;
        sh_running_sel = 0;
    }
    __syncthreads();

    const int eq_budget = topk_blocks - sh_strict_gt;

    // Parallel prefix-scan emission preserves ascending causal block order and breaks ties by lowest blk.
    for (int base = 0; base < nb; base += 256) {
        const int blk = base + tid;
        const bool active = (blk < nb);
        const int src_blk = active && use_candidates ? candidate_row[blk] : blk;
        const std::uint32_t v = active ? scores_row[src_blk] : 0u;
        const bool is_gt = active && (v > threshold);
        const bool is_eq = active && (v == threshold);

        sh_eq_scan[tid] = is_eq ? 1 : 0;
        __syncthreads();
        for (int offset = 1; offset < 256; offset <<= 1) {
            const int add = (tid >= offset) ? sh_eq_scan[tid - offset] : 0;
            __syncthreads();
            sh_eq_scan[tid] += add;
            __syncthreads();
        }
        const int eq_excl = (tid == 0) ? 0 : sh_eq_scan[tid - 1];
        const bool is_sel = is_gt || (is_eq && (sh_running_eq + eq_excl < eq_budget));

        sh_sel_scan[tid] = is_sel ? 1 : 0;
        __syncthreads();
        for (int offset = 1; offset < 256; offset <<= 1) {
            const int add = (tid >= offset) ? sh_sel_scan[tid - offset] : 0;
            __syncthreads();
            sh_sel_scan[tid] += add;
            __syncthreads();
        }
        const int sel_excl = (tid == 0) ? 0 : sh_sel_scan[tid - 1];

        if (is_sel) {
            const int out_blk = sh_running_sel + sel_excl;
            std::int32_t* dst_blk = sel_out + static_cast<std::size_t>(out_blk) * block_size;
            if (vis_pos_b != nullptr) {
                const std::int32_t* src_positions = vis_pos_b + static_cast<std::size_t>(src_blk) * block_size;
                for (int r = 0; r < block_size; ++r) {
                    dst_blk[r] = src_positions[r];
                }
            } else {
                const int pos_base = src_blk * block_size;
                for (int r = 0; r < block_size; ++r) {
                    dst_blk[r] = pos_base + r;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            sh_running_eq += sh_eq_scan[255];
            sh_running_sel += sh_sel_scan[255];
        }
        __syncthreads();
    }

    const int block_tokens = sh_running_sel * block_size;
    if (tid < rem) {
        sel_out[block_tokens + tid] = vis_pos_b ? vis_pos_b[num_blocks * block_size + tid] : (num_blocks * block_size + tid);
    }
    if (tid == 0) {
        selected_counts[row] = block_tokens + rem;
    }
}

constexpr int kIndexerTopBlocks = 512;
constexpr int kIndexerTileBlocks = 2048;

// Approximate BF16 tensor-core scores for one key tile (enabled by default;
// set HOMEENGINE_QSA_PREFILL_TC=0 to fall back to the scalar FP32 reduction).
__global__ void qsa_prefill_tc_score_kernel(const __nv_bfloat16 *q, const __nv_bfloat16 *keys, unsigned *out,
                                            int offset, int head_dim) {
    using namespace nvcuda;
    int h = threadIdx.x / 32, row = blockIdx.y * 16, col = blockIdx.x * 16;
    __shared__ float part[4 * 256];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    for (int x = 0; x < 128; x += 16) {
        wmma::load_matrix_sync(a, q + (size_t)row * 512 + h * 128 + x, 512);
        wmma::load_matrix_sync(b, keys + (size_t)(offset + col) * 128 + x, 128);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(part + h * 256, c, 16, wmma::mem_row_major);
    __syncthreads();
    float scale = rsqrtf((float)head_dim);
    for (int j = threadIdx.x; j < 256; j += 128) {
        float val = 0;
        for (int z = 0; z < 4; z++) {
            float t = part[z * 256 + j] * scale;
            if (t > 0) {
                val += t;
            }
        }
        out[(size_t)(row + j / 16) * kIndexerTileBlocks + col + j % 16] = val > 0 ? __float_as_uint(val) : 0;
    }
}

// Merge the prior top-k with this causal tile, keeping ascending block order.
__global__ void qsa_prefill_tc_select_kernel(const unsigned *tile, const unsigned *in_score,
                                             const int *in_idx, unsigned *out_score, int *out_idx, int past,
                                             int base, int width) {
    int row = blockIdx.x, thread = threadIdx.x, visible_tokens = past + row + 1,
        visible_blocks = visible_tokens / 4;
    int previous_count = min(kIndexerTopBlocks, min(base, visible_blocks)),
        tile_count = max(0, min(width, visible_blocks - base)), count = previous_count + tile_count;
    __shared__ unsigned histogram[256], prefix, mask;
    __shared__ int remaining, strict_count, equal_seen, output_count, equal_scan[256], selected_scan[256];
    const unsigned *previous_scores = in_score + (size_t)row * kIndexerTopBlocks;
    const int *previous_indices = in_idx + (size_t)row * kIndexerTopBlocks;
    const unsigned *tile_scores = tile + (size_t)row * kIndexerTileBlocks;
    unsigned *next_scores = out_score + (size_t)row * kIndexerTopBlocks;
    int *next_indices = out_idx + (size_t)row * kIndexerTopBlocks;
    if (count <= kIndexerTopBlocks) {
        for (int i = thread; i < count; i += 256) {
            next_scores[i] = i < previous_count ? previous_scores[i] : tile_scores[i - previous_count];
            next_indices[i] = i < previous_count ? previous_indices[i] : base + i - previous_count;
        }
        return;
    }
    if (!thread) {
        prefix = mask = 0;
        remaining = kIndexerTopBlocks;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; pass++) {
        int shift = 24 - 8 * pass;
        histogram[thread] = 0;
        __syncthreads();
        unsigned p = prefix, m = mask;
        for (int j = thread; j < count; j += 256) {
            unsigned x = j < previous_count ? previous_scores[j] : tile_scores[j - previous_count];
            if ((x & m) == p) {
                atomicAdd(&histogram[(x >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (!thread) {
            int acc = 0, chosen = 0;
            for (int bin = 255; bin >= 0; --bin) {
                int cnt = histogram[bin];
                if (acc + cnt >= remaining) {
                    chosen = bin;
                    break;
                }
                acc += cnt;
            }
            remaining -= acc;
            prefix |= (unsigned)chosen << shift;
            mask |= 255u << shift;
        }
        __syncthreads();
    }
    unsigned threshold = prefix;
    int loc = 0;
    for (int j = thread; j < count; j += 256) {
        loc += (j < previous_count ? previous_scores[j] : tile_scores[j - previous_count]) > threshold;
    }
    equal_scan[thread] = loc;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (thread < o) {
            equal_scan[thread] += equal_scan[thread + o];
        }
        __syncthreads();
    }
    if (!thread) {
        strict_count = equal_scan[0];
        equal_seen = output_count = 0;
    }
    __syncthreads();
    int budget = kIndexerTopBlocks - strict_count;
    for (int start = 0; start < count; start += 256) {
        int j = start + thread;
        bool valid = j < count;
        unsigned val =
            valid ? (j < previous_count ? previous_scores[j] : tile_scores[j - previous_count]) : 0;
        bool eq = valid && val == threshold;
        equal_scan[thread] = eq;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            int add = thread >= off ? equal_scan[thread - off] : 0;
            __syncthreads();
            equal_scan[thread] += add;
            __syncthreads();
        }
        int before = thread ? equal_scan[thread - 1] : 0;
        bool keep = (valid && val > threshold) || (eq && equal_seen + before < budget);
        selected_scan[thread] = keep;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            int add = thread >= off ? selected_scan[thread - off] : 0;
            __syncthreads();
            selected_scan[thread] += add;
            __syncthreads();
        }
        int pos = output_count + (thread ? selected_scan[thread - 1] : 0);
        if (keep) {
            next_scores[pos] = val;
            next_indices[pos] = j < previous_count ? previous_indices[j] : base + j - previous_count;
        }
        __syncthreads();
        if (!thread) {
            equal_seen += equal_scan[255];
            output_count += selected_scan[255];
        }
        __syncthreads();
    }
}
__global__ void qsa_prefill_tc_emit_kernel(const int *ids, int *selected, int *counts, int past) {
    int t = blockIdx.x, tid = threadIdx.x, num = past + t + 1, nb = num / 4, rem = num % 4;
    int *dst = selected + (size_t)t * kMaxQsaSelected;
    if (nb <= kIndexerTopBlocks) {
        for (int j = tid; j < num; j += 256) {
            dst[j] = j;
        }
        if (!tid) {
            counts[t] = num;
        }
        return;
    }
    for (int j = tid; j < kIndexerTopBlocks; j += 256) {
        int b = ids[(size_t)t * kIndexerTopBlocks + j];
        for (int k = 0; k < 4; k++) {
            dst[j * 4 + k] = 4 * b + k;
        }
    }
    if (tid < rem) {
        dst[kIndexerTopBlocks * 4 + tid] = nb * 4 + tid;
    }
    if (!tid) {
        counts[t] = kIndexerTopBlocks * 4 + rem;
    }
}

__global__ __launch_bounds__(256)
void qsa_prep_qkv_rope_cache_kernel(const __nv_bfloat16* __restrict__ q_proj_out,
                                     const __nv_bfloat16* __restrict__ k_proj_out,
                                     const __nv_bfloat16* __restrict__ v_proj_out,
                                     const __nv_bfloat16* __restrict__ q_norm_w,
                                     const __nv_bfloat16* __restrict__ k_norm_w,
                                     const __nv_bfloat16* __restrict__ pos_cos,
                                     const __nv_bfloat16* __restrict__ pos_sin,
                                     __nv_bfloat16* __restrict__ q_out,
                                     __nv_bfloat16* __restrict__ gate_out,
                                     __nv_bfloat16* __restrict__ k_cache,
                                     __nv_bfloat16* __restrict__ v_cache,
                                     int seq_len,
                                     int past_len,
                                     int rope_max_seq_len,
                                     int kv_cache_max_seq_len,
                                     bool write_at_past,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim,
                                     int rotary_dim,
                                     float eps,
                                     const int* __restrict__ d_past_len = nullptr) {
    const int head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (d >= head_dim) return;

    const int b = row / seq_len;
    const int t = row % seq_len;
    const int eff_past = (d_past_len != nullptr) ? d_past_len[b] : past_len;
    const int logical_pos = eff_past + t;
    const int cache_pos = write_at_past ? logical_pos : t;

    __shared__ float sh_norm[256];
    __shared__ float sh_reduce[8];

    const bool is_q = (head < num_q_heads);
    float x = 0.0f;
    const __nv_bfloat16* norm_w = nullptr;

    if (is_q) {
        // q_proj is interleaved [row, num_q_heads, 2, head_dim]: slot 0 = query, slot 1 = gate.
        const std::size_t q_base =
            (static_cast<std::size_t>(row) * num_q_heads + head) * (2 * head_dim);
        x = __bfloat162float(q_proj_out[q_base + d]);
        gate_out[(static_cast<std::size_t>(row) * num_q_heads + head) * head_dim + d] =
            q_proj_out[q_base + head_dim + d];
        norm_w = q_norm_w;
    } else {
        const int kv_head = head - num_q_heads;
        const std::size_t kv_src_off =
            (static_cast<std::size_t>(row) * num_kv_heads + kv_head) * head_dim + d;
        const std::size_t kv_dst_off =
            ((static_cast<std::size_t>(b) * kv_cache_max_seq_len + cache_pos) * num_kv_heads + kv_head) *
                head_dim +
            d;
        x = __bfloat162float(k_proj_out[kv_src_off]);
        v_cache[kv_dst_off] = v_proj_out[kv_src_off];
        norm_w = k_norm_w;
    }

    const float sum_sq = block_sum<256>(x * x, sh_reduce);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
    const float w = 1.0f + __bfloat162float(norm_w[d]);
    sh_norm[d] = __bfloat162float(__float2bfloat16(x * inv_rms * w));
    __syncthreads();

    float out_val = sh_norm[d];
    if (d < rotary_dim) {
        const int half_rot = rotary_dim / 2;
        const int j = (d < half_rot) ? d : (d - half_rot);
        const std::size_t pos_off =
            (static_cast<std::size_t>(b) * rope_max_seq_len + logical_pos) * half_rot + j;
        const float c = __bfloat162float(pos_cos[pos_off]);
        const float s = __bfloat162float(pos_sin[pos_off]);
        const float mate = (d < half_rot) ? -sh_norm[d + half_rot] : sh_norm[d - half_rot];
        out_val = sh_norm[d] * c + mate * s;
    }

    if (is_q) {
        q_out[(static_cast<std::size_t>(row) * num_q_heads + head) * head_dim + d] =
            __float2bfloat16(out_val);
    } else {
        const int kv_head = head - num_q_heads;
        const std::size_t kv_dst_off =
            ((static_cast<std::size_t>(b) * kv_cache_max_seq_len + cache_pos) * num_kv_heads + kv_head) *
                head_dim +
            d;
        k_cache[kv_dst_off] = __float2bfloat16(out_val);
    }
}

__global__ __launch_bounds__(256)
void qsa_sparse_gqa_forward_kernel(const __nv_bfloat16* __restrict__ q_states,
                                   const __nv_bfloat16* __restrict__ gate_states,
                                   const __nv_bfloat16* __restrict__ k_cache,
                                   const __nv_bfloat16* __restrict__ v_cache,
                                   const std::int32_t* __restrict__ selected_indices,
                                   const std::int32_t* __restrict__ selected_counts,
                                   __nv_bfloat16* __restrict__ attn_out,
                                   int seq_len,
                                   int max_seq_len,
                                   int max_selected,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   int head_dim) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    const int row = b * seq_len + t;
    const int sel_cnt = selected_counts[row];
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;
    const std::size_t q_off = (static_cast<std::size_t>(row) * num_q_heads + q_head) * head_dim;

    if (sel_cnt <= 0) {
        if (tid < head_dim) {
            attn_out[q_off + tid] = __float2bfloat16(0.0f);
        }
        return;
    }

    __shared__ float sh_q[256];
    __shared__ std::int32_t sh_sel[kMaxQsaSelected];
    __shared__ float sh_logits[kMaxQsaSelected];
    __shared__ __nv_bfloat16 sh_probs[kMaxQsaSelected];
    __shared__ float sh_reduce[8];

    if (tid < head_dim) {
        sh_q[tid] = __bfloat162float(q_states[q_off + tid]);
    }
    const std::int32_t* sel_ptr = selected_indices + static_cast<std::size_t>(row) * max_selected;
    for (int s = tid; s < sel_cnt; s += 256) {
        sh_sel[s] = sel_ptr[s];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const std::size_t kv_batch_head_base =
        (static_cast<std::size_t>(b) * max_seq_len * num_kv_heads + kv_head) * head_dim;
    const std::size_t kv_step_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;

    for (int s = warp_id; s < sel_cnt; s += 8) {
        const std::size_t k_off = kv_batch_head_base + static_cast<std::size_t>(sh_sel[s]) * kv_step_stride;
        const __nv_bfloat16* k_ptr = k_cache + k_off;
        float partial = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            partial += sh_q[d] * __bfloat162float(k_ptr[d]);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial += __shfl_xor_sync(0xffffffffu, partial, offset);
        }
        if (lane == 0) {
            sh_logits[s] = __bfloat162float(__float2bfloat16(partial * scale));
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int s = tid; s < sel_cnt; s += 256) {
        local_max = fmaxf(local_max, sh_logits[s]);
    }
    const float max_val = block_max<256>(local_max, sh_reduce);

    float local_sum = 0.0f;
    for (int s = tid; s < sel_cnt; s += 256) {
        const float e = expf(sh_logits[s] - max_val);
        sh_logits[s] = e;
        local_sum += e;
    }
    const float sum_exp = block_sum<256>(local_sum, sh_reduce);
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    for (int s = tid; s < sel_cnt; s += 256) {
        sh_probs[s] = __float2bfloat16(sh_logits[s] * inv_sum);
    }
    __syncthreads();

    if (tid < head_dim) {
        const __nv_bfloat16* v_col_base = v_cache + kv_batch_head_base + tid;
        float acc = 0.0f;
#pragma unroll 4
        for (int s = 0; s < sel_cnt; ++s) {
            const float p = __bfloat162float(sh_probs[s]);
            const float v = __bfloat162float(
                v_col_base[static_cast<std::size_t>(sh_sel[s]) * kv_step_stride]);
            acc += p * v;
        }
        const float out_bf = __bfloat162float(__float2bfloat16(acc));
        const float gate_f = __bfloat162float(gate_states[q_off + tid]);
        const float sig_bf = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate_f))));
        attn_out[q_off + tid] = __float2bfloat16(out_bf * sig_bf);
    }
}

#if HOMEENGINE_ENABLE_QSA_BF16_TC
__device__ __forceinline__ void qsa_cp_async_16(void* shared_dst,
                                                const void* global_src,
                                                bool valid) {
    const unsigned int shared_address =
        static_cast<unsigned int>(__cvta_generic_to_shared(shared_dst));
    const int source_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(shared_address), "l"(global_src), "r"(source_bytes));
}

__device__ __forceinline__ void qsa_cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int kPendingGroups>
__device__ __forceinline__ void qsa_cp_async_wait() {
    if constexpr (kPendingGroups == 0) {
        asm volatile("cp.async.wait_group 0;");
    } else {
        asm volatile("cp.async.wait_group 1;");
    }
}

__device__ void qsa_tc_stage_kv_matrix(const std::int32_t* __restrict__ selected_indices,
                                        const __nv_bfloat16* __restrict__ cache,
                                        __nv_bfloat16* tile_dst,
                                        int row,
                                        int batch,
                                        int kv_head,
                                        int tile_start,
                                        int selected_count,
                                        int max_selected,
                                        int max_seq_len,
                                        int num_kv_heads,
                                        int head_dim) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t* row_selected =
        selected_indices + static_cast<std::size_t>(row) * max_selected;
    const std::size_t kv_step_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
    const std::size_t batch_head_base =
        (static_cast<std::size_t>(batch) * max_seq_len * num_kv_heads + kv_head) * head_dim;

    for (int token_base = 0; token_base < kQsaTcTileKeys; token_base += 4) {
        const int tile_token = token_base + warp;
        const int selected_slot = tile_start + tile_token;
        const bool valid = selected_slot < selected_count;
        int cache_position = 0;
        if (lane == 0 && valid) cache_position = row_selected[selected_slot];
        cache_position = __shfl_sync(0xffffffffu, cache_position, 0);

        const std::size_t d_offset = static_cast<std::size_t>(lane) * 8;
        const __nv_bfloat16* source = cache;
        if (valid) {
            source = cache + batch_head_base + static_cast<std::size_t>(cache_position) * kv_step_stride + d_offset;
        }
        qsa_cp_async_16(tile_dst + static_cast<std::size_t>(tile_token) * head_dim + d_offset,
                        source, valid);
    }
    qsa_cp_async_commit();
}

__device__ void qsa_tc_process_tile_phase_a(
    const nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> (&q_frag)[4],
    __nv_bfloat16* k_tile,
    float* tile_scratch,
    float* logits,
    __nv_bfloat16* probabilities,
    float* state_max,
    float* state_sum,
    float* tile_max,
    float* tile_sum,
    float* state_mix,
    float* tile_mix,
    int tile_start,
    int selected_count,
    int head_dim) {
    namespace wmma = nvcuda::wmma;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_frag;
    wmma::fill_fragment(score_frag, 0.0f);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int d = warp * 64 + s * 16;
        wmma::load_matrix_sync(k_frag, k_tile + d, head_dim);
        wmma::mma_sync(score_frag, q_frag[s], k_frag, score_frag);
    }
    wmma::store_matrix_sync(tile_scratch + warp * 256, score_frag, 16, wmma::mem_row_major);
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    // tid = 0..127 -> 8 heads x 16 keys (one element per thread).
    const int head = tid >> 4;
    const int token = tid & 15;
    const int slot = tile_start + token;
    const bool valid = slot < selected_count;
    const float dot = tile_scratch[tid] + tile_scratch[256 + tid] +
                      tile_scratch[512 + tid] + tile_scratch[768 + tid];
    const float score = valid ? __bfloat162float(__float2bfloat16(dot * scale)) : -INFINITY;

    float max_value = score;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        max_value = fmaxf(max_value, __shfl_xor_sync(0xffffffffu, max_value, offset));
    }
    const float unnormalized =
        (isinf(max_value) && max_value < 0.0f) ? 0.0f : expf(score - max_value);
    float local_sum = unnormalized;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
    }
    if (token == 0) {
        tile_max[head] = max_value;
        tile_sum[head] = local_sum;
    }
    const float probability = local_sum > 0.0f ? unnormalized / local_sum : 0.0f;
    probabilities[tid] = __float2bfloat16(probability);
    __syncthreads();

    if (tid < kQsaTcHeadsPerKv) {
        const float previous_sum = state_sum[tid];
        const float current_sum = tile_sum[tid];
        if (current_sum == 0.0f) {
            state_mix[tid] = 1.0f;
            tile_mix[tid] = 0.0f;
        } else {
            const float next_max = previous_sum == 0.0f
                ? tile_max[tid]
                : fmaxf(state_max[tid], tile_max[tid]);
            const float previous_weight = previous_sum == 0.0f
                ? 0.0f
                : previous_sum * expf(state_max[tid] - next_max);
            const float current_weight = current_sum * expf(tile_max[tid] - next_max);
            const float next_sum = previous_weight + current_weight;
            state_mix[tid] = previous_weight / next_sum;
            tile_mix[tid] = current_weight / next_sum;
            state_max[tid] = next_max;
            state_sum[tid] = next_sum;
        }
    }
}

__device__ void qsa_tc_process_tile_phase_b(__nv_bfloat16* v_tile,
                                            __nv_bfloat16* probabilities,
                                            float (&out_reg)[4][4],
                                            float* tile_scratch,
                                            const float* state_mix,
                                            const float* tile_mix,
                                            int head_dim) {
    namespace wmma = nvcuda::wmma;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> probability_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> value_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> output_frag;
    wmma::load_matrix_sync(probability_frag, probabilities, 16);
    #pragma unroll
    for (int d_it = 0; d_it < 4; ++d_it) {
        const int d0 = warp * 16 + d_it * 64;
        wmma::fill_fragment(output_frag, 0.0f);
        wmma::load_matrix_sync(value_frag, v_tile + d0, head_dim);
        wmma::mma_sync(output_frag, probability_frag, value_frag, output_frag);
        wmma::store_matrix_sync(tile_scratch + warp * 256, output_frag, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int i = lane + sub * 32;
            const int head = i >> 4;
            const float current = tile_scratch[warp * 256 + i];
            out_reg[d_it][sub] = state_mix[head] * out_reg[d_it][sub] +
                                 tile_mix[head] * current;
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(128, 4)
void qsa_sparse_gqa_tc_split_kernel(const __nv_bfloat16* __restrict__ q_states,
                                    const __nv_bfloat16* __restrict__ gate_states,
                                    const __nv_bfloat16* __restrict__ k_cache,
                                    const __nv_bfloat16* __restrict__ v_cache,
                                    const std::int32_t* __restrict__ selected_indices,
                                    const std::int32_t* __restrict__ selected_counts,
                                    float* __restrict__ partials,
                                    __nv_bfloat16* __restrict__ attn_out,
                                    int seq_len,
                                    int max_seq_len,
                                    int max_selected,
                                    int active_key_bound,
                                    int num_splits,
                                    int tiles_per_split,
                                    int num_q_heads,
                                    int num_kv_heads,
                                    int head_dim) {
    extern __shared__ __align__(16) unsigned char storage[];
    const int split = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int kv_blocks = num_kv_heads;
    const int batch = static_cast<int>(blockIdx.z) / kv_blocks;
    const int kv_head = static_cast<int>(blockIdx.z) - batch * kv_blocks;
    const int row = batch * seq_len + t;
    const int total_key_tiles = (active_key_bound + kQsaTcTileKeys - 1) / kQsaTcTileKeys;
    const int first_tile = split * tiles_per_split;
    const int split_start = first_tile * kQsaTcTileKeys;
    const int tid = static_cast<int>(threadIdx.x);
    const int selected_count = selected_counts[row];
    const int selected_tiles = (selected_count + kQsaTcTileKeys - 1) / kQsaTcTileKeys;
    const int capped_tiles = min(total_key_tiles, selected_tiles);
    const int segment_tiles = max(0, min(tiles_per_split, capped_tiles - first_tile));
    if (segment_tiles <= 0 && num_splits > 1) {
        if (tid < kQsaTcHeadsPerKv) {
            const int q_head = kv_head * kQsaTcHeadsPerKv + tid;
            const std::size_t offset =
                ((static_cast<std::size_t>(row) * num_splits + split) * num_q_heads + q_head) *
                (static_cast<std::size_t>(head_dim) + 2);
            partials[offset] = -INFINITY;
            partials[offset + 1] = 0.0f;
        }
        return;
    }

    constexpr int k_buffer_elements = kQsaTcTileKeys * 256;
    constexpr int v_buffer_elements = kQsaTcTileKeys * 256;
    constexpr int tile_scratch_elements = 4 * 16 * 16;
    constexpr int logits_elements = kQsaTcHeadsPerKv * kQsaTcTileKeys;
    constexpr int probabilities_elements = 16 * kQsaTcTileKeys;

    auto* k_buffer = reinterpret_cast<__nv_bfloat16*>(storage);
    auto* v_buffer = k_buffer + k_buffer_elements;
    auto* tile_scratch = reinterpret_cast<float*>(v_buffer + v_buffer_elements);
    auto* logits = tile_scratch + tile_scratch_elements;
    auto* probabilities = reinterpret_cast<__nv_bfloat16*>(logits + logits_elements);
    auto* state_max = reinterpret_cast<float*>(probabilities + probabilities_elements);
    auto* state_sum = state_max + kQsaTcHeadsPerKv;
    auto* tile_max = state_sum + kQsaTcHeadsPerKv;
    auto* tile_sum = tile_max + kQsaTcHeadsPerKv;
    auto* state_mix = tile_sum + kQsaTcHeadsPerKv;
    auto* tile_mix = state_mix + kQsaTcHeadsPerKv;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int i = tid; i < probabilities_elements; i += blockDim.x) probabilities[i] = __float2bfloat16(0.0f);
    if (tid < kQsaTcHeadsPerKv) {
        state_max[tid] = -INFINITY;
        state_sum[tid] = 0.0f;
        tile_max[tid] = -INFINITY;
        tile_sum[tid] = 0.0f;
        state_mix[tid] = 1.0f;
        tile_mix[tid] = 0.0f;
    }

    float out_reg[4][4];
    #pragma unroll
    for (int d_it = 0; d_it < 4; ++d_it) {
        out_reg[d_it][0] = 0.0f;
        out_reg[d_it][1] = 0.0f;
        out_reg[d_it][2] = 0.0f;
        out_reg[d_it][3] = 0.0f;
    }

    namespace wmma = nvcuda::wmma;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[4];
    const std::size_t q_base =
        (static_cast<std::size_t>(row) * num_q_heads + kv_head * kQsaTcHeadsPerKv) * head_dim;
    for (int i = tid; i < kQsaTcMmaRows * head_dim; i += blockDim.x) {
        const int head = i / head_dim;
        const int d = i - head * head_dim;
        k_buffer[i] = head < kQsaTcHeadsPerKv
            ? q_states[q_base + static_cast<std::size_t>(head) * head_dim + d]
            : __float2bfloat16(0.0f);
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        wmma::load_matrix_sync(q_frag[s], k_buffer + warp * 64 + s * 16, head_dim);
    }
    __syncthreads();

    if (segment_tiles > 0) {
        qsa_tc_stage_kv_matrix(selected_indices, k_cache, k_buffer,
                               row, batch, kv_head, split_start,
                               selected_count, max_selected, max_seq_len, num_kv_heads, head_dim);
        qsa_cp_async_wait<0>();
    }
    __syncthreads();

    for (int tile = 0; tile < segment_tiles; ++tile) {
        const bool has_next = (tile + 1) < segment_tiles;
        qsa_tc_stage_kv_matrix(selected_indices, v_cache, v_buffer,
                               row, batch, kv_head, split_start + tile * kQsaTcTileKeys,
                               selected_count, max_selected, max_seq_len, num_kv_heads, head_dim);
        qsa_tc_process_tile_phase_a(q_frag,
                                    k_buffer,
                                    tile_scratch, logits, probabilities,
                                    state_max, state_sum, tile_max, tile_sum, state_mix, tile_mix,
                                    split_start + tile * kQsaTcTileKeys,
                                    selected_count, head_dim);
        qsa_cp_async_wait<0>();
        __syncthreads();
        if (has_next) {
            qsa_tc_stage_kv_matrix(selected_indices, k_cache, k_buffer,
                                   row, batch, kv_head, split_start + (tile + 1) * kQsaTcTileKeys,
                                   selected_count, max_selected, max_seq_len, num_kv_heads, head_dim);
        }
        qsa_tc_process_tile_phase_b(v_buffer, probabilities, out_reg, tile_scratch,
                                    state_mix, tile_mix, head_dim);
        if (has_next) {
            qsa_cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int d_it = 0; d_it < 4; ++d_it) {
            const int d0 = warp * 16 + d_it * 64;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int i = lane + sub * 32;
                const int head = i >> 4;
                const int d = d0 + (i & 15);
                const int q_head = kv_head * kQsaTcHeadsPerKv + head;
                const std::size_t q_off =
                    (static_cast<std::size_t>(row) * num_q_heads + q_head) * head_dim + d;
                const float out_bf = __bfloat162float(__float2bfloat16(out_reg[d_it][sub]));
                const float gate_f = __bfloat162float(gate_states[q_off]);
                const float sig_bf = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate_f))));
                attn_out[q_off] = __float2bfloat16(out_bf * sig_bf);
            }
        }
        return;
    }

    const std::size_t partial_stride = static_cast<std::size_t>(head_dim) + 2;
    #pragma unroll
    for (int d_it = 0; d_it < 4; ++d_it) {
        const int d0 = warp * 16 + d_it * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int i = lane + sub * 32;
            const int head = i >> 4;
            const int d = d0 + (i & 15);
            const int q_head = kv_head * kQsaTcHeadsPerKv + head;
            const std::size_t offset =
                ((static_cast<std::size_t>(row) * num_splits + split) * num_q_heads + q_head) * partial_stride;
            partials[offset + 2 + d] = out_reg[d_it][sub];
        }
    }
    if (tid < kQsaTcHeadsPerKv) {
        const int q_head = kv_head * kQsaTcHeadsPerKv + tid;
        const std::size_t offset =
            ((static_cast<std::size_t>(row) * num_splits + split) * num_q_heads + q_head) * partial_stride;
        partials[offset] = state_max[tid];
        partials[offset + 1] = state_sum[tid];
    }
}

__global__ __launch_bounds__(256)
void qsa_sparse_gqa_tc_reduce_kernel(const __nv_bfloat16* __restrict__ gate_states,
                                    const float* __restrict__ partials,
                                    __nv_bfloat16* __restrict__ attn_out,
                                    int rows,
                                    int num_splits,
                                    int num_q_heads,
                                    int head_dim) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t partial_stride = static_cast<std::size_t>(head_dim) + 2;
    const std::size_t output_offset =
        (static_cast<std::size_t>(row) * num_q_heads + q_head) * head_dim;
    __shared__ float sh_reduce[8];
    __shared__ float sh_w[256];
    __shared__ float global_max;
    __shared__ float global_sum;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    float local_max = -INFINITY;
    for (int split = tid; split < num_splits; split += 256) {
        const std::size_t offset =
            ((static_cast<std::size_t>(row) * num_splits + split) * num_q_heads + q_head) * partial_stride;
        if (partials[offset + 1] > 0.0f) {
            local_max = fmaxf(local_max, partials[offset]);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    }
    if (lane == 0) sh_reduce[warp] = local_max;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? sh_reduce[tid] : -INFINITY;
        for (int offset = 16; offset > 0; offset >>= 1) {
            m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, offset));
        }
        if (tid == 0) global_max = m;
    }
    __syncthreads();

    const float gmax = global_max;
    float local_sum = 0.0f;
    if (!isinf(gmax)) {
        for (int split = tid; split < num_splits; split += 256) {
            const std::size_t offset =
                ((static_cast<std::size_t>(row) * num_splits + split) * num_q_heads + q_head) * partial_stride;
            const float partial_sum = partials[offset + 1];
            const float w = (partial_sum > 0.0f) ? (partial_sum * expf(partials[offset] - gmax)) : 0.0f;
            if (split < 256) sh_w[split] = w;
            local_sum += w;
        }
    } else if (tid < 256) {
        sh_w[tid] = 0.0f;
    }
    const float total_sum = block_sum<256>(local_sum, sh_reduce);
    if (tid == 0) global_sum = total_sum;
    __syncthreads();

    const float gsum = global_sum;
    if (num_splits <= 256 && gsum > 0.0f && tid < num_splits) {
        sh_w[tid] /= gsum;
    }
    __syncthreads();

    if (tid < head_dim) {
        float attention = 0.0f;
        if (gsum > 0.0f) {
            if (num_splits <= 256) {
                for (int split = 0; split < num_splits; ++split) {
                    const float w = sh_w[split];
                    if (w != 0.0f) {
                        const std::size_t offset =
                            ((static_cast<std::size_t>(row) * num_splits + split) * num_q_heads + q_head) *
                            partial_stride;
                        attention += w * partials[offset + 2 + tid];
                    }
                }
            } else {
                for (int split = 0; split < num_splits; ++split) {
                    const std::size_t offset =
                        ((static_cast<std::size_t>(row) * num_splits + split) * num_q_heads + q_head) *
                        partial_stride;
                    const float partial_sum = partials[offset + 1];
                    if (partial_sum > 0.0f) {
                        const float weight = partial_sum * expf(partials[offset] - gmax) / gsum;
                        attention += weight * partials[offset + 2 + tid];
                    }
                }
            }
        }
        const __nv_bfloat16 attention_bf16 = __float2bfloat16(attention);
        const float gate = __bfloat162float(gate_states[output_offset + tid]);
        const __nv_bfloat16 sigmoid_bf16 = __float2bfloat16(1.0f / (1.0f + expf(-gate)));
        attn_out[output_offset + tid] =
            __float2bfloat16(__bfloat162float(attention_bf16) * __bfloat162float(sigmoid_bf16));
    }
}
#endif

__global__ __launch_bounds__(256)
void dense_causal_gqa_forward_kernel(const __nv_bfloat16* __restrict__ q_states,
                                     const __nv_bfloat16* __restrict__ gate_states,
                                     const __nv_bfloat16* __restrict__ k_cache,
                                     const __nv_bfloat16* __restrict__ v_cache,
                                     const std::uint8_t* __restrict__ valid_mask,
                                     __nv_bfloat16* __restrict__ attn_out,
                                     int batch_size,
                                     int seq_len,
                                     int past_len,
                                     int max_seq_len,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim) {
    const int tid = static_cast<int>(threadIdx.x);
    const int flat = static_cast<int>(blockIdx.x);
    const int q_head = flat % num_q_heads;
    const int row = flat / num_q_heads;
    const int t = row % seq_len;
    const int b = row / seq_len;
    if (b >= batch_size) return;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;
    const std::size_t q_off = (static_cast<std::size_t>(row) * num_q_heads + q_head) * head_dim;
    const std::size_t kv_batch_head_base =
        (static_cast<std::size_t>(b) * max_seq_len * num_kv_heads + kv_head) * head_dim;
    const std::size_t kv_step_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
    const int visible_len = past_len + t + 1;

    constexpr int kKeysPerTile = 8;
    __shared__ float sh_q[256];
    __shared__ float sh_scores[kKeysPerTile];
    __shared__ float sh_weights[kKeysPerTile];
    __shared__ float sh_running_max;
    __shared__ float sh_running_sum;
    __shared__ float sh_old_scale;
    sh_q[tid] = __bfloat162float(q_states[q_off + tid]);
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float value_acc = 0.0f;

    // Eight warps score separate keys; the online softmax working set stays
    // fixed-size even when the cached context is longer than the QSA budget.
    for (int key_base = 0; key_base < visible_len; key_base += kKeysPerTile) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int key_pos = key_base + warp;
        const bool key_valid = key_pos < visible_len &&
            (valid_mask == nullptr || valid_mask[static_cast<std::size_t>(b) * max_seq_len + key_pos] != 0);
        if (key_valid) {
            const std::size_t kv_off = kv_batch_head_base +
                static_cast<std::size_t>(key_pos) * kv_step_stride;
            float partial = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                partial += sh_q[d] * __bfloat162float(k_cache[kv_off + d]);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            }
            if (lane == 0) {
                sh_scores[warp] = partial * scale;
            }
        } else if (lane == 0) {
            sh_scores[warp] = -INFINITY;
        }
        __syncthreads();

        if (tid == 0) {
            float tile_max = -INFINITY;
            for (int i = 0; i < kKeysPerTile; ++i) {
                tile_max = fmaxf(tile_max, sh_scores[i]);
            }
            if (!isfinite(tile_max)) {
                sh_old_scale = 1.0f;
                for (int i = 0; i < kKeysPerTile; ++i) sh_weights[i] = 0.0f;
            } else {
                const float next_max = fmaxf(running_max, tile_max);
                sh_old_scale = isfinite(running_max) ? expf(running_max - next_max) : 0.0f;
                float tile_sum = 0.0f;
                for (int i = 0; i < kKeysPerTile; ++i) {
                    const float weight = isfinite(sh_scores[i]) ? expf(sh_scores[i] - next_max) : 0.0f;
                    sh_weights[i] = weight;
                    tile_sum += weight;
                }
                running_sum = running_sum * sh_old_scale + tile_sum;
                running_max = next_max;
            }
            sh_running_max = running_max;
            sh_running_sum = running_sum;
        }
        __syncthreads();

        value_acc *= sh_old_scale;
        for (int i = 0; i < kKeysPerTile; ++i) {
            const int key_pos = key_base + i;
            if (key_pos < visible_len && sh_weights[i] != 0.0f) {
                const std::size_t kv_off = kv_batch_head_base +
                    static_cast<std::size_t>(key_pos) * kv_step_stride;
                value_acc += sh_weights[i] * __bfloat162float(v_cache[kv_off + tid]);
            }
        }
        running_max = sh_running_max;
        running_sum = sh_running_sum;
        __syncthreads();
    }

    const float attention = (running_sum > 0.0f) ? value_acc / running_sum : 0.0f;
    const float attention_bf16 = __bfloat162float(__float2bfloat16(attention));
    const float gate = __bfloat162float(gate_states[q_off + tid]);
    const float sigmoid_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate))));
    attn_out[q_off + tid] = __float2bfloat16(attention_bf16 * sigmoid_bf16);
}

__global__ __launch_bounds__(256)
void dense_causal_gqa_splitkv_stage1_kernel(
    const __nv_bfloat16* __restrict__ q_states,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const std::uint8_t* __restrict__ valid_mask,
    float* __restrict__ partial_output,
    float* __restrict__ partial_lse,
    int past_len,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int num_splits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int split = static_cast<int>(blockIdx.x) % num_splits;
    const int head_row = static_cast<int>(blockIdx.x) / num_splits;
    const int q_head = head_row % num_q_heads;
    const int batch = head_row / num_q_heads;
    const int visible_len = past_len + 1;
    const int key_begin = static_cast<int>((static_cast<std::int64_t>(split) * visible_len) / num_splits);
    const int key_end = static_cast<int>((static_cast<std::int64_t>(split + 1) * visible_len) / num_splits);
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const std::size_t q_off = static_cast<std::size_t>(head_row) * head_dim;
    const std::size_t kv_base =
        (static_cast<std::size_t>(batch) * max_seq_len * num_kv_heads + kv_head) * head_dim;
    const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * head_dim;
    const std::size_t partial_base =
        (static_cast<std::size_t>(head_row) * num_splits + split) * head_dim;

    constexpr int kKeysPerTile = 8;
    __shared__ float sh_q[256];
    __shared__ float sh_scores[kKeysPerTile];
    __shared__ float sh_weights[kKeysPerTile];
    __shared__ float sh_running_max;
    __shared__ float sh_running_sum;
    __shared__ float sh_old_scale;
    sh_q[tid] = __bfloat162float(q_states[q_off + tid]);
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float value_acc = 0.0f;
    for (int key_base = key_begin; key_base < key_end; key_base += kKeysPerTile) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int key_pos = key_base + warp;
        const bool key_valid = key_pos < key_end &&
            (valid_mask == nullptr || valid_mask[static_cast<std::size_t>(batch) * max_seq_len + key_pos] != 0);
        if (key_valid) {
            const std::size_t kv_off = kv_base + static_cast<std::size_t>(key_pos) * kv_stride;
            float partial = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                partial += sh_q[d] * __bfloat162float(k_cache[kv_off + d]);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            }
            if (lane == 0) sh_scores[warp] = partial * scale;
        } else if (lane == 0) {
            sh_scores[warp] = -INFINITY;
        }
        __syncthreads();

        if (tid == 0) {
            float tile_max = -INFINITY;
            for (int i = 0; i < kKeysPerTile; ++i) tile_max = fmaxf(tile_max, sh_scores[i]);
            if (!isfinite(tile_max)) {
                sh_old_scale = 1.0f;
                for (int i = 0; i < kKeysPerTile; ++i) sh_weights[i] = 0.0f;
            } else {
                const float next_max = fmaxf(running_max, tile_max);
                sh_old_scale = isfinite(running_max) ? expf(running_max - next_max) : 0.0f;
                float tile_sum = 0.0f;
                for (int i = 0; i < kKeysPerTile; ++i) {
                    const float weight = isfinite(sh_scores[i]) ? expf(sh_scores[i] - next_max) : 0.0f;
                    sh_weights[i] = weight;
                    tile_sum += weight;
                }
                running_sum = running_sum * sh_old_scale + tile_sum;
                running_max = next_max;
            }
            sh_running_max = running_max;
            sh_running_sum = running_sum;
        }
        __syncthreads();

        value_acc *= sh_old_scale;
        for (int i = 0; i < kKeysPerTile; ++i) {
            const int key_pos = key_base + i;
            if (key_pos < key_end && sh_weights[i] != 0.0f) {
                const bool key_valid = valid_mask == nullptr ||
                    valid_mask[static_cast<std::size_t>(batch) * max_seq_len + key_pos] != 0;
                if (key_valid) {
                    const std::size_t kv_off = kv_base + static_cast<std::size_t>(key_pos) * kv_stride;
                    value_acc += sh_weights[i] * __bfloat162float(v_cache[kv_off + tid]);
                }
            }
        }
        running_max = sh_running_max;
        running_sum = sh_running_sum;
        __syncthreads();
    }

    partial_output[partial_base + tid] = running_sum > 0.0f ? value_acc / running_sum : 0.0f;
    if (tid == 0) {
        partial_lse[static_cast<std::size_t>(head_row) * num_splits + split] =
            running_sum > 0.0f ? running_max + logf(running_sum) : -INFINITY;
    }
}

__global__ __launch_bounds__(256)
void dense_causal_gqa_splitkv_reduce_kernel(
    const __nv_bfloat16* __restrict__ gate_states,
    const float* __restrict__ partial_output,
    const float* __restrict__ partial_lse,
    __nv_bfloat16* __restrict__ attn_out,
    int head_dim,
    int num_splits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int head_row = static_cast<int>(blockIdx.x);
    const std::size_t lse_base = static_cast<std::size_t>(head_row) * num_splits;
    const std::size_t out_base = static_cast<std::size_t>(head_row) * head_dim;
    __shared__ float sh_max;
    __shared__ float sh_denom;
    if (tid == 0) {
        float max_lse = -INFINITY;
        for (int split = 0; split < num_splits; ++split) {
            max_lse = fmaxf(max_lse, partial_lse[lse_base + split]);
        }
        float denom = 0.0f;
        if (isfinite(max_lse)) {
            for (int split = 0; split < num_splits; ++split) {
                const float lse = partial_lse[lse_base + split];
                if (isfinite(lse)) denom += expf(lse - max_lse);
            }
        }
        sh_max = max_lse;
        sh_denom = denom;
    }
    __syncthreads();

    float value = 0.0f;
    if (sh_denom > 0.0f) {
        for (int split = 0; split < num_splits; ++split) {
            const float lse = partial_lse[lse_base + split];
            if (isfinite(lse)) {
                const float weight = expf(lse - sh_max);
                const std::size_t partial_base =
                    (static_cast<std::size_t>(head_row) * num_splits + split) * head_dim;
                value += weight * partial_output[partial_base + tid];
            }
        }
        value /= sh_denom;
    }
    const float attention_bf16 = __bfloat162float(__float2bfloat16(value));
    const float gate = __bfloat162float(gate_states[out_base + tid]);
    const float sigmoid_bf16 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-gate))));
    attn_out[out_base + tid] = __float2bfloat16(attention_bf16 * sigmoid_bf16);
}

}  // namespace

#if defined(HOMEENGINE_QSA_PHASE0_CAPTURE)
void qsa_phase0_set_pass(int pass_index) noexcept {
    g_qsa_phase0_pass = pass_index;
}
#endif

std::size_t qsa_sparse_gqa_tc_workspace_bytes(int max_rows,
                                             int max_selected,
                                             int num_q_heads,
                                             int head_dim) {
    if (max_rows <= 0 || max_selected <= 0 || num_q_heads <= 0 || head_dim != 256) {
        throw std::invalid_argument("QSA Tensor Core workspace requires positive rows, selected keys, heads, and head_dim=256");
    }
    const int key_tiles = (max_selected + kQsaTcTileKeys - 1) / kQsaTcTileKeys;
    const int rows_to_check = std::min(max_rows, kQsaTcTargetCtas);
    std::size_t max_row_split_slots = static_cast<std::size_t>(max_rows);
    for (int rows = 1; rows <= rows_to_check; ++rows) {
        const int splits = std::min(key_tiles, (kQsaTcTargetCtas + rows - 1) / rows);
        max_row_split_slots = std::max(max_row_split_slots,
                                      static_cast<std::size_t>(rows) * splits);
    }
    return max_row_split_slots * static_cast<std::size_t>(num_q_heads) *
           static_cast<std::size_t>(head_dim + 2) * sizeof(float);
}

bool qsa_paged_state_enabled() noexcept {
    // On by default: the step driver materialises a row's caches before every launch, so the
    // mapping is always ahead of the kernels that read it, replay included. `0` pins the eager
    // allocation, which is what a run is compared against.
    static const bool enabled = [] {
        const char* value = std::getenv("HOMEENGINE_QSA_PAGED_STATE");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

// ---------------------------------------------------------------------------------------------
// QsaPagedArena
// ---------------------------------------------------------------------------------------------

void QsaPagedArena::adopt(int device, cuda::DeviceTensor& tensor, int batch,
                          std::size_t bytes_per_token, std::size_t unit_tokens,
                          safetensors::DType dtype, const std::vector<std::int64_t>& shape) {
    if (bytes_per_token == 0 || unit_tokens == 0) {
        throw std::invalid_argument("QsaPagedArena::adopt requires a non-zero token stride");
    }
    const std::size_t row_bytes = cuda::checked_tensor_bytes(dtype, shape) /
                                  static_cast<std::size_t>(batch);
    auto pages = cuda::PageMappedRows::reserve(device, batch, row_bytes);
    Entry entry;
    entry.bytes_per_token = bytes_per_token;
    entry.unit_tokens = unit_tokens;
    entry.capacity_tokens = static_cast<int>(row_bytes / bytes_per_token);
    entry.pages = std::move(pages);
    entry.base = entry.pages.data();
    tensor = cuda::DeviceTensor::borrow(entry.pages.data(), entry.pages.device(), dtype, shape);
    entries_.push_back(std::move(entry));
}

int QsaPagedArena::grow_row_bytes(int row, std::size_t bytes, cudaStream_t stream) {
    if (entries_.empty() || bytes == 0) return 0;
    int mapped = 0;
    for (auto& entry : entries_) {
        mapped += entry.pages.grow_row(row, bytes, stream);
    }
    return mapped;
}

int QsaPagedArena::grow_row(int row, int tokens, cudaStream_t stream) {
    if (entries_.empty() || tokens <= 0) return 0;
    int mapped = 0;
    for (auto& entry : entries_) {
        const std::size_t units = (static_cast<std::size_t>(tokens) + entry.unit_tokens - 1) /
                                  entry.unit_tokens;
        const std::size_t wanted_tokens = std::min<std::size_t>(
            units * entry.unit_tokens, static_cast<std::size_t>(entry.capacity_tokens));
        mapped += entry.pages.grow_row(row, wanted_tokens * entry.bytes_per_token, stream);
    }
    return mapped;
}

bool QsaPagedArena::matches(const QsaPagedArena& src) const noexcept {
    if (entries_.size() != src.entries_.size()) return false;
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        const auto& mine = entries_[i];
        const auto& theirs = src.entries_[i];
        // A page of one row has to cover the tokens a page of the other covers, or the chunks can
        // be moved but the row would mean something else afterwards. That is the token stride and
        // the block a family is written in; the declared window only decides how many pages a row
        // can address, which the move checks against the extent it is actually moving.
        if (mine.bytes_per_token != theirs.bytes_per_token) return false;
        if (mine.unit_tokens != theirs.unit_tokens) return false;
        if (mine.pages.device() != theirs.pages.device()) return false;
    }
    return true;
}

int QsaPagedArena::transfer_row_from(QsaPagedArena& src, int src_row, int dst_row,
                                     cudaStream_t stream) {
    if (!matches(src)) {
        throw std::invalid_argument(
            "QsaPagedArena::transfer_row_from: the two arenas do not hold the same families");
    }
    // Plan before anything moves. A page move cannot fail once the destination is known to address
    // the source's extent, so the families that can be refused are refused here, with both rows
    // still exactly as they were.
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        const std::size_t pages = src.entries_[i].pages.row_mapped_pages(src_row);
        if (pages == 0) continue;
        if (pages > entries_[i].pages.pages_per_row()) {
            throw std::invalid_argument(
                "QsaPagedArena::transfer_row_from: family " + std::to_string(i) + " holds " +
                std::to_string(pages) + " pages and the destination row addresses " +
                std::to_string(entries_[i].pages.pages_per_row()));
        }
    }
    int moved = 0;
    std::size_t done = 0;
    try {
        for (; done < entries_.size(); ++done) {
            moved += entries_[done].pages.transfer_row_from(src.entries_[done].pages, src_row,
                                                            dst_row, stream);
        }
    } catch (...) {
        // The families before the one that failed have to come back, in reverse order, or the row
        // they landed on answers with two sequences' caches at once. This is the only path where
        // the source is not what it was when the call started, so it is also the only one that has
        // to move anything twice.
        for (std::size_t undo = done; undo-- > 0;) {
            try {
                src.entries_[undo].pages.transfer_row_from(entries_[undo].pages, dst_row, src_row,
                                                           stream);
            } catch (...) {
                // Nothing better is available: the move is already failing and a row that cannot
                // be put back must not hide the reason it could not be moved.
            }
        }
        throw;
    }
    return moved;
}

int QsaPagedArena::row_mapped_tokens(int row) const noexcept {    int tokens = INT_MAX;
    for (const auto& entry : entries_) {
        const auto bytes = entry.pages.row_mapped_bytes(row);
        tokens = std::min(tokens, static_cast<int>(bytes / entry.bytes_per_token));
    }
    return entries_.empty() ? 0 : tokens;
}

bool QsaPagedArena::owns(const cuda::DeviceTensor& tensor) const noexcept {
    const void* base = tensor.data();
    for (const auto& entry : entries_) {
        if (entry.base == base) return true;
    }
    return false;
}

std::size_t QsaPagedArena::row_mapped_bytes(const cuda::DeviceTensor& tensor, int row) const {
    const void* base = tensor.data();
    for (const auto& entry : entries_) {
        if (entry.base == base) return entry.pages.row_mapped_bytes(row);
    }
    return 0;
}

void QsaPagedArena::release_row(int row, cudaStream_t stream) {
    for (auto& entry : entries_) {
        entry.pages.release_row(row, stream);
    }
}

void QsaPagedArena::release_all(cudaStream_t stream) {
    for (auto& entry : entries_) {
        entry.pages.release_all(stream);
    }
}

std::size_t QsaPagedArena::reserved_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& entry : entries_) {
        total += entry.pages.row_bytes() * static_cast<std::size_t>(entry.pages.rows());
    }
    return total;
}

std::size_t QsaPagedArena::mapped_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& entry : entries_) {
        total += entry.pages.mapped_bytes();
    }
    return total;
}

int QsaPagedArena::rows() const noexcept {
    return entries_.empty() ? 0 : entries_.front().pages.rows();
}

bool qsa_kv_k8v8_enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("HOMEENGINE_QSA_KV_K8V8");
        return !(value && value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

std::shared_ptr<QsaRopeTables> QsaRopeTables::make(cuda::DeviceBufferPool& pool,
                                                   int batch,
                                                   int max_seq,
                                                   const QsaAttentionConfig& cfg) {
    if (batch <= 0 || max_seq <= 0) {
        throw std::invalid_argument("QsaRopeTables::make requires batch > 0 and max_seq > 0");
    }
    auto tables = std::make_shared<QsaRopeTables>();
    tables->batch_size = batch;
    tables->max_seq_len = max_seq;
    const std::vector<std::int64_t> shape{batch, max_seq, cfg.half_rotary_dim()};
    const std::size_t row_bytes = cuda::checked_tensor_bytes(safetensors::DType::BF16, shape) /
                                  static_cast<std::size_t>(batch);
    // 64 B a position, and a row only ever reads the prefix its own cursor has written, so the
    // table pages exactly like a cache family does.
    const std::size_t granularity =
        qsa_paged_state_enabled() ? cuda::device_page_granularity(pool.device()) : 0;
    if (granularity != 0 && row_bytes % granularity == 0) {
        const std::size_t per_token = row_bytes / static_cast<std::size_t>(max_seq);
        tables->paged.adopt(pool.device(), tables->pos_cos, batch, per_token, 1,
                            safetensors::DType::BF16, shape);
        tables->paged.adopt(pool.device(), tables->pos_sin, batch, per_token, 1,
                            safetensors::DType::BF16, shape);
    } else {
        tables->pos_cos = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, shape);
        tables->pos_sin = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, shape);
    }
    return tables;
}

void QsaRopeTables::reset(cudaStream_t stream) {
    if (!written_) return;
    if (!pos_cos || !pos_sin) {
        throw std::logic_error("QsaRopeTables::reset called on unallocated tables");
    }
    cuda::DeviceGuard guard(pos_cos.device());
    if (paged.enabled()) {
        // The tables are cleared by the same rule as a cache family: a page that is about to be
        // unmapped does not need zeroing, and mapping it again zeroes it.
        paged.release_all(stream);
        written_ = false;
        return;
    }
    for (auto* table : {&pos_cos, &pos_sin}) {
        // A paged table is only backed where a row has got to, and touching the rest faults
        // rather than zeroing. Resetting a row's table from outside its cursor is the caller's
        // business anyway: the forward that reads a position is the one that writes it.
        const int rows = batch_size;
        for (int row = 0; row < rows; ++row) {
            const std::size_t bytes = paged.enabled() ? paged.row_mapped_bytes(*table, row)
                                                      : table->byte_size() / static_cast<std::size_t>(rows);
            if (bytes == 0) continue;
            auto* address = static_cast<char*>(table->data()) +
                            static_cast<std::size_t>(row) *
                                (table->byte_size() / static_cast<std::size_t>(rows));
            if (stream != nullptr) {
                cuda::cuda_check(cudaMemsetAsync(address, 0, bytes, stream),
                                 "reset shared rope table");
            } else {
                cuda::cuda_check(cudaMemset(address, 0, bytes), "reset shared rope table");
            }
        }
    }
    written_ = false;
}

void QsaLayerState::allocate(cuda::DeviceBufferPool& pool,
                             int batch,
                             int max_seq,
                             const QsaAttentionConfig& cfg,
                             std::shared_ptr<QsaRopeTables> shared) {
    if (batch <= 0 || max_seq <= 0) {
        throw std::invalid_argument("QsaLayerState::allocate requires batch > 0 and max_seq > 0");
    }
    batch_size = batch;
    max_seq_len = max_seq;
    row_all_valid.assign(static_cast<std::size_t>(batch), 1);
    row_cursor_synced.assign(static_cast<std::size_t>(batch), 0);
    row_pooled_blocks.assign(static_cast<std::size_t>(batch), 0);
    const bool native_k8v8 = qsa_kv_k8v8_enabled();
    if (native_k8v8 && qsa_k8v8_enabled()) {
        throw std::invalid_argument("native QSA K8V8 and legacy simulation cannot be enabled together");
    }
    if (native_k8v8 && (cfg.num_attention_heads != 8 || cfg.num_key_value_heads != 1 ||
                        cfg.head_dim != 256 || cfg.rotary_dim() != 64 ||
                        cfg.indexer_block_size != 4 || cfg.indexer_topk_blocks != 512)) {
        throw std::invalid_argument("native QSA K8V8 requires Qwen4 TP=2 attention geometry");
    }
    // The tables are taken after the configuration is validated, so a rejected geometry still
    // allocates nothing, and a shared table is checked before the pool hands anything out.
    rope = shared ? std::move(shared) : QsaRopeTables::make(pool, batch, max_seq, cfg);
    if (rope->batch_size != batch || rope->max_seq_len != max_seq) {
        throw std::invalid_argument(
            "QsaLayerState::allocate: shared RoPE table geometry does not match the state");
    }
    // A resident family is page-mapped when one row of it is a whole number of driver pages, and
    // allocated eagerly otherwise. A family that is not page-aligned keeps the bytes it had: it is
    // at most a few pages a row, so it is not what makes a 512K window impossible.
    const std::size_t granularity =
        qsa_paged_state_enabled() ? cuda::device_page_granularity(pool.device()) : 0;
    auto resident = [&](cuda::DeviceTensor& tensor, safetensors::DType dtype,
                        const std::vector<std::int64_t>& shape, std::size_t unit_tokens) {
        const std::size_t row_bytes = cuda::checked_tensor_bytes(dtype, shape) /
                                      static_cast<std::size_t>(batch);
        if (granularity != 0 && row_bytes % granularity == 0 &&
            row_bytes % static_cast<std::size_t>(max_seq) == 0) {
            paged.adopt(pool.device(), tensor, batch, row_bytes / static_cast<std::size_t>(max_seq),
                        unit_tokens, dtype, shape);
        } else {
            tensor = cuda::DeviceTensor::allocate(pool, dtype, shape);
        }
    };
    const int kv = cfg.num_key_value_heads;
    if (!native_k8v8) {
        resident(k_cache, safetensors::DType::BF16, {batch, max_seq, kv, cfg.head_dim}, 1);
        resident(v_cache, safetensors::DType::BF16, {batch, max_seq, kv, cfg.head_dim}, 1);
    }
    resident(indexer_k_cache, safetensors::DType::BF16, {batch, max_seq, cfg.indexer_head_dim}, 1);
    const int max_blocks = std::max(1, max_seq / cfg.indexer_block_size);
    // The pooled indexer keys are written one whole block at a time, so growth rounds up to the
    // block the cursor lands in rather than to the token.
    resident(block_keys, safetensors::DType::BF16, {batch, max_blocks, cfg.indexer_head_dim},
             static_cast<std::size_t>(cfg.indexer_block_size));
    valid_mask = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::U8, {batch, max_seq});
    // One cursor per batch row so sequences of different lengths share a launch.
    d_past_len = cuda::DeviceTensor::allocate(
        pool, safetensors::DType::I32, {batch});
    if (batch > 1) row_seq_len.assign(static_cast<std::size_t>(batch), 0);
    if (native_k8v8 || qsa_k8v8_enabled()) {
        resident(k8_cache, safetensors::DType::I8, {batch, max_seq, kv, cfg.head_dim}, 1);
        resident(k8_scales, safetensors::DType::F16, {batch, max_seq, kv, 4}, 1);
        resident(v8_cache, safetensors::DType::I8, {batch, max_seq, kv, cfg.head_dim}, 1);
        resident(v8_scales, safetensors::DType::F16, {batch, max_seq, kv, 1}, 1);
    }
    if (native_k8v8) {
        k_bf16_prefix = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::BF16,
            {batch, kPrefixBf16Cap, cfg.num_key_value_heads, cfg.head_dim});
        v_bf16_prefix = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::BF16,
            {batch, kPrefixBf16Cap, cfg.num_key_value_heads, cfg.head_dim});
    }
    reset(nullptr);
}

void QsaLayerState::reset(cudaStream_t stream) {
    if ((!qsa_kv_k8v8_enabled() && (!k_cache || !v_cache)) ||
        (qsa_kv_k8v8_enabled() && (!k8_cache || !k8_scales || !v8_cache || !v8_scales)) ||
        (qsa_kv_k8v8_enabled() && (!k_bf16_prefix || !v_bf16_prefix)) ||
        !indexer_k_cache || !block_keys || !rope ||
        !valid_mask || !d_past_len) {
        throw std::logic_error("QsaLayerState::reset called on unallocated state");
    }
    cuda::DeviceGuard guard(indexer_k_cache.device());
    auto zero_buf = [&](cuda::DeviceTensor& t, const char* name) {
        // A page-mapped family is not cleared here: its pages are about to go back to the pool,
        // and whatever maps them next zeroes them on the way in. Clearing a page nobody will read
        // is work with no result, and the memset would have to complete before the unmap.
        if (paged.owns(t)) return;
        // An eager tensor is reused in place and is only backed where it was allocated, so the
        // extent still comes from the mapping rather than from the shape.
        const std::size_t row_bytes = t.byte_size() / static_cast<std::size_t>(t.shape()[0]);
        for (int row = 0; row < batch_size; ++row) {
            const std::size_t bytes = row_mapped_bytes(t, row);
            if (bytes == 0) continue;
            auto* address = static_cast<char*>(t.data()) +
                            static_cast<std::size_t>(row) * row_bytes;
            if (stream != nullptr) {
                cuda::cuda_check(cudaMemsetAsync(address, 0, bytes, stream), name);
            } else {
                cuda::cuda_check(cudaMemset(address, 0, bytes), name);
            }
        }
    };
    // A reset is a state set going back to no history at all, so the pages a row holds go back to
    // the pool here rather than at the next admit: that is the reuse path. This waits on the
    // stream, because the work queued against these rows may still be reading them.
    paged.release_all(stream);
    if (k_cache) zero_buf(k_cache, "reset qsa k_cache");
    if (v_cache) zero_buf(v_cache, "reset qsa v_cache");
    zero_buf(indexer_k_cache, "reset qsa indexer_k_cache");
    zero_buf(block_keys, "reset qsa block_keys");
    rope->reset(stream);
    zero_buf(valid_mask, "reset qsa valid_mask");
    zero_buf(d_past_len, "reset qsa d_past_len");
    std::fill(row_seq_len.begin(), row_seq_len.end(), 0);
    if (k8_cache) {
        zero_buf(k8_cache, "reset qsa k8_cache");
        zero_buf(k8_scales, "reset qsa k8_scales");
        zero_buf(v8_cache, "reset qsa v8_cache");
        zero_buf(v8_scales, "reset qsa v8_scales");
    }
    if (k_bf16_prefix) zero_buf(k_bf16_prefix, "reset qsa k_bf16_prefix");
    if (v_bf16_prefix) zero_buf(v_bf16_prefix, "reset qsa v_bf16_prefix");
    current_seq_len = 0;
    std::fill(row_pooled_blocks.begin(), row_pooled_blocks.end(), 0);
    std::fill(row_all_valid.begin(), row_all_valid.end(), 1);
    std::fill(row_cursor_synced.begin(), row_cursor_synced.end(), 1);
}

int QsaLayerState::row_length(int row) const noexcept {
    if (row_seq_len.empty()) return current_seq_len;
    if (row < 0 || row >= static_cast<int>(row_seq_len.size())) return current_seq_len;
    return row_seq_len[static_cast<std::size_t>(row)];
}

int QsaLayerState::grow_for_step(int tokens_per_row, int rows, cudaStream_t stream,
                                 bool allow_grow) {
    if (!paged.enabled() || tokens_per_row <= 0) return 0;
    const int bounded = rows <= 0 ? batch_size : std::min(rows, batch_size);
    int mapped = 0;
    for (int row = 0; row < bounded; ++row) {
        const int reach = row_length(row) + tokens_per_row;
        if (!allow_grow) {
            if (paged.row_mapped_tokens(row) < reach) {
                throw std::logic_error(
                    "QSA page mapping is behind a capture: row " + std::to_string(row) + " needs " +
                    std::to_string(reach) + " tokens and holds " +
                    std::to_string(paged.row_mapped_tokens(row)));
            }
            continue;
        }
        mapped += grow_row(row, reach, stream);
        // The M-RoPE table is a function of the positions of a row, so it grows with the same
        // cursor. It is shared by every QSA layer of the state set, so the first layer through maps
        // it and the other nine find the pages already there.
        if (rope) mapped += rope->grow_row(row, reach, stream);
    }
    return mapped;
}

void QsaLayerState::grow_row_bytes(int row, std::size_t bytes, cudaStream_t stream) {
    if (!paged.enabled() || bytes == 0) return;
    if (row < 0 || row >= batch_size) return;
    paged.grow_row_bytes(row, bytes, stream);
}

int QsaLayerState::grow_row(int row, int tokens, cudaStream_t stream) {
    if (!paged.enabled() || tokens <= 0) return 0;
    if (row < 0 || row >= batch_size) return 0;
    return paged.grow_row(row, std::min(tokens, max_seq_len), stream);
}

std::size_t QsaLayerState::row_mapped_bytes(const cuda::DeviceTensor& tensor, int row) const {
    // A page-mapped family answers from its mapping even when the answer is zero: zero here means
    // "this row has not been grown", not "this tensor is eagerly allocated".
    if (paged.owns(tensor)) return paged.row_mapped_bytes(tensor, row);
    const auto& shape = tensor.shape();
    if (!tensor || shape.empty() || shape[0] <= 0) return 0;
    if (row < 0 || row >= static_cast<int>(shape[0])) return 0;
    return tensor.byte_size() / static_cast<std::size_t>(shape[0]);
}

void QsaLayerState::release_row(int row, cudaStream_t stream) {
    if (paged.enabled()) paged.release_row(row, stream);
}

std::size_t QsaLayerState::resident_bytes() const noexcept {
    // What this state holds right now: the pages its rows have mapped, plus every tensor that was
    // allocated eagerly because its row is not a whole number of driver pages.
    std::size_t total = paged.mapped_bytes();
    for (const auto* tensor : {&k_cache, &v_cache, &k8_cache, &k8_scales, &v8_cache, &v8_scales,
                               &k_bf16_prefix, &v_bf16_prefix, &indexer_k_cache, &block_keys,
                               &valid_mask, &d_past_len}) {
        if (!*tensor) continue;
        if (paged.owns(*tensor)) continue;
        total += tensor->byte_size();
    }
    return total;
}

std::size_t QsaLayerState::declared_row_bytes() const noexcept {
    // What one row costs when it is paid for up front, which is the number a 512K window makes
    // impossible and the number paging replaces with an occupancy.
    std::size_t total = 0;
    for (const auto* tensor : {&k_cache, &v_cache, &k8_cache, &k8_scales, &v8_cache, &v8_scales,
                               &k_bf16_prefix, &v_bf16_prefix, &indexer_k_cache, &block_keys,
                               &valid_mask, &d_past_len}) {
        if (!*tensor) continue;
        const auto& shape = tensor->shape();
        if (shape.empty() || shape[0] <= 0) continue;
        total += tensor->byte_size() / static_cast<std::size_t>(shape[0]);
    }
    return total;
}

std::size_t QsaLayerState::mapped_bytes() const noexcept { return paged.mapped_bytes(); }

void compute_rope_inv_freq_and_scale(int rotary_dim,
                                     const RopeScalingParams& params,
                                     std::vector<float>& out_inv_freq,
                                     float& out_attention_factor) {
    if (rotary_dim <= 0 || rotary_dim % 2 != 0) {
        throw std::invalid_argument("compute_rope_inv_freq_and_scale requires positive even rotary_dim");
    }
    const int half_rot = rotary_dim / 2;
    out_inv_freq.resize(static_cast<std::size_t>(half_rot));
    out_attention_factor = 1.0f;

    if (params.rope_type == RopeType::Default) {
        for (int j = 0; j < half_rot; ++j) {
            const float pos_freq = std::pow(static_cast<float>(params.rope_theta),
                                            static_cast<float>(2 * j) / static_cast<float>(rotary_dim));
            out_inv_freq[static_cast<std::size_t>(j)] = 1.0f / pos_freq;
        }
        return;
    }

    if (params.factor <= 0.0f || params.original_max_position_embeddings <= 0) {
        throw std::invalid_argument("YaRN requires positive factor and original_max_position_embeddings");
    }
    constexpr double kPi = 3.14159265358979323846;
    auto find_cdim = [&](float num_rot) -> float {
        return static_cast<float>(
            (static_cast<double>(rotary_dim) *
             std::log(static_cast<double>(params.original_max_position_embeddings) /
                      (static_cast<double>(num_rot) * 2.0 * kPi))) /
            (2.0 * std::log(params.rope_theta)));
    };
    float low = find_cdim(params.beta_fast);
    float high = find_cdim(params.beta_slow);
    if (params.truncate) {
        low = std::floor(low);
        high = std::ceil(high);
    }
    low = std::max(low, 0.0f);
    high = std::min(high, static_cast<float>(rotary_dim - 1));
    if (low == high) {
        high += 0.001f;
    }

    for (int j = 0; j < half_rot; ++j) {
        const float pos_freq = std::pow(static_cast<float>(params.rope_theta),
                                        static_cast<float>(2 * j) / static_cast<float>(rotary_dim));
        const float inv_ext = 1.0f / pos_freq;
        const float inv_int = 1.0f / (params.factor * pos_freq);
        const float ramp = std::min(std::max((static_cast<float>(j) - low) / (high - low), 0.0f), 1.0f);
        const float ext_factor = 1.0f - ramp;
        out_inv_freq[static_cast<std::size_t>(j)] =
            inv_int * (1.0f - ext_factor) + inv_ext * ext_factor;
    }

    if (params.attention_factor_override > 0.0f) {
        out_attention_factor = params.attention_factor_override;
    } else if (params.factor > 1.0f) {
        out_attention_factor = static_cast<float>(0.1 * std::log(static_cast<double>(params.factor)) + 1.0);
    }
}

void launch_compute_mrope_cos_sin(const std::int64_t* position_ids_3bt_dev,
                                  void* pos_cos_bf16,
                                  void* pos_sin_bf16,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int rotary_dim,
                                  double rope_theta,
                                  cudaStream_t stream,
                                  const int* d_past_len,
                                  int rewind_positions) {
    RopeScalingParams params;
    params.rope_type = RopeType::Default;
    params.rope_theta = rope_theta;
    launch_compute_mrope_cos_sin(position_ids_3bt_dev, pos_cos_bf16, pos_sin_bf16,
                                 batch_size, seq_len, past_len, max_seq_len,
                                 rotary_dim, params, stream, d_past_len, rewind_positions);
}

void launch_compute_mrope_cos_sin(const std::int64_t* position_ids_3bt_dev,
                                  void* pos_cos_bf16,
                                  void* pos_sin_bf16,
                                  int batch_size,
                                  int seq_len,
                                  int past_len,
                                  int max_seq_len,
                                  int rotary_dim,
                                  const RopeScalingParams& rope_params,
                                  cudaStream_t stream,
                                  const int* d_past_len,
                                  int rewind_positions) {
    const int half_rot = rotary_dim / 2;
    if (half_rot <= 0 || half_rot > 64) {
        throw std::invalid_argument("compute_mrope_cos_sin supports 0 < half_rotary <= 64");
    }
    if (rope_params.rope_type == RopeType::Yarn &&
        (rope_params.factor <= 0.0f || rope_params.original_max_position_embeddings <= 0)) {
        throw std::invalid_argument("compute_mrope_cos_sin YaRN requires positive factor and original_max_position_embeddings");
    }
    // A per-position id list describes this step and has no entry for a position the step does
    // not carry, so a rewind there would have to invent one. Only the sequential form rewinds.
    const int rewind = (position_ids_3bt_dev == nullptr && rewind_positions > 0 && seq_len > 0)
                           ? std::min(rewind_positions, max_seq_len)
                           : 0;
    const dim3 grid(static_cast<unsigned int>(seq_len + rewind),
                    static_cast<unsigned int>(batch_size));
    const dim3 block(static_cast<unsigned int>(half_rot <= 32 ? 32 : 64));
    compute_mrope_cos_sin_kernel<<<grid, block, 0, stream>>>(
        position_ids_3bt_dev,
        static_cast<__nv_bfloat16*>(pos_cos_bf16),
        static_cast<__nv_bfloat16*>(pos_sin_bf16),
        batch_size,
        seq_len,
        past_len,
        max_seq_len,
        rotary_dim,
        rope_params,
        d_past_len,
        rewind);
    cuda::cuda_check(cudaGetLastError(), "compute_mrope_cos_sin_kernel");
}

void launch_update_valid_mask(std::uint8_t* valid_mask_u8,
                              const std::uint8_t* step_valid_mask_u8,
                              int batch_size,
                              int seq_len,
                              int past_len,
                              int max_seq_len,
                              cudaStream_t stream,
                              const int* d_past_len) {
    const dim3 grid(static_cast<unsigned int>((seq_len + 255) / 256),
                    static_cast<unsigned int>(batch_size));
    update_valid_mask_kernel<<<grid, 256, 0, stream>>>(
        valid_mask_u8,
        step_valid_mask_u8,
        batch_size,
        seq_len,
        past_len,
        max_seq_len,
        d_past_len);
    cuda::cuda_check(cudaGetLastError(), "update_valid_mask_kernel");
}

void launch_qsa_indexer_prep_q_cache_k(const void* index_qk_bf16,
                                       const void* q_layernorm_w_bf16,
                                       const void* pos_cos_bf16,
                                       const void* pos_sin_bf16,
                                       void* idx_q_out_bf16,
                                       void* indexer_k_cache_bf16,
                                       int batch_size,
                                       int seq_len,
                                       int past_len,
                                       int max_seq_len,
                                       int num_idx_heads,
                                       int idx_head_dim,
                                       int rotary_dim,
                                       float eps,
                                       cudaStream_t stream,
                                       const int* d_past_len) {
    if (idx_head_dim != 128) {
        throw std::invalid_argument("qsa_indexer_prep_q_cache_k requires idx_head_dim == 128");
    }
    const int m = batch_size * seq_len;
    const dim3 grid(static_cast<unsigned int>(num_idx_heads + 1), static_cast<unsigned int>(m));
    qsa_indexer_prep_q_cache_k_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(index_qk_bf16),
        static_cast<const __nv_bfloat16*>(q_layernorm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(idx_q_out_bf16),
        static_cast<__nv_bfloat16*>(indexer_k_cache_bf16),
        seq_len,
        past_len,
        max_seq_len,
        num_idx_heads,
        idx_head_dim,
        rotary_dim,
        eps,
        d_past_len);
    cuda::cuda_check(cudaGetLastError(), "qsa_indexer_prep_q_cache_k_kernel");
}

void launch_qsa_compact_valid_positions(const std::uint8_t* valid_mask_u8,
                                        std::int32_t* vis_pos_i32,
                                        std::int32_t* vis_prefix_i32,
                                        std::int32_t* total_vis_per_batch_i32,
                                        int batch_size,
                                        int total_kv_len,
                                        int max_seq_len,
                                        cudaStream_t stream) {
    qsa_compact_valid_positions_kernel<<<batch_size, 256, 0, stream>>>(
        valid_mask_u8,
        vis_pos_i32,
        vis_prefix_i32,
        total_vis_per_batch_i32,
        total_kv_len,
        max_seq_len);
    cuda::cuda_check(cudaGetLastError(), "qsa_compact_valid_positions_kernel");
}

void launch_qsa_pool_blocks(const void* indexer_k_cache_bf16,
                            const void* k_layernorm_w_bf16,
                            const void* pos_cos_bf16,
                            const void* pos_sin_bf16,
                            const std::int32_t* vis_pos_i32,
                            const std::int32_t* total_vis_per_batch_i32,
                            void* block_keys_bf16,
                            int batch_size,
                            int total_kv_len,
                            int max_seq_len,
                            int max_blocks,
                            int idx_head_dim,
                            int rotary_dim,
                            int block_size,
                            float eps,
                            cudaStream_t stream,
                            int start_block) {
    if (idx_head_dim != 128) {
        throw std::invalid_argument("qsa_pool_blocks requires idx_head_dim == 128");
    }
    const int upper_blocks = total_kv_len / block_size;
    const int safe_start = std::max(0, start_block);
    const int num_new_blocks = upper_blocks - safe_start;
    if (num_new_blocks <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned int>(num_new_blocks), static_cast<unsigned int>(batch_size));
    qsa_pool_blocks_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(indexer_k_cache_bf16),
        static_cast<const __nv_bfloat16*>(k_layernorm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        vis_pos_i32,
        total_vis_per_batch_i32,
        static_cast<__nv_bfloat16*>(block_keys_bf16),
        total_kv_len,
        safe_start,
        max_seq_len,
        max_blocks,
        idx_head_dim,
        rotary_dim,
        block_size,
        eps);
    cuda::cuda_check(cudaGetLastError(), "qsa_pool_blocks_kernel");
}

void launch_qsa_pool_block_m1(const void* indexer_k_cache_bf16,
                              const void* k_layernorm_w_bf16,
                              const void* pos_cos_bf16,
                              const void* pos_sin_bf16,
                              void* block_keys_bf16,
                              const int* d_past_len,
                              int max_seq_len,
                              int max_blocks,
                              int idx_head_dim,
                              int rotary_dim,
                              int block_size,
                              float eps,
                              cudaStream_t stream,
                              int batch_size,
                              int seq_len) {
    if (idx_head_dim != 128) {
        throw std::invalid_argument("qsa_pool_block_m1 requires idx_head_dim == 128");
    }
    if (batch_size <= 0 || seq_len <= 0) {
        throw std::invalid_argument("qsa_pool_block_m1 requires batch_size > 0 and seq_len > 0");
    }
    const int blocks_per_step = (seq_len + block_size - 1) / block_size;
    qsa_pool_block_m1_kernel<<<dim3(blocks_per_step, batch_size), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(indexer_k_cache_bf16),
        static_cast<const __nv_bfloat16*>(k_layernorm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(block_keys_bf16),
        d_past_len,
        max_seq_len,
        max_blocks,
        idx_head_dim,
        rotary_dim,
        block_size,
        eps,
        seq_len);
    cuda::cuda_check(cudaGetLastError(), "qsa_pool_block_m1_kernel");
}

void launch_qsa_set_past_len(int* d_past_len, int value, cudaStream_t stream) {
    qsa_set_past_len_kernel<<<1, 1, 0, stream>>>(d_past_len, value);
    cuda::cuda_check(cudaGetLastError(), "qsa_set_past_len_kernel");
}

void launch_qsa_set_row_past_len(int* d_past_len, int row, int value, cudaStream_t stream) {
    if (row < 0) throw std::invalid_argument("qsa_set_row_past_len requires row >= 0");
    qsa_set_row_past_len_kernel<<<1, 1, 0, stream>>>(d_past_len + row, value);
    cuda::cuda_check(cudaGetLastError(), "qsa_set_row_past_len_kernel");
}

void launch_qsa_advance_past_len(int* d_past_len, int delta, cudaStream_t stream, int rows) {
    if (rows <= 0) throw std::invalid_argument("qsa_advance_past_len requires rows > 0");
    qsa_advance_past_len_kernel<<<1, 1, 0, stream>>>(d_past_len, delta, rows);
    cuda::cuda_check(cudaGetLastError(), "qsa_advance_past_len_kernel");
}

void launch_qsa_read_max_row_past(const int* d_past_len, int* d_out, int rows, cudaStream_t stream) {
    if (rows <= 0) throw std::invalid_argument("qsa_read_max_row_past requires rows > 0");
    qsa_read_max_row_past_kernel<<<1, 1, 0, stream>>>(d_past_len, d_out, rows);
    cuda::cuda_check(cudaGetLastError(), "qsa_read_max_row_past_kernel");
}

__global__ __launch_bounds__(256)
void qsa_score_decode_split_kernel(const __nv_bfloat16* idx_q,
                                   const __nv_bfloat16* block_keys,
                                   const std::int32_t* vis_prefix,
                                   std::uint32_t* scores,
                                   int past_len, int max_seq_len, int max_blocks,
                                   int block_size, int topk_blocks, int idx_head_dim,
                                   const int* d_past_len) {
    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    const int eff_past = d_past_len ? d_past_len[b] : past_len;
    const int num_vis = vis_prefix ? vis_prefix[static_cast<std::size_t>(b) * max_seq_len + eff_past] : eff_past + 1;
    const int nb = num_vis / block_size;
    if (nb <= topk_blocks) return;
    __shared__ float sh_q[4 * 128];
    const __nv_bfloat16* q = idx_q + static_cast<std::size_t>(b) * 512;
    for (int i = tid; i < 512; i += 256) sh_q[i] = __bfloat162float(q[i]);
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(idx_head_dim));
    const __nv_bfloat16* keys = block_keys + static_cast<std::size_t>(b) * max_blocks * 128;
    std::uint32_t* out = scores + static_cast<std::size_t>(b) * max_blocks;
    for (int blk = static_cast<int>(blockIdx.x) * 8 + warp; blk < nb; blk += static_cast<int>(gridDim.x) * 8) {
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(keys + static_cast<std::size_t>(blk) * 128 + lane * 4);
        const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&k_u2);
        const float k0 = __bfloat162float(kb[0]);
        const float k1 = __bfloat162float(kb[1]);
        const float k2 = __bfloat162float(kb[2]);
        const float k3 = __bfloat162float(kb[3]);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(sh_q + h * 128 + lane * 4);
            float dot = q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3;
            for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            const float s = dot * inv_sqrt_d;
            if (s > 0.0f) score += s;
        }
        if (lane == 0) out[blk] = score > 0.0f ? __float_as_uint(score) : 0u;
    }
}

// Every global top-K element is in its tile's top-K. Keep 512 per tile;
// reducing this budget would discard valid winners in an adversarial tile.
__global__ __launch_bounds__(256)
void qsa_decode_local_topk_kernel(const std::uint32_t* scores,
                                  const std::int32_t* vis_prefix,
                                  std::int32_t* candidates,
                                  int past_len, int max_seq_len, int max_blocks,
                                  int block_size,
                                  const int* d_past_len) {
    using Sort = cub::BlockRadixSort<unsigned long long, 256, 8>;
    __shared__ typename Sort::TempStorage storage;
    __shared__ int indices[512];
    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    const int past = d_past_len ? d_past_len[b] : past_len;
    const int visible = vis_prefix ? vis_prefix[static_cast<std::size_t>(b) * max_seq_len + past] : past + 1;
    const int nb = visible / block_size;
    const int start = static_cast<int>(blockIdx.x) * 2048;
    if (nb <= 4096 || start >= nb) return;
    const int count = min(2048, nb - start);
    const int keep = min(512, count);
    const std::uint32_t* row = scores + static_cast<std::size_t>(b) * max_blocks;
    unsigned long long keys[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int offset = tid * 8 + j;
        const int blk = start + offset;
        keys[j] = offset < count ? (static_cast<unsigned long long>(row[blk]) << 32) |
                                       (0xffffffffu - static_cast<unsigned int>(blk)) : 0ull;
    }
    Sort(storage).SortDescending(keys);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rank = tid * 8 + j;
        if (rank < 512) {
            indices[rank] = rank < keep
                ? static_cast<int>(0xffffffffu - static_cast<unsigned int>(keys[j])) : INT_MAX;
        }
    }
    __syncthreads();
    // Restore causal order so the final selector keeps its original tie policy.
    for (int width = 2; width <= 512; width <<= 1) {
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < 512; i += 256) {
                const int peer = i ^ stride;
                if (peer > i) {
                    const int a = indices[i], c = indices[peer];
                    const bool ascending = (i & width) == 0;
                    if ((a > c) == ascending) {
                        indices[i] = c;
                        indices[peer] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    const int tiles = (max_blocks + 2047) / 2048;
    for (int i = tid; i < keep; i += 256) {
        candidates[(static_cast<std::size_t>(b) * tiles + blockIdx.x) * 512 + i] = indices[i];
    }
}

void launch_qsa_score_select_blocks(const void* idx_q_bf16,
                                    const void* block_keys_bf16,
                                    const std::int32_t* vis_pos_i32,
                                    const std::int32_t* vis_prefix_i32,
                                    std::uint32_t* block_scores_u32,
                                    std::int32_t* selected_indices_i32,
                                    std::int32_t* selected_counts_i32,
                                    int batch_size,
                                    int seq_len,
                                    int past_len,
                                    int max_seq_len,
                                    int max_blocks,
                                    int max_selected,
                                    int num_idx_heads,
                                    int idx_head_dim,
                                    int block_size,
                                    int topk_blocks,
                                    cudaStream_t stream,
                                    const int* d_past_len,
                                    std::int32_t* decode_candidates_i32) {
    if (num_idx_heads != 4 || idx_head_dim != 128) {
        throw std::invalid_argument("qsa_score_select_blocks requires num_idx_heads == 4 and idx_head_dim == 128");
    }
    const char* prefill_tc_flag = std::getenv("HOMEENGINE_QSA_PREFILL_TC");
    const bool prefill_tc_enabled =
        !(prefill_tc_flag && prefill_tc_flag[0] == '0' && prefill_tc_flag[1] == '\0');
    const bool use_prefill_tc = prefill_tc_enabled && batch_size == 1 && seq_len > 1 &&
        seq_len % 16 == 0 && max_blocks >= 4096 && max_blocks % 16 == 0 &&
        past_len + seq_len > 2048 && block_size == 4 && topk_blocks == 512 &&
        max_selected == kMaxQsaSelected && !vis_pos_i32 && !vis_prefix_i32 && !d_past_len;
    if (use_prefill_tc) {
        const std::size_t rows = static_cast<std::size_t>(seq_len);
        auto* tile_scores = block_scores_u32;
        auto* score0 = tile_scores + rows * kIndexerTileBlocks;
        auto* score1 = score0 + rows * kIndexerTopBlocks;
        auto* index0 = reinterpret_cast<std::int32_t*>(score1 + rows * kIndexerTopBlocks);
        auto* index1 = index0 + rows * kIndexerTopBlocks;
        const int blocks = (past_len + seq_len) / block_size;
        int selected = 0;
        for (int base = 0; base < blocks; base += kIndexerTileBlocks) {
            const int width = std::min(kIndexerTileBlocks, blocks - base);
            const dim3 score_grid((width + 15) / 16, seq_len / 16);
            qsa_prefill_tc_score_kernel<<<score_grid, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(idx_q_bf16),
                static_cast<const __nv_bfloat16*>(block_keys_bf16),
                tile_scores, base, idx_head_dim);
            cuda::cuda_check(cudaGetLastError(), "qsa_prefill_tc_score_kernel");
            qsa_prefill_tc_select_kernel<<<seq_len, 256, 0, stream>>>(
                tile_scores, selected ? score1 : score0, selected ? index1 : index0,
                selected ? score0 : score1, selected ? index0 : index1,
                past_len, base, width);
            cuda::cuda_check(cudaGetLastError(), "qsa_prefill_tc_select_kernel");
            selected ^= 1;
        }
        qsa_prefill_tc_emit_kernel<<<seq_len, 256, 0, stream>>>(
            selected ? index1 : index0, selected_indices_i32, selected_counts_i32, past_len);
        cuda::cuda_check(cudaGetLastError(), "qsa_prefill_tc_indexer");
        return;
    }
    const bool split_decode = seq_len == 1;
    if (split_decode) {
        qsa_score_decode_split_kernel<<<dim3(64, static_cast<unsigned int>(batch_size)), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(idx_q_bf16),
            static_cast<const __nv_bfloat16*>(block_keys_bf16), vis_prefix_i32,
            block_scores_u32, past_len, max_seq_len, max_blocks, block_size, topk_blocks, idx_head_dim, d_past_len);
        cuda::cuda_check(cudaGetLastError(), "qsa_score_decode_split_kernel");
    }
    const bool local_topk = split_decode && decode_candidates_i32 && topk_blocks == 512;
    if (local_topk) {
        qsa_decode_local_topk_kernel<<<dim3((max_blocks + 2047) / 2048, batch_size), 256, 0, stream>>>(
            block_scores_u32, vis_prefix_i32, decode_candidates_i32, past_len, max_seq_len,
            max_blocks, block_size, d_past_len);
        cuda::cuda_check(cudaGetLastError(), "qsa_decode_local_topk_kernel");
    }
    // The tiled TC workspace is bounded; process fallback query rows in batches when needed.
    const int scratch_rows = prefill_tc_enabled && seq_len > 1 && max_blocks > 4096
        ? std::max(1, std::min(seq_len, static_cast<int>(static_cast<std::int64_t>(seq_len) * 4096 / max_blocks)))
        : seq_len;
    for (int offset = 0; offset < seq_len; offset += scratch_rows) {
        const dim3 grid(static_cast<unsigned int>(std::min(scratch_rows, seq_len - offset)),
                        static_cast<unsigned int>(batch_size));
        qsa_score_select_blocks_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(idx_q_bf16),
            static_cast<const __nv_bfloat16*>(block_keys_bf16),
            vis_pos_i32,
            vis_prefix_i32,
            block_scores_u32,
            selected_indices_i32,
            selected_counts_i32,
            seq_len,
            past_len,
            max_seq_len,
            max_blocks,
            max_selected,
            num_idx_heads,
            idx_head_dim,
            block_size,
            topk_blocks,
            d_past_len,
            split_decode,
            local_topk ? decode_candidates_i32 : nullptr,
            offset,
            scratch_rows);
        cuda::cuda_check(cudaGetLastError(), "qsa_score_select_blocks_kernel");
    }
}

void launch_qsa_prep_qkv_rope_cache(const void* q_proj_bf16,
                                    const void* k_proj_bf16,
                                    const void* v_proj_bf16,
                                    const void* q_norm_w_bf16,
                                    const void* k_norm_w_bf16,
                                    const void* pos_cos_bf16,
                                    const void* pos_sin_bf16,
                                    void* q_out_bf16,
                                    void* gate_out_bf16,
                                    void* k_cache_bf16,
                                    void* v_cache_bf16,
                                    int batch_size,
                                    int seq_len,
                                    int past_len,
                                    int rope_max_seq_len,
                                    int kv_cache_max_seq_len,
                                    int num_q_heads,
                                    int num_kv_heads,
                                    int head_dim,
                                    int rotary_dim,
                                    float eps,
                                    cudaStream_t stream,
                                    const int* d_past_len) {
    if (batch_size <= 0 || seq_len <= 0 ||
        (d_past_len == nullptr &&
         (past_len < 0 ||
          static_cast<std::int64_t>(past_len) + seq_len > rope_max_seq_len ||
          static_cast<std::int64_t>(past_len) + seq_len > kv_cache_max_seq_len)) ||
        rope_max_seq_len <= 0 || kv_cache_max_seq_len <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != 256 || rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 ||
        q_proj_bf16 == nullptr || k_proj_bf16 == nullptr || v_proj_bf16 == nullptr ||
        q_norm_w_bf16 == nullptr || k_norm_w_bf16 == nullptr || pos_cos_bf16 == nullptr ||
        pos_sin_bf16 == nullptr || q_out_bf16 == nullptr || gate_out_bf16 == nullptr ||
        k_cache_bf16 == nullptr || v_cache_bf16 == nullptr) {
        throw std::invalid_argument("qsa_prep_qkv_rope_cache requires valid buffers and geometry");
    }
    const std::int64_t m = static_cast<std::int64_t>(batch_size) * seq_len;
    if (m > 65535) {
        throw std::invalid_argument("qsa_prep_qkv_rope_cache grid exceeds the CUDA y-dimension limit");
    }
    const std::int64_t blocks = m * (static_cast<std::int64_t>(num_q_heads) + num_kv_heads);
    if (blocks > 2147483647LL) {
        throw std::invalid_argument("qsa_prep_qkv_rope_cache grid exceeds the one-dimensional CUDA grid limit");
    }
    const dim3 grid(static_cast<unsigned int>(num_q_heads + num_kv_heads),
                    static_cast<unsigned int>(m));
    qsa_prep_qkv_rope_cache_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_proj_bf16),
        static_cast<const __nv_bfloat16*>(k_proj_bf16),
        static_cast<const __nv_bfloat16*>(v_proj_bf16),
        static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(q_out_bf16),
        static_cast<__nv_bfloat16*>(gate_out_bf16),
        static_cast<__nv_bfloat16*>(k_cache_bf16),
        static_cast<__nv_bfloat16*>(v_cache_bf16),
        seq_len,
        past_len,
        rope_max_seq_len,
        kv_cache_max_seq_len,
        true,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        eps,
        d_past_len);
    cuda::cuda_check(cudaGetLastError(), "qsa_prep_qkv_rope_cache_kernel");
}

void launch_qsa_prep_qkv_rope_step(const void* q_proj_bf16,
                                   const void* k_proj_bf16,
                                   const void* v_proj_bf16,
                                   const void* q_norm_w_bf16,
                                   const void* k_norm_w_bf16,
                                   const void* pos_cos_bf16,
                                   const void* pos_sin_bf16,
                                   void* q_out_bf16,
                                   void* gate_out_bf16,
                                   void* k_step_bf16,
                                   void* v_step_bf16,
                                   int batch_size,
                                   int seq_len,
                                   int past_len,
                                   int rope_max_seq_len,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   int head_dim,
                                   int rotary_dim,
                                   float eps,
                                   cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || past_len < 0 || rope_max_seq_len <= 0 ||
        static_cast<std::int64_t>(past_len) + seq_len > rope_max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != 256 || rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 ||
        q_proj_bf16 == nullptr || k_proj_bf16 == nullptr || v_proj_bf16 == nullptr ||
        q_norm_w_bf16 == nullptr || k_norm_w_bf16 == nullptr || pos_cos_bf16 == nullptr ||
        pos_sin_bf16 == nullptr || q_out_bf16 == nullptr || gate_out_bf16 == nullptr ||
        k_step_bf16 == nullptr || v_step_bf16 == nullptr) {
        throw std::invalid_argument("qsa_prep_qkv_rope_step requires valid buffers and geometry");
    }
    const std::int64_t rows = static_cast<std::int64_t>(batch_size) * seq_len;
    if (rows > 65535) {
        throw std::invalid_argument("qsa_prep_qkv_rope_step grid exceeds the CUDA y-dimension limit");
    }
    const std::int64_t blocks = rows * (static_cast<std::int64_t>(num_q_heads) + num_kv_heads);
    if (blocks > 2147483647LL) {
        throw std::invalid_argument("qsa_prep_qkv_rope_step grid exceeds the one-dimensional CUDA grid limit");
    }
    const dim3 grid(static_cast<unsigned int>(num_q_heads + num_kv_heads),
                    static_cast<unsigned int>(rows));
    qsa_prep_qkv_rope_cache_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_proj_bf16),
        static_cast<const __nv_bfloat16*>(k_proj_bf16),
        static_cast<const __nv_bfloat16*>(v_proj_bf16),
        static_cast<const __nv_bfloat16*>(q_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(k_norm_w_bf16),
        static_cast<const __nv_bfloat16*>(pos_cos_bf16),
        static_cast<const __nv_bfloat16*>(pos_sin_bf16),
        static_cast<__nv_bfloat16*>(q_out_bf16),
        static_cast<__nv_bfloat16*>(gate_out_bf16),
        static_cast<__nv_bfloat16*>(k_step_bf16),
        static_cast<__nv_bfloat16*>(v_step_bf16),
        seq_len,
        past_len,
        rope_max_seq_len,
        seq_len,
        false,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        eps);
    cuda::cuda_check(cudaGetLastError(), "qsa_prep_qkv_rope_step_kernel");
}

void launch_qsa_sparse_gqa_forward(const void* q_bf16,
                                   const void* gate_bf16,
                                   const void* k_cache_bf16,
                                   const void* v_cache_bf16,
                                   const std::int32_t* selected_indices_i32,
                                   const std::int32_t* selected_counts_i32,
                                   void* attn_out_bf16,
                                   int batch_size,
                                   int seq_len,
                                   int max_seq_len,
                                   int max_selected,
                                   int num_q_heads,
                                   int num_kv_heads,
                                   int head_dim,
                                   int past_len,
                                   int layer_idx,
                                   cudaStream_t stream,
                                   void* tc_partial_workspace,
                                   std::size_t tc_partial_workspace_bytes,
                                   const int* d_past_len,
                                   int max_splits_override) {
    if (head_dim != 256 || max_selected > kMaxQsaSelected) {
        throw std::invalid_argument(
            "qsa_sparse_gqa_forward requires head_dim == 256 and max_selected <= 2051");
    }
    if (num_q_heads % num_kv_heads != 0) {
        throw std::invalid_argument("num_q_heads must be divisible by num_kv_heads");
    }
    bool used_tensor_cores = false;
#if HOMEENGINE_ENABLE_QSA_BF16_TC
    const int rows = batch_size * seq_len;
    const bool fixed_m1_decode = (d_past_len != nullptr && batch_size == 1 && seq_len == 1);
    const int active_key_bound = fixed_m1_decode
        ? max_selected
        : std::min(max_selected, past_len + seq_len);
    if (tc_partial_workspace != nullptr &&
        (fixed_m1_decode || active_key_bound >= kQsaTcTileKeys) &&
        num_q_heads == num_kv_heads * kQsaTcHeadsPerKv && head_dim == 256) {
        const int key_tiles = (active_key_bound + kQsaTcTileKeys - 1) / kQsaTcTileKeys;
        const int query_groups = rows * num_kv_heads;
        const int target_splits = fixed_m1_decode
            ? 65
            : (max_splits_override > 0
                   ? max_splits_override
                   : std::max(1, (kQsaTcTargetCtas + query_groups - 1) / query_groups));
        const int num_splits = std::min(key_tiles, target_splits);
        const int tiles_per_split = (key_tiles + num_splits - 1) / num_splits;
        const std::size_t required_bytes = static_cast<std::size_t>(rows) * num_splits *
            num_q_heads * (head_dim + 2) * sizeof(float);
        if (tc_partial_workspace_bytes < required_bytes) {
            throw std::invalid_argument("QSA Tensor Core partial workspace is too small");
        }

        int device = 0;
        cuda::cuda_check(cudaGetDevice(&device), "qsa Tensor Core device query");
        static std::array<std::once_flag, 32> shared_memory_flags;
        auto configure_shared_memory = [] {
            cuda::cuda_check(cudaFuncSetAttribute(
                                 qsa_sparse_gqa_tc_split_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kQsaTcSharedBytes)),
                             "configure QSA Tensor Core shared memory");
        };
        if (device >= 0 && static_cast<std::size_t>(device) < shared_memory_flags.size()) {
            std::call_once(shared_memory_flags[device], configure_shared_memory);
        } else {
            configure_shared_memory();
        }

        const dim3 split_grid(static_cast<unsigned int>(num_splits),
                              static_cast<unsigned int>(seq_len),
                              static_cast<unsigned int>(batch_size * num_kv_heads));
        qsa_sparse_gqa_tc_split_kernel<<<split_grid, 128, kQsaTcSharedBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<const __nv_bfloat16*>(k_cache_bf16),
            static_cast<const __nv_bfloat16*>(v_cache_bf16),
            selected_indices_i32,
            selected_counts_i32,
            static_cast<float*>(tc_partial_workspace),
            static_cast<__nv_bfloat16*>(attn_out_bf16),
            seq_len,
            max_seq_len,
            max_selected,
            active_key_bound,
            num_splits,
            tiles_per_split,
            num_q_heads,
            num_kv_heads,
            head_dim);
        cuda::cuda_check(cudaGetLastError(), "qsa_sparse_gqa_tc_split_kernel");

        if (num_splits > 1) {
            const dim3 reduce_grid(static_cast<unsigned int>(num_q_heads),
                                   static_cast<unsigned int>(rows));
            qsa_sparse_gqa_tc_reduce_kernel<<<reduce_grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(gate_bf16),
                static_cast<const float*>(tc_partial_workspace),
                static_cast<__nv_bfloat16*>(attn_out_bf16),
                rows,
                num_splits,
                num_q_heads,
                head_dim);
            cuda::cuda_check(cudaGetLastError(), "qsa_sparse_gqa_tc_reduce_kernel");
        }
        used_tensor_cores = true;
    }
#else
    (void)tc_partial_workspace;
    (void)tc_partial_workspace_bytes;
#endif

    if (!used_tensor_cores) {
        const dim3 grid(static_cast<unsigned int>(num_q_heads),
                        static_cast<unsigned int>(seq_len),
                        static_cast<unsigned int>(batch_size));
        qsa_sparse_gqa_forward_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<const __nv_bfloat16*>(k_cache_bf16),
            static_cast<const __nv_bfloat16*>(v_cache_bf16),
            selected_indices_i32,
            selected_counts_i32,
            static_cast<__nv_bfloat16*>(attn_out_bf16),
            seq_len,
            max_seq_len,
            max_selected,
            num_q_heads,
            num_kv_heads,
            head_dim);
        cuda::cuda_check(cudaGetLastError(), "qsa_sparse_gqa_forward_kernel");
    }
#if defined(HOMEENGINE_QSA_PHASE0_CAPTURE)
    try {
        capture_qsa_phase0(q_bf16, gate_bf16, k_cache_bf16, v_cache_bf16,
                           selected_indices_i32, selected_counts_i32, attn_out_bf16,
                           batch_size, seq_len, max_seq_len, max_selected,
                           num_q_heads, num_kv_heads, head_dim, past_len, layer_idx, stream);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "QSA phase-0 capture failed: %s\n", error.what());
    }
#endif
}

void launch_dense_causal_gqa_forward(const void* q_bf16,
                                     const void* gate_bf16,
                                     const void* k_cache_bf16,
                                     const void* v_cache_bf16,
                                     const std::uint8_t* valid_mask_u8,
                                     void* attn_out_bf16,
                                     int batch_size,
                                     int seq_len,
                                     int past_len,
                                     int max_seq_len,
                                     int num_q_heads,
                                     int num_kv_heads,
                                     int head_dim,
                                     cudaStream_t stream) {
    if (batch_size <= 0 || seq_len <= 0 || past_len < 0 || max_seq_len <= 0 ||
        static_cast<std::int64_t>(past_len) + seq_len > max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads % num_kv_heads != 0 || head_dim != 256 || q_bf16 == nullptr ||
        gate_bf16 == nullptr || k_cache_bf16 == nullptr || v_cache_bf16 == nullptr ||
        attn_out_bf16 == nullptr) {
        throw std::invalid_argument("dense causal GQA requires valid buffers, divisible head counts, and head_dim=256");
    }

    const std::int64_t rows = static_cast<std::int64_t>(batch_size) * seq_len;
    if (rows > 2147483647LL / num_q_heads) {
        throw std::invalid_argument("dense causal GQA grid exceeds the one-dimensional CUDA grid limit");
    }
    const std::int64_t num_blocks = rows * num_q_heads;

    dense_causal_gqa_forward_kernel<<<static_cast<unsigned int>(num_blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        valid_mask_u8,
        static_cast<__nv_bfloat16*>(attn_out_bf16),
        batch_size,
        seq_len,
        past_len,
        max_seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim);
    cuda::cuda_check(cudaGetLastError(), "dense_causal_gqa_forward_kernel");
}

void launch_dense_causal_gqa_splitkv_forward(const void* q_bf16,
                                             const void* gate_bf16,
                                             const void* k_cache_bf16,
                                             const void* v_cache_bf16,
                                             const std::uint8_t* valid_mask_u8,
                                             float* partial_output_f32,
                                             float* partial_lse_f32,
                                             void* attn_out_bf16,
                                             int batch_size,
                                             int past_len,
                                             int max_seq_len,
                                             int num_q_heads,
                                             int num_kv_heads,
                                             int head_dim,
                                             int num_splits,
                                             cudaStream_t stream) {
    if (batch_size <= 0 || past_len < 0 || past_len >= max_seq_len ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
        head_dim != 256 || num_splits <= 0 || num_splits > past_len + 1 ||
        q_bf16 == nullptr || gate_bf16 == nullptr || k_cache_bf16 == nullptr ||
        v_cache_bf16 == nullptr || partial_output_f32 == nullptr ||
        partial_lse_f32 == nullptr || attn_out_bf16 == nullptr ||
        static_cast<std::int64_t>(past_len) + 1 > max_seq_len) {
        throw std::invalid_argument("split-KV dense GQA requires valid buffers, geometry, and split count");
    }
    const std::int64_t head_rows = static_cast<std::int64_t>(batch_size) * num_q_heads;
    if (head_rows > 2147483647LL / num_splits) {
        throw std::invalid_argument("split-KV dense GQA grid exceeds the one-dimensional CUDA grid limit");
    }
    const std::int64_t blocks = head_rows * num_splits;

    dense_causal_gqa_splitkv_stage1_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(k_cache_bf16),
        static_cast<const __nv_bfloat16*>(v_cache_bf16),
        valid_mask_u8,
        partial_output_f32,
        partial_lse_f32,
        past_len,
        max_seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        num_splits);
    cuda::cuda_check(cudaGetLastError(), "dense_causal_gqa_splitkv_stage1_kernel");

    const std::int64_t reduce_blocks = head_rows;
    dense_causal_gqa_splitkv_reduce_kernel<<<static_cast<unsigned int>(reduce_blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16),
        partial_output_f32,
        partial_lse_f32,
        static_cast<__nv_bfloat16*>(attn_out_bf16),
        head_dim,
        num_splits);
    cuda::cuda_check(cudaGetLastError(), "dense_causal_gqa_splitkv_reduce_kernel");
}

}  // namespace homeengine::runtime

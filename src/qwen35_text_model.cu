#include "homeengine/qwen35_text_model.hpp"

#include "homeengine/exl3_kernel.hpp"
#include "homeengine/gdn_wy_prefill.hpp"
#include "homeengine/homequant_checkpoint.hpp"
#include "homeengine/homequant_w6a8_linear.hpp"
#include "homeengine/qwen38_checkpoint.hpp"
#include "homeengine/nvlink_all_reduce.hpp"
#include "homeengine/nvtx_profile.hpp"
#include "homeengine/ops.hpp"
#include "homeengine/paged_kv_cache.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/qwen35_hybrid_ops.hpp"
#include "homeengine/sage_attention_sm86.hpp"
#include "homeengine/w4a16_expert.hpp"
#include "homeengine/w8a8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace homeengine::runtime {
namespace {

void dump_bf16_if_env(const char* tag,
                      const void* dev_ptr,
                      std::size_t elems,
                      int layer,
                      int m,
                      cudaStream_t stream) {
    const char* dir = std::getenv("HOMEENGINE_DUMP_DIR");
    if (!dir) return;
    std::vector<std::uint16_t> host(elems);
    cuda::cuda_check(cudaMemcpyAsync(host.data(), dev_ptr, elems * sizeof(std::uint16_t),
                                     cudaMemcpyDeviceToHost, stream),
                     "dump activation D2H");
    cuda::cuda_check(cudaStreamSynchronize(stream), "dump activation sync");
    char path[1024];
    std::snprintf(path, sizeof path, "%s/%s_l%d_m%d.bf16", dir, tag, layer, m);
    std::ofstream f(path, std::ios::binary);
    if (f) f.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(std::uint16_t));
}

constexpr std::size_t kGemmWorkspaceBytes = 8ull * 1024 * 1024;
constexpr int kGdnConvDim = 10240;
constexpr int kGdnKeyDim = 2048;
constexpr int kGdnValueDim = 6144;
constexpr int kGdnHeads = 48;
constexpr int kGdnHeadDim = 128;
constexpr int kRotaryDim = 64;
constexpr int kDenseAttentionMaxSplits = 64;
constexpr int kMinLogitsGatherChunk = 32;
constexpr int kPrefillCudaGraphChunkTokens = 2048;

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
    cuda::DeviceTensor w_scales_f32;
    cuda::DeviceTensor native_int6_packed;
    cuda::DeviceTensor native_bf16_weight;
    cuda::Exl3GpuPtrs ptrs{};
    bool native_homequant_w6a8 = false;
    bool native_bf16 = false;
};

void compute_projection_w_scales(Exl3Projection& proj,
                                 int n,
                                 cuda::DeviceBufferPool& pool,
                                 cudaStream_t stream) {
    proj.w_scales_f32 = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32,
                                                     {static_cast<std::int64_t>(n)});
    cuda::exl3_compute_w_scales_f32(proj.ptrs, proj.w_scales_f32.data_as<float>(), stream);
    proj.ptrs.w_scales_f32 = proj.w_scales_f32.data_as<const float>();
}

void validate_exl3_header(const CheckpointStore& store,
                          const std::string& base,
                          int k,
                          int n,
                          int& out_k2,
                          int& out_tile_u16) {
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
    const auto& t = store.info(base + ".trellis");
    if (t.dtype != safetensors::DType::I16 || t.shape.size() != 3 ||
        t.shape[0] != static_cast<std::uint64_t>(k / 16) ||
        t.shape[1] != static_cast<std::uint64_t>(n / 16)) {
        throw std::runtime_error("invalid EXL3 trellis geometry for " + base);
    }
    validate_dtype_shape(store, base + ".suh", safetensors::DType::F16,
                         {static_cast<std::uint64_t>(k)});
    validate_dtype_shape(store, base + ".svh", safetensors::DType::F16,
                         {static_cast<std::uint64_t>(n)});
    out_tile_u16 = static_cast<int>(t.shape[2]);
    out_k2 = cuda::exl3_k2_from_tile_width(out_tile_u16);
}

Exl3Projection load_exl3_full(const CheckpointStore& store,
                              const std::string& base,
                              int k,
                              int n,
                              cuda::DeviceBufferPool& pool,
                              bool compute_scales,
                              cudaStream_t stream) {
    int k2 = 0;
    int tile_u16 = 0;
    validate_exl3_header(store, base, k, n, k2, tile_u16);
    Exl3Projection result;
    result.trellis = store.load_device(base + ".trellis", pool);
    result.suh = store.load_device(base + ".suh", pool);
    result.svh = store.load_device(base + ".svh", pool);
    result.ptrs = {result.trellis.data_as<const std::uint16_t>(), result.suh.data(),
                   result.svh.data(), k, n, k2};
    if (compute_scales) {
        compute_projection_w_scales(result, n, pool, stream);
    }
    return result;
}

Exl3Projection load_exl3_input_shard(const CheckpointStore& store,
                                     const std::string& base,
                                     int full_k,
                                     int n,
                                     int rank,
                                     cuda::DeviceBufferPool& pool,
                                     bool compute_scales,
                                     cudaStream_t stream) {
    int k2 = 0;
    int tile_u16 = 0;
    validate_exl3_header(store, base, full_k, n, k2, tile_u16);
    const int shard_k = full_k / 2;
    const int k_offset = rank * shard_k;
    if ((shard_k % 128) != 0) {
        throw std::runtime_error("TP=2 InputK shard must align to 128: " + base);
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(n / 16) * static_cast<std::size_t>(tile_u16) * sizeof(std::uint16_t);
    const std::size_t trellis_bytes = static_cast<std::size_t>(shard_k / 16) * row_bytes;
    const std::uint64_t trellis_off = static_cast<std::uint64_t>(k_offset / 16) * row_bytes;

    Exl3Projection result;
    result.trellis = store.load_device_range(
        base + ".trellis", safetensors::DType::I16,
        {shard_k / 16, n / 16, tile_u16}, trellis_off, trellis_bytes, pool);
    result.suh = store.load_device_range(
        base + ".suh", safetensors::DType::F16,
        {shard_k}, static_cast<std::uint64_t>(k_offset) * sizeof(std::uint16_t),
        static_cast<std::size_t>(shard_k) * sizeof(std::uint16_t), pool);
    result.svh = store.load_device(base + ".svh", pool);
    result.ptrs = {result.trellis.data_as<const std::uint16_t>(), result.suh.data(),
                   result.svh.data(), shard_k, n, k2};
    if (compute_scales) {
        compute_projection_w_scales(result, n, pool, stream);
    }
    return result;
}

std::array<Exl3Projection, 2> load_exl3_output_shards_pair(
    const CheckpointStore& store,
    const std::string& base,
    int k,
    int full_n,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools,
    const std::array<cudaStream_t, 2>& streams,
    bool compute_scales) {
    int k2 = 0;
    int tile_u16 = 0;
    validate_exl3_header(store, base, k, full_n, k2, tile_u16);
    const int shard_n = full_n / 2;
    if ((shard_n % 128) != 0) {
        throw std::runtime_error("TP=2 OutputN shard must align to 128: " + base);
    }
    const auto trellis_cpu = store.load_cpu(base + ".trellis");
    const int k_tiles = k / 16;
    const int full_n_tiles = full_n / 16;
    const int shard_n_tiles = shard_n / 16;
    const std::size_t tile_bytes = static_cast<std::size_t>(tile_u16) * sizeof(std::uint16_t);
    const std::size_t src_pitch = static_cast<std::size_t>(full_n_tiles) * tile_bytes;
    const std::size_t dst_pitch = static_cast<std::size_t>(shard_n_tiles) * tile_bytes;

    std::array<Exl3Projection, 2> res;
    for (int rank = 0; rank < 2; ++rank) {
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
        auto& pool = *pools[static_cast<std::size_t>(rank)];
        const cudaStream_t stream = streams[static_cast<std::size_t>(rank)];
        auto& out = res[static_cast<std::size_t>(rank)];
        out.trellis = cuda::DeviceTensor::allocate(pool, safetensors::DType::I16,
                                                   {k_tiles, shard_n_tiles, tile_u16});
        const std::byte* src_ptr =
            trellis_cpu.data() + static_cast<std::size_t>(rank) * dst_pitch;
        cuda::cuda_check(cudaMemcpy2DAsync(out.trellis.data(), dst_pitch, src_ptr, src_pitch,
                                           dst_pitch, static_cast<std::size_t>(k_tiles),
                                           cudaMemcpyHostToDevice, stream),
                         "upload TP=2 OutputN trellis shard");
        out.suh = store.load_device(base + ".suh", pool);
        out.svh = store.load_device_range(
            base + ".svh", safetensors::DType::F16, {shard_n},
            static_cast<std::uint64_t>(rank * shard_n) * sizeof(std::uint16_t),
            static_cast<std::size_t>(shard_n) * sizeof(std::uint16_t), pool);
        out.ptrs = {out.trellis.data_as<const std::uint16_t>(), out.suh.data(),
                    out.svh.data(), k, shard_n, k2};
        if (compute_scales) {
            compute_projection_w_scales(out, shard_n, pool, stream);
        }
        cuda::cuda_check(cudaStreamSynchronize(stream), "sync TP=2 OutputN shard upload");
    }
    return res;
}

std::array<Exl3Projection, 2> load_exl3_qkv_shards_pair(
    const CheckpointStore& store,
    const std::string& base,
    int k,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools,
    const std::array<cudaStream_t, 2>& streams,
    bool compute_scales) {
    int k2 = 0;
    int tile_u16 = 0;
    validate_exl3_header(store, base, k, kGdnConvDim, k2, tile_u16);
    const int shard_n = kGdnConvDim / 2;  // 5120
    const int k_tiles = k / 16;
    const int full_n_tiles = kGdnConvDim / 16;  // 640
    const int shard_n_tiles = shard_n / 16;     // 320
    const std::size_t tile_bytes = static_cast<std::size_t>(tile_u16) * sizeof(std::uint16_t);
    const std::size_t src_pitch = static_cast<std::size_t>(full_n_tiles) * tile_bytes;
    const std::size_t dst_pitch = static_cast<std::size_t>(shard_n_tiles) * tile_bytes;

    const auto trellis_cpu = store.load_cpu(base + ".trellis");
    const auto svh_cpu = store.load_cpu(base + ".svh");
    const int q_shard = kGdnKeyDim / 2;      // 1024 (64 N-tiles)
    const int k_shard = kGdnKeyDim / 2;      // 1024 (64 N-tiles)
    const int v_shard = kGdnValueDim / 2;    // 3072 (192 N-tiles)
    const int q_tiles = q_shard / 16;        // 64
    const int k_slice_tiles = k_shard / 16;  // 64
    const int v_tiles = v_shard / 16;        // 192
    const int k_tile_off = kGdnKeyDim / 16;  // 128
    const int v_tile_off = (2 * kGdnKeyDim) / 16;  // 256

    std::array<Exl3Projection, 2> res;
    std::vector<std::byte> svh_stage(static_cast<std::size_t>(shard_n) * sizeof(std::uint16_t));
    for (int rank = 0; rank < 2; ++rank) {
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
        auto& pool = *pools[static_cast<std::size_t>(rank)];
        const cudaStream_t stream = streams[static_cast<std::size_t>(rank)];
        auto& out = res[static_cast<std::size_t>(rank)];
        out.trellis = cuda::DeviceTensor::allocate(pool, safetensors::DType::I16,
                                                   {k_tiles, shard_n_tiles, tile_u16});
        auto* dst_ptr = static_cast<std::byte*>(out.trellis.data());
        const auto copy_slice = [&](int src_n_tile, int dst_n_tile, int count_tiles) {
            cuda::cuda_check(cudaMemcpy2DAsync(
                dst_ptr + static_cast<std::size_t>(dst_n_tile) * tile_bytes,
                dst_pitch,
                trellis_cpu.data() + static_cast<std::size_t>(src_n_tile) * tile_bytes,
                src_pitch,
                static_cast<std::size_t>(count_tiles) * tile_bytes,
                static_cast<std::size_t>(k_tiles),
                cudaMemcpyHostToDevice,
                stream),
                "upload TP=2 in_proj_qkv trellis shard");
        };
        copy_slice(rank * q_tiles, 0, q_tiles);
        copy_slice(k_tile_off + rank * k_slice_tiles, q_tiles, k_slice_tiles);
        copy_slice(v_tile_off + rank * v_tiles, q_tiles + k_slice_tiles, v_tiles);

        out.suh = store.load_device(base + ".suh", pool);
        std::memcpy(svh_stage.data(),
                    svh_cpu.data() + static_cast<std::size_t>(rank * q_shard) * 2,
                    static_cast<std::size_t>(q_shard) * 2);
        std::memcpy(svh_stage.data() + static_cast<std::size_t>(q_shard) * 2,
                    svh_cpu.data() + static_cast<std::size_t>(kGdnKeyDim + rank * k_shard) * 2,
                    static_cast<std::size_t>(k_shard) * 2);
        std::memcpy(svh_stage.data() + static_cast<std::size_t>(q_shard + k_shard) * 2,
                    svh_cpu.data() + static_cast<std::size_t>(2 * kGdnKeyDim + rank * v_shard) * 2,
                    static_cast<std::size_t>(v_shard) * 2);
        out.svh = cuda::DeviceTensor::allocate(pool, safetensors::DType::F16, {shard_n});
        cuda::cuda_check(cudaMemcpyAsync(out.svh.data(), svh_stage.data(), svh_stage.size(),
                                         cudaMemcpyHostToDevice, stream),
                         "upload TP=2 in_proj_qkv svh shard");
        out.ptrs = {out.trellis.data_as<const std::uint16_t>(), out.suh.data(),
                    out.svh.data(), k, shard_n, k2};
        if (compute_scales) {
            compute_projection_w_scales(out, shard_n, pool, stream);
        }
        cuda::cuda_check(cudaStreamSynchronize(stream), "sync TP=2 qkv shard upload");
    }
    return res;
}

std::array<cuda::DeviceTensor, 2> load_conv1d_qkv_shards_pair(
    const CheckpointStore& store,
    const std::string& key,
    int kernel_dim,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools) {
    validate_dtype_shape(store, key, safetensors::DType::BF16,
                         {kGdnConvDim, 1, static_cast<std::uint64_t>(kernel_dim)});
    const auto full_cpu = store.load_cpu(key);
    const std::size_t ch_bytes = static_cast<std::size_t>(kernel_dim) * sizeof(std::uint16_t);
    const int shard_ch = kGdnConvDim / 2;
    const int q_shard = kGdnKeyDim / 2;
    const int k_shard = kGdnKeyDim / 2;
    const int v_shard = kGdnValueDim / 2;
    std::vector<std::byte> stage(static_cast<std::size_t>(shard_ch) * ch_bytes);

    std::array<cuda::DeviceTensor, 2> out;
    for (int rank = 0; rank < 2; ++rank) {
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
        std::memcpy(stage.data(),
                    full_cpu.data() + static_cast<std::size_t>(rank * q_shard) * ch_bytes,
                    static_cast<std::size_t>(q_shard) * ch_bytes);
        std::memcpy(stage.data() + static_cast<std::size_t>(q_shard) * ch_bytes,
                    full_cpu.data() + static_cast<std::size_t>(kGdnKeyDim + rank * k_shard) * ch_bytes,
                    static_cast<std::size_t>(k_shard) * ch_bytes);
        std::memcpy(stage.data() + static_cast<std::size_t>(q_shard + k_shard) * ch_bytes,
                    full_cpu.data() + static_cast<std::size_t>(2 * kGdnKeyDim + rank * v_shard) * ch_bytes,
                    static_cast<std::size_t>(v_shard) * ch_bytes);
        auto& dst = out[static_cast<std::size_t>(rank)];
        dst = cuda::DeviceTensor::allocate(
            *pools[static_cast<std::size_t>(rank)], safetensors::DType::BF16,
            {shard_ch, 1, kernel_dim});
        cuda::cuda_check(cudaMemcpy(dst.data(), stage.data(), stage.size(), cudaMemcpyHostToDevice),
                         "upload TP=2 conv1d shard");
    }
    return out;
}

std::array<Exl3Projection, 2> load_homequant_projection_shards_pair(
    const HomeQuantCheckpointStore& store,
    const std::string& key,
    int full_n,
    int full_k,
    std::array<std::vector<int>, 2> row_indices,
    std::array<int, 2> k_offsets,
    int local_k,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools) {
    if (full_n <= 0 || full_k <= 0 || local_k <= 0 || (local_k % 4) != 0) {
        throw std::invalid_argument("invalid HomeQuant TP shard dimensions: " + key);
    }
    if (row_indices[0].empty() || row_indices[0].size() != row_indices[1].size()) {
        throw std::invalid_argument("HomeQuant TP ranks must select equal nonzero output rows: " + key);
    }
    const auto packed = store.load_cpu(key, HomeQuantPayload::Packed);
    const auto scales = store.load_cpu(key, HomeQuantPayload::Scales);
    const std::size_t source_row_bytes = static_cast<std::size_t>(full_k) * 3 / 4;
    const std::size_t shard_row_bytes = static_cast<std::size_t>(local_k) * 3 / 4;
    const std::size_t local_n = row_indices[0].size();
    const std::size_t local_packed_bytes = local_n * shard_row_bytes;
    if (packed.size() != static_cast<std::size_t>(full_n) * source_row_bytes ||
        scales.size() != static_cast<std::size_t>(full_n) * sizeof(float)) {
        throw std::runtime_error("HomeQuant payload byte size mismatch: " + key);
    }

    std::array<Exl3Projection, 2> result;
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<std::byte> packed_shard(local_packed_bytes);
        std::vector<float> scale_shard(local_n);
        const std::size_t packed_k_offset = static_cast<std::size_t>(k_offsets[rank]) * 3 / 4;
        for (std::size_t local_row = 0; local_row < local_n; ++local_row) {
            const int source_row = row_indices[rank][local_row];
            if (source_row < 0 || source_row >= full_n || k_offsets[rank] < 0 ||
                k_offsets[rank] + local_k > full_k || (k_offsets[rank] % 4) != 0) {
                throw std::invalid_argument("HomeQuant TP shard index is outside source projection: " + key);
            }
            std::memcpy(packed_shard.data() + local_row * shard_row_bytes,
                        packed.data() + static_cast<std::size_t>(source_row) * source_row_bytes + packed_k_offset,
                        shard_row_bytes);
            std::memcpy(&scale_shard[local_row],
                        scales.data() + static_cast<std::size_t>(source_row) * sizeof(float), sizeof(float));
        }
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
        auto& pool = *pools[static_cast<std::size_t>(rank)];
        auto& out = result[static_cast<std::size_t>(rank)];
        out.native_int6_packed = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::U8,
            {static_cast<std::int64_t>(local_n), static_cast<std::int64_t>(shard_row_bytes)});
        out.w_scales_f32 = cuda::DeviceTensor::allocate(
            pool, safetensors::DType::F32, {static_cast<std::int64_t>(local_n)});
        cuda::cuda_check(cudaMemcpy(out.native_int6_packed.data(), packed_shard.data(), local_packed_bytes,
                                    cudaMemcpyHostToDevice), "upload HomeQuant packed TP shard");
        cuda::cuda_check(cudaMemcpy(out.w_scales_f32.data(), scale_shard.data(), local_n * sizeof(float),
                                    cudaMemcpyHostToDevice), "upload HomeQuant scales TP shard");
        out.native_homequant_w6a8 = true;
        out.ptrs.n = static_cast<int>(local_n);
        out.ptrs.k = local_k;
    }
    return result;
}

std::array<Exl3Projection, 2> load_homequant_output_shards_pair(
    const HomeQuantCheckpointStore& store,
    const std::string& key,
    int n,
    int k,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools) {
    if ((n % 2) != 0) throw std::runtime_error("HomeQuant output dimension is not divisible by TP=2: " + key);
    const int local_n = n / 2;
    std::array<std::vector<int>, 2> rows;
    for (int rank = 0; rank < 2; ++rank) {
        rows[rank].resize(static_cast<std::size_t>(local_n));
        for (int i = 0; i < local_n; ++i) rows[rank][static_cast<std::size_t>(i)] = rank * local_n + i;
    }
    return load_homequant_projection_shards_pair(
        store, key, n, k, std::move(rows), {0, 0}, k, devices, pools);
}

std::array<Exl3Projection, 2> load_homequant_input_shards_pair(
    const HomeQuantCheckpointStore& store,
    const std::string& key,
    int n,
    int k,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools) {
    if ((k % 2) != 0 || ((k / 2) % 4) != 0)
        throw std::runtime_error("HomeQuant input dimension is not INT6-aligned for TP=2: " + key);
    std::array<std::vector<int>, 2> rows;
    for (int rank = 0; rank < 2; ++rank) {
        rows[rank].resize(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) rows[rank][static_cast<std::size_t>(i)] = i;
    }
    const int local_k = k / 2;
    return load_homequant_projection_shards_pair(
        store, key, n, k, std::move(rows), {0, local_k}, local_k, devices, pools);
}

std::array<cuda::DeviceTensor, 2> load_homequant_dense_rows_pair(
    const HomeQuantCheckpointStore& store,
    const std::string& key,
    safetensors::DType dtype,
    int full_rows,
    int columns,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools,
    const std::array<std::vector<int>, 2>& row_indices) {
    const auto full = store.load_cpu(key);
    const std::size_t element_bytes = safetensors::dtype_size(dtype);
    const std::size_t row_bytes = static_cast<std::size_t>(columns) * element_bytes;
    std::array<cuda::DeviceTensor, 2> result;
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<std::byte> rows(row_indices[rank].size() * row_bytes);
        for (std::size_t row = 0; row < row_indices[rank].size(); ++row) {
            const int source_row = row_indices[rank][row];
            if (source_row < 0 || source_row >= full_rows ||
                (static_cast<std::size_t>(source_row) + 1) * row_bytes > full.size())
                throw std::invalid_argument("HomeQuant dense TP shard row is out of bounds: " + key);
            std::memcpy(rows.data() + row * row_bytes,
                        full.data() + static_cast<std::size_t>(source_row) * row_bytes, row_bytes);
        }
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
        auto& out = result[static_cast<std::size_t>(rank)];
        out = cuda::DeviceTensor::allocate(*pools[static_cast<std::size_t>(rank)], dtype,
                                           {static_cast<std::int64_t>(row_indices[rank].size()), columns});
        cuda::cuda_check(cudaMemcpy(out.data(), rows.data(), rows.size(), cudaMemcpyHostToDevice),
                         "upload HomeQuant dense TP shard");
    }
    return result;
}

void validate_exl3_metadata(const CheckpointStore& store,
                            const std::string& base,
                            int k,
                            int n) {
    int k2 = 0;
    int tile_u16 = 0;
    validate_exl3_header(store, base, k, n, k2, tile_u16);
}

void append_projection_sizes(const CheckpointStore& store,
                             const std::string& base,
                             int n,
                             int tp_div,
                             bool include_w_scales,
                             std::vector<std::size_t>& sizes) {
    for (const char* suffix : {".trellis", ".suh", ".svh"}) {
        const auto byte_size = static_cast<std::size_t>(store.info(base + suffix).byte_size);
        sizes.push_back((tp_div == 2 && (std::string_view(suffix) == ".trellis")) ? byte_size / 2 : byte_size);
    }
    if (include_w_scales) {
        sizes.push_back(static_cast<std::size_t>(n / tp_div) * sizeof(float));
    }
}

void append_tp2_proj_sizes(const CheckpointStore& store,
                           const std::string& base,
                           int k,
                           int n,
                           bool shard_n,
                           bool include_w_scales,
                           std::vector<std::size_t>& sizes) {
    const auto trellis_bytes = static_cast<std::size_t>(store.info(base + ".trellis").byte_size);
    const auto suh_bytes = static_cast<std::size_t>(store.info(base + ".suh").byte_size);
    const auto svh_bytes = static_cast<std::size_t>(store.info(base + ".svh").byte_size);
    sizes.push_back(trellis_bytes / 2);
    sizes.push_back(shard_n ? suh_bytes : suh_bytes / 2);
    sizes.push_back(shard_n ? svh_bytes / 2 : svh_bytes);
    if (include_w_scales) {
        sizes.push_back(static_cast<std::size_t>(shard_n ? n / 2 : n) * sizeof(float));
    }
    (void)k;
}

void append_layer_sizes(const CheckpointStore& store,
                        const Qwen35DenseTextConfig& cfg,
                        int layer,
                        bool tp2,
                        bool w6a8_otf,
                        std::vector<std::size_t>& sizes) {
    const auto add_raw = [&](const std::string& key, int div = 1) {
        sizes.push_back(static_cast<std::size_t>(store.info(key).byte_size) / static_cast<std::size_t>(div));
    };
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
        if (tp2) {
            append_tp2_proj_sizes(store, layer_key(layer, "linear_attn.in_proj_qkv"), H, kGdnConvDim, true, w6a8_otf, sizes);
            append_tp2_proj_sizes(store, layer_key(layer, "linear_attn.in_proj_z"), H, kGdnValueDim, true, w6a8_otf, sizes);
            append_tp2_proj_sizes(store, layer_key(layer, "linear_attn.out_proj"), kGdnValueDim, H, false, w6a8_otf, sizes);
            add_raw(layer_key(layer, "linear_attn.in_proj_a.weight"), 2);
            add_raw(layer_key(layer, "linear_attn.in_proj_b.weight"), 2);
            add_raw(layer_key(layer, "linear_attn.conv1d.weight"), 2);
            add_raw(layer_key(layer, "linear_attn.A_log"), 2);
            add_raw(layer_key(layer, "linear_attn.dt_bias"), 2);
        } else {
            append_projection_sizes(store, layer_key(layer, "linear_attn.in_proj_qkv"), kGdnConvDim, 1, w6a8_otf, sizes);
            append_projection_sizes(store, layer_key(layer, "linear_attn.in_proj_z"), kGdnValueDim, 1, w6a8_otf, sizes);
            append_projection_sizes(store, layer_key(layer, "linear_attn.out_proj"), H, 1, w6a8_otf, sizes);
            add_raw(layer_key(layer, "linear_attn.in_proj_a.weight"));
            add_raw(layer_key(layer, "linear_attn.in_proj_b.weight"));
            add_raw(layer_key(layer, "linear_attn.conv1d.weight"));
            add_raw(layer_key(layer, "linear_attn.A_log"));
            add_raw(layer_key(layer, "linear_attn.dt_bias"));
        }
        add_raw(layer_key(layer, "linear_attn.norm.weight"));
    } else {
        const int Q2 = cfg.num_attention_heads * 2 * cfg.head_dim;
        const int KV = cfg.num_key_value_heads * cfg.head_dim;
        if (tp2) {
            append_tp2_proj_sizes(store, layer_key(layer, "self_attn.q_proj"), H, Q2, true, w6a8_otf, sizes);
            append_tp2_proj_sizes(store, layer_key(layer, "self_attn.k_proj"), H, KV, true, w6a8_otf, sizes);
            append_tp2_proj_sizes(store, layer_key(layer, "self_attn.v_proj"), H, KV, true, w6a8_otf, sizes);
            append_tp2_proj_sizes(store, layer_key(layer, "self_attn.o_proj"), Q2 / 2, H, false, w6a8_otf, sizes);
        } else {
            append_projection_sizes(store, layer_key(layer, "self_attn.q_proj"), Q2, 1, w6a8_otf, sizes);
            append_projection_sizes(store, layer_key(layer, "self_attn.k_proj"), KV, 1, w6a8_otf, sizes);
            append_projection_sizes(store, layer_key(layer, "self_attn.v_proj"), KV, 1, w6a8_otf, sizes);
            append_projection_sizes(store, layer_key(layer, "self_attn.o_proj"), H, 1, w6a8_otf, sizes);
        }
        add_raw(layer_key(layer, "self_attn.q_norm.weight"));
        add_raw(layer_key(layer, "self_attn.k_norm.weight"));
    }
    if (tp2) {
        append_tp2_proj_sizes(store, layer_key(layer, "mlp.gate_proj"), H, I, true, w6a8_otf, sizes);
        append_tp2_proj_sizes(store, layer_key(layer, "mlp.up_proj"), H, I, true, w6a8_otf, sizes);
        append_tp2_proj_sizes(store, layer_key(layer, "mlp.down_proj"), I, H, false, w6a8_otf, sizes);
    } else {
        append_projection_sizes(store, layer_key(layer, "mlp.gate_proj"), I, 1, w6a8_otf, sizes);
        append_projection_sizes(store, layer_key(layer, "mlp.up_proj"), I, 1, w6a8_otf, sizes);
        append_projection_sizes(store, layer_key(layer, "mlp.down_proj"), H, 1, w6a8_otf, sizes);
    }
    add_raw(layer_key(layer, "input_layernorm.weight"));
    add_raw(layer_key(layer, "post_attention_layernorm.weight"));
}

std::vector<std::size_t> single_gpu_layer_pool_capacities(const CheckpointStore& store,
                                                          const Qwen35DenseTextConfig& cfg,
                                                          bool w6a8_otf) {
    std::vector<std::vector<std::size_t>> layer_sizes;
    layer_sizes.reserve(static_cast<std::size_t>(cfg.num_hidden_layers));
    std::size_t max_count = 0;
    for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
        layer_sizes.emplace_back();
        append_layer_sizes(store, cfg, layer, false, w6a8_otf, layer_sizes.back());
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
    Exl3Projection native_in_proj_a;
    Exl3Projection native_in_proj_b;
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

cuda::DeviceTensor load_ab_range(const CheckpointStore& store,
                                 const std::string& key,
                                 std::initializer_list<std::uint64_t> full_shape,
                                 int rows,
                                 int cols,
                                 int row_offset,
                                 cuda::DeviceBufferPool& pool) {
    const auto& info = store.info(key);
    if (info.dtype != safetensors::DType::F16 && info.dtype != safetensors::DType::BF16) {
        throw std::runtime_error("GDN in_proj_a/b must be F16 or BF16: " + key);
    }
    store.validate_tensor(key, info.dtype, full_shape);
    const std::size_t off = static_cast<std::size_t>(row_offset) * cols * sizeof(std::uint16_t);
    const std::size_t bytes = static_cast<std::size_t>(rows) * cols * sizeof(std::uint16_t);
    return store.load_device_range(key, info.dtype, {rows, cols}, off, bytes, pool);
}

LayerWeights load_layer_single(const CheckpointStore& store,
                               const Qwen35DenseTextConfig& cfg,
                               int layer,
                               cuda::DeviceBufferPool& pool,
                               bool compute_w_scales,
                               cudaStream_t stream) {
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    LayerWeights w;
    if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
        w.qkv = load_exl3_full(store, layer_key(layer, "linear_attn.in_proj_qkv"), H, kGdnConvDim, pool, compute_w_scales, stream);
        w.z = load_exl3_full(store, layer_key(layer, "linear_attn.in_proj_z"), H, kGdnValueDim, pool, compute_w_scales, stream);
        w.gdn_out = load_exl3_full(store, layer_key(layer, "linear_attn.out_proj"), kGdnValueDim, H, pool, compute_w_scales, stream);
        w.in_proj_a = load_ab_range(store, layer_key(layer, "linear_attn.in_proj_a.weight"),
                                    {kGdnHeads, static_cast<std::uint64_t>(H)}, kGdnHeads, H, 0, pool);
        w.in_proj_b = load_ab_range(store, layer_key(layer, "linear_attn.in_proj_b.weight"),
                                    {kGdnHeads, static_cast<std::uint64_t>(H)}, kGdnHeads, H, 0, pool);
        w.conv1d = load_bf16(store, layer_key(layer, "linear_attn.conv1d.weight"),
                             {kGdnConvDim, 1, static_cast<std::uint64_t>(cfg.linear_conv_kernel_dim)}, pool);
        w.a_log = load_bf16(store, layer_key(layer, "linear_attn.A_log"), {kGdnHeads}, pool);
        w.dt_bias = load_bf16(store, layer_key(layer, "linear_attn.dt_bias"), {kGdnHeads}, pool);
        w.gdn_norm = load_bf16(store, layer_key(layer, "linear_attn.norm.weight"), {kGdnHeadDim}, pool);
    } else {
        w.q = load_exl3_full(store, layer_key(layer, "self_attn.q_proj"), H,
                             cfg.num_attention_heads * 2 * cfg.head_dim, pool, compute_w_scales, stream);
        w.k = load_exl3_full(store, layer_key(layer, "self_attn.k_proj"), H,
                             cfg.num_key_value_heads * cfg.head_dim, pool, compute_w_scales, stream);
        w.v = load_exl3_full(store, layer_key(layer, "self_attn.v_proj"), H,
                             cfg.num_key_value_heads * cfg.head_dim, pool, compute_w_scales, stream);
        w.attn_out = load_exl3_full(store, layer_key(layer, "self_attn.o_proj"),
                                    cfg.num_attention_heads * cfg.head_dim, H, pool, compute_w_scales, stream);
        w.q_norm = load_bf16(store, layer_key(layer, "self_attn.q_norm.weight"),
                             {static_cast<std::uint64_t>(cfg.head_dim)}, pool);
        w.k_norm = load_bf16(store, layer_key(layer, "self_attn.k_norm.weight"),
                             {static_cast<std::uint64_t>(cfg.head_dim)}, pool);
    }
    w.mlp_gate = load_exl3_full(store, layer_key(layer, "mlp.gate_proj"), H, I, pool, compute_w_scales, stream);
    w.mlp_up = load_exl3_full(store, layer_key(layer, "mlp.up_proj"), H, I, pool, compute_w_scales, stream);
    w.mlp_down = load_exl3_full(store, layer_key(layer, "mlp.down_proj"), I, H, pool, compute_w_scales, stream);
    w.input_norm = load_bf16(store, layer_key(layer, "input_layernorm.weight"), {static_cast<std::uint64_t>(H)}, pool);
    w.post_norm = load_bf16(store, layer_key(layer, "post_attention_layernorm.weight"), {static_cast<std::uint64_t>(H)}, pool);
    return w;
}

std::array<LayerWeights, 2> load_layer_tp2(
    const CheckpointStore& store,
    const Qwen35DenseTextConfig& cfg,
    int layer,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools,
    const std::array<cudaStream_t, 2>& streams,
    bool compute_w_scales) {
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    std::array<LayerWeights, 2> w;

    auto assign_pair = [&](auto member_ptr, std::array<Exl3Projection, 2>&& pair) {
        w[0].*member_ptr = std::move(pair[0]);
        w[1].*member_ptr = std::move(pair[1]);
    };

    if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
        assign_pair(&LayerWeights::qkv,
                    load_exl3_qkv_shards_pair(store, layer_key(layer, "linear_attn.in_proj_qkv"),
                                              H, devices, pools, streams, compute_w_scales));
        assign_pair(&LayerWeights::z,
                    load_exl3_output_shards_pair(store, layer_key(layer, "linear_attn.in_proj_z"),
                                                 H, kGdnValueDim, devices, pools, streams, compute_w_scales));
        auto conv_pair = load_conv1d_qkv_shards_pair(
            store, layer_key(layer, "linear_attn.conv1d.weight"),
            cfg.linear_conv_kernel_dim, devices, pools);
        for (int rank = 0; rank < 2; ++rank) {
            cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
            auto& pool = *pools[static_cast<std::size_t>(rank)];
            const cudaStream_t s = streams[static_cast<std::size_t>(rank)];
            const int heads_r = kGdnHeads / 2;
            w[static_cast<std::size_t>(rank)].gdn_out = load_exl3_input_shard(
                store, layer_key(layer, "linear_attn.out_proj"), kGdnValueDim, H, rank, pool, compute_w_scales, s);
            w[static_cast<std::size_t>(rank)].in_proj_a = load_ab_range(
                store, layer_key(layer, "linear_attn.in_proj_a.weight"),
                {kGdnHeads, static_cast<std::uint64_t>(H)}, heads_r, H, rank * heads_r, pool);
            w[static_cast<std::size_t>(rank)].in_proj_b = load_ab_range(
                store, layer_key(layer, "linear_attn.in_proj_b.weight"),
                {kGdnHeads, static_cast<std::uint64_t>(H)}, heads_r, H, rank * heads_r, pool);
            w[static_cast<std::size_t>(rank)].conv1d = std::move(conv_pair[static_cast<std::size_t>(rank)]);
            w[static_cast<std::size_t>(rank)].a_log = store.load_device_range(
                layer_key(layer, "linear_attn.A_log"), safetensors::DType::BF16, {heads_r},
                static_cast<std::uint64_t>(rank * heads_r) * sizeof(std::uint16_t),
                static_cast<std::size_t>(heads_r) * sizeof(std::uint16_t), pool);
            w[static_cast<std::size_t>(rank)].dt_bias = store.load_device_range(
                layer_key(layer, "linear_attn.dt_bias"), safetensors::DType::BF16, {heads_r},
                static_cast<std::uint64_t>(rank * heads_r) * sizeof(std::uint16_t),
                static_cast<std::size_t>(heads_r) * sizeof(std::uint16_t), pool);
            w[static_cast<std::size_t>(rank)].gdn_norm = load_bf16(
                store, layer_key(layer, "linear_attn.norm.weight"), {kGdnHeadDim}, pool);
        }
    } else {
        const int Q2 = cfg.num_attention_heads * 2 * cfg.head_dim;
        const int KV = cfg.num_key_value_heads * cfg.head_dim;
        assign_pair(&LayerWeights::q,
                    load_exl3_output_shards_pair(store, layer_key(layer, "self_attn.q_proj"),
                                                 H, Q2, devices, pools, streams, compute_w_scales));
        assign_pair(&LayerWeights::k,
                    load_exl3_output_shards_pair(store, layer_key(layer, "self_attn.k_proj"),
                                                 H, KV, devices, pools, streams, compute_w_scales));
        assign_pair(&LayerWeights::v,
                    load_exl3_output_shards_pair(store, layer_key(layer, "self_attn.v_proj"),
                                                 H, KV, devices, pools, streams, compute_w_scales));
        for (int rank = 0; rank < 2; ++rank) {
            cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
            auto& pool = *pools[static_cast<std::size_t>(rank)];
            const cudaStream_t s = streams[static_cast<std::size_t>(rank)];
            w[static_cast<std::size_t>(rank)].attn_out = load_exl3_input_shard(
                store, layer_key(layer, "self_attn.o_proj"), Q2 / 2, H, rank, pool, compute_w_scales, s);
            w[static_cast<std::size_t>(rank)].q_norm = load_bf16(
                store, layer_key(layer, "self_attn.q_norm.weight"),
                {static_cast<std::uint64_t>(cfg.head_dim)}, pool);
            w[static_cast<std::size_t>(rank)].k_norm = load_bf16(
                store, layer_key(layer, "self_attn.k_norm.weight"),
                {static_cast<std::uint64_t>(cfg.head_dim)}, pool);
        }
    }

    assign_pair(&LayerWeights::mlp_gate,
                load_exl3_output_shards_pair(store, layer_key(layer, "mlp.gate_proj"),
                                             H, I, devices, pools, streams, compute_w_scales));
    assign_pair(&LayerWeights::mlp_up,
                load_exl3_output_shards_pair(store, layer_key(layer, "mlp.up_proj"),
                                             H, I, devices, pools, streams, compute_w_scales));
    for (int rank = 0; rank < 2; ++rank) {
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
        auto& pool = *pools[static_cast<std::size_t>(rank)];
        const cudaStream_t s = streams[static_cast<std::size_t>(rank)];
        w[static_cast<std::size_t>(rank)].mlp_down = load_exl3_input_shard(
            store, layer_key(layer, "mlp.down_proj"), I, H, rank, pool, compute_w_scales, s);
        w[static_cast<std::size_t>(rank)].input_norm = load_bf16(
            store, layer_key(layer, "input_layernorm.weight"), {static_cast<std::uint64_t>(H)}, pool);
        w[static_cast<std::size_t>(rank)].post_norm = load_bf16(
            store, layer_key(layer, "post_attention_layernorm.weight"), {static_cast<std::uint64_t>(H)}, pool);
    }
    return w;
}

void append_homequant_projection_capacity(std::vector<std::size_t>& caps, int n, int k) {
    caps.push_back(static_cast<std::size_t>(n) * static_cast<std::size_t>(k) * 3 / 4);
    caps.push_back(static_cast<std::size_t>(n) * sizeof(float));
}

std::array<LayerWeights, 2> load_layer_homequant_tp2(
    const HomeQuantCheckpointStore& store,
    const Qwen35DenseTextConfig& cfg,
    int layer,
    const std::array<int, 2>& devices,
    const std::array<cuda::DeviceBufferPool*, 2>& pools) {
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    std::array<LayerWeights, 2> w;
    auto assign_pair = [&](auto member_ptr, std::array<Exl3Projection, 2>&& pair) {
        w[0].*member_ptr = std::move(pair[0]);
        w[1].*member_ptr = std::move(pair[1]);
    };

    if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
        const int local_q = kGdnKeyDim / 2;
        const int local_v = kGdnValueDim / 2;
        std::array<std::vector<int>, 2> qkv_rows;
        for (int rank = 0; rank < 2; ++rank) {
            auto& rows = qkv_rows[static_cast<std::size_t>(rank)];
            rows.reserve(static_cast<std::size_t>(local_q * 2 + local_v));
            for (int i = 0; i < local_q; ++i) rows.push_back(rank * local_q + i);
            for (int i = 0; i < local_q; ++i) rows.push_back(kGdnKeyDim + rank * local_q + i);
            for (int i = 0; i < local_v; ++i) rows.push_back(2 * kGdnKeyDim + rank * local_v + i);
        }
        assign_pair(&LayerWeights::qkv, load_homequant_projection_shards_pair(
            store, layer_key(layer, "linear_attn.in_proj_qkv.weight"), kGdnConvDim, H,
            qkv_rows, {0, 0}, H, devices, pools));
        assign_pair(&LayerWeights::z, load_homequant_output_shards_pair(
            store, layer_key(layer, "linear_attn.in_proj_z.weight"), kGdnValueDim, H, devices, pools));
        assign_pair(&LayerWeights::gdn_out, load_homequant_input_shards_pair(
            store, layer_key(layer, "linear_attn.out_proj.weight"), H, kGdnValueDim, devices, pools));
        assign_pair(&LayerWeights::native_in_proj_a, load_homequant_output_shards_pair(
            store, layer_key(layer, "linear_attn.in_proj_a.weight"), kGdnHeads, H, devices, pools));
        assign_pair(&LayerWeights::native_in_proj_b, load_homequant_output_shards_pair(
            store, layer_key(layer, "linear_attn.in_proj_b.weight"), kGdnHeads, H, devices, pools));
        auto conv_pair = load_homequant_dense_rows_pair(
            store, layer_key(layer, "linear_attn.conv1d.weight"), safetensors::DType::BF16,
            kGdnConvDim, cfg.linear_conv_kernel_dim, devices, pools, qkv_rows);
        for (int rank = 0; rank < 2; ++rank) {
            cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
            auto& pool = *pools[static_cast<std::size_t>(rank)];
            auto& out = w[static_cast<std::size_t>(rank)];
            const int heads = kGdnHeads / 2;
            out.conv1d = std::move(conv_pair[static_cast<std::size_t>(rank)]);
            out.a_log = store.load_device_range(
                layer_key(layer, "linear_attn.A_log"), HomeQuantPayload::Tensor,
                safetensors::DType::BF16, {heads},
                static_cast<std::uint64_t>(rank * heads) * sizeof(std::uint16_t),
                static_cast<std::size_t>(heads) * sizeof(std::uint16_t), pool);
            out.dt_bias = store.load_device_range(
                layer_key(layer, "linear_attn.dt_bias"), HomeQuantPayload::Tensor,
                safetensors::DType::BF16, {heads},
                static_cast<std::uint64_t>(rank * heads) * sizeof(std::uint16_t),
                static_cast<std::size_t>(heads) * sizeof(std::uint16_t), pool);
            out.gdn_norm = store.load_device(layer_key(layer, "linear_attn.norm.weight"),
                                             HomeQuantPayload::Tensor, pool);
        }
    } else {
        const int qn = cfg.num_attention_heads * 2 * cfg.head_dim;
        const int kv = cfg.num_key_value_heads * cfg.head_dim;
        assign_pair(&LayerWeights::q, load_homequant_output_shards_pair(
            store, layer_key(layer, "self_attn.q_proj.weight"), qn, H, devices, pools));
        assign_pair(&LayerWeights::k, load_homequant_output_shards_pair(
            store, layer_key(layer, "self_attn.k_proj.weight"), kv, H, devices, pools));
        assign_pair(&LayerWeights::v, load_homequant_output_shards_pair(
            store, layer_key(layer, "self_attn.v_proj.weight"), kv, H, devices, pools));
        assign_pair(&LayerWeights::attn_out, load_homequant_input_shards_pair(
            store, layer_key(layer, "self_attn.o_proj.weight"), H, cfg.num_attention_heads * cfg.head_dim,
            devices, pools));
        for (int rank = 0; rank < 2; ++rank) {
            cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
            auto& pool = *pools[static_cast<std::size_t>(rank)];
            auto& out = w[static_cast<std::size_t>(rank)];
            out.q_norm = store.load_device(layer_key(layer, "self_attn.q_norm.weight"),
                                           HomeQuantPayload::Tensor, pool);
            out.k_norm = store.load_device(layer_key(layer, "self_attn.k_norm.weight"),
                                           HomeQuantPayload::Tensor, pool);
        }
    }

    assign_pair(&LayerWeights::mlp_gate, load_homequant_output_shards_pair(
        store, layer_key(layer, "mlp.gate_proj.weight"), I, H, devices, pools));
    assign_pair(&LayerWeights::mlp_up, load_homequant_output_shards_pair(
        store, layer_key(layer, "mlp.up_proj.weight"), I, H, devices, pools));
    assign_pair(&LayerWeights::mlp_down, load_homequant_input_shards_pair(
        store, layer_key(layer, "mlp.down_proj.weight"), H, I, devices, pools));
    for (int rank = 0; rank < 2; ++rank) {
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(rank)]);
        auto& pool = *pools[static_cast<std::size_t>(rank)];
        auto& out = w[static_cast<std::size_t>(rank)];
        out.input_norm = store.load_device(layer_key(layer, "input_layernorm.weight"),
                                           HomeQuantPayload::Tensor, pool);
        out.post_norm = store.load_device(layer_key(layer, "post_attention_layernorm.weight"),
                                          HomeQuantPayload::Tensor, pool);
    }
    return w;
}

void append_homequant_layer_capacities(const Qwen35DenseTextConfig& cfg,
                                       int layer,
                                       std::vector<std::size_t>& caps) {
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size / 2;
    if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
        append_homequant_projection_capacity(caps, kGdnConvDim / 2, H);
        append_homequant_projection_capacity(caps, kGdnValueDim / 2, H);
        append_homequant_projection_capacity(caps, H, kGdnValueDim / 2);
        append_homequant_projection_capacity(caps, kGdnHeads / 2, H);
        append_homequant_projection_capacity(caps, kGdnHeads / 2, H);
        caps.push_back(static_cast<std::size_t>(kGdnConvDim / 2) * cfg.linear_conv_kernel_dim * sizeof(std::uint16_t));
        caps.push_back(static_cast<std::size_t>(kGdnHeads / 2) * sizeof(std::uint16_t));
        caps.push_back(static_cast<std::size_t>(kGdnHeads / 2) * sizeof(std::uint16_t));
        caps.push_back(static_cast<std::size_t>(kGdnHeadDim) * sizeof(std::uint16_t));
    } else {
        append_homequant_projection_capacity(caps, cfg.num_attention_heads * cfg.head_dim, H); // local Q + gate rows
        append_homequant_projection_capacity(caps, cfg.num_key_value_heads * cfg.head_dim, H);
        append_homequant_projection_capacity(caps, cfg.num_key_value_heads * cfg.head_dim, H);
        append_homequant_projection_capacity(caps, H, cfg.num_attention_heads * cfg.head_dim / 2);
        caps.push_back(static_cast<std::size_t>(cfg.head_dim) * sizeof(std::uint16_t));
        caps.push_back(static_cast<std::size_t>(cfg.head_dim) * sizeof(std::uint16_t));
    }
    append_homequant_projection_capacity(caps, I, H);
    append_homequant_projection_capacity(caps, I, H);
    append_homequant_projection_capacity(caps, H, I);
    caps.push_back(static_cast<std::size_t>(H) * sizeof(float));
    caps.push_back(static_cast<std::size_t>(H) * sizeof(float));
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

struct RankRuntime {
    int device_id = 0;
    bool active = false;
    cudaStream_t stream = nullptr;
    std::unique_ptr<cuda::DeviceBufferPool> model_pool;
    std::unique_ptr<cuda::DeviceBufferPool> layer_pool;
    std::unique_ptr<cuda::DeviceBufferPool> scratch_pool;
    std::unique_ptr<cuda::CublasBf16Gemm> gemm;
    std::unique_ptr<cuda::DeviceBufferPool> native_w8a8_pool;
    cuda::DeviceTensor native_w8a8_workspace;
    cuda::DeviceTensor native_w8a8_tensor_b;
    cuda::DeviceTensor native_w8a8_unpacked_weights;
    cuda::DeviceTensor native_w8a8_activation_i8;
    cuda::DeviceTensor native_w8a8_activation_scales;
    cuda::DeviceTensor native_w8a8_accumulators;
    std::unique_ptr<cuda::W8A8Gemm> native_w8a8_gemm;

    cuda::DeviceTensor embedding;
    cuda::DeviceTensor final_norm;
    Exl3Projection lm_head;
    std::vector<LayerWeights> resident_layers;

    cuda::DeviceTensor ids;
    cuda::DeviceTensor x;
    cuda::DeviceTensor residual;
    cuda::DeviceTensor normalized;
    cuda::DeviceTensor branch;
    cuda::DeviceTensor linear_a_had;
    cuda::DeviceTensor split_c;
    cuda::DeviceTensor w6a8_a_had_i8;
    cuda::DeviceTensor w6a8_act_scales_f32;
    cuda::DeviceTensor w6a8_split_c_i32;
    cuda::DeviceTensor w6a8_temp_w_nk_i8;
    cuda::DeviceTensor w6a8_accum_i32;
    std::unique_ptr<cuda::Exl3W6A8TempI8Context> w6a8_temp_i8_ctx;
    std::unique_ptr<cuda::DeviceBufferPool> w6a8_temp_i8_pool;
    std::unique_ptr<cuda::DeviceBufferPool> gdn_wy_pool;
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
    cuda::DeviceTensor native_pos_cos;
    cuda::DeviceTensor native_pos_sin;
    cuda::DeviceTensor yarn2_pos_cos;
    cuda::DeviceTensor yarn2_pos_sin;
    int native_max_seq_len = 0;
    int yarn2_max_seq_len = 0;
    cuda::DeviceTensor attention_split_output;
    cuda::DeviceTensor attention_split_lse;
    cuda::DeviceTensor k_step;
    cuda::DeviceTensor v_step;
    cuda::DeviceTensor lm_head_logits_shard;
    cuda::DeviceTensor lm_head_logits_full_peer;
    cuda::DeviceTensor sage_i8_q;
    cuda::DeviceTensor sage_i8_q_scales;
    cuda::DeviceTensor sage_i8_k;
    cuda::DeviceTensor sage_i8_k_scales;
    cuda::DeviceTensor sage_i8_k_mean;
    cuda::DeviceTensor sage_i8_k_mean_partial;
    cuda::DeviceTensor kvarn_q_i8;
    cuda::DeviceTensor kvarn_q_scales;
    cuda::DeviceTensor kvarn_seq_ids_dev;
    cuda::DeviceTensor kvarn_past_lens_dev;
    std::vector<std::shared_ptr<KvarnPagedKvCache>> kvarn_kv_caches;

    void init_stream() {
        if (!stream) {
            cuda::DeviceGuard guard(device_id);
            cuda::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                             "create Qwen35 rank stream");
        }
    }

    ~RankRuntime() {
        // Release DeviceTensors and pools before destroying stream and device context.
        resident_layers.clear();
        lm_head = {};
        embedding = {};
        final_norm = {};
        ids = {};
        x = {};
        residual = {};
        normalized = {};
        branch = {};
        linear_a_had = {};
        split_c = {};
        w6a8_a_had_i8 = {};
        w6a8_act_scales_f32 = {};
        w6a8_split_c_i32 = {};
        w6a8_temp_w_nk_i8 = {};
        w6a8_accum_i32 = {};
        w6a8_temp_i8_ctx.reset();
        w6a8_temp_i8_pool.reset();
        input_f16 = {};
        a_f16 = {};
        b_f16 = {};
        a_bf16 = {};
        b_bf16 = {};
        qkv = {};
        z = {};
        q = {};
        k = {};
        v = {};
        beta = {};
        g = {};
        core = {};
        gated = {};
        q_raw = {};
        k_raw = {};
        v_raw = {};
        q_states = {};
        gate_states = {};
        attn_out = {};
        mlp_gate = {};
        mlp_up = {};
        mlp_mid = {};
        native_pos_cos = {};
        native_pos_sin = {};
        yarn2_pos_cos = {};
        yarn2_pos_sin = {};
        native_max_seq_len = 0;
        yarn2_max_seq_len = 0;
        attention_split_output = {};
        attention_split_lse = {};
        k_step = {};
        v_step = {};
        lm_head_logits_shard = {};
        lm_head_logits_full_peer = {};
        sage_i8_q = {};
        sage_i8_q_scales = {};
        sage_i8_k = {};
        sage_i8_k_scales = {};
        sage_i8_k_mean = {};
        sage_i8_k_mean_partial = {};
        kvarn_q_i8 = {};
        kvarn_q_scales = {};
        kvarn_seq_ids_dev = {};
        kvarn_past_lens_dev = {};
        kvarn_kv_caches.clear();
        gemm.reset();
        gdn_wy_pool.reset();
        scratch_pool.reset();
        layer_pool.reset();
        model_pool.reset();
        if (stream) {
            cuda::DeviceGuard guard(device_id);
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

float event_elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    cuda::cuda_check(cudaEventSynchronize(b), "sync profile event");
    cuda::cuda_check(cudaEventElapsedTime(&ms, a, b), "elapsed profile time");
    return ms;
}

}  // namespace

struct Qwen35DenseTextModel::Impl {
    explicit Impl(const Qwen35DenseTextModelConfig& cfg) {
        const int num_ranks = cfg.enable_tp2 ? 2 : 1;
        for (int r = 0; r < num_ranks; ++r) {
            ranks[static_cast<std::size_t>(r)].device_id =
                cfg.enable_tp2 ? cfg.tp_devices[static_cast<std::size_t>(r)] : cfg.device_id;
            ranks[static_cast<std::size_t>(r)].active = true;
            ranks[static_cast<std::size_t>(r)].gemm = std::make_unique<cuda::CublasBf16Gemm>(
                ranks[static_cast<std::size_t>(r)].device_id, kGemmWorkspaceBytes);
        }
    }

    ~Impl() {
        if (prof_start) {
            cuda::DeviceGuard guard(ranks[0].device_id);
            cudaEventDestroy(prof_start);
            cudaEventDestroy(prof_end);
        }
    }

    std::unique_ptr<CheckpointStore> store;
    std::unique_ptr<HomeQuantCheckpointStore> homequant_store;
    std::array<RankRuntime, 2> ranks;
    std::unique_ptr<cuda::NvlinkAllReduceBf16> ar_hidden;
    std::unique_ptr<cuda::NvlinkAllReduceBf16> ar_logits;
    int max_gather_tokens = kMinLogitsGatherChunk;
    bool loaded = false;
    bool resolved_sage_int8_prefill = false;
    bool resolved_gdn_wy_prefill = false;
    GdnPrefillBackend resolved_gdn_backend = GdnPrefillBackend::RecurrenceFp32;
    KvCacheBackend resolved_kv_backend = KvCacheBackend::ContiguousBf16;
    std::array<std::size_t, 2> weight_bytes_per_rank{0, 0};
    Qwen35StageTimingsMs last_timings{};
    cudaEvent_t prof_start = nullptr;
    cudaEvent_t prof_end = nullptr;
    PrefillCudaGraphCache prefill_graph_cache;
};

namespace {

bool is_kvarn_backend(KvCacheBackend b) noexcept {
    return b == KvCacheBackend::K8V2Kvarn || b == KvCacheBackend::K4V2Kvarn;
}

struct KvarnStateLease {
    std::vector<std::weak_ptr<KvarnPagedKvCache>> c0;
    std::vector<std::weak_ptr<KvarnPagedKvCache>> c1;
    std::vector<int> s0;
    std::vector<int> s1;
    std::array<int, 2> devs{0, 1};
    int batch_size = 1;
    bool tp2 = false;

    ~KvarnStateLease() {
        const std::size_t bsz = static_cast<std::size_t>(std::max(1, batch_size));
        for (std::size_t i = 0; i < s0.size(); ++i) {
            const std::size_t layer = i / bsz;
            if (layer < c0.size()) {
                if (auto cache = c0[layer].lock()) {
                    try { cache->release_sequence(s0[i], nullptr); } catch (...) {}
                }
            }
        }
        if (tp2) {
            for (std::size_t i = 0; i < s1.size(); ++i) {
                const std::size_t layer = i / bsz;
                if (layer < c1.size()) {
                    if (auto cache = c1[layer].lock()) {
                        try { cache->release_sequence(s1[i], nullptr); } catch (...) {}
                    }
                }
            }
        }
    }
};

PrefillGraphKey build_prefill_graph_key(const Qwen35DenseTextModelConfig& cfg,
                                          bool resolved_sage_int8_prefill,
                                          int chunk_tokens) {
    PrefillGraphKey key;
    key.batch_size = 1;
    key.chunk_tokens = chunk_tokens;
    if (resolved_sage_int8_prefill) {
        key.attn_kind = PrefillGraphAttnKind::SageInt8;
    } else if (cfg.enable_sage_sm86_prefill) {
        key.attn_kind = PrefillGraphAttnKind::Fa2Bf16;
    } else {
        key.attn_kind = PrefillGraphAttnKind::DenseCausalBf16;
    }
    key.sage_int8_pv_mode = cfg.sage_int8_pv_mode;
    key.sage_int8_k_smooth_mode = cfg.sage_int8_k_smooth_mode;
    key.enable_tp2 = cfg.enable_tp2;
    key.enable_w6a8_otf = cfg.enable_w6a8_otf;
    key.enable_w6a8_temp_i8_prefill = cfg.enable_w6a8_temp_i8_prefill && (chunk_tokens >= 1024);
    return key;
}

std::array<PrefillRankStateBinding, 2> build_prefill_rank_bindings(
    const std::array<RankRuntime, 2>& ranks,
    const Qwen35DenseTextState& state) {
    std::array<PrefillRankStateBinding, 2> bindings;
    for (int r = 0; r < 2; ++r) {
        const auto& rank = ranks[static_cast<std::size_t>(r)];
        auto& b = bindings[static_cast<std::size_t>(r)];
        const auto& pos_cos = (state.rope_profile == RopeProfile::Yarn2)
            ? rank.yarn2_pos_cos : rank.native_pos_cos;
        const auto& pos_sin = (state.rope_profile == RopeProfile::Yarn2)
            ? rank.yarn2_pos_sin : rank.native_pos_sin;
        const int rank_rope_cap = (state.rope_profile == RopeProfile::Yarn2)
            ? rank.yarn2_max_seq_len : rank.native_max_seq_len;
        if (!pos_cos || !pos_sin || state.max_seq_len > rank_rope_cap ||
            state.max_seq_len > rope_profile_max_seq_len(state.rope_profile)) {
            throw std::logic_error("state rope_profile is incompatible with rank RoPE tables");
        }
        b.pos_cos = pos_cos.data();
        b.pos_sin = pos_sin.data();
        b.past_len = state.sequence_length;
        b.rope_max_seq_len = rank_rope_cap;
        b.kv_cache_max_seq_len = state.max_seq_len;
        b.gdn_conv_states.resize(48);
        b.gdn_recurrent_states.resize(48);
        for (std::size_t g = 0; g < 48; ++g) {
            const auto& conv = (r == 0) ? state.gdn_conv_states[g] : state.tp1_gdn_conv_states[g];
            const auto& rec = (r == 0) ? state.gdn_recurrent_states[g] : state.tp1_gdn_recurrent_states[g];
            b.gdn_conv_states[g] = const_cast<void*>(conv.data());
            b.gdn_recurrent_states[g] = const_cast<float*>(rec.data_as<const float>());
        }
        b.k_caches.resize(16);
        b.v_caches.resize(16);
        for (std::size_t a = 0; a < 16; ++a) {
            const auto& kc = (r == 0) ? state.attention_k_caches[a] : state.tp1_attention_k_caches[a];
            const auto& vc = (r == 0) ? state.attention_v_caches[a] : state.tp1_attention_v_caches[a];
            b.k_caches[a] = const_cast<void*>(kc.data());
            b.v_caches[a] = const_cast<void*>(vc.data());
        }
    }
    return bindings;
}

void ensure_prefill_graph_captured_impl(
    const Qwen35DenseTextModelConfig& cfg,
    std::array<RankRuntime, 2>& ranks,
    cuda::NvlinkAllReduceBf16& ar_hidden,
    bool resolved_sage_int8_prefill,
    PrefillCudaGraphCache& cache,
    const std::array<cudaStream_t, 2>& streams,
    const std::array<PrefillRankStateBinding, 2>& bindings,
    const PrefillGraphKey& key) {
    if (cache.has_entry(key)) {
        return;
    }

    const int H = cfg.model.hidden_size;
    const int V = cfg.model.vocab_size;
    const int local_I = cfg.model.intermediate_size / 2;
    const int gdn_conv_local = kGdnConvDim / 2;
    const int gdn_key_local = kGdnKeyDim / 2;
    const int gdn_val_local = kGdnValueDim / 2;
    const int gdn_heads_local = kGdnHeads / 2;
    const int gdn_k_heads_local = cfg.model.linear_num_key_heads / 2;
    const int local_q_heads = cfg.model.num_attention_heads / 2;
    const int local_kv_heads = cfg.model.num_key_value_heads / 2;
    const int M = key.chunk_tokens;
    const std::size_t Hbytes = static_cast<std::size_t>(M) * H * sizeof(std::uint16_t);
    const std::array<int, 2> devs{ranks[0].device_id, ranks[1].device_id};

    cache.ensure_captured(
        key, devs, streams, bindings,
        [&](int r, cudaStream_t s, PrefillRankGraphRecorder& rec) {
            auto& rank = ranks[static_cast<std::size_t>(r)];
            const auto& rb = bindings[static_cast<std::size_t>(r)];
            const auto run_lin = [&](const void* in_bf16, const Exl3Projection& proj, void* out_bf16) {
                cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                    in_bf16, proj.ptrs.suh_f16, rank.w6a8_a_had_i8.data_as<std::int8_t>(),
                    rank.w6a8_act_scales_f32.data_as<float>(), M, proj.ptrs.k, s);
                cuda::exl3_w6a8_gemm_only_bf16(
                    rank.w6a8_a_had_i8.data_as<const std::int8_t>(),
                    rank.w6a8_act_scales_f32.data_as<const float>(),
                    proj.ptrs, rank.w6a8_split_c_i32.data_as<std::int32_t>(), 16, out_bf16, M, s);
            };
            const auto get_w = [&](int layer) -> const LayerWeights& {
                return rank.resident_layers[static_cast<std::size_t>(layer)];
            };

            embedding_lookup_bf16<<<(M * H + 255) / 256, 256, 0, s>>>(
                rank.embedding.data_as<const __nv_bfloat16>(),
                rank.ids.data_as<const std::int32_t>(),
                rank.x.data_as<__nv_bfloat16>(), M, H, V);
            cuda::cuda_check(cudaGetLastError(), "Qwen3.8-27B embedding lookup (graph)");

            cuda::grouped_rms_norm_zero_centered_bf16(
                rank.x.data(), get_w(0).input_norm.data(), rank.normalized.data(),
                M, H, H, cfg.model.rms_norm_eps, s);

            std::size_t gdn_idx = 0;
            std::size_t attn_idx = 0;
            for (int layer = 0; layer < cfg.model.num_hidden_layers; ++layer) {
                const auto& w = get_w(layer);
                if (cfg.model.layer_kind(layer) == Qwen35LayerKind::Gdn) {
                    run_lin(rank.normalized.data(), w.qkv, rank.qkv.data());
                    run_lin(rank.normalized.data(), w.z, rank.z.data());
                    if (w.in_proj_a.dtype() == safetensors::DType::F16 ||
                        w.in_proj_b.dtype() == safetensors::DType::F16) {
                        cuda::bf16_to_f16(rank.normalized.data(), rank.input_f16.data(), Hbytes / 2, s);
                    }
                    const auto linear_ab = [&](const cuda::DeviceTensor& weight,
                                               cuda::DeviceTensor& out_f16,
                                               cuda::DeviceTensor& out_bf16) {
                        if (weight.dtype() == safetensors::DType::F16) {
                            rank.gemm->linear_f16(rank.input_f16.data(), weight.data(), out_f16.data(),
                                                  M, gdn_heads_local, H, s);
                            cuda::f16_to_bf16(out_f16.data(), out_bf16.data(),
                                              static_cast<std::size_t>(M) * gdn_heads_local, s);
                        } else {
                            rank.gemm->linear(rank.normalized.data(), weight.data(), out_bf16.data(),
                                              M, gdn_heads_local, H, s);
                        }
                    };
                    linear_ab(w.in_proj_a, rank.a_f16, rank.a_bf16);
                    linear_ab(w.in_proj_b, rank.b_f16, rank.b_bf16);

                    const bool has_prev = (rb.past_len != 0);
                    void* conv_ptr = rb.gdn_conv_states[gdn_idx];
                    rec.begin_capture_range(s);
                    qwen35_gdn_causal_conv1d_silu(
                        rank.qkv.data(), w.conv1d.data(), conv_ptr,
                        rank.q.data(), rank.k.data(), rank.v.data(),
                        1, M, gdn_conv_local, gdn_key_local, gdn_val_local, has_prev, s);
                    rec.record_gdn_conv1d(
                        s, gdn_idx,
                        GdnConvPrefillNodeSpec{
                            rank.qkv.data(), w.conv1d.data(), conv_ptr,
                            rank.q.data(), rank.k.data(), rank.v.data(),
                            1, M, gdn_conv_local, gdn_key_local, gdn_val_local, has_prev},
                        GdnConvUpdateNodeSpec{
                            rank.qkv.data(), conv_ptr, 1, M, gdn_conv_local});

                    qwen35_gdn_compute_gates(
                        rank.b_bf16.data(), rank.a_bf16.data(), w.dt_bias.data(), w.a_log.data(),
                        rank.beta.data_as<float>(), rank.g.data_as<float>(), M, gdn_heads_local, s);

                    float* rec_ptr = rb.gdn_recurrent_states[gdn_idx];
                    rec.begin_capture_range(s);
                    qwen35_gdn_delta_rule(
                        rank.q.data(), rank.k.data(), rank.v.data(),
                        rank.beta.data_as<const float>(), rank.g.data_as<const float>(),
                        rec_ptr, rank.core.data(),
                        1, M, gdn_k_heads_local, gdn_heads_local, kGdnHeadDim, has_prev, s);
                    rec.record_gdn_delta_rule(
                        s, gdn_idx,
                        GdnDeltaRuleNodeSpec{
                            rank.q.data(), rank.k.data(), rank.v.data(),
                            rank.beta.data_as<const float>(), rank.g.data_as<const float>(),
                            rec_ptr, rank.core.data(),
                            M, gdn_k_heads_local, gdn_heads_local, kGdnHeadDim, has_prev});

                    cuda::gated_rms_norm_silu_bf16(
                        rank.core.data(), rank.z.data(), w.gdn_norm.data(), rank.gated.data(),
                        M * gdn_heads_local, kGdnHeadDim, cfg.model.rms_norm_eps, s);
                    run_lin(rank.gated.data(), w.gdn_out, rank.branch.data());
                    ++gdn_idx;
                } else {
                    run_lin(rank.normalized.data(), w.q, rank.q_raw.data());
                    run_lin(rank.normalized.data(), w.k, rank.k_raw.data());
                    run_lin(rank.normalized.data(), w.v, rank.v_raw.data());

                    void* k_cache_ptr = rb.k_caches[attn_idx];
                    void* v_cache_ptr = rb.v_caches[attn_idx];
                    rec.begin_capture_range(s);
                    launch_qsa_prep_qkv_rope_cache(
                        rank.q_raw.data(), rank.k_raw.data(), rank.v_raw.data(),
                        w.q_norm.data(), w.k_norm.data(), rb.pos_cos, rb.pos_sin,
                        rank.q_states.data(), rank.gate_states.data(), k_cache_ptr, v_cache_ptr,
                        1, M, rb.past_len, rb.rope_max_seq_len, rb.kv_cache_max_seq_len,
                        local_q_heads, local_kv_heads, cfg.model.head_dim, kRotaryDim,
                        cfg.model.rms_norm_eps, s);
                    rec.record_qsa_prep(
                        s, attn_idx,
                        QsaPrepQkvNodeSpec{
                            rank.q_raw.data(), rank.k_raw.data(), rank.v_raw.data(),
                            w.q_norm.data(), w.k_norm.data(), rb.pos_cos, rb.pos_sin,
                            rank.q_states.data(), rank.gate_states.data(), k_cache_ptr, v_cache_ptr,
                            M, rb.past_len, rb.rope_max_seq_len, rb.kv_cache_max_seq_len,
                            true, local_q_heads, local_kv_heads, cfg.model.head_dim, kRotaryDim,
                            cfg.model.rms_norm_eps});

                    if (resolved_sage_int8_prefill) {
                        const SageInt8Sm86Scratch i8_scratch{
                            rank.sage_i8_q.data_as<std::int8_t>(),
                            rank.sage_i8_q_scales.data_as<float>(),
                            rank.sage_i8_k.data_as<std::int8_t>(),
                            rank.sage_i8_k_scales.data_as<float>(),
                            rank.sage_i8_k_mean.data_as<float>(),
                            rank.sage_i8_k_mean_partial.data_as<float>(),
                        };
                        const auto pv_mode = (cfg.sage_int8_pv_mode == 0)
                            ? SageInt8PvMode::Fp16TwoLevel
                            : SageInt8PvMode::Bf16Fp32;
                        const auto k_smooth = (cfg.sage_int8_k_smooth_mode == 1)
                            ? SageInt8KSmoothMode::None
                            : SageInt8KSmoothMode::GlobalMean;
                        const bool has_gm = (k_smooth == SageInt8KSmoothMode::GlobalMean);
                        const int visible = rb.past_len + M;
                        rec.begin_capture_range(s);
                        launch_sage_int8_sm86_quantize_qk(
                            rank.q_states.data(), k_cache_ptr, i8_scratch,
                            M, rb.past_len, local_q_heads, local_kv_heads,
                            cfg.model.head_dim, k_smooth, s);
                        rec.record_sage_quantize_qk(
                            s, attn_idx, has_gm,
                            SageKMeanPartialNodeSpec{
                                k_cache_ptr, i8_scratch.k_mean_partial, visible, local_kv_heads},
                            SageKMeanFinalizeNodeSpec{
                                i8_scratch.k_mean_partial, i8_scratch.k_mean, visible, local_kv_heads},
                            SageQuantizeKNodeSpec{
                                k_cache_ptr, has_gm ? i8_scratch.k_mean : nullptr,
                                i8_scratch.k_i8, i8_scratch.k_scales, visible, local_kv_heads});

                        rec.begin_capture_range(s);
                        launch_sage_int8_sm86_core(
                            i8_scratch, rank.gate_states.data(), v_cache_ptr,
                            rank.attn_out.data(), M, rb.past_len, rb.kv_cache_max_seq_len,
                            local_q_heads, local_kv_heads, cfg.model.head_dim, pv_mode, s);
                        rec.record_sage_core(
                            s, attn_idx,
                            SageInt8CoreNodeSpec{
                                i8_scratch.q_i8, i8_scratch.q_scales,
                                i8_scratch.k_i8, i8_scratch.k_scales,
                                rank.gate_states.data(), v_cache_ptr, rank.attn_out.data(),
                                M, rb.past_len, local_q_heads, local_kv_heads});
                    } else if (cfg.enable_sage_sm86_prefill) {
                        rec.begin_capture_range(s);
                        launch_sage_sm86_prefill_gqa(
                            rank.q_states.data(), rank.gate_states.data(), k_cache_ptr, v_cache_ptr,
                            rank.attn_out.data(), M, rb.past_len, rb.kv_cache_max_seq_len,
                            local_q_heads, local_kv_heads, cfg.model.head_dim, s);
                        rec.record_fa2_bf16(
                            s, attn_idx,
                            SageFa2Bf16NodeSpec{
                                rank.q_states.data(), rank.gate_states.data(),
                                k_cache_ptr, v_cache_ptr, rank.attn_out.data(),
                                M, rb.past_len, rb.kv_cache_max_seq_len,
                                local_q_heads, local_kv_heads});
                    } else {
                        rec.begin_capture_range(s);
                        launch_dense_causal_gqa_forward(
                            rank.q_states.data(), rank.gate_states.data(), k_cache_ptr, v_cache_ptr, nullptr,
                            rank.attn_out.data(), 1, M, rb.past_len, rb.kv_cache_max_seq_len,
                            local_q_heads, local_kv_heads, cfg.model.head_dim, s);
                        rec.record_dense_gqa(
                            s, attn_idx,
                            DenseCausalGqaNodeSpec{
                                rank.q_states.data(), rank.gate_states.data(),
                                k_cache_ptr, v_cache_ptr, nullptr, rank.attn_out.data(),
                                1, M, rb.past_len, rb.kv_cache_max_seq_len,
                                local_q_heads, local_kv_heads, cfg.model.head_dim});
                    }
                    run_lin(rank.attn_out.data(), w.attn_out, rank.branch.data());
                    ++attn_idx;
                }

                ar_hidden.all_reduce_rank(
                    r, rank.branch.data(), rank.normalized.data(), M, s,
                    rank.x.data(), w.post_norm.data(), cfg.model.rms_norm_eps, rank.residual.data());

                run_lin(rank.normalized.data(), w.mlp_gate, rank.mlp_gate.data());
                run_lin(rank.normalized.data(), w.mlp_up, rank.mlp_up.data());
                cuda::swiglu_bf16_raw(rank.mlp_gate.data(), rank.mlp_up.data(), rank.mlp_mid.data(),
                                      M * local_I, s);
                run_lin(rank.mlp_mid.data(), w.mlp_down, rank.branch.data());

                const void* next_norm_ptr = (layer + 1 < cfg.model.num_hidden_layers)
                    ? get_w(layer + 1).input_norm.data()
                    : rank.final_norm.data();
                ar_hidden.all_reduce_rank(
                    r, rank.branch.data(), rank.normalized.data(), M, s,
                    rank.residual.data(), next_norm_ptr, cfg.model.rms_norm_eps, rank.x.data());
            }
        });
}

}  // namespace

void Qwen35DenseTextState::reset(cudaStream_t stream) {
    const std::size_t bsz = static_cast<std::size_t>(std::max(1, batch_size));
    {
        cuda::DeviceGuard guard(tp_devices[0]);
        for (auto& state : gdn_conv_states) state.zero_async(stream);
        for (auto& state : gdn_recurrent_states) state.zero_async(stream);
        for (std::size_t i = 0; i < attention_paged_kv_caches.size(); ++i) {
            auto& cache = *attention_paged_kv_caches[i];
            const int sequence_id = attention_paged_sequence_ids.at(i);
            cache.release_sequence(sequence_id, stream);
            attention_paged_sequence_ids[i] = cache.create_sequence();
        }
        for (std::size_t i = 0; i < kvarn_r0_seq_ids.size(); ++i) {
            const std::size_t layer = i / bsz;
            attention_kvarn_kv_caches[layer]->reset_sequence(kvarn_r0_seq_ids[i], stream);
        }
    }
    if (enable_tp2) {
        cuda::DeviceGuard guard(tp_devices[1]);
        for (auto& state : tp1_gdn_conv_states) state.zero_async(nullptr);
        for (auto& state : tp1_gdn_recurrent_states) state.zero_async(nullptr);
        for (std::size_t i = 0; i < kvarn_r1_seq_ids.size(); ++i) {
            const std::size_t layer = i / bsz;
            tp1_attention_kvarn_kv_caches[layer]->reset_sequence(kvarn_r1_seq_ids[i], nullptr);
        }
        cuda::cuda_check(cudaDeviceSynchronize(), "reset TP=2 rank 1 states");
    }
    sequence_length = 0;
}

Qwen35DenseTextModel::Qwen35DenseTextModel(Qwen35DenseTextModelConfig config)
    : config_(std::move(config)), impl_(std::make_unique<Impl>(config_)) {
    config_.model.validate();
    if (config_.gdn_prefill_backend == GdnPrefillBackend::RecurrenceFp32 &&
        config_.enable_gdn_wy_prefill) {
        throw std::invalid_argument(
            "Qwen35DenseTextModel conflicting GDN prefill options: both RecurrenceFp32 and enable_gdn_wy_prefill requested");
    }
    impl_->resolved_kv_backend =
        (config_.kv_cache_backend != KvCacheBackend::ContiguousBf16)
            ? config_.kv_cache_backend
            : (config_.enable_paged_int8_kv ? KvCacheBackend::PagedInt8
                                             : KvCacheBackend::ContiguousBf16);
    if (impl_->resolved_kv_backend == KvCacheBackend::PagedInt8) {
        config_.enable_paged_int8_kv = true;
    }
    const bool use_kvarn = is_kvarn_backend(impl_->resolved_kv_backend);
    if (config_.model.checkpoint_dir.empty() || config_.max_seq_len <= 0 ||
        config_.max_forward_tokens <= 0 || config_.max_forward_tokens > config_.max_seq_len ||
        config_.max_batch_size <= 0 ||
        config_.kv_page_size <= 0 || config_.max_kv_physical_pages < 0 ||
        (use_kvarn && (config_.kvarn_group_size != 128 || config_.kvarn_sink_tokens < 0 ||
                       (config_.kvarn_sink_tokens % 128) != 0 || config_.kvarn_sinkhorn_iters <= 0)) ||
        (config_.enable_sage_sm86_prefill && (config_.enable_paged_int8_kv || use_kvarn)) ||
        ((config_.prefill_attention_backend == PrefillAttentionBackend::SageInt8 ||
          config_.enable_sage_int8_sm86_prefill) && (config_.enable_paged_int8_kv || use_kvarn))) {
        throw std::invalid_argument("Qwen35DenseTextModel requires valid sequence/cache settings");
    }
    if (config_.enable_homequant_native_w6a8 &&
        (!config_.enable_tp2 || config_.enable_w6a8_otf || config_.enable_w6a8_temp_i8_prefill ||
         config_.enable_prefill_cuda_graph)) {
        throw std::invalid_argument(
            "native HomeQuant W6A8 currently requires TP=2 and eager execution without EXL3 W6A8 transforms");
    }
    if (config_.enable_tp2) {
        if (config_.tp_devices[0] < 0 || config_.tp_devices[1] < 0 ||
            config_.tp_devices[0] == config_.tp_devices[1]) {
            throw std::invalid_argument("Qwen35DenseTextModel TP=2 requires two distinct valid GPU device IDs");
        }
        if (config_.enable_paged_int8_kv) {
            throw std::invalid_argument("Qwen35DenseTextModel TP=2 requires ContiguousBf16 or KVarN KV cache");
        }
        if ((config_.model.hidden_size % 128) != 0 ||
            ((config_.model.vocab_size / 2) % 128) != 0 ||
            ((config_.model.intermediate_size / 2) % 128) != 0) {
            throw std::invalid_argument("Qwen35DenseTextModel TP=2 requires 128-aligned local tensor dimensions");
        }
    }
}

Qwen35DenseTextModel::~Qwen35DenseTextModel() = default;

void Qwen35DenseTextModel::load() {
    if (impl_->loaded) return;
    const bool native_homequant = config_.enable_homequant_native_w6a8;
    if (native_homequant) {
        impl_->homequant_store = std::make_unique<HomeQuantCheckpointStore>(config_.model.checkpoint_dir);
        (void)inspect_qwen38_homequant_checkpoint(config_.model.checkpoint_dir);
    } else {
        impl_->store = std::make_unique<CheckpointStore>(config_.model.checkpoint_dir);
        validate_checkpoint(*impl_->store, config_.model);
    }

    const int num_ranks = config_.enable_tp2 ? 2 : 1;
    const int tp_div = config_.enable_tp2 ? 2 : 1;
    const int H = config_.model.hidden_size;
    const int I = config_.model.intermediate_size;
    const int V = config_.model.vocab_size;
    const int local_I = I / tp_div;
    const int local_V = V / tp_div;
    const int gdn_conv_local = kGdnConvDim / tp_div;
    const int gdn_key_local = kGdnKeyDim / tp_div;
    const int gdn_val_local = kGdnValueDim / tp_div;
    const int gdn_heads_local = kGdnHeads / tp_div;
    const int full_q = config_.model.num_attention_heads * config_.model.head_dim;
    const int full_kv = config_.model.num_key_value_heads * config_.model.head_dim;
    const int local_q = full_q / tp_div;
    const int local_kv = full_kv / tp_div;
    const int local_q_heads = config_.model.num_attention_heads / tp_div;

    const int M_int = std::max(config_.max_forward_tokens, config_.max_batch_size);
    const std::size_t M = static_cast<std::size_t>(M_int);
    impl_->max_gather_tokens = std::max(kMinLogitsGatherChunk, config_.max_batch_size);
    const std::size_t M_gather = static_cast<std::size_t>(impl_->max_gather_tokens);

    if (config_.max_seq_len <= 0 || config_.max_seq_len > 524288) {
        throw std::invalid_argument("Qwen35DenseTextModel max_seq_len must be in [1, 524288]");
    }
    if (config_.rope_profile == RopeProfile::Native &&
        !config_.enable_concurrent_rope_profiles &&
        config_.max_seq_len > rope_profile_max_seq_len(RopeProfile::Native)) {
        throw std::invalid_argument(
            "Native RoPE profile max_seq_len cannot exceed 262144; use RopeProfile::Yarn2 for 512K");
    }
    const bool need_native_rope =
        (config_.rope_profile == RopeProfile::Native) || config_.enable_concurrent_rope_profiles;
    const bool need_yarn2_rope =
        (config_.rope_profile == RopeProfile::Yarn2) || config_.enable_concurrent_rope_profiles;
    const int native_rope_max_seq = need_native_rope
        ? std::min(config_.max_seq_len, rope_profile_max_seq_len(RopeProfile::Native))
        : 0;
    const int yarn2_rope_max_seq = need_yarn2_rope
        ? std::min(config_.max_seq_len, rope_profile_max_seq_len(RopeProfile::Yarn2))
        : 0;

    if (config_.enable_stage_profiling) {
        cuda::DeviceGuard guard(impl_->ranks[0].device_id);
        cuda::cuda_check(cudaEventCreate(&impl_->prof_start), "create prof_start event");
        cuda::cuda_check(cudaEventCreate(&impl_->prof_end), "create prof_end event");
    }

    bool all_sm86 = true;
    for (int r = 0; r < num_ranks; ++r) {
        cudaDeviceProp prop{};
        cuda::cuda_check(cudaGetDeviceProperties(&prop, impl_->ranks[static_cast<std::size_t>(r)].device_id),
                         "query device compute capability");
        if (prop.major != 8 || prop.minor != 6) {
            all_sm86 = false;
        }
    }
    const bool use_kvarn = is_kvarn_backend(impl_->resolved_kv_backend);
    const bool sage_int8_compatible =
        all_sm86 && !config_.enable_paged_int8_kv && !use_kvarn && (config_.model.head_dim == 256);
    if (config_.prefill_attention_backend == PrefillAttentionBackend::FlashAttn2Bf16 || use_kvarn) {
        impl_->resolved_sage_int8_prefill = false;
    } else if (config_.prefill_attention_backend == PrefillAttentionBackend::SageInt8 ||
               config_.enable_sage_int8_sm86_prefill) {
        if (!sage_int8_compatible) {
            throw std::invalid_argument(
                "SM86 SageAttention INT8 prefill requires SM86 GPUs, contiguous BF16 KV cache, and head_dim=256");
        }
        impl_->resolved_sage_int8_prefill = true;
    } else {
        impl_->resolved_sage_int8_prefill =
            (config_.enable_w6a8_otf || config_.enable_homequant_native_w6a8) && sage_int8_compatible;
    }

    for (int r = 0; r < num_ranks; ++r) {
        auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
        rank.init_stream();
        cuda::DeviceGuard guard(rank.device_id);

        if (native_homequant) {
            const auto& store = *impl_->homequant_store;
            std::vector<std::size_t> model_caps{
                static_cast<std::size_t>(V) * H * sizeof(std::uint16_t),
                static_cast<std::size_t>(H) * sizeof(float),
                static_cast<std::size_t>(local_V) * H * sizeof(std::uint16_t),
            };
            for (int layer = 0; layer < config_.model.num_hidden_layers; ++layer) {
                append_homequant_layer_capacities(config_.model, layer, model_caps);
            }
            rank.model_pool = std::make_unique<cuda::DeviceBufferPool>(rank.device_id, model_caps);
            rank.embedding = store.load_device(text_key("embed_tokens.weight"), HomeQuantPayload::Tensor,
                                               *rank.model_pool);
            rank.final_norm = store.load_device(text_key("norm.weight"), HomeQuantPayload::Tensor,
                                                *rank.model_pool);
            continue;
        }

        const auto& store = *impl_->store;
        std::vector<std::size_t> model_caps{
            static_cast<std::size_t>(store.info(text_key("embed_tokens.weight")).byte_size),
            static_cast<std::size_t>(store.info(text_key("norm.weight")).byte_size),
        };
        if (config_.enable_tp2) {
            append_tp2_proj_sizes(store, "lm_head", H, V, true, config_.enable_w6a8_otf, model_caps);
            for (int layer = 0; layer < config_.model.num_hidden_layers; ++layer) {
                append_layer_sizes(store, config_.model, layer, true, config_.enable_w6a8_otf, model_caps);
            }
        } else {
            append_projection_sizes(store, "lm_head", V, 1, config_.enable_w6a8_otf, model_caps);
        }
        rank.model_pool = std::make_unique<cuda::DeviceBufferPool>(rank.device_id, model_caps);
        rank.embedding = store.load_device(text_key("embed_tokens.weight"), *rank.model_pool);
        rank.final_norm = load_bf16(store, text_key("norm.weight"),
                                    {static_cast<std::uint64_t>(H)}, *rank.model_pool);
        if (!config_.enable_tp2) {
            rank.lm_head = load_exl3_full(store, "lm_head", H, V, *rank.model_pool,
                                          config_.enable_w6a8_otf, rank.stream);
            rank.layer_pool = std::make_unique<cuda::DeviceBufferPool>(
                rank.device_id, single_gpu_layer_pool_capacities(store, config_.model, config_.enable_w6a8_otf));
            impl_->weight_bytes_per_rank[0] = rank.model_pool->reserved_bytes();
        }
    }

    if (config_.enable_tp2) {
        std::array<cuda::DeviceBufferPool*, 2> m_pools{
            impl_->ranks[0].model_pool.get(), impl_->ranks[1].model_pool.get()};
        std::array<cudaStream_t, 2> streams{
            impl_->ranks[0].stream, impl_->ranks[1].stream};
        if (native_homequant) {
            const auto& hq_store = *impl_->homequant_store;
            const std::array<std::vector<int>, 2> lm_rows = [&] {
                std::array<std::vector<int>, 2> rows;
                for (int rank = 0; rank < 2; ++rank) {
                    rows[static_cast<std::size_t>(rank)].resize(static_cast<std::size_t>(local_V));
                    for (int i = 0; i < local_V; ++i)
                        rows[static_cast<std::size_t>(rank)][static_cast<std::size_t>(i)] = rank * local_V + i;
                }
                return rows;
            }();
            auto lm_pair = load_homequant_dense_rows_pair(
                hq_store, "lm_head.weight", safetensors::DType::BF16, V, H,
                config_.tp_devices, m_pools, lm_rows);
            for (int rank = 0; rank < 2; ++rank) {
                auto& lm = impl_->ranks[static_cast<std::size_t>(rank)].lm_head;
                lm.native_bf16_weight = std::move(lm_pair[static_cast<std::size_t>(rank)]);
                lm.native_bf16 = true;
                lm.ptrs.n = local_V;
                lm.ptrs.k = H;
            }
            for (auto& rank : impl_->ranks) {
                rank.resident_layers.reserve(static_cast<std::size_t>(config_.model.num_hidden_layers));
            }
            for (int layer = 0; layer < config_.model.num_hidden_layers; ++layer) {
                auto layer_pair = load_layer_homequant_tp2(
                    hq_store, config_.model, layer, config_.tp_devices, m_pools);
                impl_->ranks[0].resident_layers.push_back(std::move(layer_pair[0]));
                impl_->ranks[1].resident_layers.push_back(std::move(layer_pair[1]));
            }
        } else {
            const auto& store = *impl_->store;
            auto lm_pair = load_exl3_output_shards_pair(
                store, "lm_head", H, V, config_.tp_devices, m_pools, streams, config_.enable_w6a8_otf);
            impl_->ranks[0].lm_head = std::move(lm_pair[0]);
            impl_->ranks[1].lm_head = std::move(lm_pair[1]);

            impl_->ranks[0].resident_layers.reserve(static_cast<std::size_t>(config_.model.num_hidden_layers));
            impl_->ranks[1].resident_layers.reserve(static_cast<std::size_t>(config_.model.num_hidden_layers));
            for (int layer = 0; layer < config_.model.num_hidden_layers; ++layer) {
                auto layer_pair = load_layer_tp2(
                    store, config_.model, layer, config_.tp_devices, m_pools, streams, config_.enable_w6a8_otf);
                impl_->ranks[0].resident_layers.push_back(std::move(layer_pair[0]));
                impl_->ranks[1].resident_layers.push_back(std::move(layer_pair[1]));
            }
        }
        impl_->weight_bytes_per_rank[0] = impl_->ranks[0].model_pool->reserved_bytes();
        impl_->weight_bytes_per_rank[1] = impl_->ranks[1].model_pool->reserved_bytes();
    }

    const std::initializer_list<std::pair<int, int>> local_shapes = {
        {H, gdn_conv_local}, {H, gdn_val_local}, {gdn_val_local, H},
        {H, local_q * 2},    {H, local_kv},      {local_q, H},
        {H, local_I},        {local_I, H},       {H, local_V}};
    const std::initializer_list<std::pair<int, int>> layer_local_shapes = {
        {H, gdn_conv_local}, {H, gdn_val_local}, {gdn_val_local, H},
        {H, local_q * 2},    {H, local_kv},      {local_q, H},
        {H, local_I},        {local_I, H}};
    const std::size_t max_linear = static_cast<std::size_t>(
        std::max({H, local_I, gdn_val_local, local_q}));
    std::size_t max_temp_w_bytes = 0;
    int max_layer_n = 0;
    for (const auto& [sk, sn] : layer_local_shapes) {
        max_temp_w_bytes = std::max(max_temp_w_bytes, static_cast<std::size_t>(sk) * static_cast<std::size_t>(sn));
        max_layer_n = std::max(max_layer_n, sn);
    }
    const bool alloc_temp_i8 = config_.enable_w6a8_otf && config_.enable_w6a8_temp_i8_prefill &&
        !config_.force_w6a8_opt3a_prefill && config_.enable_tp2 &&
        config_.kv_cache_backend == KvCacheBackend::ContiguousBf16 && !config_.enable_paged_int8_kv &&
        config_.rope_profile == RopeProfile::Native &&
        !config_.enable_prefill_cuda_graph && impl_->resolved_sage_int8_prefill &&
        config_.max_seq_len <= 32768 && M_int >= 1024;

    std::size_t split_f32_elems = 0;
    std::size_t split_i32_elems = 0;
    if (config_.enable_w6a8_otf) {
        split_i32_elems = cuda::exl3_w6a8_max_split_i32_elements(M_int, local_shapes, 16);
    } else {
        split_f32_elems = cuda::exl3_max_split_c_elements(M_int, local_shapes, 16);
    }

    for (int r = 0; r < num_ranks; ++r) {
        auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
        cuda::DeviceGuard guard(rank.device_id);
        const int rope_batch_dim = use_kvarn ? 1 : config_.max_batch_size;
        std::vector<std::size_t> scratch_caps{
            M * sizeof(std::int32_t),                                // ids
            M * H * 2, M * H * 2, M * H * 2, M * H * 2,              // x, residual, normalized, branch
            M * H * 2,                                               // input_f16
            M * gdn_heads_local * 2, M * gdn_heads_local * 2,        // a_f16, b_f16
            M * gdn_heads_local * 2, M * gdn_heads_local * 2,        // a_bf16, b_bf16
            M * gdn_conv_local * 2, M * gdn_val_local * 2,           // qkv, z
            M * gdn_key_local * 2, M * gdn_key_local * 2, M * gdn_val_local * 2,  // q, k, v
            M * gdn_heads_local * sizeof(float), M * gdn_heads_local * sizeof(float),  // beta, g
            M * gdn_val_local * 2, M * gdn_val_local * 2,            // core, gated
            M * (local_q * 2) * 2, M * local_kv * 2, M * local_kv * 2,  // q_raw, k_raw, v_raw
            M * local_q * 2, M * local_q * 2, M * local_q * 2,       // q_states, gate_states, attn_out
            M * local_I * 2, M * local_I * 2, M * local_I * 2,       // mlp_gate, mlp_up, mlp_mid
        };
        if (native_rope_max_seq > 0) {
            const std::size_t bytes =
                static_cast<std::size_t>(rope_batch_dim) * native_rope_max_seq * (kRotaryDim / 2) * 2;
            scratch_caps.push_back(bytes);
            scratch_caps.push_back(bytes);
        }
        if (yarn2_rope_max_seq > 0) {
            const std::size_t bytes =
                static_cast<std::size_t>(rope_batch_dim) * yarn2_rope_max_seq * (kRotaryDim / 2) * 2;
            scratch_caps.push_back(bytes);
            scratch_caps.push_back(bytes);
        }
        if (config_.enable_w6a8_otf) {
            scratch_caps.push_back(M * max_linear * sizeof(std::int8_t));
            scratch_caps.push_back(M * sizeof(float));
            scratch_caps.push_back(split_i32_elems * sizeof(std::int32_t));
        } else {
            scratch_caps.push_back(M * max_linear * 2);
            scratch_caps.push_back(split_f32_elems * sizeof(float));
        }
        if (config_.enable_splitkv_decode || use_kvarn) {
            scratch_caps.push_back(static_cast<std::size_t>(config_.max_batch_size) * local_q_heads *
                                   kDenseAttentionMaxSplits * config_.model.head_dim * sizeof(float));
            scratch_caps.push_back(static_cast<std::size_t>(config_.max_batch_size) * local_q_heads *
                                   kDenseAttentionMaxSplits * sizeof(float));
        }
        if (config_.enable_paged_int8_kv) {
            scratch_caps.push_back(M * local_kv * 2);
            scratch_caps.push_back(M * local_kv * 2);
        }
        if (use_kvarn) {
            const std::size_t hd = static_cast<std::size_t>(config_.model.head_dim);
            scratch_caps.push_back(static_cast<std::size_t>(local_q_heads) * M * hd * sizeof(std::int8_t));
            scratch_caps.push_back(static_cast<std::size_t>(local_q_heads) * M * sizeof(float));
            scratch_caps.push_back(static_cast<std::size_t>(config_.max_batch_size) * sizeof(std::int32_t));
            scratch_caps.push_back(static_cast<std::size_t>(config_.max_batch_size) * sizeof(std::int32_t));
        }
        if (impl_->resolved_sage_int8_prefill) {
            const std::size_t kvh = static_cast<std::size_t>(config_.model.num_key_value_heads / tp_div);
            const std::size_t hd = static_cast<std::size_t>(config_.model.head_dim);
            const std::size_t max_seq = static_cast<std::size_t>(config_.max_seq_len);
            scratch_caps.push_back(static_cast<std::size_t>(local_q_heads) * M * hd * sizeof(std::int8_t));
            scratch_caps.push_back(static_cast<std::size_t>(local_q_heads) * M * sizeof(float));
            scratch_caps.push_back(kvh * max_seq * hd * sizeof(std::int8_t));
            scratch_caps.push_back(kvh * max_seq * sizeof(float));
            scratch_caps.push_back(kvh * hd * sizeof(float));
            scratch_caps.push_back(kvh * 64 * hd * sizeof(float));
        }
        if (config_.enable_tp2) {
            scratch_caps.push_back(M_gather * static_cast<std::size_t>(local_V) * 2);
            if (r == 1) {
                scratch_caps.push_back(M_gather * static_cast<std::size_t>(V) * 2);
            }
        }

        rank.scratch_pool = std::make_unique<cuda::DeviceBufferPool>(rank.device_id, scratch_caps);
        if (native_homequant) {
            const std::size_t max_nk = std::max({
                static_cast<std::size_t>(gdn_conv_local) * H,
                static_cast<std::size_t>(gdn_val_local) * H,
                static_cast<std::size_t>(H) * gdn_val_local,
                static_cast<std::size_t>(gdn_heads_local) * H,
                static_cast<std::size_t>(local_q * 2) * H,
                static_cast<std::size_t>(local_kv) * H,
                static_cast<std::size_t>(H) * local_q,
                static_cast<std::size_t>(local_I) * H,
                static_cast<std::size_t>(H) * local_I});
            const std::size_t max_k = static_cast<std::size_t>(
                std::max({H, local_I, local_q}));
            const std::size_t max_n = static_cast<std::size_t>(
                std::max({gdn_conv_local, gdn_val_local, H, local_q * 2, local_kv, local_I}));
            const std::size_t max_mk = M * max_k;
            const std::size_t max_mn = M * max_n;
            constexpr std::size_t workspace_bytes = 32u * 1024u * 1024u;
            rank.native_w8a8_pool = std::make_unique<cuda::DeviceBufferPool>(rank.device_id,
                std::vector<std::size_t>{workspace_bytes, max_nk, max_mk, M * sizeof(float), max_nk,
                                         max_mn * sizeof(std::int32_t)});
            rank.native_w8a8_workspace = cuda::DeviceTensor::allocate(
                *rank.native_w8a8_pool, safetensors::DType::U8,
                {static_cast<std::int64_t>(workspace_bytes)});
            rank.native_w8a8_unpacked_weights = cuda::DeviceTensor::allocate(
                *rank.native_w8a8_pool, safetensors::DType::I8,
                {static_cast<std::int64_t>(max_nk)});
            rank.native_w8a8_activation_i8 = cuda::DeviceTensor::allocate(
                *rank.native_w8a8_pool, safetensors::DType::I8,
                {static_cast<std::int64_t>(max_mk)});
            rank.native_w8a8_activation_scales = cuda::DeviceTensor::allocate(
                *rank.native_w8a8_pool, safetensors::DType::F32, {M_int});
            rank.native_w8a8_accumulators = cuda::DeviceTensor::allocate(
                *rank.native_w8a8_pool, safetensors::DType::I32,
                {static_cast<std::int64_t>(max_mn)});
            rank.native_w8a8_tensor_b = cuda::DeviceTensor::allocate(
                *rank.native_w8a8_pool, safetensors::DType::I8,
                {static_cast<std::int64_t>(max_nk)});
            rank.native_w8a8_gemm = std::make_unique<cuda::W8A8Gemm>(
                rank.native_w8a8_workspace.lease(), rank.native_w8a8_activation_i8.lease(),
                rank.native_w8a8_tensor_b.lease(), rank.native_w8a8_accumulators.lease());
        }
        rank.ids = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::I32, {M_int});
        rank.x = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, H});
        rank.residual = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, H});
        rank.normalized = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, H});
        rank.branch = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, H});
        if (config_.enable_w6a8_otf) {
            rank.w6a8_a_had_i8 = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::I8, {M_int, static_cast<std::int64_t>(max_linear)});
            rank.w6a8_act_scales_f32 = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32, {M_int});
            rank.w6a8_split_c_i32 = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::I32, {static_cast<std::int64_t>(split_i32_elems)});
            if (alloc_temp_i8) {
                try {
                    rank.w6a8_temp_i8_pool = std::make_unique<cuda::DeviceBufferPool>(rank.device_id,
                        std::vector<std::size_t>{max_temp_w_bytes,
                            M * static_cast<std::size_t>(max_layer_n) * sizeof(std::int32_t)});
                    rank.w6a8_temp_w_nk_i8 = cuda::DeviceTensor::allocate(
                        *rank.w6a8_temp_i8_pool, safetensors::DType::I8,
                        {static_cast<std::int64_t>(max_temp_w_bytes)});
                    rank.w6a8_accum_i32 = cuda::DeviceTensor::allocate(
                        *rank.w6a8_temp_i8_pool, safetensors::DType::I32, {M_int, max_layer_n});
                    rank.w6a8_temp_i8_ctx = std::make_unique<cuda::Exl3W6A8TempI8Context>(rank.device_id);
                    for (const auto& [sk, sn] : layer_local_shapes) {
                        rank.w6a8_temp_i8_ctx->prewarm_plan(M_int, sn, sk);
                    }
                } catch (const std::exception&) {
                    for (auto& temp_rank : impl_->ranks) {
                        cuda::DeviceGuard temp_guard(temp_rank.device_id);
                        temp_rank.w6a8_temp_i8_ctx.reset();
                        temp_rank.w6a8_temp_w_nk_i8 = {};
                        temp_rank.w6a8_accum_i32 = {};
                        temp_rank.w6a8_temp_i8_pool.reset();
                    }
                    config_.enable_w6a8_temp_i8_prefill = false;
                }
            }
        } else {
            rank.linear_a_had = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F16, {M_int, static_cast<std::int64_t>(max_linear)});
            rank.split_c = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32, {static_cast<std::int64_t>(split_f32_elems)});
        }
        rank.input_f16 = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::F16, {M_int, H});
        rank.a_f16 = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::F16, {M_int, gdn_heads_local});
        rank.b_f16 = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::F16, {M_int, gdn_heads_local});
        rank.a_bf16 = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_heads_local});
        rank.b_bf16 = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_heads_local});
        rank.qkv = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_conv_local});
        rank.z = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_val_local});
        rank.q = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_key_local});
        rank.k = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_key_local});
        rank.v = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_val_local});
        rank.beta = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::F32, {M_int, gdn_heads_local});
        rank.g = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::F32, {M_int, gdn_heads_local});
        rank.core = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_val_local});
        rank.gated = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, gdn_val_local});
        rank.q_raw = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_q * 2});
        rank.k_raw = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_kv});
        rank.v_raw = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_kv});
        rank.q_states = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_q});
        rank.gate_states = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_q});
        rank.attn_out = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_q});
        rank.mlp_gate = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_I});
        rank.mlp_up = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_I});
        rank.mlp_mid = cuda::DeviceTensor::allocate(*rank.scratch_pool, safetensors::DType::BF16, {M_int, local_I});
        rank.native_max_seq_len = native_rope_max_seq;
        rank.yarn2_max_seq_len = yarn2_rope_max_seq;
        if (native_rope_max_seq > 0) {
            rank.native_pos_cos = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::BF16,
                {rope_batch_dim, native_rope_max_seq, kRotaryDim / 2});
            rank.native_pos_sin = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::BF16,
                {rope_batch_dim, native_rope_max_seq, kRotaryDim / 2});
        }
        if (yarn2_rope_max_seq > 0) {
            rank.yarn2_pos_cos = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::BF16,
                {rope_batch_dim, yarn2_rope_max_seq, kRotaryDim / 2});
            rank.yarn2_pos_sin = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::BF16,
                {rope_batch_dim, yarn2_rope_max_seq, kRotaryDim / 2});
        }
        if (config_.enable_splitkv_decode || use_kvarn) {
            rank.attention_split_output = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32,
                {config_.max_batch_size, local_q_heads, kDenseAttentionMaxSplits, config_.model.head_dim});
            rank.attention_split_lse = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32,
                {config_.max_batch_size, local_q_heads, kDenseAttentionMaxSplits});
        }
        if (config_.enable_paged_int8_kv) {
            rank.k_step = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::BF16,
                {M_int, config_.model.num_key_value_heads / tp_div, config_.model.head_dim});
            rank.v_step = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::BF16,
                {M_int, config_.model.num_key_value_heads / tp_div, config_.model.head_dim});
        }
        if (use_kvarn) {
            rank.kvarn_q_i8 = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::I8,
                {local_q_heads, M_int, config_.model.head_dim});
            rank.kvarn_q_scales = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32,
                {local_q_heads, M_int});
            rank.kvarn_seq_ids_dev = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::I32,
                {config_.max_batch_size});
            rank.kvarn_past_lens_dev = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::I32,
                {config_.max_batch_size});

            const int local_kv_heads = config_.model.num_key_value_heads / tp_div;
            const int max_seqs = std::max({config_.max_kv_sequences, config_.max_batch_size, 1});
            const int pages_per_seq =
                (config_.max_seq_len + config_.kvarn_group_size - 1) / config_.kvarn_group_size;
            const int max_phys_pages = (config_.max_kv_physical_pages > 0)
                ? config_.max_kv_physical_pages
                : (pages_per_seq * max_seqs);
            rank.kvarn_kv_caches.clear();
            for (int layer = 0; layer < config_.model.num_hidden_layers; ++layer) {
                if (config_.model.layer_kind(layer) != Qwen35LayerKind::FullAttention) continue;
                KvarnPagedKvCacheConfig kv_cfg;
                kv_cfg.device_id = rank.device_id;
                kv_cfg.max_sequences = max_seqs;
                kv_cfg.max_seq_len = config_.max_seq_len;
                kv_cfg.page_size = config_.kvarn_group_size;
                kv_cfg.max_physical_pages = max_phys_pages;
                kv_cfg.max_forward_tokens = M_int;
                kv_cfg.num_kv_heads = local_kv_heads;
                kv_cfg.head_dim = config_.model.head_dim;
                kv_cfg.sink_tokens = config_.kvarn_sink_tokens;
                kv_cfg.sinkhorn_iters = config_.kvarn_sinkhorn_iters;
                kv_cfg.k_bits = (impl_->resolved_kv_backend == KvCacheBackend::K4V2Kvarn) ? 4 : 8;
                kv_cfg.v_bits = 2;
                kv_cfg.enable_k_varn = (impl_->resolved_kv_backend == KvCacheBackend::K4V2Kvarn)
                    ? true : config_.kvarn_enable_k_varn;
                kv_cfg.protect_k_sink_tail = (impl_->resolved_kv_backend == KvCacheBackend::K4V2Kvarn)
                    ? true : config_.kvarn_protect_k_sink_tail;
                kv_cfg.pv_mma_mode = config_.kvarn_pv_mma_mode;
                rank.kvarn_kv_caches.push_back(std::make_shared<KvarnPagedKvCache>(std::move(kv_cfg)));
            }
        }
        if (impl_->resolved_sage_int8_prefill) {
            const int local_kv_heads = config_.model.num_key_value_heads / tp_div;
            const int hd = config_.model.head_dim;
            rank.sage_i8_q = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::I8, {local_q_heads, M_int, hd});
            rank.sage_i8_q_scales = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32, {local_q_heads, M_int});
            rank.sage_i8_k = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::I8, {local_kv_heads, config_.max_seq_len, hd});
            rank.sage_i8_k_scales = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32, {local_kv_heads, config_.max_seq_len});
            rank.sage_i8_k_mean = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32, {local_kv_heads, hd});
            rank.sage_i8_k_mean_partial = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::F32, {local_kv_heads, 64, hd});
        }
        if (config_.enable_tp2) {
            rank.lm_head_logits_shard = cuda::DeviceTensor::allocate(
                *rank.scratch_pool, safetensors::DType::BF16, {impl_->max_gather_tokens, local_V});
            if (r == 1) {
                rank.lm_head_logits_full_peer = cuda::DeviceTensor::allocate(
                    *rank.scratch_pool, safetensors::DType::BF16, {impl_->max_gather_tokens, V});
            }
        }
        if (native_rope_max_seq > 0) {
            RopeScalingParams native_params = RopeScalingParams::default_qwen38();
            native_params.rope_theta = config_.model.rope_theta;
            launch_compute_mrope_cos_sin(nullptr, rank.native_pos_cos.data(), rank.native_pos_sin.data(),
                                         use_kvarn ? 1 : config_.max_batch_size, native_rope_max_seq, 0,
                                         native_rope_max_seq, kRotaryDim, native_params,
                                         rank.stream);
        }
        if (yarn2_rope_max_seq > 0) {
            RopeScalingParams yarn2_params = RopeScalingParams::yarn2_qwen38();
            yarn2_params.rope_theta = config_.model.rope_theta;
            launch_compute_mrope_cos_sin(nullptr, rank.yarn2_pos_cos.data(), rank.yarn2_pos_sin.data(),
                                         use_kvarn ? 1 : config_.max_batch_size, yarn2_rope_max_seq, 0,
                                         yarn2_rope_max_seq, kRotaryDim, yarn2_params,
                                         rank.stream);
        }
        cuda::cuda_check(cudaStreamSynchronize(rank.stream), "initialize Qwen3.8-27B RoPE tables");
    }

    {
        const int gdn_k_heads_local = config_.model.linear_num_key_heads / tp_div;
        bool all_wy_sm86 = true;
        for (int r = 0; r < num_ranks; ++r) {
            if (!cuda::gdn_wy_v4_device_supported(impl_->ranks[static_cast<std::size_t>(r)].device_id)) {
                all_wy_sm86 = false;
            }
        }
        GdnWyDispatchQuery wy_query;
        wy_query.requested_backend = config_.gdn_prefill_backend;
        wy_query.legacy_enable_gdn_wy_prefill = config_.enable_gdn_wy_prefill;
        wy_query.enable_tp2 = config_.enable_tp2;
        wy_query.enable_w6a8_otf = config_.enable_w6a8_otf || config_.enable_homequant_native_w6a8;
        wy_query.all_ranks_sm86 = all_wy_sm86;
        wy_query.enable_prefill_cuda_graph = config_.enable_prefill_cuda_graph;
        wy_query.kv_cache_backend = impl_->resolved_kv_backend;
        wy_query.prefill_attention_backend = config_.prefill_attention_backend;
        wy_query.kvarn_pv_mma_mode = config_.kvarn_pv_mma_mode;
        wy_query.rope_profile = config_.rope_profile;
        wy_query.enable_concurrent_rope_profiles = config_.enable_concurrent_rope_profiles;
        wy_query.max_seq_len = config_.max_seq_len;
        wy_query.max_forward_tokens = config_.max_forward_tokens;
        wy_query.gdn_k_heads_local = gdn_k_heads_local;
        wy_query.gdn_v_heads_local = gdn_heads_local;
        wy_query.gdn_head_dim = kGdnHeadDim;
        wy_query.num_hidden_layers = config_.model.num_hidden_layers;

        const bool wy_eligible = resolve_gdn_wy_prefill(wy_query);
        if (wy_eligible) {
            const std::size_t wy_bytes = cuda::GdnWyWorkspaceV4::required_bytes(
                1, config_.max_forward_tokens, gdn_k_heads_local, gdn_heads_local);
            try {
                for (int r = 0; r < num_ranks; ++r) {
                    auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                    rank.gdn_wy_pool = std::make_unique<cuda::DeviceBufferPool>(
                        rank.device_id, std::vector<std::size_t>{wy_bytes});
                }
                impl_->resolved_gdn_wy_prefill = true;
                impl_->resolved_gdn_backend = GdnPrefillBackend::WyV4;
            } catch (const std::exception&) {
                for (int r = 0; r < num_ranks; ++r) {
                    auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                    cuda::DeviceGuard wy_guard(rank.device_id);
                    rank.gdn_wy_pool.reset();
                }
                impl_->resolved_gdn_wy_prefill = false;
                impl_->resolved_gdn_backend = GdnPrefillBackend::RecurrenceFp32;
            }
        } else {
            impl_->resolved_gdn_wy_prefill = false;
            impl_->resolved_gdn_backend = GdnPrefillBackend::RecurrenceFp32;
        }
    }

    if (config_.enable_tp2) {
        impl_->ar_hidden = std::make_unique<cuda::NvlinkAllReduceBf16>(cuda::NvlinkAllReduceConfig{
            config_.tp_devices, H, H, M_int, 128});
        impl_->ar_logits = std::make_unique<cuda::NvlinkAllReduceBf16>(cuda::NvlinkAllReduceConfig{
            config_.tp_devices, H, local_V, impl_->max_gather_tokens, 128});
    }

    impl_->loaded = true;
}

Qwen35DenseTextState Qwen35DenseTextModel::create_state() const {
    return create_state(1, config_.max_seq_len, config_.rope_profile);
}

Qwen35DenseTextState Qwen35DenseTextModel::create_state(int batch_size, int max_seq_len_override) const {
    return create_state(batch_size, max_seq_len_override, config_.rope_profile);
}

Qwen35DenseTextState Qwen35DenseTextModel::create_state(int batch_size,
                                                        int max_seq_len_override,
                                                        RopeProfile rope_profile) const {
    if (!impl_->loaded) throw std::logic_error("Qwen35DenseTextModel::create_state called before load()");
    if (batch_size <= 0 || batch_size > config_.max_batch_size) {
        throw std::invalid_argument("Qwen35DenseTextModel::create_state batch_size out of bounds");
    }
    const int profile_cap = rope_profile_max_seq_len(rope_profile);
    const int rank_rope_cap = (rope_profile == RopeProfile::Yarn2)
        ? impl_->ranks[0].yarn2_max_seq_len
        : impl_->ranks[0].native_max_seq_len;
    if (rank_rope_cap <= 0) {
        throw std::invalid_argument(
            std::string("Qwen35DenseTextModel::create_state requested rope_profile '") +
            rope_profile_name(rope_profile) + "' which is not initialized on this model");
    }
    const int default_cap = std::min(config_.max_seq_len, rank_rope_cap);
    const int seq_len_cap = (max_seq_len_override > 0) ? max_seq_len_override : default_cap;
    if (seq_len_cap <= 0 || seq_len_cap > profile_cap || seq_len_cap > rank_rope_cap) {
        throw std::invalid_argument("Qwen35DenseTextModel::create_state max_seq_len out of bounds for rope_profile");
    }
    const auto& cfg = config_.model;
    const int tp_div = config_.enable_tp2 ? 2 : 1;
    const int conv_dim_local = kGdnConvDim / tp_div;
    const int gdn_heads_local = kGdnHeads / tp_div;
    const int kv_heads_local = cfg.num_key_value_heads / tp_div;
    const bool use_kvarn = is_kvarn_backend(impl_->resolved_kv_backend);

    Qwen35DenseTextState state;
    state.batch_size = batch_size;
    state.max_seq_len = seq_len_cap;
    state.rope_profile = rope_profile;
    state.enable_tp2 = config_.enable_tp2;
    state.tp_devices = config_.enable_tp2 ? config_.tp_devices : std::array<int, 2>{config_.device_id, config_.device_id};
    state.kv_cache_backend = impl_->resolved_kv_backend;
    state.gdn_conv_states.reserve(48);
    state.gdn_recurrent_states.reserve(48);
    if (!use_kvarn && !config_.enable_paged_int8_kv) {
        state.attention_k_caches.reserve(16);
        state.attention_v_caches.reserve(16);
    }
    if (config_.enable_tp2) {
        state.tp1_gdn_conv_states.reserve(48);
        state.tp1_gdn_recurrent_states.reserve(48);
        if (!use_kvarn) {
            state.tp1_attention_k_caches.reserve(16);
            state.tp1_attention_v_caches.reserve(16);
        }
    } else if (config_.enable_paged_int8_kv) {
        state.attention_paged_kv_caches.reserve(16);
        state.attention_paged_sequence_ids.reserve(16);
    }

    if (use_kvarn) {
        auto lease = std::make_shared<KvarnStateLease>();
        lease->tp2 = config_.enable_tp2;
        lease->batch_size = batch_size;
        lease->devs = state.tp_devices;
        state.attention_kvarn_kv_caches = impl_->ranks[0].kvarn_kv_caches;
        if (config_.enable_tp2) {
            state.tp1_attention_kvarn_kv_caches = impl_->ranks[1].kvarn_kv_caches;
        }
        const std::uint64_t rope_tag = static_cast<std::uint64_t>(rope_profile);
        state.kvarn_r0_seq_ids.reserve(static_cast<std::size_t>(16 * batch_size));
        for (const auto& cache : state.attention_kvarn_kv_caches) {
            lease->c0.push_back(cache);
            for (int b = 0; b < batch_size; ++b) {
                const int sid = cache->create_sequence(rope_tag);
                state.kvarn_r0_seq_ids.push_back(sid);
                lease->s0.push_back(sid);
            }
        }
        if (config_.enable_tp2) {
            state.kvarn_r1_seq_ids.reserve(static_cast<std::size_t>(16 * batch_size));
            for (const auto& cache : state.tp1_attention_kvarn_kv_caches) {
                lease->c1.push_back(cache);
                for (int b = 0; b < batch_size; ++b) {
                    const int sid = cache->create_sequence(rope_tag);
                    state.kvarn_r1_seq_ids.push_back(sid);
                    lease->s1.push_back(sid);
                }
            }
        }
        state.kvarn_lease = std::move(lease);
    }

    const int num_ranks = config_.enable_tp2 ? 2 : 1;
    for (int r = 0; r < num_ranks; ++r) {
        const int dev = state.tp_devices[static_cast<std::size_t>(r)];
        cuda::DeviceGuard guard(dev);
        std::vector<std::size_t> caps;
        for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
            if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
                caps.push_back(static_cast<std::size_t>(batch_size) * conv_dim_local * 4 * 2);
                caps.push_back(static_cast<std::size_t>(batch_size) * gdn_heads_local *
                               kGdnHeadDim * kGdnHeadDim * sizeof(float));
            } else if (!config_.enable_paged_int8_kv && !use_kvarn) {
                const std::size_t kv = static_cast<std::size_t>(batch_size) * seq_len_cap *
                                       kv_heads_local * cfg.head_dim * sizeof(std::uint16_t);
                caps.push_back(kv);
                caps.push_back(kv);
            }
        }
        auto pool = std::make_shared<cuda::DeviceBufferPool>(dev, caps);
        auto& conv_vec = (r == 0) ? state.gdn_conv_states : state.tp1_gdn_conv_states;
        auto& rec_vec = (r == 0) ? state.gdn_recurrent_states : state.tp1_gdn_recurrent_states;
        auto& k_vec = (r == 0) ? state.attention_k_caches : state.tp1_attention_k_caches;
        auto& v_vec = (r == 0) ? state.attention_v_caches : state.tp1_attention_v_caches;

        for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
            if (cfg.layer_kind(layer) == Qwen35LayerKind::Gdn) {
                conv_vec.push_back(cuda::DeviceTensor::allocate(
                    *pool, safetensors::DType::BF16, {batch_size, conv_dim_local, 4}));
                rec_vec.push_back(cuda::DeviceTensor::allocate(
                    *pool, safetensors::DType::F32, {batch_size, gdn_heads_local, kGdnHeadDim, kGdnHeadDim}));
                conv_vec.back().zero_async(nullptr);
                rec_vec.back().zero_async(nullptr);
            } else if (!use_kvarn) {
                if (config_.enable_paged_int8_kv) {
                    const int full_pages = static_cast<int>(
                        (static_cast<std::int64_t>(seq_len_cap) + config_.kv_page_size - 1) /
                        config_.kv_page_size);
                    PagedKvCacheConfig kv_config;
                    kv_config.device_id = dev;
                    kv_config.max_sequences = 1;
                    kv_config.max_seq_len = seq_len_cap;
                    kv_config.page_size = config_.kv_page_size;
                    kv_config.max_physical_pages = config_.max_kv_physical_pages == 0
                        ? full_pages : config_.max_kv_physical_pages;
                    kv_config.num_kv_heads = kv_heads_local;
                    kv_config.head_dim = cfg.head_dim;
                    state.attention_paged_kv_caches.push_back(std::make_shared<PagedKvCache>(std::move(kv_config)));
                    state.attention_paged_sequence_ids.push_back(
                        state.attention_paged_kv_caches.back()->create_sequence());
                } else {
                    k_vec.push_back(cuda::DeviceTensor::allocate(
                        *pool, safetensors::DType::BF16,
                        {batch_size, seq_len_cap, kv_heads_local, cfg.head_dim}));
                    v_vec.push_back(cuda::DeviceTensor::allocate(
                        *pool, safetensors::DType::BF16,
                        {batch_size, seq_len_cap, kv_heads_local, cfg.head_dim}));
                }
            }
        }
        cuda::cuda_check(cudaDeviceSynchronize(), "initialize Qwen3.8-27B state");
    }
    return state;
}

void Qwen35DenseTextModel::forward(std::span<const std::int32_t> token_ids,
                                   Qwen35DenseTextState& state,
                                   void* logits_bf16,
                                   cudaStream_t stream) {
    forward_batched(token_ids, 1, static_cast<int>(token_ids.size()), state, logits_bf16, false, stream);
}

void Qwen35DenseTextModel::forward_batched(std::span<const std::int32_t> token_ids,
                                           int batch_size,
                                           int seq_len,
                                           Qwen35DenseTextState& state,
                                           void* logits_bf16,
                                           bool last_token_logits_only,
                                           cudaStream_t stream) {
    if (!impl_->loaded) throw std::logic_error("Qwen35DenseTextModel::forward called before load()");
    const bool use_kvarn = is_kvarn_backend(impl_->resolved_kv_backend);
    if (batch_size <= 0 || seq_len <= 0 || batch_size != state.batch_size ||
        token_ids.size() != static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(seq_len) ||
        state.sequence_length < 0 ||
        state.sequence_length > state.max_seq_len - seq_len ||
        (batch_size > 1 && static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(seq_len) >
             static_cast<std::size_t>(std::max(config_.max_forward_tokens, config_.max_batch_size))) ||
        state.enable_tp2 != config_.enable_tp2 ||
        state.kv_cache_backend != impl_->resolved_kv_backend ||
        state.gdn_conv_states.size() != 48 || state.gdn_recurrent_states.size() != 48 ||
        (config_.enable_tp2 &&
            (state.tp1_gdn_conv_states.size() != 48 || state.tp1_gdn_recurrent_states.size() != 48 ||
             (use_kvarn ? (state.tp1_attention_kvarn_kv_caches.size() != 16 ||
                           state.kvarn_r1_seq_ids.size() != static_cast<std::size_t>(16 * batch_size))
                        : (state.tp1_attention_k_caches.size() != 16 || state.tp1_attention_v_caches.size() != 16)))) ||
        (use_kvarn &&
            (state.attention_kvarn_kv_caches.size() != 16 ||
             state.kvarn_r0_seq_ids.size() != static_cast<std::size_t>(16 * batch_size))) ||
        (!use_kvarn && config_.enable_paged_int8_kv &&
            (state.attention_paged_kv_caches.size() != 16 || state.attention_paged_sequence_ids.size() != 16)) ||
        (!use_kvarn && !config_.enable_paged_int8_kv &&
            (state.attention_k_caches.size() != 16 || state.attention_v_caches.size() != 16)) ||
        !logits_bf16) {
        throw std::invalid_argument("Qwen35DenseTextModel::forward received invalid token or state bounds");
    }
    if (std::any_of(token_ids.begin(), token_ids.end(), [&](std::int32_t id) {
            return id < 0 || id >= config_.model.vocab_size;
        })) {
        throw std::invalid_argument("Qwen35DenseTextModel::forward received an out-of-range token ID");
    }

    const int num_ranks = config_.enable_tp2 ? 2 : 1;
    const int tp_div = config_.enable_tp2 ? 2 : 1;
    const int H = config_.model.hidden_size;
    const int V = config_.model.vocab_size;
    const int local_V = V / tp_div;
    const int gdn_conv_local = kGdnConvDim / tp_div;
    const int gdn_key_local = kGdnKeyDim / tp_div;
    const int gdn_val_local = kGdnValueDim / tp_div;
    const int gdn_heads_local = kGdnHeads / tp_div;
    const int gdn_k_heads_local = config_.model.linear_num_key_heads / tp_div;
    const int local_q_heads = config_.model.num_attention_heads / tp_div;
    const int local_kv_heads = config_.model.num_key_value_heads / tp_div;
    const int local_I = config_.model.intermediate_size / tp_div;

    impl_->last_timings = {};
    const bool prof = config_.enable_stage_profiling && impl_->prof_start != nullptr;
    const char* disable_reuse_env = std::getenv("HOMEENGINE_DISABLE_NATIVE_W6A8_ACT_REUSE");
    const bool allow_native_w6a8_act_reuse =
        !(disable_reuse_env != nullptr && disable_reuse_env[0] == '1');
    auto& r0 = impl_->ranks[0];
    cudaEvent_t sync_ev = nullptr;
    if (stream != nullptr && config_.enable_tp2) {
        cuda::DeviceGuard guard(r0.device_id);
        cuda::cuda_check(cudaEventCreateWithFlags(&sync_ev, cudaEventDisableTiming), "create caller sync event");
        cuda::cuda_check(cudaEventRecord(sync_ev, stream), "record caller stream event");
        cuda::cuda_check(cudaStreamWaitEvent(r0.stream, sync_ev, 0), "wait caller stream on rank 0");
    }
    const auto rank_stream = [&](int r) -> cudaStream_t {
        if (!config_.enable_tp2 && stream != nullptr) return stream;
        return impl_->ranks[static_cast<std::size_t>(r)].stream;
    };

    const auto wait_state_leases_on_rank_streams = [&]() {
        for (int r = 0; r < num_ranks; ++r) {
            const cudaStream_t s = rank_stream(r);
            cuda::DeviceGuard guard(impl_->ranks[static_cast<std::size_t>(r)].device_id);
            for (std::size_t g = 0; g < 48; ++g) {
                auto& conv = (r == 0) ? state.gdn_conv_states[g] : state.tp1_gdn_conv_states[g];
                auto& rec = (r == 0) ? state.gdn_recurrent_states[g] : state.tp1_gdn_recurrent_states[g];
                conv.wait_for_uses_on(s);
                rec.wait_for_uses_on(s);
            }
            for (std::size_t a = 0; a < 16; ++a) {
                auto& kc = (r == 0) ? state.attention_k_caches[a] : state.tp1_attention_k_caches[a];
                auto& vc = (r == 0) ? state.attention_v_caches[a] : state.tp1_attention_v_caches[a];
                kc.wait_for_uses_on(s);
                vc.wait_for_uses_on(s);
            }
        }
    };

    const bool prefill_graph_model_eligible =
        config_.enable_prefill_cuda_graph &&
        config_.enable_tp2 &&
        config_.enable_w6a8_otf &&
        impl_->resolved_kv_backend == KvCacheBackend::ContiguousBf16 &&
        !config_.enable_paged_int8_kv &&
        !config_.enable_stage_profiling &&
        config_.max_forward_tokens >= kPrefillCudaGraphChunkTokens &&
        state.max_seq_len <= config_.max_seq_len &&
        std::getenv("HOMEENGINE_DUMP_DIR") == nullptr;

    bool waited_state_for_graph = false;
    const int request_context_tokens = state.sequence_length + seq_len;

    std::array<cuda::BufferLease, 2> wy_leases;
    if (impl_->resolved_gdn_wy_prefill &&
        !config_.enable_prefill_cuda_graph &&
        !prefill_graph_model_eligible &&
        request_context_tokens <= 524288 &&
        request_context_tokens <= rope_profile_max_seq_len(state.rope_profile) &&
        cuda::gdn_wy_v4_shape_supported(
            (batch_size == 1 && seq_len > config_.max_forward_tokens) ? 1 : batch_size,
            (batch_size == 1 && seq_len > config_.max_forward_tokens)
                ? std::min(config_.max_forward_tokens, seq_len)
                : seq_len,
            gdn_k_heads_local, gdn_heads_local, kGdnHeadDim)) {
        const int wy_b = (batch_size == 1 && seq_len > config_.max_forward_tokens) ? 1 : batch_size;
        const int wy_t = (batch_size == 1 && seq_len > config_.max_forward_tokens)
            ? std::min(config_.max_forward_tokens, seq_len)
            : seq_len;
        const std::size_t wy_req_bytes = cuda::GdnWyWorkspaceV4::required_bytes(
            wy_b, wy_t, gdn_k_heads_local, gdn_heads_local);
        bool all_acquired = (wy_req_bytes > 0);
        for (int r = 0; r < num_ranks && all_acquired; ++r) {
            auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
            if (!rank.gdn_wy_pool || rank.gdn_wy_pool->reserved_bytes() < wy_req_bytes) {
                all_acquired = false;
                break;
            }
            try {
                wy_leases[static_cast<std::size_t>(r)] = rank.gdn_wy_pool->acquire(wy_req_bytes);
                wy_leases[static_cast<std::size_t>(r)].wait_for_uses_on(rank_stream(r));
            } catch (const std::exception&) {
                all_acquired = false;
            }
        }
        if (!all_acquired) {
            for (auto& lease : wy_leases) {
                lease = {};
            }
        }
    }

    const auto run_chunk = [&](std::span<const std::int32_t> chunk_tokens,
                               int chunk_b,
                               int chunk_t,
                               bool compute_logits,
                               void* dst_logits_bf16) {
        const int M = chunk_b * chunk_t;
        const std::size_t Hbytes = static_cast<std::size_t>(M) * H * sizeof(std::uint16_t);
        const auto start_prof = [&]() {
            if (prof) {
                cuda::DeviceGuard guard(r0.device_id);
                cuda::cuda_check(cudaEventRecord(impl_->prof_start, rank_stream(0)), "record prof start");
            }
        };
        const auto end_prof = [&](double& accum) {
            if (prof) {
                cuda::DeviceGuard guard(r0.device_id);
                cuda::cuda_check(cudaEventRecord(impl_->prof_end, rank_stream(0)), "record prof end");
                accum += event_elapsed_ms(impl_->prof_start, impl_->prof_end);
            }
        };

        const auto run_linear_on_stream = [&](int r,
                                              const void* in_bf16,
                                              cuda::BufferLease& in_lease,
                                              Exl3Projection& proj,
                                              void* out_bf16,
                                              cuda::BufferLease& out_lease,
                                              int m_rows,
                                              cudaStream_t s) {
            auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
            cuda::DeviceGuard guard(rank.device_id);
            if (proj.native_homequant_w6a8) {
                const auto input_address = reinterpret_cast<std::uintptr_t>(in_bf16);
                const auto lease_address = reinterpret_cast<std::uintptr_t>(in_lease.data());
                if (input_address < lease_address) throw std::invalid_argument("native W6A8 input is outside its lease");
                const std::size_t input_offset = input_address - lease_address;
                if (r == 0) {
                    ++impl_->last_timings.native_a8_quant_calls;
                    ++impl_->last_timings.native_w6a8_calls;
                }
                if (prof && r == 0) {
                    cuda::cuda_check(cudaEventRecord(impl_->prof_start, s), "prof native quant start");
                    {
                        NvtxRange nvtx("native_a8_quant");
                        cuda::quantize_bf16_to_int8(
                            in_lease, input_offset, rank.native_w8a8_activation_i8.lease(),
                            rank.native_w8a8_activation_scales.lease(), m_rows, proj.ptrs.k, s);
                    }
                    cuda::cuda_check(cudaEventRecord(impl_->prof_end, s), "prof native quant end");
                    impl_->last_timings.input_quant_ms += event_elapsed_ms(impl_->prof_start, impl_->prof_end);

                    cuda::cuda_check(cudaEventRecord(impl_->prof_start, s), "prof native gemm start");
                    {
                        NvtxRange nvtx("native_w6a8_gemm");
                        cuda::homequant_w6a8_linear_prequantized(
                            *rank.native_w8a8_gemm, rank.native_w8a8_activation_i8.lease(),
                            rank.native_w8a8_activation_scales.lease(),
                            proj.native_int6_packed.lease(), proj.w_scales_f32.lease(),
                            rank.native_w8a8_unpacked_weights.lease(),
                            rank.native_w8a8_accumulators.lease(),
                            out_lease, m_rows, proj.ptrs.n, proj.ptrs.k, s);
                    }
                    cuda::cuda_check(cudaEventRecord(impl_->prof_end, s), "prof native gemm end");
                    impl_->last_timings.gemm_ms += event_elapsed_ms(impl_->prof_start, impl_->prof_end);
                } else {
                    cuda::homequant_w6a8_linear(
                        *rank.native_w8a8_gemm, in_lease, input_offset,
                        proj.native_int6_packed.lease(), proj.w_scales_f32.lease(),
                        rank.native_w8a8_unpacked_weights.lease(), rank.native_w8a8_activation_i8.lease(),
                        rank.native_w8a8_activation_scales.lease(), rank.native_w8a8_accumulators.lease(),
                        out_lease, m_rows, proj.ptrs.n, proj.ptrs.k, s);
                }
                return;
            }
            if (proj.native_bf16) {
                if (r == 0) ++impl_->last_timings.native_bf16_calls;
                rank.gemm->linear(in_bf16, proj.native_bf16_weight.data(), out_bf16,
                                  m_rows, proj.ptrs.n, proj.ptrs.k, s);
                return;
            }
            if (config_.enable_w6a8_otf) {
                const bool use_temp_i8 =
                    config_.enable_w6a8_temp_i8_prefill &&
                    !config_.force_w6a8_opt3a_prefill &&
                    config_.enable_tp2 && state.rope_profile == RopeProfile::Native &&
                    !config_.enable_prefill_cuda_graph &&
                    impl_->resolved_kv_backend == KvCacheBackend::ContiguousBf16 &&
                    impl_->resolved_sage_int8_prefill &&
                    w6a8_temp_i8_chunk_length_eligible(
                        request_context_tokens, state.sequence_length, chunk_t, m_rows) &&
                    rank.w6a8_temp_i8_ctx &&
                    cuda::Exl3W6A8TempI8Context::is_supported(
                        proj.ptrs, m_rows,
                        rank.w6a8_temp_w_nk_i8.byte_size(),
                        rank.w6a8_accum_i32.byte_size());
                if (r == 0) {
                    if (use_temp_i8) ++impl_->last_timings.exl3_temp_i8_calls;
                    else ++impl_->last_timings.exl3_w6a8_opt3a_calls;
                }
                const auto run_gemm_only = [&]() {
                    if (use_temp_i8) {
                        {
                            NvtxRange nvtx_d("w6a8_temp_decomp");
                            rank.w6a8_temp_i8_ctx->decompress_only(
                                proj.ptrs, rank.w6a8_temp_w_nk_i8.data_as<std::int8_t>(), false, s);
                        }
                        {
                            NvtxRange nvtx_c("w6a8_temp_cublas");
                            rank.w6a8_temp_i8_ctx->cublaslt_matmul_only(
                                rank.w6a8_a_had_i8.data_as<const std::int8_t>(),
                                rank.w6a8_temp_w_nk_i8.data_as<const std::int8_t>(),
                                rank.w6a8_accum_i32.data_as<std::int32_t>(),
                                m_rows, proj.ptrs.n, proj.ptrs.k, s);
                        }
                        {
                            NvtxRange nvtx_e("w6a8_temp_epi");
                            rank.w6a8_temp_i8_ctx->epilogue_only(
                                rank.w6a8_accum_i32.data_as<const std::int32_t>(),
                                rank.w6a8_act_scales_f32.data_as<const float>(),
                                proj.ptrs, out_bf16, m_rows, s);
                        }
                    } else {
                        cuda::exl3_w6a8_gemm_only_bf16(
                            rank.w6a8_a_had_i8.data_as<const std::int8_t>(),
                            rank.w6a8_act_scales_f32.data_as<const float>(),
                            proj.ptrs, rank.w6a8_split_c_i32.data_as<std::int32_t>(), 16, out_bf16, m_rows, s);
                    }
                };
                if (prof && r == 0) {
                    cuda::cuda_check(cudaEventRecord(impl_->prof_start, s), "prof quant start");
                    {
                        NvtxRange nvtx("hadamard_quant");
                        cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                            in_bf16, proj.ptrs.suh_f16, rank.w6a8_a_had_i8.data_as<std::int8_t>(),
                            rank.w6a8_act_scales_f32.data_as<float>(), m_rows, proj.ptrs.k, s);
                    }
                    cuda::cuda_check(cudaEventRecord(impl_->prof_end, s), "prof quant end");
                    impl_->last_timings.input_quant_ms += event_elapsed_ms(impl_->prof_start, impl_->prof_end);

                    cuda::cuda_check(cudaEventRecord(impl_->prof_start, s), "prof gemm start");
                    {
                        NvtxRange nvtx(use_temp_i8 ? "w6a8_temp_i8_gemm" : "w6a8_gemm");
                        run_gemm_only();
                    }
                    cuda::cuda_check(cudaEventRecord(impl_->prof_end, s), "prof gemm end");
                    impl_->last_timings.gemm_ms += event_elapsed_ms(impl_->prof_start, impl_->prof_end);
                } else {
                    {
                        NvtxRange nvtx("hadamard_quant");
                        cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                            in_bf16, proj.ptrs.suh_f16, rank.w6a8_a_had_i8.data_as<std::int8_t>(),
                            rank.w6a8_act_scales_f32.data_as<float>(), m_rows, proj.ptrs.k, s);
                    }
                    {
                        NvtxRange nvtx(use_temp_i8 ? "w6a8_temp_i8_gemm" : "w6a8_gemm");
                        run_gemm_only();
                    }
                }
            } else {
                if (r == 0) ++impl_->last_timings.exl3_fp16_fallback_calls;
                cuda::Exl3LinearScratch fp16_scratch{
                    rank.linear_a_had.data(), rank.split_c.data_as<float>(), 16};
                if (prof && r == 0) {
                    cuda::cuda_check(cudaEventRecord(impl_->prof_start, s), "prof exl3 start");
                    {
                        NvtxRange nvtx("exl3_fp16_gemm");
                        cuda::exl3_linear_bf16(in_bf16, proj.ptrs, fp16_scratch, out_bf16, m_rows, s);
                    }
                    cuda::cuda_check(cudaEventRecord(impl_->prof_end, s), "prof exl3 end");
                    impl_->last_timings.gemm_ms += event_elapsed_ms(impl_->prof_start, impl_->prof_end);
                } else {
                    NvtxRange nvtx("exl3_fp16_gemm");
                    cuda::exl3_linear_bf16(in_bf16, proj.ptrs, fp16_scratch, out_bf16, m_rows, s);
                }
            }
        };

        const auto run_logits_epilogue = [&]() {
            if (!compute_logits) return;
            const int logit_rows = last_token_logits_only ? chunk_b : M;
            const bool pack_batched_last = (last_token_logits_only && chunk_t > 1);
            if (pack_batched_last) {
                NvtxRange nvtx("other_logits_pack");
                for (int r = 0; r < num_ranks; ++r) {
                    auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                    const cudaStream_t s = rank_stream(r);
                    cuda::DeviceGuard guard(rank.device_id);
                    const auto* src_last = rank.normalized.data_as<const std::uint16_t>() +
                                           static_cast<std::size_t>(chunk_t - 1) * H;
                    if (chunk_b == 1) {
                        cuda::cuda_check(
                            cudaMemcpyAsync(rank.x.data(), src_last,
                                            static_cast<std::size_t>(H) * sizeof(std::uint16_t),
                                            cudaMemcpyDeviceToDevice, s),
                            "pack last token normalized state");
                    } else {
                        cuda::cuda_check(
                            cudaMemcpy2DAsync(rank.x.data(), static_cast<std::size_t>(H) * sizeof(std::uint16_t),
                                              src_last, static_cast<std::size_t>(chunk_t) * H * sizeof(std::uint16_t),
                                              static_cast<std::size_t>(H) * sizeof(std::uint16_t),
                                              static_cast<std::size_t>(chunk_b),
                                              cudaMemcpyDeviceToDevice, s),
                            "pack batched last-token normalized states");
                    }
                }
            }
            const auto get_logits_src = [&](int r, int row_off) -> const std::uint16_t* {
                const auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                return (pack_batched_last ? rank.x.data_as<const std::uint16_t>()
                                          : rank.normalized.data_as<const std::uint16_t>()) +
                       static_cast<std::size_t>(row_off) * H;
            };
            if (!config_.enable_tp2) {
                run_linear_on_stream(0, get_logits_src(0, 0), r0.normalized.lease(), r0.lm_head,
                                     dst_logits_bf16, r0.branch.lease(), logit_rows, rank_stream(0));
            } else {
                const int gather_cap = impl_->max_gather_tokens;
                auto* dst_base = static_cast<std::uint16_t*>(dst_logits_bf16);
                for (int off = 0; off < logit_rows; off += gather_cap) {
                    const int cnt = std::min(gather_cap, logit_rows - off);
                    for (int r = 0; r < 2; ++r) {
                        auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                        auto& input = pack_batched_last ? rank.x : rank.normalized;
                        run_linear_on_stream(r, get_logits_src(r, off), input.lease(), rank.lm_head,
                                             rank.lm_head_logits_shard.data(), rank.lm_head_logits_shard.lease(),
                                             cnt, rank_stream(r));
                    }
                    start_prof();
                    {
                        NvtxRange nvtx("nvlink_all_gather");
                        impl_->ar_logits->all_gather(
                            {impl_->ranks[0].lm_head_logits_shard.data(), impl_->ranks[1].lm_head_logits_shard.data()},
                            {dst_base + static_cast<std::size_t>(off) * V,
                             impl_->ranks[1].lm_head_logits_full_peer.data()},
                            cnt, local_V, {rank_stream(0), rank_stream(1)});
                        if (off + cnt < logit_rows) {
                            for (int r = 0; r < 2; ++r) {
                                cuda::DeviceGuard guard(impl_->ranks[static_cast<std::size_t>(r)].device_id);
                                cuda::cuda_check(cudaStreamSynchronize(rank_stream(r)), "sync lm_head gather slice");
                            }
                        }
                    }
                    end_prof(impl_->last_timings.nvlink_comm_ms);
                }
            }
        };

        if (prefill_graph_model_eligible && chunk_b == 1 && chunk_t == kPrefillCudaGraphChunkTokens) {
            const PrefillGraphKey key =
                build_prefill_graph_key(config_, impl_->resolved_sage_int8_prefill, kPrefillCudaGraphChunkTokens);
            const std::array<int, 2> devs{impl_->ranks[0].device_id, impl_->ranks[1].device_id};
            const std::array<cudaStream_t, 2> streams{rank_stream(0), rank_stream(1)};
            const auto bindings = build_prefill_rank_bindings(impl_->ranks, state);

            bool capture_ok = true;
            if (!impl_->prefill_graph_cache.has_entry(key)) {
                try {
                    if (!waited_state_for_graph) {
                        wait_state_leases_on_rank_streams();
                        waited_state_for_graph = true;
                    }
                    ensure_prefill_graph_captured_impl(
                        config_, impl_->ranks, *impl_->ar_hidden,
                        impl_->resolved_sage_int8_prefill, impl_->prefill_graph_cache,
                        streams, bindings, key);
                } catch (...) {
                    capture_ok = false;
                }
            }

            if (capture_ok) {
                if (!waited_state_for_graph) {
                    wait_state_leases_on_rank_streams();
                    waited_state_for_graph = true;
                }
                NvtxRange chunk_nvtx("chunk_cuda_graph");
                impl_->prefill_graph_cache.update_and_launch(
                    key, devs, streams, bindings,
                    [&](int r, cudaStream_t s) {
                        auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                        cuda::cuda_check(cudaMemcpyAsync(rank.ids.data(), chunk_tokens.data(),
                                                         chunk_tokens.size_bytes(), cudaMemcpyHostToDevice, s),
                                         "copy Qwen3.8-27B token IDs (graph)");
                    });
                run_logits_epilogue();
                state.sequence_length += chunk_t;
                return;
            }
            impl_->prefill_graph_cache.record_fallback_chunk();
        } else if (config_.enable_prefill_cuda_graph) {
            impl_->prefill_graph_cache.record_fallback_chunk();
        }

        NvtxRange chunk_nvtx("chunk");
        start_prof();
        {
            NvtxRange nvtx("embed");
            for (int r = 0; r < num_ranks; ++r) {
                auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                const cudaStream_t s = rank_stream(r);
                cuda::DeviceGuard guard(rank.device_id);
                cuda::cuda_check(cudaMemcpyAsync(rank.ids.data(), chunk_tokens.data(),
                                                 chunk_tokens.size_bytes(), cudaMemcpyHostToDevice, s),
                                 "copy Qwen3.8-27B token IDs");
                embedding_lookup_bf16<<<(M * H + 255) / 256, 256, 0, s>>>(
                    rank.embedding.data_as<const __nv_bfloat16>(),
                    rank.ids.data_as<const std::int32_t>(),
                    rank.x.data_as<__nv_bfloat16>(), M, H, V);
                cuda::cuda_check(cudaGetLastError(), "Qwen3.8-27B embedding lookup");
            }
        }
        end_prof(impl_->last_timings.embed_ms);

        const bool reuse_native_w6a8_activations =
            config_.enable_homequant_native_w6a8 && allow_native_w6a8_act_reuse && (chunk_t > 1);
        struct PreparedNativeW6A8Input {
            const void* src_ptr = nullptr;
            int m = 0;
            int k = 0;
            int uses = 0;
            bool valid = false;
        };
        const auto prepare_native_w6a8_input = [&](int r,
                                                   const void* in_bf16,
                                                   cuda::BufferLease& in_lease,
                                                   int m_rows,
                                                   int k,
                                                   cudaStream_t s) -> PreparedNativeW6A8Input {
            if (!reuse_native_w6a8_activations) return {};
            auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
            cuda::DeviceGuard guard(rank.device_id);
            const auto input_address = reinterpret_cast<std::uintptr_t>(in_bf16);
            const auto lease_address = reinterpret_cast<std::uintptr_t>(in_lease.data());
            if (input_address < lease_address) throw std::invalid_argument("native W6A8 input is outside its lease");
            const std::size_t input_offset = input_address - lease_address;
            if (r == 0) ++impl_->last_timings.native_a8_quant_calls;
            if (prof && r == 0) {
                cuda::cuda_check(cudaEventRecord(impl_->prof_start, s), "prof native shared quant start");
                {
                    NvtxRange nvtx("native_a8_quant");
                    cuda::quantize_bf16_to_int8(
                        in_lease, input_offset, rank.native_w8a8_activation_i8.lease(),
                        rank.native_w8a8_activation_scales.lease(), m_rows, k, s);
                }
                cuda::cuda_check(cudaEventRecord(impl_->prof_end, s), "prof native shared quant end");
                impl_->last_timings.input_quant_ms += event_elapsed_ms(impl_->prof_start, impl_->prof_end);
            } else {
                NvtxRange nvtx("native_a8_quant");
                cuda::quantize_bf16_to_int8(
                    in_lease, input_offset, rank.native_w8a8_activation_i8.lease(),
                    rank.native_w8a8_activation_scales.lease(), m_rows, k, s);
            }
            return PreparedNativeW6A8Input{in_bf16, m_rows, k, 0, true};
        };
        const auto run_linear = [&](int r,
                                    const void* in_bf16,
                                    cuda::BufferLease& in_lease,
                                    Exl3Projection& proj,
                                    void* out_bf16,
                                    cuda::BufferLease& out_lease,
                                    int m_rows) {
            run_linear_on_stream(r, in_bf16, in_lease, proj, out_bf16, out_lease, m_rows, rank_stream(r));
        };
        const auto run_linear_shared = [&](int r,
                                           PreparedNativeW6A8Input& prepared,
                                           const void* in_bf16,
                                           cuda::BufferLease& in_lease,
                                           Exl3Projection& proj,
                                           void* out_bf16,
                                           cuda::BufferLease& out_lease,
                                           int m_rows) {
            if (prepared.valid && proj.native_homequant_w6a8 &&
                prepared.src_ptr == in_bf16 && prepared.m == m_rows && prepared.k == proj.ptrs.k) {
                auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                const cudaStream_t s = rank_stream(r);
                cuda::DeviceGuard guard(rank.device_id);
                if (r == 0) {
                    ++impl_->last_timings.native_w6a8_calls;
                    if (prepared.uses > 0) ++impl_->last_timings.native_a8_quant_reused;
                }
                ++prepared.uses;
                if (prof && r == 0) {
                    cuda::cuda_check(cudaEventRecord(impl_->prof_start, s), "prof native prequant gemm start");
                    {
                        NvtxRange nvtx("native_w6a8_gemm");
                        cuda::homequant_w6a8_linear_prequantized(
                            *rank.native_w8a8_gemm, rank.native_w8a8_activation_i8.lease(),
                            rank.native_w8a8_activation_scales.lease(),
                            proj.native_int6_packed.lease(), proj.w_scales_f32.lease(),
                            rank.native_w8a8_unpacked_weights.lease(),
                            rank.native_w8a8_accumulators.lease(),
                            out_lease, m_rows, proj.ptrs.n, proj.ptrs.k, s);
                    }
                    cuda::cuda_check(cudaEventRecord(impl_->prof_end, s), "prof native prequant gemm end");
                    impl_->last_timings.gemm_ms += event_elapsed_ms(impl_->prof_start, impl_->prof_end);
                } else {
                    cuda::homequant_w6a8_linear_prequantized(
                        *rank.native_w8a8_gemm, rank.native_w8a8_activation_i8.lease(),
                        rank.native_w8a8_activation_scales.lease(),
                        proj.native_int6_packed.lease(), proj.w_scales_f32.lease(),
                        rank.native_w8a8_unpacked_weights.lease(),
                        rank.native_w8a8_accumulators.lease(),
                        out_lease, m_rows, proj.ptrs.n, proj.ptrs.k, s);
                }
                return;
            }
            run_linear(r, in_bf16, in_lease, proj, out_bf16, out_lease, m_rows);
        };
        const auto run_native_rms_norm = [&](const void* input,
                                             const cuda::DeviceTensor& weight,
                                             void* output,
                                             int tokens,
                                             cudaStream_t s) {
            if (weight.dtype() == safetensors::DType::F32) {
                cuda::grouped_rms_norm_zero_centered_f32w_bf16(
                    input, weight.data_as<const float>(), output,
                    tokens, H, H, config_.model.rms_norm_eps, s);
            } else {
                cuda::grouped_rms_norm_zero_centered_bf16(
                    input, weight.data(), output, tokens, H, H, config_.model.rms_norm_eps, s);
            }
        };

        std::array<LayerWeights, 2> streamed_layers;
        LayerWeights single_streamed;
        const auto get_layer = [&](int r, int layer) -> LayerWeights& {
            if (config_.enable_tp2) {
                return impl_->ranks[static_cast<std::size_t>(r)].resident_layers[static_cast<std::size_t>(layer)];
            }
            if (r == 0) return single_streamed;
            return streamed_layers[static_cast<std::size_t>(r)];
        };

        if (!config_.enable_tp2) {
            auto& rank = impl_->ranks[0];
            cuda::DeviceGuard guard(rank.device_id);
            single_streamed = load_layer_single(
                *impl_->store, config_.model, 0, *rank.layer_pool, config_.enable_w6a8_otf, rank_stream(0));
        }

        // Layer 0 input RMSNorm into normalized (in TP=2 subsequent layers fuse input_norm into MLP all_reduce).
        start_prof();
        {
            NvtxRange nvtx("rms_norm");
            for (int r = 0; r < num_ranks; ++r) {
                auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                const cudaStream_t s = rank_stream(r);
                cuda::DeviceGuard guard(rank.device_id);
                if (config_.enable_homequant_native_w6a8) {
                    run_native_rms_norm(rank.x.data(), get_layer(r, 0).input_norm,
                                        rank.normalized.data(), M, s);
                } else {
                    cuda::grouped_rms_norm_zero_centered_bf16(
                        rank.x.data(), get_layer(r, 0).input_norm.data(), rank.normalized.data(),
                        M, H, H, config_.model.rms_norm_eps, s);
                }
            }
        }
        end_prof(impl_->last_timings.other_ms);

        std::size_t gdn_index = 0;
        std::size_t attn_index = 0;
        for (int layer = 0; layer < config_.model.num_hidden_layers; ++layer) {
            if (!config_.enable_tp2 && layer > 0) {
                auto& rank = impl_->ranks[0];
                cuda::DeviceGuard guard(rank.device_id);
                single_streamed = {};
                single_streamed = load_layer_single(
                    *impl_->store, config_.model, layer, *rank.layer_pool, config_.enable_w6a8_otf, rank_stream(0));
                start_prof();
                {
                    NvtxRange nvtx("rms_norm");
                    cuda::grouped_rms_norm_zero_centered_bf16(
                        rank.x.data(), single_streamed.input_norm.data(), rank.normalized.data(),
                        M, H, H, config_.model.rms_norm_eps, rank_stream(0));
                }
                end_prof(impl_->last_timings.other_ms);
            }
            if (layer == 0 && !config_.enable_tp2) {
                dump_bf16_if_env("norm_in", r0.normalized.data(), static_cast<std::size_t>(M) * H, layer, M, rank_stream(0));
            }

            if (config_.model.layer_kind(layer) == Qwen35LayerKind::Gdn) {
                for (int r = 0; r < num_ranks; ++r) {
                    auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                    auto& w = get_layer(r, layer);
                    const cudaStream_t s = rank_stream(r);
                    cuda::DeviceGuard guard(rank.device_id);

                    auto shared_in = prepare_native_w6a8_input(
                        r, rank.normalized.data(), rank.normalized.lease(), M, H, s);
                    run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(), w.qkv,
                                      rank.qkv.data(), rank.qkv.lease(), M);
                    if (layer == 0 && r == 0 && !config_.enable_tp2) {
                        dump_bf16_if_env("qkv_out", rank.qkv.data(), static_cast<std::size_t>(M) * gdn_conv_local, layer, M, s);
                    }
                    run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(), w.z,
                                      rank.z.data(), rank.z.lease(), M);
                    if (layer == 0 && r == 0 && !config_.enable_tp2) {
                        dump_bf16_if_env("z_out", rank.z.data(), static_cast<std::size_t>(M) * gdn_val_local, layer, M, s);
                    }

                    if (config_.enable_homequant_native_w6a8) {
                        NvtxRange nvtx("gdn_proj_ab");
                        run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(),
                                          w.native_in_proj_a, rank.a_bf16.data(), rank.a_bf16.lease(), M);
                        run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(),
                                          w.native_in_proj_b, rank.b_bf16.data(), rank.b_bf16.lease(), M);
                    }
                    if (r == 0) start_prof();
                    if (!config_.enable_homequant_native_w6a8) {
                        NvtxRange nvtx("gdn_proj_ab");
                        if (w.in_proj_a.dtype() == safetensors::DType::F16 ||
                            w.in_proj_b.dtype() == safetensors::DType::F16) {
                            cuda::bf16_to_f16(rank.normalized.data(), rank.input_f16.data(), Hbytes / 2, s);
                        }
                        const auto linear_ab = [&](const cuda::DeviceTensor& weight,
                                                   cuda::DeviceTensor& out_f16,
                                                   cuda::DeviceTensor& out_bf16) {
                            if (weight.dtype() == safetensors::DType::F16) {
                                rank.gemm->linear_f16(rank.input_f16.data(), weight.data(), out_f16.data(),
                                                      M, gdn_heads_local, H, s);
                                cuda::f16_to_bf16(out_f16.data(), out_bf16.data(),
                                                  static_cast<std::size_t>(M) * gdn_heads_local, s);
                            } else {
                                rank.gemm->linear(rank.normalized.data(), weight.data(), out_bf16.data(),
                                                  M, gdn_heads_local, H, s);
                            }
                        };
                        linear_ab(w.in_proj_a, rank.a_f16, rank.a_bf16);
                        linear_ab(w.in_proj_b, rank.b_f16, rank.b_bf16);
                    }

                    auto& conv_state = (r == 0) ? state.gdn_conv_states[gdn_index]
                                                : state.tp1_gdn_conv_states[gdn_index];
                    auto& recurrent_state = (r == 0) ? state.gdn_recurrent_states[gdn_index]
                                                     : state.tp1_gdn_recurrent_states[gdn_index];
                    conv_state.wait_for_uses_on(s);
                    recurrent_state.wait_for_uses_on(s);
                    {
                        NvtxRange nvtx("gdn_conv1d");
                        qwen35_gdn_causal_conv1d_silu(
                            rank.qkv.data(), w.conv1d.data(), conv_state.data(),
                            rank.q.data(), rank.k.data(), rank.v.data(),
                            chunk_b, chunk_t, gdn_conv_local, gdn_key_local, gdn_val_local,
                            state.sequence_length != 0, s);
                    }
                    {
                        NvtxRange nvtx("gdn_gates");
                        qwen35_gdn_compute_gates(
                            rank.b_bf16.data(), rank.a_bf16.data(), w.dt_bias.data(), w.a_log.data(),
                            rank.beta.data_as<float>(), rank.g.data_as<float>(), M, gdn_heads_local, s);
                    }
                    {
                        NvtxRange nvtx("gdn_delta_rule");
                        auto& wy_lease = wy_leases[static_cast<std::size_t>(r)];
                        if (wy_lease &&
                            cuda::gdn_wy_v4_shape_supported(
                                chunk_b, chunk_t, gdn_k_heads_local, gdn_heads_local, kGdnHeadDim)) {
                            cuda::GdnWyWorkspaceV4 wy_ws;
                            wy_ws.bind_pointers(
                                wy_lease.data(), wy_lease.capacity(),
                                chunk_b, chunk_t, gdn_k_heads_local, gdn_heads_local);
                            cuda::launch_gdn_wy_v4_prefill(
                                rank.q.data(), rank.k.data(), rank.v.data(),
                                rank.beta.data_as<const float>(), rank.g.data_as<const float>(),
                                recurrent_state.data_as<float>(), rank.core.data(),
                                wy_ws,
                                chunk_b, chunk_t, gdn_k_heads_local, gdn_heads_local, kGdnHeadDim,
                                state.sequence_length != 0, s);
                        } else {
                            qwen35_gdn_delta_rule(
                                rank.q.data(), rank.k.data(), rank.v.data(),
                                rank.beta.data_as<const float>(), rank.g.data_as<const float>(),
                                recurrent_state.data_as<float>(), rank.core.data(),
                                chunk_b, chunk_t, gdn_k_heads_local, gdn_heads_local, kGdnHeadDim,
                                state.sequence_length != 0, s);
                        }
                    }
                    {
                        NvtxRange nvtx("gdn_norm");
                        cuda::gated_rms_norm_silu_bf16(
                            rank.core.data(), rank.z.data(), w.gdn_norm.data(), rank.gated.data(),
                            M * gdn_heads_local, kGdnHeadDim, config_.model.rms_norm_eps, s);
                    }
                    conv_state.record_use(s);
                    recurrent_state.record_use(s);
                    if (prof && r == 0) end_prof(impl_->last_timings.attn_gdn_ms);

                    run_linear(r, rank.gated.data(), rank.gated.lease(), w.gdn_out,
                               rank.branch.data(), rank.branch.lease(), M);
                    if (layer == 0 && r == 0 && !config_.enable_tp2) {
                        dump_bf16_if_env("gated_in", rank.gated.data(), static_cast<std::size_t>(M) * gdn_val_local, layer, M, s);
                    }
                }
                ++gdn_index;
            } else {
                const int visible_len = state.sequence_length + chunk_t;
                for (int r = 0; r < num_ranks; ++r) {
                    auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                    auto& w = get_layer(r, layer);
                    const cudaStream_t s = rank_stream(r);
                    cuda::DeviceGuard guard(rank.device_id);

                    auto shared_in = prepare_native_w6a8_input(
                        r, rank.normalized.data(), rank.normalized.lease(), M, H, s);
                    run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(), w.q,
                                      rank.q_raw.data(), rank.q_raw.lease(), M);
                    run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(), w.k,
                                      rank.k_raw.data(), rank.k_raw.lease(), M);
                    run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(), w.v,
                                      rank.v_raw.data(), rank.v_raw.lease(), M);

                    if (r == 0) start_prof();
                    const auto& pos_cos = (state.rope_profile == RopeProfile::Yarn2)
                        ? rank.yarn2_pos_cos : rank.native_pos_cos;
                    const auto& pos_sin = (state.rope_profile == RopeProfile::Yarn2)
                        ? rank.yarn2_pos_sin : rank.native_pos_sin;
                    const int rank_rope_cap = (state.rope_profile == RopeProfile::Yarn2)
                        ? rank.yarn2_max_seq_len : rank.native_max_seq_len;
                    if (!pos_cos || !pos_sin || state.max_seq_len > rank_rope_cap ||
                        state.max_seq_len > rope_profile_max_seq_len(state.rope_profile)) {
                        throw std::logic_error("state rope_profile is incompatible with rank RoPE tables");
                    }
                    if (is_kvarn_backend(impl_->resolved_kv_backend)) {
                        auto& cache = *(r == 0 ? state.attention_kvarn_kv_caches[attn_index]
                                               : state.tp1_attention_kvarn_kv_caches[attn_index]);
                        const int* seq_ids = (r == 0 ? state.kvarn_r0_seq_ids.data()
                                                     : state.kvarn_r1_seq_ids.data()) +
                                             static_cast<std::size_t>(attn_index) * chunk_b;
                        const std::uint64_t expected_rope_tag = static_cast<std::uint64_t>(state.rope_profile);
                        for (int b = 0; b < chunk_b; ++b) {
                            cache.validate_sequence_rope_tag(seq_ids[b], expected_rope_tag);
                        }
                        const KvarnAttentionScratch kscratch{
                            rank.kvarn_q_i8.data_as<std::int8_t>(),
                            rank.kvarn_q_scales.data_as<float>(),
                            rank.attention_split_output.data_as<float>(),
                            rank.attention_split_lse.data_as<float>(),
                            rank.kvarn_seq_ids_dev.data_as<std::int32_t>(),
                            rank.kvarn_past_lens_dev.data_as<std::int32_t>(),
                        };
                        if (chunk_t == 1) {
                            NvtxRange nvtx("full_attn_kvarn_prep_append");
                            if (chunk_b == 1) {
                                cache.append_fused_prep(
                                    seq_ids[0], rank.q_raw.data(), rank.k_raw.data(), rank.v_raw.data(),
                                    w.q_norm.data(), w.k_norm.data(), pos_cos.data(), pos_sin.data(),
                                    rank.q_states.data(), rank.gate_states.data(),
                                    1, local_q_heads, kRotaryDim, config_.model.rms_norm_eps, s);
                            } else {
                                cache.append_fused_prep_batched(
                                    seq_ids, chunk_b, rank.q_raw.data(), rank.k_raw.data(), rank.v_raw.data(),
                                    w.q_norm.data(), w.k_norm.data(), pos_cos.data(), pos_sin.data(),
                                    rank.q_states.data(), rank.gate_states.data(),
                                    local_q_heads, kRotaryDim, config_.model.rms_norm_eps, s);
                            }
                            NvtxRange nvtx_core("full_attn_kvarn_decode");
                            const int max_useful = std::min(kDenseAttentionMaxSplits, (visible_len + 63) / 64);
                            const int splits = (visible_len >= 256)
                                ? std::min(max_useful, std::max(1, (82 + chunk_b * local_kv_heads - 1) / (chunk_b * local_kv_heads)))
                                : 1;
                            std::vector<int> past_lens(static_cast<std::size_t>(chunk_b), state.sequence_length);
                            launch_kvarn_sm86_decode_splitkv(
                                cache, seq_ids, past_lens.data(), false,
                                rank.q_states.data(), rank.gate_states.data(), kscratch,
                                rank.attn_out.data(), chunk_b, local_q_heads, splits,
                                config_.kvarn_pv_mma_mode, s);
                        } else {
                            const int local_q_elems = local_q_heads * config_.model.head_dim;
                            const int local_kv_elems = local_kv_heads * config_.model.head_dim;
                            for (int b = 0; b < chunk_b; ++b) {
                                const auto* q_raw_b = rank.q_raw.data_as<const std::uint16_t>() +
                                    static_cast<std::size_t>(b) * chunk_t * (local_q_elems * 2);
                                const auto* k_raw_b = rank.k_raw.data_as<const std::uint16_t>() +
                                    static_cast<std::size_t>(b) * chunk_t * local_kv_elems;
                                const auto* v_raw_b = rank.v_raw.data_as<const std::uint16_t>() +
                                    static_cast<std::size_t>(b) * chunk_t * local_kv_elems;
                                auto* q_st_b = rank.q_states.data_as<std::uint16_t>() +
                                    static_cast<std::size_t>(b) * chunk_t * local_q_elems;
                                auto* gate_b = rank.gate_states.data_as<std::uint16_t>() +
                                    static_cast<std::size_t>(b) * chunk_t * local_q_elems;
                                auto* out_b = rank.attn_out.data_as<std::uint16_t>() +
                                    static_cast<std::size_t>(b) * chunk_t * local_q_elems;
                                {
                                    NvtxRange nvtx("full_attn_kvarn_prep_append");
                                    cache.append_fused_prep(
                                        seq_ids[b], q_raw_b, k_raw_b, v_raw_b,
                                        w.q_norm.data(), w.k_norm.data(), pos_cos.data(), pos_sin.data(),
                                        q_st_b, gate_b, chunk_t, local_q_heads, kRotaryDim,
                                        config_.model.rms_norm_eps, s);
                                }
                                {
                                    NvtxRange nvtx("full_attn_kvarn_prefill");
                                    launch_kvarn_sm86_prefill_gqa(
                                        cache, seq_ids[b], q_st_b, gate_b, kscratch, out_b,
                                        chunk_t, state.sequence_length, local_q_heads,
                                        config_.kvarn_pv_mma_mode, s);
                                }
                            }
                        }
                    } else if (config_.enable_paged_int8_kv) {
                        auto& cache = *state.attention_paged_kv_caches[attn_index];
                        const int sequence_id = state.attention_paged_sequence_ids[attn_index];
                        if (cache.sequence_length(sequence_id) != state.sequence_length) {
                            throw std::logic_error("paged KV length does not match model sequence length");
                        }
                        {
                            NvtxRange nvtx("full_attn_prep_rope");
                            launch_qsa_prep_qkv_rope_step(
                                rank.q_raw.data(), rank.k_raw.data(), rank.v_raw.data(),
                                w.q_norm.data(), w.k_norm.data(), pos_cos.data(), pos_sin.data(),
                                rank.q_states.data(), rank.gate_states.data(), rank.k_step.data(), rank.v_step.data(),
                                chunk_b, chunk_t, state.sequence_length, rank_rope_cap,
                                local_q_heads, local_kv_heads, config_.model.head_dim, kRotaryDim,
                                config_.model.rms_norm_eps, s);
                            cache.append(sequence_id, rank.k_step.data(), rank.v_step.data(), chunk_t, s);
                        }
                        const int splits = config_.enable_splitkv_decode && chunk_t == 1 && visible_len >= 512
                            ? std::min(kDenseAttentionMaxSplits, std::max(4, (visible_len + 511) / 512))
                            : 1;
                        {
                            NvtxRange nvtx("full_attn_core");
                            launch_dense_causal_gqa_paged_int8_splitkv_forward(
                                rank.q_states.data(), rank.gate_states.data(), cache.key_data(), cache.value_data(),
                                cache.key_scales(), cache.value_scales(),
                                cache.page_table() + static_cast<std::size_t>(sequence_id) * cache.pages_per_sequence(),
                                splits > 1 ? rank.attention_split_output.data_as<float>() : nullptr,
                                splits > 1 ? rank.attention_split_lse.data_as<float>() : nullptr,
                                rank.attn_out.data(), chunk_b, chunk_t, state.sequence_length, state.max_seq_len,
                                local_q_heads, local_kv_heads, config_.model.head_dim, cache.page_size(), splits, s);
                        }
                    } else {
                        auto& k_cache = (r == 0) ? state.attention_k_caches[attn_index]
                                                 : state.tp1_attention_k_caches[attn_index];
                        auto& v_cache = (r == 0) ? state.attention_v_caches[attn_index]
                                                 : state.tp1_attention_v_caches[attn_index];
                        k_cache.wait_for_uses_on(s);
                        v_cache.wait_for_uses_on(s);
                        {
                            NvtxRange nvtx("full_attn_prep_rope");
                            launch_qsa_prep_qkv_rope_cache(
                                rank.q_raw.data(), rank.k_raw.data(), rank.v_raw.data(),
                                w.q_norm.data(), w.k_norm.data(), pos_cos.data(), pos_sin.data(),
                                rank.q_states.data(), rank.gate_states.data(), k_cache.data(), v_cache.data(),
                                chunk_b, chunk_t, state.sequence_length, rank_rope_cap, state.max_seq_len,
                                local_q_heads, local_kv_heads, config_.model.head_dim, kRotaryDim,
                                config_.model.rms_norm_eps, s);
                        }
                        {
                            NvtxRange nvtx("full_attn_core");
                            if (impl_->resolved_sage_int8_prefill &&
                                chunk_b == 1 && chunk_t > 1) {
                                const SageInt8Sm86Scratch i8_scratch{
                                    rank.sage_i8_q.data_as<std::int8_t>(),
                                    rank.sage_i8_q_scales.data_as<float>(),
                                    rank.sage_i8_k.data_as<std::int8_t>(),
                                    rank.sage_i8_k_scales.data_as<float>(),
                                    rank.sage_i8_k_mean.data_as<float>(),
                                    rank.sage_i8_k_mean_partial.data_as<float>(),
                                };
                                const auto pv_mode = (config_.sage_int8_pv_mode == 0)
                                    ? SageInt8PvMode::Fp16TwoLevel
                                    : SageInt8PvMode::Bf16Fp32;
                                const auto k_smooth = (config_.sage_int8_k_smooth_mode == 1)
                                    ? SageInt8KSmoothMode::None
                                    : SageInt8KSmoothMode::GlobalMean;
                                launch_sage_int8_sm86_prefill_gqa(
                                    rank.q_states.data(), rank.gate_states.data(), k_cache.data(), v_cache.data(),
                                    i8_scratch, rank.attn_out.data(), chunk_t, state.sequence_length, state.max_seq_len,
                                    local_q_heads, local_kv_heads, config_.model.head_dim, pv_mode, k_smooth, s);
                            } else if (config_.enable_sage_sm86_prefill &&
                                       chunk_b == 1 && chunk_t > 1) {
                                launch_sage_sm86_prefill_gqa(
                                    rank.q_states.data(), rank.gate_states.data(), k_cache.data(), v_cache.data(),
                                    rank.attn_out.data(), chunk_t, state.sequence_length, state.max_seq_len,
                                    local_q_heads, local_kv_heads, config_.model.head_dim, s);
                            } else if (config_.enable_splitkv_decode && chunk_t == 1 && visible_len >= 512) {
                                const int splits = std::min(kDenseAttentionMaxSplits,
                                                            std::max(4, (visible_len + 511) / 512));
                                launch_dense_causal_gqa_splitkv_forward(
                                    rank.q_states.data(), rank.gate_states.data(), k_cache.data(), v_cache.data(), nullptr,
                                    rank.attention_split_output.data_as<float>(), rank.attention_split_lse.data_as<float>(),
                                    rank.attn_out.data(), chunk_b, state.sequence_length, state.max_seq_len,
                                    local_q_heads, local_kv_heads, config_.model.head_dim, splits, s);
                            } else {
                                launch_dense_causal_gqa_forward(
                                    rank.q_states.data(), rank.gate_states.data(), k_cache.data(), v_cache.data(), nullptr,
                                    rank.attn_out.data(), chunk_b, chunk_t, state.sequence_length, state.max_seq_len,
                                    local_q_heads, local_kv_heads, config_.model.head_dim, s);
                            }
                        }
                        k_cache.record_use(s);
                        v_cache.record_use(s);
                    }
                    if (prof && r == 0) end_prof(impl_->last_timings.attn_gdn_ms);

                    run_linear(r, rank.attn_out.data(), rank.attn_out.lease(), w.attn_out,
                               rank.branch.data(), rank.branch.lease(), M);
                    if (layer == 3 && r == 0 && !config_.enable_tp2) {
                        dump_bf16_if_env("attn_out_in", rank.attn_out.data(), static_cast<std::size_t>(M) * 24 * 256, layer, M, s);
                    }
                }
                ++attn_index;
            }

            if (config_.enable_tp2) {
                start_prof();
                {
                    NvtxRange nvtx("nvlink_all_reduce");
                    const std::array<const void*, 2> ar_in{impl_->ranks[0].branch.data(), impl_->ranks[1].branch.data()};
                    const std::array<void*, 2> ar_out{impl_->ranks[0].normalized.data(), impl_->ranks[1].normalized.data()};
                    if (config_.enable_homequant_native_w6a8) {
                        // Each K shard is dequantized to BF16 with its own activation and weight scales
                        // before the collective; raw INT32 partials with different scales are never summed.
                        impl_->ar_hidden->all_reduce(ar_in, ar_out, M, {rank_stream(0), rank_stream(1)});
                        for (int r = 0; r < 2; ++r) {
                            auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                            cuda::DeviceGuard guard(rank.device_id);
                            const cudaStream_t s = rank_stream(r);
                            cuda::residual_add_bf16(rank.x.data(), rank.normalized.data(),
                                                    rank.residual.data(), M * H, s);
                            run_native_rms_norm(rank.residual.data(), get_layer(r, layer).post_norm,
                                                rank.normalized.data(), M, s);
                        }
                    } else {
                        const std::array<const void*, 2> ar_res{impl_->ranks[0].x.data(), impl_->ranks[1].x.data()};
                        const std::array<const void*, 2> ar_nw{get_layer(0, layer).post_norm.data(), get_layer(1, layer).post_norm.data()};
                        const std::array<void*, 2> ar_pre{impl_->ranks[0].residual.data(), impl_->ranks[1].residual.data()};
                        impl_->ar_hidden->all_reduce(
                            ar_in, ar_out, M, {rank_stream(0), rank_stream(1)},
                            ar_res, ar_nw, config_.model.rms_norm_eps, ar_pre);
                    }
                }
                end_prof(impl_->last_timings.nvlink_comm_ms);
            } else {
                start_prof();
                {
                    NvtxRange nvtx("rms_norm");
                    auto& rank = impl_->ranks[0];
                    const cudaStream_t s = rank_stream(0);
                    cuda::residual_add_bf16(rank.x.data(), rank.branch.data(), rank.residual.data(), M * H, s);
                    cuda::grouped_rms_norm_zero_centered_bf16(
                        rank.residual.data(), get_layer(0, layer).post_norm.data(), rank.normalized.data(),
                        M, H, H, config_.model.rms_norm_eps, s);
                }
                end_prof(impl_->last_timings.other_ms);
            }

            for (int r = 0; r < num_ranks; ++r) {
                auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                auto& w = get_layer(r, layer);
                const cudaStream_t s = rank_stream(r);
                cuda::DeviceGuard guard(rank.device_id);

                auto shared_in = prepare_native_w6a8_input(
                    r, rank.normalized.data(), rank.normalized.lease(), M, H, s);
                run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(), w.mlp_gate,
                                  rank.mlp_gate.data(), rank.mlp_gate.lease(), M);
                run_linear_shared(r, shared_in, rank.normalized.data(), rank.normalized.lease(), w.mlp_up,
                                  rank.mlp_up.data(), rank.mlp_up.lease(), M);
                if (r == 0) start_prof();
                {
                    NvtxRange nvtx("mlp_swiglu");
                    cuda::swiglu_bf16_raw(rank.mlp_gate.data(), rank.mlp_up.data(), rank.mlp_mid.data(),
                                          M * local_I, s);
                }
                if (prof && r == 0) end_prof(impl_->last_timings.other_ms);
                if (layer == 0 && r == 0 && !config_.enable_tp2) {
                    dump_bf16_if_env("mlp_mid_in", rank.mlp_mid.data(), static_cast<std::size_t>(M) * local_I, layer, M, s);
                }
                run_linear(r, rank.mlp_mid.data(), rank.mlp_mid.lease(), w.mlp_down,
                           rank.branch.data(), rank.branch.lease(), M);
            }

            if (config_.enable_tp2) {
                start_prof();
                {
                    NvtxRange nvtx("nvlink_all_reduce");
                    const std::array<const void*, 2> ar_in{impl_->ranks[0].branch.data(), impl_->ranks[1].branch.data()};
                    const std::array<void*, 2> ar_out{impl_->ranks[0].normalized.data(), impl_->ranks[1].normalized.data()};
                    if (config_.enable_homequant_native_w6a8) {
                        impl_->ar_hidden->all_reduce(ar_in, ar_out, M, {rank_stream(0), rank_stream(1)});
                        for (int r = 0; r < 2; ++r) {
                            auto& rank = impl_->ranks[static_cast<std::size_t>(r)];
                            cuda::DeviceGuard guard(rank.device_id);
                            const cudaStream_t s = rank_stream(r);
                            cuda::residual_add_bf16(rank.residual.data(), rank.normalized.data(),
                                                    rank.x.data(), M * H, s);
                            const auto& next_norm = layer + 1 < config_.model.num_hidden_layers
                                ? get_layer(r, layer + 1).input_norm : rank.final_norm;
                            run_native_rms_norm(rank.x.data(), next_norm, rank.normalized.data(), M, s);
                        }
                    } else {
                        const std::array<const void*, 2> ar_res{impl_->ranks[0].residual.data(), impl_->ranks[1].residual.data()};
                        const std::array<void*, 2> ar_pre{impl_->ranks[0].x.data(), impl_->ranks[1].x.data()};
                        const std::array<const void*, 2> ar_nw = (layer + 1 < config_.model.num_hidden_layers)
                            ? std::array<const void*, 2>{
                                  get_layer(0, layer + 1).input_norm.data(),
                                  get_layer(1, layer + 1).input_norm.data()}
                            : std::array<const void*, 2>{
                                  impl_->ranks[0].final_norm.data(),
                                  impl_->ranks[1].final_norm.data()};
                        impl_->ar_hidden->all_reduce(
                            ar_in, ar_out, M, {rank_stream(0), rank_stream(1)},
                            ar_res, ar_nw, config_.model.rms_norm_eps, ar_pre);
                    }
                }
                end_prof(impl_->last_timings.nvlink_comm_ms);
            } else {
                start_prof();
                {
                    NvtxRange nvtx("rms_norm");
                    auto& rank = impl_->ranks[0];
                    const cudaStream_t s = rank_stream(0);
                    cuda::residual_add_bf16(rank.residual.data(), rank.branch.data(), rank.x.data(), M * H, s);
                    cuda::cuda_check(cudaStreamSynchronize(s), "finish Qwen3.8-27B layer");
                }
                end_prof(impl_->last_timings.other_ms);
            }
        }

        if (!config_.enable_tp2) {
            start_prof();
            {
                NvtxRange nvtx("rms_norm");
                cuda::grouped_rms_norm_zero_centered_bf16(
                    r0.x.data(), r0.final_norm.data(), r0.normalized.data(),
                    M, H, H, config_.model.rms_norm_eps, rank_stream(0));
            }
            dump_bf16_if_env("final_norm_in", r0.normalized.data(), static_cast<std::size_t>(M) * H, -1, M, rank_stream(0));
            end_prof(impl_->last_timings.other_ms);
        }

        run_logits_epilogue();
        state.sequence_length += chunk_t;
    };

    const auto wall_start = std::chrono::steady_clock::now();
    if (batch_size == 1 && seq_len > config_.max_forward_tokens) {
        int offset = 0;
        while (offset < seq_len) {
            const int cnt = std::min(config_.max_forward_tokens, seq_len - offset);
            const bool is_last = (offset + cnt >= seq_len);
            const bool want_logits = is_last || !last_token_logits_only;
            void* dst = nullptr;
            if (want_logits) {
                dst = last_token_logits_only
                    ? logits_bf16
                    : static_cast<void*>(static_cast<std::uint16_t*>(logits_bf16) +
                                         static_cast<std::size_t>(offset) * V);
            }
            run_chunk(token_ids.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(cnt)),
                      1, cnt, want_logits, dst);
            offset += cnt;
        }
    } else {
        if (batch_size * seq_len > std::max(config_.max_forward_tokens, config_.max_batch_size)) {
            throw std::invalid_argument("Qwen35DenseTextModel::forward_batched exceeds configured scratch tokens");
        }
        run_chunk(token_ids, batch_size, seq_len, true, logits_bf16);
    }

    for (int r = 0; r < num_ranks; ++r) {
        auto& wy_lease = wy_leases[static_cast<std::size_t>(r)];
        if (wy_lease) {
            wy_lease.record_use(rank_stream(r));
        }
    }

    {
        NvtxRange nvtx("forward_sync");
        for (int r = 0; r < num_ranks; ++r) {
            cuda::DeviceGuard guard(impl_->ranks[static_cast<std::size_t>(r)].device_id);
            cuda::cuda_check(cudaStreamSynchronize(rank_stream(r)), "finish Qwen3.8-27B forward");
        }
    }
    if (sync_ev) {
        cuda::DeviceGuard guard(r0.device_id);
        cudaEventDestroy(sync_ev);
    }
    impl_->last_timings.total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_start).count();
}

const Qwen35DenseTextModelConfig& Qwen35DenseTextModel::config() const noexcept {
    return config_;
}

bool Qwen35DenseTextModel::using_sage_int8_sm86_prefill() const noexcept {
    return impl_->resolved_sage_int8_prefill;
}

bool Qwen35DenseTextModel::using_gdn_wy_prefill() const noexcept {
    return impl_->resolved_gdn_wy_prefill;
}

GdnPrefillBackend Qwen35DenseTextModel::resolved_gdn_prefill_backend() const noexcept {
    return impl_->resolved_gdn_backend;
}

KvCacheBackend Qwen35DenseTextModel::resolved_kv_cache_backend() const noexcept {
    return impl_->resolved_kv_backend;
}

KvarnKvMemoryBreakdown Qwen35DenseTextModel::kvarn_kv_memory_breakdown(int rank) const {
    if (rank < 0 || rank >= (config_.enable_tp2 ? 2 : 1)) {
        throw std::invalid_argument("kvarn_kv_memory_breakdown rank out of range");
    }
    KvarnKvMemoryBreakdown sum{};
    for (const auto& cache : impl_->ranks[static_cast<std::size_t>(rank)].kvarn_kv_caches) {
        const auto part = cache->memory_breakdown();
        sum.k_data_bytes += part.k_data_bytes;
        sum.k_meta_bytes += part.k_meta_bytes;
        sum.v_data_bytes += part.v_data_bytes;
        sum.v_meta_bytes += part.v_meta_bytes;
        sum.sink_tail_pool_bytes += part.sink_tail_pool_bytes;
        sum.page_table_bytes += part.page_table_bytes;
        sum.aux_bytes += part.aux_bytes;
        sum.active_pages += part.active_pages;
        sum.max_pages += part.max_pages;
        sum.flushed_v_tiles += part.flushed_v_tiles;
        sum.total_tokens_stored = std::max(sum.total_tokens_stored, part.total_tokens_stored);
    }
    return sum;
}

void Qwen35DenseTextModel::set_stage_profiling(bool enabled) {
    config_.enable_stage_profiling = enabled;
    if (enabled && !impl_->prof_start) {
        cuda::DeviceGuard guard(impl_->ranks[0].device_id);
        cuda::cuda_check(cudaEventCreate(&impl_->prof_start), "create prof_start event");
        cuda::cuda_check(cudaEventCreate(&impl_->prof_end), "create prof_end event");
    }
}

const Qwen35StageTimingsMs& Qwen35DenseTextModel::last_stage_timings() const noexcept {
    return impl_->last_timings;
}

std::array<std::size_t, 2> Qwen35DenseTextModel::resident_weight_bytes_per_rank() const noexcept {
    return impl_->weight_bytes_per_rank;
}

void Qwen35DenseTextModel::set_prefill_cuda_graph_enabled(bool enabled) {
    config_.enable_prefill_cuda_graph = enabled;
}

bool Qwen35DenseTextModel::prefill_cuda_graph_enabled() const noexcept {
    return config_.enable_prefill_cuda_graph;
}

void Qwen35DenseTextModel::warmup_prefill_cuda_graph(Qwen35DenseTextState& state) {
    if (!impl_->loaded) {
        throw std::logic_error("warmup_prefill_cuda_graph called before load()");
    }
    if (!config_.enable_tp2 || !config_.enable_w6a8_otf ||
        impl_->resolved_kv_backend != KvCacheBackend::ContiguousBf16 ||
        config_.enable_paged_int8_kv ||
        config_.max_forward_tokens < kPrefillCudaGraphChunkTokens ||
        state.batch_size != 1 || state.enable_tp2 != config_.enable_tp2 ||
        state.max_seq_len < kPrefillCudaGraphChunkTokens ||
        state.max_seq_len > config_.max_seq_len) {
        throw std::invalid_argument("warmup_prefill_cuda_graph: incompatible model or state configuration");
    }

    const PrefillGraphKey key =
        build_prefill_graph_key(config_, impl_->resolved_sage_int8_prefill, kPrefillCudaGraphChunkTokens);
    const std::array<cudaStream_t, 2> streams{impl_->ranks[0].stream, impl_->ranks[1].stream};
    const auto bindings = build_prefill_rank_bindings(impl_->ranks, state);
    ensure_prefill_graph_captured_impl(
        config_, impl_->ranks, *impl_->ar_hidden,
        impl_->resolved_sage_int8_prefill, impl_->prefill_graph_cache,
        streams, bindings, key);
}

void Qwen35DenseTextModel::reset_prefill_cuda_graph_stats() noexcept {
    impl_->prefill_graph_cache.reset_stats();
}

PrefillCudaGraphStats Qwen35DenseTextModel::prefill_cuda_graph_stats() const noexcept {
    return impl_->prefill_graph_cache.stats();
}

}  // namespace homeengine::runtime

#include "homeengine/lora_forward.hpp"

#include "homeengine/lora_adapter.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace homeengine::lora {

namespace {

using cuda::cuda_check;

constexpr std::string_view kProjectionSuffix[kAttentionProjectionCount] = {
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
};

constexpr std::size_t kAllocationAlignment = 256;

std::size_t align_up(std::size_t bytes) {
    return (bytes + kAllocationAlignment - 1) / kAllocationAlignment * kAllocationAlignment;
}

// "layers.<index>.<suffix>" -> index, or -1 when the key is not per-layer.
int layer_index_of(std::string_view module_key) {
    constexpr std::string_view prefix = "layers.";
    if (module_key.size() <= prefix.size() || module_key.compare(0, prefix.size(), prefix) != 0)
        return -1;
    const auto dot = module_key.find('.', prefix.size());
    if (dot == std::string_view::npos) return -1;
    int value = 0;
    for (std::size_t i = prefix.size(); i < dot; ++i) {
        const char c = module_key[i];
        if (c < '0' || c > '9') return -1;
        value = value * 10 + (c - '0');
        if (value > 100000) return -1;
    }
    return value;
}

// Everything after "layers.<index>.".
std::string_view projection_suffix(std::string_view module_key) {
    const auto first = module_key.find('.');
    if (first == std::string_view::npos) return {};
    const auto second = module_key.find('.', first + 1);
    if (second == std::string_view::npos) return {};
    return module_key.substr(second + 1);
}

bool is_row_parallel(AttentionProjection projection) {
    return projection == AttentionProjection::O;
}

// Width a projection splits across the tensor-parallel ranks: n for the column-parallel
// q/k/v, k for the row-parallel o.
int split_width(AttentionProjection projection, int k, int n) {
    return is_row_parallel(projection) ? k : n;
}

template <typename OutT>
__device__ __forceinline__ OutT lora_store(float value);

template <>
__device__ __forceinline__ __nv_bfloat16 lora_store<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template <>
__device__ __forceinline__ float lora_store<float>(float value) {
    return value;
}

// One row's delta: reduce x_row against A into h[rank], then spread h over B_t onto y_row.
// Single-sourced so the by-value launch and the slot launch below cannot drift apart, which
// is what lets the slot path be qualified as byte-identical to the one already validated.
template <typename OutT>
__device__ __forceinline__ void lora_row_delta(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ a,
                                               const __nv_bfloat16* __restrict__ b_t,
                                               const float* __restrict__ rank_partial,
                                               OutT* __restrict__ y,
                                               float* h,
                                               int row_begin,
                                               int rows,
                                               int k,
                                               int n,
                                               int rank,
                                               int k_split,
                                               float scale) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows) return;
    const int nsplit = static_cast<int>(gridDim.x);
    const int n_begin = static_cast<int>(blockIdx.x) * ((n + nsplit - 1) / nsplit);
    const int n_end = min(n, n_begin + ((n + nsplit - 1) / nsplit));
    if (n_begin >= n) return;

    if (k_split > 0) {
        // Fixed-order sum over the k slices: h[j] = sum_s partial[s][row][j].
        for (int j = static_cast<int>(threadIdx.x); j < rank; j += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
            const float* base = rank_partial + static_cast<std::size_t>(row) * rank;
            for (int s = 0; s < k_split; ++s)
                acc += base[static_cast<std::size_t>(s) * kRowBlock * rank + j];
            h[j] = acc;
        }
    } else {
        // No scratch was supplied: compute the rank vector here, one warp per column.
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int source_row = row_begin + row;
        const __nv_bfloat16* x_row = x + static_cast<std::size_t>(source_row) * k;
        for (int j = warp; j < rank; j += nwarps) {
            const __nv_bfloat16* a_row = a + static_cast<std::size_t>(j) * k;
            float acc = 0.0f;
            for (int t = lane; t < k; t += 32)
                acc = fmaf(__bfloat162float(x_row[t]), __bfloat162float(a_row[t]), acc);
            for (int offset = 16; offset > 0; offset >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            if (lane == 0) h[j] = acc;
        }
    }
    __syncthreads();

    OutT* y_row = y + static_cast<std::size_t>(row) * n;
    for (int i = n_begin + static_cast<int>(threadIdx.x); i < n_end;
         i += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int j = 0; j < rank; ++j)
            acc = fmaf(h[j], __bfloat162float(b_t[static_cast<std::size_t>(j) * n + i]), acc);
        y_row[i] = lora_store<OutT>(static_cast<float>(y_row[i]) + scale * acc);
    }
}

template <typename OutT>
__global__ void lora_delta_kernel(const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ a,
                                  const __nv_bfloat16* __restrict__ b_t,
                                  const float* __restrict__ rank_partial,
                                  OutT* __restrict__ y,
                                  int row_begin,
                                  int rows,
                                  int k,
                                  int n,
                                  int rank,
                                  int k_split,
                                  float scale) {
    extern __shared__ float h[];
    lora_row_delta<OutT>(x, a, b_t, rank_partial, y, h, row_begin, rows, k, n, rank, k_split,
                         scale);
}

// Same delta, factors read from the descriptor at block entry. The pointer is the only thing
// the launch captures, so a policy change is a write into the record and the captured graph
// replays unchanged. Shared staging is fixed at kSlotMaxRank floats for the same reason.
template <typename OutT>
__global__ void lora_delta_slot_kernel(const __nv_bfloat16* __restrict__ x,
                                       const ProjectionSlot* __restrict__ slot,
                                       const float* __restrict__ rank_partial,
                                       OutT* __restrict__ y,
                                       int row_begin,
                                       int rows,
                                       int k,
                                       int n,
                                       int k_split) {
    extern __shared__ float h[];
    const ProjectionSlot factors = *slot;
    if (factors.b_t == nullptr || factors.rank <= 0) return;
    lora_row_delta<OutT>(x, static_cast<const __nv_bfloat16*>(factors.a),
                         static_cast<const __nv_bfloat16*>(factors.b_t), rank_partial, y, h,
                         row_begin, rows, k, n, factors.rank, k_split, factors.scale);
}

// Partial rank vector for one k slice of one row: grid (k_split, rows), one warp per rank
// column with a fixed butterfly, exactly the reduction the unsplit kernel performed.
__device__ __forceinline__ void lora_rank_partial_row(const __nv_bfloat16* __restrict__ x,
                                                     const __nv_bfloat16* __restrict__ a,
                                                     float* __restrict__ rank_partial,
                                                     int row_begin,
                                                     int rows,
                                                     int k,
                                                     int rank,
                                                     int k_split) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows) return;
    const int slice = static_cast<int>(blockIdx.x);
    if (slice >= k_split) return;
    const int chunk = (k + k_split - 1) / k_split;
    const int t_begin = slice * chunk;
    const int t_end = min(k, t_begin + chunk);
    if (t_begin >= k) return;

    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(row_begin + row) * k;
    float* out = rank_partial + (static_cast<std::size_t>(slice) * kRowBlock + row) * rank;
    for (int j = warp; j < rank; j += nwarps) {
        const __nv_bfloat16* a_row = a + static_cast<std::size_t>(j) * k;
        float acc = 0.0f;
        for (int t = t_begin + lane; t < t_end; t += 32)
            acc = fmaf(__bfloat162float(x_row[t]), __bfloat162float(a_row[t]), acc);
        for (int offset = 16; offset > 0; offset >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        if (lane == 0) out[j] = acc;
    }
}

__global__ void lora_rank_partial_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ a,
                                         float* __restrict__ rank_partial,
                                         int row_begin,
                                         int rows,
                                         int k,
                                         int rank,
                                         int k_split) {
    lora_rank_partial_row(x, a, rank_partial, row_begin, rows, k, rank, k_split);
}

__global__ void lora_rank_partial_slot_kernel(const __nv_bfloat16* __restrict__ x,
                                              const ProjectionSlot* __restrict__ slot,
                                              float* __restrict__ rank_partial,
                                              int row_begin,
                                              int rows,
                                              int k,
                                              int k_split) {
    const ProjectionSlot factors = *slot;
    if (factors.a == nullptr || factors.rank <= 0) return;
    lora_rank_partial_row(x, static_cast<const __nv_bfloat16*>(factors.a), rank_partial, row_begin,
                          rows, k, factors.rank, k_split);
}

void release(void*& pointer) {
    if (pointer == nullptr) return;
    cudaFree(pointer);
    pointer = nullptr;
}

}  // namespace

const char* projection_name(AttentionProjection projection) noexcept {
    switch (projection) {
        case AttentionProjection::Q: return "q_proj";
        case AttentionProjection::K: return "k_proj";
        case AttentionProjection::V: return "v_proj";
        case AttentionProjection::O: return "o_proj";
    }
    return "unknown";
}

AttentionPlan AttentionPlan::build(const Adapter& adapter, const AttentionGeometry& geometry) {
    AttentionPlan plan;
    plan.name_ = adapter.name;
    plan.rank_ = adapter.config.rank;
    plan.scale_ = adapter.config.scaling;
    plan.tp_size_ = std::max(1, geometry.tp_size);
    if (plan.rank_ <= 0) throw std::runtime_error("LoRA plan: adapter rank must be positive");
    if (plan.rank_ > DeviceAttentionLora::kMaxRank)
        throw std::runtime_error("LoRA plan: rank " + std::to_string(plan.rank_) + " exceeds the " +
                                 std::to_string(DeviceAttentionLora::kMaxRank) +
                                 " the serving kernel stages in shared memory");

    const int tp = plan.tp_size_;
    const int q_width = geometry.q_proj_width();
    const int kv_width = geometry.kv_proj_width();
    const int o_width = geometry.o_proj_width();
    if (geometry.hidden_size <= 0 || q_width <= 0 || kv_width <= 0)
        throw std::runtime_error("LoRA plan: checkpoint geometry is incomplete");
    if (geometry.num_attention_heads % tp != 0 || geometry.num_key_value_heads % tp != 0)
        throw std::runtime_error("LoRA plan: checkpoint attention heads are not divisible by "
                                 "tp_size " + std::to_string(tp));
    if (geometry.full_attention_layers.empty())
        throw std::runtime_error("LoRA plan: the model has no full-attention layer to serve");

    // Every problem is collected before failing: a partial report invites fixing one
    // tensor at a time against a multi-minute model load.
    std::vector<std::string> errors;

    for (const auto& [module_key, factors] : adapter.projections) {
        const int layer_idx = layer_index_of(module_key);
        const std::string_view suffix = projection_suffix(module_key);
        if (layer_idx < 0) {
            errors.push_back(module_key + ": not a per-layer projection");
            continue;
        }
        if (std::find(geometry.full_attention_layers.begin(), geometry.full_attention_layers.end(),
                      layer_idx) == geometry.full_attention_layers.end()) {
            errors.push_back(module_key +
                             ": layer is not a full-attention layer, so this engine has no "
                             "sparse-GQA projection to add the delta to");
            continue;
        }
        int selected = -1;
        for (int p = 0; p < kAttentionProjectionCount; ++p) {
            if (suffix == kProjectionSuffix[p]) selected = p;
        }
        if (selected < 0) {
            errors.push_back(module_key +
                             ": not self_attn.{q,k,v,o}_proj, which is the only family the Qwen4 "
                             "EXL3 forward exposes additively");
            continue;
        }
        const auto projection = static_cast<AttentionProjection>(selected);
        const int expected_k = is_row_parallel(projection) ? o_width : geometry.hidden_size;
        const int expected_n = projection == AttentionProjection::Q   ? q_width
                               : projection == AttentionProjection::K ? kv_width
                               : projection == AttentionProjection::V ? kv_width
                                                                      : geometry.hidden_size;
        if (factors.k != expected_k || factors.n != expected_n) {
            errors.push_back(module_key + ": adapter factor is [" + std::to_string(factors.n) +
                             ", " + std::to_string(factors.k) + "], checkpoint geometry implies [" +
                             std::to_string(expected_n) + ", " + std::to_string(expected_k) + "]");
            continue;
        }
        const int split = split_width(projection, expected_k, expected_n);
        if (split % tp != 0) {
            errors.push_back(module_key + ": width " + std::to_string(split) +
                             " is not divisible by tp_size " + std::to_string(tp));
            continue;
        }

        LayerFactors& entry = plan.layers_[layer_idx];
        entry.layer_idx = layer_idx;
        Factor& target = entry.projections[selected];
        if (target.present) {
            errors.push_back(module_key + ": duplicated factor");
            continue;
        }
        const int rank = plan.rank_;
        target.present = true;
        target.k = expected_k;
        target.n = expected_n;
        target.a = factors.a_bf16;
        // Transpose [n, rank] to [rank, n] once, on the host, so the delta pass reads B
        // coalesced at every width.
        target.b_t.resize(static_cast<std::size_t>(rank) * expected_n);
        for (int j = 0; j < rank; ++j) {
            for (int i = 0; i < expected_n; ++i) {
                target.b_t[static_cast<std::size_t>(j) * expected_n + i] =
                    factors.b_bf16[static_cast<std::size_t>(i) * rank + j];
            }
        }
    }

    if (errors.empty() && plan.layers_.empty())
        errors.push_back("adapter names no self_attn projection this engine serves");
    if (!errors.empty()) {
        std::string message = "LoRA plan for adapter '" + adapter.name + "' rejected (" +
                              std::to_string(errors.size()) + " problem(s)):";
        for (const auto& error : errors) message += "\n  - " + error;
        throw std::runtime_error(message);
    }

    for (const auto& [layer_idx, factors] : plan.layers_) plan.layer_indices_.push_back(layer_idx);
    return plan;
}

std::string AttentionPlan::identity() const {
    // FNV-1a over the factor bytes, in a fixed traversal order so two runs that load the same
    // directory agree and a single changed byte does not.
    std::uint64_t hash = 1469598103934665603ull;
    auto mix = [&hash](const void* data, std::size_t bytes) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            hash ^= p[i];
            hash *= 1099511628211ull;
        }
    };
    mix(&rank_, sizeof(rank_));
    const float scaling = scale_;
    mix(&scaling, sizeof(scaling));
    for (const auto& [layer_idx, factors] : layers_) {
        mix(&layer_idx, sizeof(layer_idx));
        for (int p = 0; p < kAttentionProjectionCount; ++p) {
            const Factor& factor = factors.projections[p];
            if (!factor.present) continue;
            mix(&factor.k, sizeof(factor.k));
            mix(&factor.n, sizeof(factor.n));
            mix(factor.a.data(), factor.a.size() * sizeof(std::uint16_t));
            mix(factor.b_t.data(), factor.b_t.size() * sizeof(std::uint16_t));
        }
    }
    char suffix[17];
    std::snprintf(suffix, sizeof(suffix), "%016llx", static_cast<unsigned long long>(hash));
    return name_ + "-r" + std::to_string(rank_) + "-a" + std::to_string(static_cast<int>(scale_ * rank_)) +
           "-" + std::to_string(layers_.size()) + "L-" + suffix;
}

const LayerFactors* AttentionPlan::find(int layer_idx) const noexcept {
    const auto it = layers_.find(layer_idx);
    return it == layers_.end() ? nullptr : &it->second;
}

std::size_t AttentionPlan::device_bytes(int tp_rank) const {
    const int tp = std::max(1, tp_size_);
    if (tp_rank < 0 || tp_rank >= tp) return 0;
    std::size_t bytes = 0;
    for (const auto& [layer_idx, factors] : layers_) {
        for (int p = 0; p < kAttentionProjectionCount; ++p) {
            const Factor& factor = factors.projections[p];
            if (!factor.present) continue;
            const auto projection = static_cast<AttentionProjection>(p);
            const int local = split_width(projection, factor.k, factor.n) / tp;
            const int k_local = is_row_parallel(projection) ? local : factor.k;
            const int n_local = is_row_parallel(projection) ? factor.n : local;
            bytes += static_cast<std::size_t>(factor.present ? 1 : 0) *
                     static_cast<std::size_t>(rank_) *
                     static_cast<std::size_t>(k_local + n_local) * sizeof(std::uint16_t);
        }
    }
    return bytes;
}

DeviceAttentionLora::~DeviceAttentionLora() {
    release(factor_data_);
    release(rank_scratch_);
}

bool DeviceAttentionLora::has(AttentionProjection projection) const noexcept {
    const auto index = static_cast<std::size_t>(projection);
    return enabled_ && index < kAttentionProjectionCount && projections_[index].b_t != nullptr;
}

void DeviceAttentionLora::upload(const AttentionPlan& plan, int layer_idx, int tp_rank, int device,
                                 cudaStream_t stream) {
    enabled_ = false;
    scale_ = plan.scale();
    rank_ = plan.rank();
    for (auto& projection : projections_) projection = Projection{};
    traced_.fill(false);
    layer_idx_ = layer_idx;
    tp_rank_ = tp_rank;
    if (const char* dir = std::getenv("HOMEENGINE_LORA_TRACE"); dir != nullptr && *dir != '\0')
        trace_dir_ = dir;

    const LayerFactors* factors = plan.find(layer_idx);
    if (factors == nullptr) return;

    const int tp = std::max(1, plan.tp_size());
    if (tp_rank < 0 || tp_rank >= tp)
        throw std::runtime_error("LoRA upload: tp_rank " + std::to_string(tp_rank) + " outside " +
                                 std::to_string(tp));

    // One record per present projection: the rank's slice plus where it starts in the plan's
    // full factor rows.
    struct Slice {
        int projection = 0;
        int k = 0;       // local input width
        int n = 0;       // local output width
        int begin = 0;   // first element of the sliced axis, inside a plan factor row
        int slice_k = 0; // width of one source A row in the plan
        int slice_n = 0; // width of one source B_t row in the plan
    };
    std::vector<Slice> slices;
    std::size_t factor_bytes = 0;
    for (int p = 0; p < kAttentionProjectionCount; ++p) {
        const Factor& factor = factors->projections[p];
        if (!factor.present) continue;
        const auto projection = static_cast<AttentionProjection>(p);
        const int split = split_width(projection, factor.k, factor.n);
        if (split % tp != 0)
            throw std::runtime_error(std::string("LoRA upload: ") + projection_name(projection) +
                                     " width " + std::to_string(split) +
                                     " is not divisible by tp_size " + std::to_string(tp));
        Slice slice;
        slice.projection = p;
        slice.k = is_row_parallel(projection) ? split / tp : factor.k;
        slice.n = is_row_parallel(projection) ? factor.n : split / tp;
        slice.begin = tp_rank * (split / tp);
        slice.slice_k = factor.k;
        slice.slice_n = factor.n;
        factor_bytes += align_up(static_cast<std::size_t>(rank_) * slice.k * sizeof(std::uint16_t));
        factor_bytes += align_up(static_cast<std::size_t>(rank_) * slice.n * sizeof(std::uint16_t));
        slices.push_back(slice);
    }
    if (slices.empty()) return;

    // The split reduction writes kRankSplit slices for at most kRowBlock rows at a time, so
    // the scratch is a fixed kRowBlock * kRankSplit * rank floats however long the prompt is.
    const std::size_t scratch_bytes = static_cast<std::size_t>(kRankSplit) * kRowBlock *
                                      static_cast<std::size_t>(rank_) * sizeof(float);

    cuda::DeviceGuard guard(device);
    void* block = nullptr;
    cuda_check(cudaMalloc(&block, factor_bytes), "cudaMalloc(lora factors)");
    factor_data_ = block;
    factor_bytes_ = factor_bytes;
    void* scratch = nullptr;
    cuda_check(cudaMalloc(&scratch, scratch_bytes), "cudaMalloc(lora rank scratch)");
    rank_scratch_ = scratch;
    std::size_t cursor = 0;
    auto take = [&](std::size_t size) {
        const std::size_t aligned = align_up(size);
        void* out = static_cast<unsigned char*>(block) + cursor;
        cursor += aligned;
        return out;
    };

    std::vector<std::uint16_t> staged;
    for (const Slice& slice : slices) {
        void* a_dev = take(static_cast<std::size_t>(rank_) * slice.k * sizeof(std::uint16_t));
        void* b_dev = take(static_cast<std::size_t>(rank_) * slice.n * sizeof(std::uint16_t));

        // A is [rank, k]; for o_proj each plan row is wider than the slice this rank owns.
        const auto projection = static_cast<AttentionProjection>(slice.projection);
        const Factor& factor = factors->projections[slice.projection];
        staged.resize(static_cast<std::size_t>(rank_) * slice.k);
        for (int j = 0; j < rank_; ++j) {
            const std::uint16_t* source = factor.a.data() + static_cast<std::size_t>(j) * slice.slice_k;
            std::memcpy(staged.data() + static_cast<std::size_t>(j) * slice.k,
                        source + (is_row_parallel(projection) ? slice.begin : 0),
                        static_cast<std::size_t>(slice.k) * sizeof(std::uint16_t));
        }
        cuda_check(cudaMemcpyAsync(a_dev, staged.data(),
                                   static_cast<std::size_t>(rank_) * slice.k * sizeof(std::uint16_t),
                                   cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(lora A)");

        // B_t is [rank, n]; for q/k/v each plan row is wider than the slice this rank owns.
        staged.resize(static_cast<std::size_t>(rank_) * slice.n);
        for (int j = 0; j < rank_; ++j) {
            const std::uint16_t* source = factor.b_t.data() + static_cast<std::size_t>(j) * slice.slice_n;
            std::memcpy(staged.data() + static_cast<std::size_t>(j) * slice.n,
                        source + (is_row_parallel(projection) ? 0 : slice.begin),
                        static_cast<std::size_t>(slice.n) * sizeof(std::uint16_t));
        }
        cuda_check(cudaMemcpyAsync(b_dev, staged.data(),
                                   static_cast<std::size_t>(rank_) * slice.n * sizeof(std::uint16_t),
                                   cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(lora B)");

        Projection& target = projections_[slice.projection];
        target.a = a_dev;
        target.b_t = b_dev;
        target.k = slice.k;
        target.n = slice.n;
    }

    enabled_ = true;
    device_bytes_ = factor_bytes + scratch_bytes;
}

void DeviceAttentionLora::apply(AttentionProjection projection,
                                const void* x,
                                void* y,
                                int m,
                                bool y_is_f32,
                                cudaStream_t stream) const {
    if (!enabled_) return;
    const auto index = static_cast<std::size_t>(projection);
    if (index >= kAttentionProjectionCount) return;
    const Projection& factors = projections_[index];
    if (factors.b_t == nullptr || m <= 0) return;
    // A scaling of zero makes the adapter a no-op, and skipping the work is exact.
    if (scale_ == 0.0f) return;

    if (!trace_dir_.empty() && !traced_[index]) {
        trace_once(projection_name(projection), projection, x, y, m, y_is_f32, stream);
        return;
    }
    launch_lora_delta(x, factors.a, factors.b_t, y, m, factors.n, factors.k, rank_, scale_,
                      y_is_f32, static_cast<float*>(rank_scratch_), stream);
}

ProjectionSlot DeviceAttentionLora::descriptor(AttentionProjection projection) const {
    ProjectionSlot slot;
    if (!enabled_) return slot;
    const auto index = static_cast<std::size_t>(projection);
    if (index >= kAttentionProjectionCount) return slot;
    const Projection& factors = projections_[index];
    if (factors.b_t == nullptr) return slot;
    // A swappable slot fixes the shared staging, so an adapter wider than that cannot be
    // served through one. Failing here beats serving base while reporting a policy.
    if (rank_ > kSlotMaxRank)
        throw std::runtime_error("LoRA slot: adapter rank " + std::to_string(rank_) +
                                 " exceeds the swappable slot limit " +
                                 std::to_string(kSlotMaxRank));
    slot.a = factors.a;
    slot.b_t = factors.b_t;
    slot.rank = rank_;
    slot.scale = scale_;
    return slot;
}

// Writes <dir>/l<NN>-<proj>.bin once per projection per layer:
//   int32 m, n, k, y_is_f32
//   m*k  BF16 x
//   m*n  F32  y before the delta
//   m*n  F32  y after the delta
// The trace fires on the first forward the adapter reaches, which is an eager prefill, so it
// never acquires memory inside a captured graph; if it is somehow asked to, it skips the
// trace and applies the plain delta instead.
void DeviceAttentionLora::trace_once(const char* label,
                                     AttentionProjection projection,
                                     const void* x,
                                     void* y,
                                     int m,
                                     bool y_is_f32,
                                     cudaStream_t stream) const {
    const auto index = static_cast<std::size_t>(projection);
    const Projection& factors = projections_[index];
    const int n = factors.n;
    const int k = factors.k;
    auto plain = [&] {
        launch_lora_delta(x, factors.a, factors.b_t, y, m, n, k, rank_, scale_, y_is_f32,
                          static_cast<float*>(rank_scratch_), stream);
    };

    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capturing) != cudaSuccess ||
        capturing != cudaStreamCaptureStatusNone) {
        plain();
        return;
    }

    const std::size_t elements = static_cast<std::size_t>(m) * n;
    auto read_as_f32 = [&](float* destination) {
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            throw std::runtime_error("lora trace: stream sync failed");
        if (y_is_f32) {
            cudaMemcpy(destination, y, elements * sizeof(float), cudaMemcpyDeviceToHost);
            return;
        }
        std::vector<std::uint16_t> raw(elements);
        cudaMemcpy(raw.data(), y, elements * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
        for (std::size_t i = 0; i < elements; ++i) destination[i] = bf16_to_f32(raw[i]);
    };

    std::vector<float> before(elements);
    read_as_f32(before.data());
    plain();
    std::vector<float> after(elements);
    read_as_f32(after.data());

    std::vector<std::uint16_t> x_host(static_cast<std::size_t>(m) * k);
    cudaMemcpy(x_host.data(), x, x_host.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);

    std::error_code error;
    std::filesystem::create_directories(trace_dir_, error);
    char name[48];
    std::snprintf(name, sizeof(name), "l%02d-r%d-%s.bin", layer_idx_, tp_rank_, label);
    std::ofstream out(trace_dir_ / name, std::ios::binary);
    const std::int32_t header[4] = {m, n, k, y_is_f32 ? 1 : 0};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(reinterpret_cast<const char*>(x_host.data()),
              static_cast<std::streamsize>(x_host.size() * sizeof(std::uint16_t)));
    out.write(reinterpret_cast<const char*>(before.data()),
              static_cast<std::streamsize>(elements * sizeof(float)));
    out.write(reinterpret_cast<const char*>(after.data()),
              static_cast<std::streamsize>(elements * sizeof(float)));
    traced_[index] = true;
}

void launch_lora_delta(const void* x,
                       const void* a,
                       const void* b_t,
                       void* y,
                       int m,
                       int n,
                       int k,
                       int rank,
                       float scale,
                       bool y_is_f32,
                       float* rank_scratch,
                       cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || rank <= 0) return;
    if (rank > DeviceAttentionLora::kMaxRank) return;

    // A k slice needs a full warp pass to be worth a block; below that the unsplit form is
    // both faster and identical.
    // The tree is a function of k and rank alone: the split is taken whenever the widths
    // allow it, at every m, so a row's bytes never depend on the width that produced them.
    const bool split = rank_scratch != nullptr && k >= 32 * kRankSplit;
    const int k_split = split ? kRankSplit : 0;
    const int nsplit = std::max(1, (n + DeviceAttentionLora::kThreads - 1) /
                                       DeviceAttentionLora::kThreads);
    const std::size_t shared = static_cast<std::size_t>(rank) * sizeof(float);

    for (int row_begin = 0; row_begin < m; row_begin += kRowBlock) {
        const int rows = std::min(kRowBlock, m - row_begin);
        if (split) {
            const dim3 grid(static_cast<unsigned int>(k_split), static_cast<unsigned int>(rows));
            lora_rank_partial_kernel<<<grid, DeviceAttentionLora::kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(a),
                rank_scratch, row_begin, rows, k, rank, k_split);
        }
        const dim3 grid(static_cast<unsigned int>(nsplit), static_cast<unsigned int>(rows));
        const dim3 block(DeviceAttentionLora::kThreads);
        const auto* x_row = static_cast<const __nv_bfloat16*>(x) +
                            static_cast<std::size_t>(row_begin) * k;
        void* y_row = y_is_f32
                          ? static_cast<void*>(static_cast<float*>(y) +
                                               static_cast<std::size_t>(row_begin) * n)
                          : static_cast<void*>(static_cast<__nv_bfloat16*>(y) +
                                               static_cast<std::size_t>(row_begin) * n);
        if (y_is_f32) {
            lora_delta_kernel<float><<<grid, block, shared, stream>>>(
                x_row, static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(b_t), rank_scratch, static_cast<float*>(y_row),
                row_begin, rows, k, n, rank, k_split, scale);
        } else {
            lora_delta_kernel<__nv_bfloat16><<<grid, block, shared, stream>>>(
                x_row, static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(b_t), rank_scratch,
                static_cast<__nv_bfloat16*>(y_row), row_begin, rows, k, n, rank, k_split, scale);
        }
    }
}

void apply_policy(const PolicyBinding& binding,
                  AttentionProjection projection,
                  const void* x,
                  void* y,
                  int m,
                  bool y_is_f32,
                  cudaStream_t stream) {
    if (binding.slots == nullptr || m <= 0) return;
    const auto index = static_cast<std::size_t>(projection);
    if (index >= kAttentionProjectionCount) return;
    const auto& shape = binding.shape[index];
    if (shape.k <= 0 || shape.n <= 0) return;
    launch_lora_delta_slot(x, binding.slots + index, y, m, shape.n, shape.k, y_is_f32,
                           binding.rank_scratch, stream);
}

void launch_lora_delta_slot(const void* x,
                            const ProjectionSlot* slot,
                            void* y,
                            int m,
                            int n,
                            int k,
                            bool y_is_f32,
                            float* rank_scratch,
                            cudaStream_t stream) {
    if (slot == nullptr || m <= 0 || n <= 0 || k <= 0) return;

    // Identical split rule to launch_lora_delta: the tree is a function of k alone here, since
    // the rank it walks lives in the descriptor.
    const bool split = rank_scratch != nullptr && k >= 32 * kRankSplit;
    const int k_split = split ? kRankSplit : 0;
    const int nsplit = std::max(1, (n + DeviceAttentionLora::kThreads - 1) /
                                       DeviceAttentionLora::kThreads);
    // Fixed: the descriptor decides the rank, so a captured launch must not.
    const std::size_t shared = static_cast<std::size_t>(DeviceAttentionLora::kSlotMaxRank) *
                               sizeof(float);

    for (int row_begin = 0; row_begin < m; row_begin += kRowBlock) {
        const int rows = std::min(kRowBlock, m - row_begin);
        if (split) {
            const dim3 grid(static_cast<unsigned int>(k_split), static_cast<unsigned int>(rows));
            lora_rank_partial_slot_kernel<<<grid, DeviceAttentionLora::kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x), slot, rank_scratch, row_begin, rows, k,
                k_split);
        }
        const dim3 grid(static_cast<unsigned int>(nsplit), static_cast<unsigned int>(rows));
        const dim3 block(DeviceAttentionLora::kThreads);
        const auto* x_row = static_cast<const __nv_bfloat16*>(x) +
                            static_cast<std::size_t>(row_begin) * k;
        void* y_row = y_is_f32
                          ? static_cast<void*>(static_cast<float*>(y) +
                                               static_cast<std::size_t>(row_begin) * n)
                          : static_cast<void*>(static_cast<__nv_bfloat16*>(y) +
                                               static_cast<std::size_t>(row_begin) * n);
        if (y_is_f32) {
            lora_delta_slot_kernel<float><<<grid, block, shared, stream>>>(
                x_row, slot, rank_scratch, static_cast<float*>(y_row), row_begin, rows, k, n,
                k_split);
        } else {
            lora_delta_slot_kernel<__nv_bfloat16><<<grid, block, shared, stream>>>(
                x_row, slot, rank_scratch, static_cast<__nv_bfloat16*>(y_row), row_begin, rows, k,
                n, k_split);
        }
    }
}

}  // namespace homeengine::lora

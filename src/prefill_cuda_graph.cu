#include "homeengine/prefill_cuda_graph.hpp"

#include "homeengine/tensor.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace homeengine::runtime {
namespace {

template <typename Spec, typename Fn>
void for_each_field(Spec& s, Fn&& fn);

template <typename Fn>
void for_each_field(GdnConvPrefillNodeSpec& s, Fn&& fn) {
    fn(0, s.mixed_qkv);
    fn(1, s.conv_weight);
    fn(2, s.conv_state);
    fn(3, s.out_q);
    fn(4, s.out_k);
    fn(5, s.out_v);
    fn(6, s.batch_size);
    fn(7, s.seq_len);
    fn(8, s.conv_dim);
    fn(9, s.key_dim);
    fn(10, s.value_dim);
    fn(11, s.has_previous_state);
}

template <typename Fn>
void for_each_field(GdnConvUpdateNodeSpec& s, Fn&& fn) {
    fn(0, s.mixed_qkv);
    fn(1, s.conv_state);
    fn(2, s.batch_size);
    fn(3, s.seq_len);
    fn(4, s.conv_dim);
}

template <typename Fn>
void for_each_field(GdnDeltaRuleNodeSpec& s, Fn&& fn) {
    fn(0, s.q_bf16);
    fn(1, s.k_bf16);
    fn(2, s.v_bf16);
    fn(3, s.beta_f32);
    fn(4, s.g_f32);
    fn(5, s.recurrent_state);
    fn(6, s.out_bf16);
    fn(7, s.seq_len);
    fn(8, s.num_k_heads);
    fn(9, s.num_v_heads);
    fn(10, s.head_dim);
    fn(11, s.has_previous_state);
}

template <typename Fn>
void for_each_field(QsaPrepQkvNodeSpec& s, Fn&& fn) {
    fn(0, s.q_proj_out);
    fn(1, s.k_proj_out);
    fn(2, s.v_proj_out);
    fn(3, s.q_norm_w);
    fn(4, s.k_norm_w);
    fn(5, s.pos_cos);
    fn(6, s.pos_sin);
    fn(7, s.q_out);
    fn(8, s.gate_out);
    fn(9, s.k_cache);
    fn(10, s.v_cache);
    fn(11, s.seq_len);
    fn(12, s.past_len);
    fn(13, s.rope_max_seq_len);
    fn(14, s.kv_cache_max_seq_len);
    fn(15, s.write_at_past);
    fn(16, s.num_q_heads);
    fn(17, s.num_kv_heads);
    fn(18, s.head_dim);
    fn(19, s.rotary_dim);
    fn(20, s.eps);
}

template <typename Fn>
void for_each_field(SageKMeanPartialNodeSpec& s, Fn&& fn) {
    fn(0, s.k_cache);
    fn(1, s.k_mean_partial);
    fn(2, s.visible);
    fn(3, s.num_kv_heads);
}

template <typename Fn>
void for_each_field(SageKMeanFinalizeNodeSpec& s, Fn&& fn) {
    fn(0, s.k_mean_partial);
    fn(1, s.k_mean);
    fn(2, s.visible);
    fn(3, s.num_kv_heads);
}

template <typename Fn>
void for_each_field(SageQuantizeKNodeSpec& s, Fn&& fn) {
    fn(0, s.k_cache);
    fn(1, s.k_mean);
    fn(2, s.k_i8);
    fn(3, s.k_scales);
    fn(4, s.visible);
    fn(5, s.num_kv_heads);
}

template <typename Fn>
void for_each_field(SageInt8CoreNodeSpec& s, Fn&& fn) {
    fn(0, s.q_i8);
    fn(1, s.q_scales);
    fn(2, s.k_i8);
    fn(3, s.k_scales);
    fn(4, s.gate);
    fn(5, s.v_cache);
    fn(6, s.output);
    fn(7, s.seq_len);
    fn(8, s.past_len);
    fn(9, s.num_q_heads);
    fn(10, s.num_kv_heads);
}

template <typename Fn>
void for_each_field(SageFa2Bf16NodeSpec& s, Fn&& fn) {
    fn(0, s.q);
    fn(1, s.gate);
    fn(2, s.k_cache);
    fn(3, s.v_cache);
    fn(4, s.output);
    fn(5, s.seq_len);
    fn(6, s.past_len);
    fn(7, s.max_seq_len);
    fn(8, s.num_q_heads);
    fn(9, s.num_kv_heads);
}

template <typename Fn>
void for_each_field(DenseCausalGqaNodeSpec& s, Fn&& fn) {
    fn(0, s.q_states);
    fn(1, s.gate_states);
    fn(2, s.k_cache);
    fn(3, s.v_cache);
    fn(4, s.valid_mask);
    fn(5, s.attn_out);
    fn(6, s.batch_size);
    fn(7, s.seq_len);
    fn(8, s.past_len);
    fn(9, s.max_seq_len);
    fn(10, s.num_q_heads);
    fn(11, s.num_kv_heads);
    fn(12, s.head_dim);
}

template <typename Spec>
struct NodeSpecCount;

template <> struct NodeSpecCount<GdnConvPrefillNodeSpec> { static constexpr std::size_t value = 12; };
template <> struct NodeSpecCount<GdnConvUpdateNodeSpec> { static constexpr std::size_t value = 5; };
template <> struct NodeSpecCount<GdnDeltaRuleNodeSpec> { static constexpr std::size_t value = 12; };
template <> struct NodeSpecCount<QsaPrepQkvNodeSpec> { static constexpr std::size_t value = 21; };
template <> struct NodeSpecCount<SageKMeanPartialNodeSpec> { static constexpr std::size_t value = 4; };
template <> struct NodeSpecCount<SageKMeanFinalizeNodeSpec> { static constexpr std::size_t value = 4; };
template <> struct NodeSpecCount<SageQuantizeKNodeSpec> { static constexpr std::size_t value = 6; };
template <> struct NodeSpecCount<SageInt8CoreNodeSpec> { static constexpr std::size_t value = 11; };
template <> struct NodeSpecCount<SageFa2Bf16NodeSpec> { static constexpr std::size_t value = 10; };
template <> struct NodeSpecCount<DenseCausalGqaNodeSpec> { static constexpr std::size_t value = 13; };

template <typename Spec>
struct CapturedNode {
    cudaGraphNode_t node = nullptr;
    cudaKernelNodeParams base_params{};
    Spec spec{};
};

template <typename Spec>
CapturedNode<Spec> capture_and_validate_node(cudaGraphNode_t node,
                                             const Spec& expected_spec,
                                             const char* label) {
    cudaGraphNodeType type{};
    cuda::cuda_check(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
    if (type != cudaGraphNodeTypeKernel) {
        throw std::runtime_error(std::string(label) + ": expected kernel graph node");
    }
    CapturedNode<Spec> out;
    out.node = node;
    cuda::cuda_check(cudaGraphKernelNodeGetParams(node, &out.base_params),
                     "cudaGraphKernelNodeGetParams");
    if (out.base_params.kernelParams == nullptr || out.base_params.extra != nullptr) {
        throw std::runtime_error(std::string(label) + ": kernel node missing kernelParams ABI array");
    }

    Spec copy = expected_spec;
    for_each_field(copy, [&](std::size_t idx, auto& field) {
        if (out.base_params.kernelParams[idx] == nullptr) {
            std::ostringstream oss;
            oss << label << ": null kernelParams[" << idx << "]";
            throw std::runtime_error(oss.str());
        }
        if (std::memcmp(out.base_params.kernelParams[idx], &field, sizeof(field)) != 0) {
            std::ostringstream oss;
            oss << label << ": parameter mismatch at index " << idx
                << " (expected bytes do not match captured kernel ABI)";
            throw std::runtime_error(oss.str());
        }
    });
    out.spec = expected_spec;
    out.base_params.kernelParams = nullptr;
    out.base_params.extra = nullptr;
    return out;
}

template <typename Spec>
void apply_node_update(cudaGraphExec_t exec, CapturedNode<Spec>& holder, const char* label) {
    std::array<void*, NodeSpecCount<Spec>::value> ptrs{};
    for_each_field(holder.spec, [&](std::size_t idx, auto& field) {
        ptrs[idx] = static_cast<void*>(&field);
    });
    cudaKernelNodeParams params = holder.base_params;
    params.kernelParams = ptrs.data();
    params.extra = nullptr;
    cuda::cuda_check(cudaGraphExecKernelNodeSetParams(exec, holder.node, &params), label);
}

std::vector<cudaGraphNode_t> query_stream_deps(cudaStream_t stream) {
    cudaStreamCaptureStatus status{};
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    std::size_t num_deps = 0;
    cuda::cuda_check(
        cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, nullptr, &num_deps),
        "cudaStreamGetCaptureInfo");
    if (status != cudaStreamCaptureStatusActive) {
        throw std::logic_error("PrefillRankGraphRecorder requires an active stream capture");
    }
    return std::vector<cudaGraphNode_t>(deps, deps + num_deps);
}

void collect_added_nodes_dfs(cudaGraphNode_t node,
                             const std::unordered_set<cudaGraphNode_t>& pre_set,
                             std::unordered_set<cudaGraphNode_t>& visited,
                             std::vector<cudaGraphNode_t>& ordered) {
    if (pre_set.find(node) != pre_set.end() || visited.find(node) != visited.end()) {
        return;
    }
    visited.insert(node);
    std::size_t num_deps = 0;
    cuda::cuda_check(cudaGraphNodeGetDependencies(node, nullptr, nullptr, &num_deps),
                     "cudaGraphNodeGetDependencies count");
    if (num_deps > 0) {
        std::vector<cudaGraphNode_t> deps(num_deps);
        cuda::cuda_check(cudaGraphNodeGetDependencies(node, deps.data(), nullptr, &num_deps),
                         "cudaGraphNodeGetDependencies list");
        for (cudaGraphNode_t dep : deps) {
            collect_added_nodes_dfs(dep, pre_set, visited, ordered);
        }
    }
    ordered.push_back(node);
}

std::vector<cudaGraphNode_t> extract_new_nodes(cudaStream_t stream,
                                               const std::vector<cudaGraphNode_t>& pre_deps) {
    const auto post_deps = query_stream_deps(stream);
    std::unordered_set<cudaGraphNode_t> pre_set(pre_deps.begin(), pre_deps.end());
    std::unordered_set<cudaGraphNode_t> visited;
    std::vector<cudaGraphNode_t> ordered;
    for (cudaGraphNode_t node : post_deps) {
        collect_added_nodes_dfs(node, pre_set, visited, ordered);
    }
    return ordered;
}

class StreamCaptureGuard {
public:
    StreamCaptureGuard(int device, cudaStream_t stream)
        : device_(device), stream_(stream), active_(true) {}

    ~StreamCaptureGuard() {
        if (!active_) return;
        try {
            cuda::DeviceGuard guard(device_);
            cudaGraph_t discarded = nullptr;
            if (cudaStreamEndCapture(stream_, &discarded) == cudaSuccess && discarded != nullptr) {
                (void)cudaGraphDestroy(discarded);
            }
        } catch (...) {
        }
    }

    void dismiss() noexcept { active_ = false; }

private:
    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    bool active_ = false;
};

std::size_t query_device_used_bytes(int device_id) {
    cuda::DeviceGuard guard(device_id);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    cuda::cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    return total_bytes - free_bytes;
}

}  // namespace

struct GdnCapturedLayerNodes {
    CapturedNode<GdnConvPrefillNodeSpec> conv_prefill;
    CapturedNode<GdnConvUpdateNodeSpec> conv_update;
    CapturedNode<GdnDeltaRuleNodeSpec> delta_rule;
};

struct AttnCapturedLayerNodes {
    CapturedNode<QsaPrepQkvNodeSpec> qsa_prep;
    CapturedNode<SageKMeanPartialNodeSpec> k_mean_partial;
    CapturedNode<SageKMeanFinalizeNodeSpec> k_mean_finalize;
    CapturedNode<SageQuantizeKNodeSpec> quant_k;
    CapturedNode<SageInt8CoreNodeSpec> sage_core;
    CapturedNode<SageFa2Bf16NodeSpec> fa2_bf16;
    CapturedNode<DenseCausalGqaNodeSpec> dense_gqa;
};

struct PrefillRankGraphRecorder::CapturedMutableState {
    int device_id = 0;
    PrefillGraphAttnKind attn_kind = PrefillGraphAttnKind::SageInt8;
    bool sage_global_mean = true;
    std::vector<GdnCapturedLayerNodes> gdn_layers;
    std::vector<AttnCapturedLayerNodes> attn_layers;
};

PrefillRankGraphRecorder::PrefillRankGraphRecorder(int device_id,
                                                   PrefillGraphAttnKind attn_kind,
                                                   bool sage_global_mean)
    : state_(std::make_unique<CapturedMutableState>()) {
    state_->device_id = device_id;
    state_->attn_kind = attn_kind;
    state_->sage_global_mean = sage_global_mean;
    state_->gdn_layers.resize(48);
    state_->attn_layers.resize(16);
}

PrefillRankGraphRecorder::~PrefillRankGraphRecorder() = default;

void PrefillRankGraphRecorder::begin_capture_range(cudaStream_t stream) {
    pre_deps_ = query_stream_deps(stream);
}

void PrefillRankGraphRecorder::record_gdn_conv1d(cudaStream_t stream,
                                                 std::size_t gdn_idx,
                                                 const GdnConvPrefillNodeSpec& prefill_spec,
                                                 const GdnConvUpdateNodeSpec& update_spec) {
    const auto nodes = extract_new_nodes(stream, pre_deps_);
    if (nodes.size() != 2) {
        throw std::runtime_error("record_gdn_conv1d expected 2 kernel nodes, got " +
                                 std::to_string(nodes.size()));
    }
    auto& dst = state_->gdn_layers.at(gdn_idx);
    dst.conv_prefill = capture_and_validate_node(nodes[0], prefill_spec, "gdn_causal_conv1d_silu_prefill_kernel");
    dst.conv_update = capture_and_validate_node(nodes[1], update_spec, "gdn_causal_conv1d_update_state_kernel");
}

void PrefillRankGraphRecorder::record_gdn_delta_rule(cudaStream_t stream,
                                                     std::size_t gdn_idx,
                                                     const GdnDeltaRuleNodeSpec& spec) {
    const auto nodes = extract_new_nodes(stream, pre_deps_);
    if (nodes.size() != 1) {
        throw std::runtime_error("record_gdn_delta_rule expected 1 kernel node, got " +
                                 std::to_string(nodes.size()));
    }
    state_->gdn_layers.at(gdn_idx).delta_rule =
        capture_and_validate_node(nodes[0], spec, "gdn_delta_rule_forward_kernel");
}

void PrefillRankGraphRecorder::record_qsa_prep(cudaStream_t stream,
                                               std::size_t attn_idx,
                                               const QsaPrepQkvNodeSpec& spec) {
    const auto nodes = extract_new_nodes(stream, pre_deps_);
    if (nodes.size() != 1) {
        throw std::runtime_error("record_qsa_prep expected 1 kernel node, got " +
                                 std::to_string(nodes.size()));
    }
    state_->attn_layers.at(attn_idx).qsa_prep =
        capture_and_validate_node(nodes[0], spec, "qsa_prep_qkv_rope_cache_kernel");
}

void PrefillRankGraphRecorder::record_sage_quantize_qk(cudaStream_t stream,
                                                       std::size_t attn_idx,
                                                       bool has_global_mean,
                                                       const SageKMeanPartialNodeSpec& mean_partial_spec,
                                                       const SageKMeanFinalizeNodeSpec& mean_finalize_spec,
                                                       const SageQuantizeKNodeSpec& quant_k_spec) {
    const auto nodes = extract_new_nodes(stream, pre_deps_);
    const std::size_t expected = has_global_mean ? 4u : 2u;
    if (nodes.size() != expected) {
        throw std::runtime_error("record_sage_quantize_qk expected " + std::to_string(expected) +
                                 " kernel nodes, got " + std::to_string(nodes.size()));
    }
    auto& dst = state_->attn_layers.at(attn_idx);
    if (has_global_mean) {
        dst.k_mean_partial =
            capture_and_validate_node(nodes[1], mean_partial_spec, "sage_int8_k_mean_partial_kernel");
        dst.k_mean_finalize =
            capture_and_validate_node(nodes[2], mean_finalize_spec, "sage_int8_k_mean_finalize_kernel");
        dst.quant_k =
            capture_and_validate_node(nodes[3], quant_k_spec, "sage_int8_quantize_k_kernel(GlobalMean)");
    } else {
        dst.quant_k =
            capture_and_validate_node(nodes[1], quant_k_spec, "sage_int8_quantize_k_kernel(None)");
    }
}

void PrefillRankGraphRecorder::record_sage_core(cudaStream_t stream,
                                                std::size_t attn_idx,
                                                const SageInt8CoreNodeSpec& spec) {
    const auto nodes = extract_new_nodes(stream, pre_deps_);
    if (nodes.size() != 1) {
        throw std::runtime_error("record_sage_core expected 1 kernel node, got " +
                                 std::to_string(nodes.size()));
    }
    state_->attn_layers.at(attn_idx).sage_core =
        capture_and_validate_node(nodes[0], spec, "sage_int8_sm86_core_kernel");
}

void PrefillRankGraphRecorder::record_fa2_bf16(cudaStream_t stream,
                                               std::size_t attn_idx,
                                               const SageFa2Bf16NodeSpec& spec) {
    const auto nodes = extract_new_nodes(stream, pre_deps_);
    if (nodes.size() != 1) {
        throw std::runtime_error("record_fa2_bf16 expected 1 kernel node, got " +
                                 std::to_string(nodes.size()));
    }
    state_->attn_layers.at(attn_idx).fa2_bf16 =
        capture_and_validate_node(nodes[0], spec, "sage_sm86_prefill_gqa_kernel");
}

void PrefillRankGraphRecorder::record_dense_gqa(cudaStream_t stream,
                                                std::size_t attn_idx,
                                                const DenseCausalGqaNodeSpec& spec) {
    const auto nodes = extract_new_nodes(stream, pre_deps_);
    if (nodes.size() != 1) {
        throw std::runtime_error("record_dense_gqa expected 1 kernel node, got " +
                                 std::to_string(nodes.size()));
    }
    state_->attn_layers.at(attn_idx).dense_gqa =
        capture_and_validate_node(nodes[0], spec, "dense_causal_gqa_forward_kernel");
}

std::size_t PrefillGraphKeyHash::operator()(const PrefillGraphKey& k) const noexcept {
    std::size_t h = std::hash<int>{}(k.batch_size);
    h ^= (std::hash<int>{}(k.chunk_tokens) + 0x9e3779b9 + (h << 6) + (h >> 2));
    h ^= (std::hash<int>{}(static_cast<int>(k.attn_kind)) + 0x9e3779b9 + (h << 6) + (h >> 2));
    h ^= (std::hash<int>{}(k.sage_int8_pv_mode) + 0x9e3779b9 + (h << 6) + (h >> 2));
    h ^= (std::hash<int>{}(k.sage_int8_k_smooth_mode) + 0x9e3779b9 + (h << 6) + (h >> 2));
    h ^= (std::hash<bool>{}(k.enable_tp2) + 0x9e3779b9 + (h << 6) + (h >> 2));
    h ^= (std::hash<bool>{}(k.enable_w6a8_otf) + 0x9e3779b9 + (h << 6) + (h >> 2));
    h ^= (std::hash<bool>{}(k.enable_w6a8_temp_i8_prefill) + 0x9e3779b9 + (h << 6) + (h >> 2));
    return h;
}

struct PrefillCudaGraphCache::Entry {
    PrefillGraphKey key{};
    std::array<int, 2> devices{0, 1};
    std::array<cudaGraph_t, 2> graphs{nullptr, nullptr};
    std::array<cudaGraphExec_t, 2> execs{nullptr, nullptr};
    std::array<std::unique_ptr<PrefillRankGraphRecorder::CapturedMutableState>, 2> mutable_states;
    std::array<PrefillRankStateBinding, 2> bound;

    ~Entry() {
        for (int r = 0; r < 2; ++r) {
            try {
                cuda::DeviceGuard guard(devices[static_cast<std::size_t>(r)]);
                if (execs[static_cast<std::size_t>(r)] != nullptr) {
                    (void)cudaGraphExecDestroy(execs[static_cast<std::size_t>(r)]);
                    execs[static_cast<std::size_t>(r)] = nullptr;
                }
                if (graphs[static_cast<std::size_t>(r)] != nullptr) {
                    (void)cudaGraphDestroy(graphs[static_cast<std::size_t>(r)]);
                    graphs[static_cast<std::size_t>(r)] = nullptr;
                }
            } catch (...) {
            }
        }
    }
};

struct PrefillCudaGraphCache::Impl {
    std::unordered_map<PrefillGraphKey, std::unique_ptr<Entry>, PrefillGraphKeyHash> entries;
    PrefillCudaGraphStats stats{};
};

PrefillCudaGraphCache::PrefillCudaGraphCache() = default;
PrefillCudaGraphCache::~PrefillCudaGraphCache() = default;

bool PrefillCudaGraphCache::has_entry(const PrefillGraphKey& key) const noexcept {
    if (!impl_) return false;
    return impl_->entries.find(key) != impl_->entries.end();
}

void PrefillCudaGraphCache::ensure_captured(const PrefillGraphKey& key,
                                            const std::array<int, 2>& devices,
                                            const std::array<cudaStream_t, 2>& streams,
                                            const std::array<PrefillRankStateBinding, 2>& initial_bindings,
                                            const RankCaptureFn& capture_fn) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    if (impl_->entries.find(key) != impl_->entries.end()) {
        return;
    }
    if (!key.enable_tp2) {
        throw std::invalid_argument("PrefillCudaGraphCache currently supports TP=2 only");
    }

    for (int r = 0; r < 2; ++r) {
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(r)]);
        cuda::cuda_check(cudaStreamSynchronize(streams[static_cast<std::size_t>(r)]),
                         "sync stream before prefill graph capture");
        cuda::cuda_check(cudaDeviceSynchronize(), "sync device before prefill graph VRAM snapshot");
    }

    std::array<std::size_t, 2> vram_before{
        query_device_used_bytes(devices[0]),
        query_device_used_bytes(devices[1]),
    };

    auto entry = std::make_unique<Entry>();
    entry->key = key;
    entry->devices = devices;
    entry->bound = initial_bindings;
    const bool has_global_mean = (key.sage_int8_k_smooth_mode == 0);

    const auto t_cap0 = std::chrono::steady_clock::now();
    std::size_t nodes_per_rank = 0;
    for (int r = 0; r < 2; ++r) {
        const auto sr = static_cast<std::size_t>(r);
        const int dev = devices[sr];
        const cudaStream_t stream = streams[sr];
        cuda::DeviceGuard guard(dev);

        auto recorder = std::make_unique<PrefillRankGraphRecorder>(
            dev, key.attn_kind, has_global_mean);
        cuda::cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                         "cudaStreamBeginCapture(prefill)");
        StreamCaptureGuard cap_guard(dev, stream);

        capture_fn(r, stream, *recorder);

        cuda::cuda_check(cudaStreamEndCapture(stream, &entry->graphs[sr]),
                         "cudaStreamEndCapture(prefill)");
        cap_guard.dismiss();
        entry->mutable_states[sr] = std::move(recorder->state_);

        if (r == 0) {
            cuda::cuda_check(cudaGraphGetNodes(entry->graphs[0], nullptr, &nodes_per_rank),
                             "cudaGraphGetNodes");
        }
    }
    const auto t_cap1 = std::chrono::steady_clock::now();

    const auto t_inst0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 2; ++r) {
        const auto sr = static_cast<std::size_t>(r);
        cuda::DeviceGuard guard(devices[sr]);
        cuda::cuda_check(cudaGraphInstantiate(&entry->execs[sr], entry->graphs[sr], 0),
                         "cudaGraphInstantiate(prefill)");
        cuda::cuda_check(cudaGraphUpload(entry->execs[sr], streams[sr]),
                         "cudaGraphUpload(prefill)");
        cuda::cuda_check(cudaStreamSynchronize(streams[sr]),
                         "sync stream after prefill graph upload");
    }
    const auto t_inst1 = std::chrono::steady_clock::now();

    for (int r = 0; r < 2; ++r) {
        cuda::DeviceGuard guard(devices[static_cast<std::size_t>(r)]);
        cuda::cuda_check(cudaDeviceSynchronize(), "sync device after prefill graph instantiate");
    }

    std::array<std::size_t, 2> vram_after{
        query_device_used_bytes(devices[0]),
        query_device_used_bytes(devices[1]),
    };
    std::array<std::size_t, 2> vram_delta{
        (vram_after[0] > vram_before[0]) ? (vram_after[0] - vram_before[0]) : 0,
        (vram_after[1] > vram_before[1]) ? (vram_after[1] - vram_before[1]) : 0,
    };

    if (vram_delta[0] > kMaxVramBudgetBytesPerGpu || vram_delta[1] > kMaxVramBudgetBytesPerGpu) {
        std::ostringstream oss;
        oss << "Prefill CUDA Graph exceeded 256 MiB/GPU VRAM budget: gpu0="
            << (vram_delta[0] / (1024.0 * 1024.0)) << " MiB gpu1="
            << (vram_delta[1] / (1024.0 * 1024.0)) << " MiB";
        throw std::runtime_error(oss.str());
    }

    std::size_t mutable_nodes = 48 * 3 + 16;  // GDN (conv_prefill + conv_update + delta_rule) + qsa_prep
    if (key.attn_kind == PrefillGraphAttnKind::SageInt8) {
        mutable_nodes += 16 * (has_global_mean ? 4u : 2u);
    } else {
        mutable_nodes += 16;
    }

    impl_->stats.graph_captures += 1;
    impl_->stats.nodes_per_rank = nodes_per_rank;
    impl_->stats.mutable_nodes_per_rank = mutable_nodes;
    impl_->stats.capture_ms = std::chrono::duration<double, std::milli>(t_cap1 - t_cap0).count();
    impl_->stats.instantiate_ms = std::chrono::duration<double, std::milli>(t_inst1 - t_inst0).count();
    impl_->stats.vram_before_capture_bytes = vram_before;
    impl_->stats.vram_after_instantiate_bytes = vram_after;
    impl_->stats.graph_vram_delta_bytes = vram_delta;

    impl_->entries.emplace(key, std::move(entry));
}

void PrefillCudaGraphCache::update_and_launch(const PrefillGraphKey& key,
                                              const std::array<int, 2>& devices,
                                              const std::array<cudaStream_t, 2>& streams,
                                              const std::array<PrefillRankStateBinding, 2>& bindings,
                                              const PrepareInputsFn& prepare_inputs_fn) {
    if (!impl_) {
        throw std::logic_error("update_and_launch called on empty PrefillCudaGraphCache");
    }
    auto it = impl_->entries.find(key);
    if (it == impl_->entries.end()) {
        throw std::logic_error("update_and_launch: graph entry missing");
    }
    Entry& entry = *it->second;
    const bool has_global_mean = (key.sage_int8_k_smooth_mode == 0);

    const auto t_prep0 = std::chrono::steady_clock::now();
    std::array<std::size_t, 2> updated_counts{0, 0};

    for (int r = 0; r < 2; ++r) {
        const auto sr = static_cast<std::size_t>(r);
        cuda::DeviceGuard guard(devices[sr]);
        const cudaGraphExec_t exec = entry.execs[sr];
        auto& mstate = *entry.mutable_states[sr];
        auto& bound = entry.bound[sr];
        const auto& target = bindings[sr];

        const bool has_prev = (target.past_len != 0);
        const bool bound_has_prev = (bound.past_len != 0);
        const bool prev_changed = (has_prev != bound_has_prev);
        const bool past_changed = (target.past_len != bound.past_len);
        const bool rope_changed = (target.pos_cos != bound.pos_cos) ||
                                  (target.pos_sin != bound.pos_sin) ||
                                  (target.rope_max_seq_len != bound.rope_max_seq_len);
        const bool kv_cap_changed = (target.kv_cache_max_seq_len != bound.kv_cache_max_seq_len);
        const int visible = target.past_len + key.chunk_tokens;

        if (target.gdn_conv_states.size() != 48 || target.gdn_recurrent_states.size() != 48 ||
            target.k_caches.size() != 16 || target.v_caches.size() != 16) {
            throw std::invalid_argument("PrefillRankStateBinding state vector sizes do not match 64-layer Qwen3.8");
        }

        for (std::size_t g = 0; g < 48; ++g) {
            const bool conv_ptr_changed = (target.gdn_conv_states[g] != bound.gdn_conv_states[g]);
            const bool rec_ptr_changed = (target.gdn_recurrent_states[g] != bound.gdn_recurrent_states[g]);
            auto& gl = mstate.gdn_layers[g];
            if (conv_ptr_changed || prev_changed) {
                gl.conv_prefill.spec.conv_state = target.gdn_conv_states[g];
                gl.conv_prefill.spec.has_previous_state = has_prev;
                apply_node_update(exec, gl.conv_prefill, "update gdn_causal_conv1d_silu_prefill_kernel");
                ++updated_counts[sr];
            }
            if (conv_ptr_changed) {
                gl.conv_update.spec.conv_state = target.gdn_conv_states[g];
                apply_node_update(exec, gl.conv_update, "update gdn_causal_conv1d_update_state_kernel");
                ++updated_counts[sr];
            }
            if (rec_ptr_changed || prev_changed) {
                gl.delta_rule.spec.recurrent_state = target.gdn_recurrent_states[g];
                gl.delta_rule.spec.has_previous_state = has_prev;
                apply_node_update(exec, gl.delta_rule, "update gdn_delta_rule_forward_kernel");
                ++updated_counts[sr];
            }
        }

        for (std::size_t a = 0; a < 16; ++a) {
            const bool k_ptr_changed = (target.k_caches[a] != bound.k_caches[a]);
            const bool v_ptr_changed = (target.v_caches[a] != bound.v_caches[a]);
            auto& al = mstate.attn_layers[a];
            if (rope_changed || k_ptr_changed || v_ptr_changed || past_changed || kv_cap_changed) {
                al.qsa_prep.spec.pos_cos = target.pos_cos;
                al.qsa_prep.spec.pos_sin = target.pos_sin;
                al.qsa_prep.spec.k_cache = target.k_caches[a];
                al.qsa_prep.spec.v_cache = target.v_caches[a];
                al.qsa_prep.spec.past_len = target.past_len;
                al.qsa_prep.spec.rope_max_seq_len = target.rope_max_seq_len;
                al.qsa_prep.spec.kv_cache_max_seq_len = target.kv_cache_max_seq_len;
                apply_node_update(exec, al.qsa_prep, "update qsa_prep_qkv_rope_cache_kernel");
                ++updated_counts[sr];
            }
            if (key.attn_kind == PrefillGraphAttnKind::SageInt8) {
                if (has_global_mean) {
                    if (k_ptr_changed || past_changed) {
                        al.k_mean_partial.spec.k_cache = target.k_caches[a];
                        al.k_mean_partial.spec.visible = visible;
                        apply_node_update(exec, al.k_mean_partial, "update sage_int8_k_mean_partial_kernel");
                        ++updated_counts[sr];
                    }
                    if (past_changed) {
                        al.k_mean_finalize.spec.visible = visible;
                        apply_node_update(exec, al.k_mean_finalize, "update sage_int8_k_mean_finalize_kernel");
                        ++updated_counts[sr];
                    }
                }
                if (k_ptr_changed || past_changed) {
                    al.quant_k.spec.k_cache = target.k_caches[a];
                    al.quant_k.spec.visible = visible;
                    al.quant_k.base_params.gridDim.x = static_cast<unsigned int>((visible + 3) / 4);
                    apply_node_update(exec, al.quant_k, "update sage_int8_quantize_k_kernel");
                    ++updated_counts[sr];
                }
                if (v_ptr_changed || past_changed) {
                    al.sage_core.spec.v_cache = target.v_caches[a];
                    al.sage_core.spec.past_len = target.past_len;
                    apply_node_update(exec, al.sage_core, "update sage_int8_sm86_core_kernel");
                    ++updated_counts[sr];
                }
            } else if (key.attn_kind == PrefillGraphAttnKind::Fa2Bf16) {
                if (k_ptr_changed || v_ptr_changed || past_changed || kv_cap_changed) {
                    al.fa2_bf16.spec.k_cache = target.k_caches[a];
                    al.fa2_bf16.spec.v_cache = target.v_caches[a];
                    al.fa2_bf16.spec.past_len = target.past_len;
                    al.fa2_bf16.spec.max_seq_len = target.kv_cache_max_seq_len;
                    apply_node_update(exec, al.fa2_bf16, "update sage_sm86_prefill_gqa_kernel");
                    ++updated_counts[sr];
                }
            } else {
                if (k_ptr_changed || v_ptr_changed || past_changed || kv_cap_changed) {
                    al.dense_gqa.spec.k_cache = target.k_caches[a];
                    al.dense_gqa.spec.v_cache = target.v_caches[a];
                    al.dense_gqa.spec.past_len = target.past_len;
                    al.dense_gqa.spec.max_seq_len = target.kv_cache_max_seq_len;
                    apply_node_update(exec, al.dense_gqa, "update dense_causal_gqa_forward_kernel");
                    ++updated_counts[sr];
                }
            }
        }
        bound = target;

        if (prepare_inputs_fn) {
            prepare_inputs_fn(r, streams[sr]);
        }
    }
    const auto t_prep1 = std::chrono::steady_clock::now();

    const auto t_launch0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 2; ++r) {
        const auto sr = static_cast<std::size_t>(r);
        cuda::DeviceGuard guard(devices[sr]);
        cuda::cuda_check(cudaGraphLaunch(entry.execs[sr], streams[sr]),
                         "cudaGraphLaunch(prefill)");
    }
    const auto t_launch1 = std::chrono::steady_clock::now();

    const double prep_ms = std::chrono::duration<double, std::milli>(t_prep1 - t_prep0).count();
    const double launch_ms = std::chrono::duration<double, std::milli>(t_launch1 - t_launch0).count();
    impl_->stats.graph_replays += 1;
    impl_->stats.last_updated_nodes_per_rank = std::max(updated_counts[0], updated_counts[1]);
    impl_->stats.total_node_updates += static_cast<std::uint64_t>(updated_counts[0] + updated_counts[1]);
    impl_->stats.last_prep_update_ms = prep_ms;
    impl_->stats.total_prep_update_ms += prep_ms;
    impl_->stats.last_launch_ms = launch_ms;
}

void PrefillCudaGraphCache::record_fallback_chunk() noexcept {
    if (!impl_) impl_ = std::make_unique<Impl>();
    impl_->stats.fallback_chunks += 1;
}

void PrefillCudaGraphCache::reset_stats() noexcept {
    if (!impl_) return;
    const auto preserved_captures = impl_->stats.graph_captures;
    const auto preserved_nodes = impl_->stats.nodes_per_rank;
    const auto preserved_mut = impl_->stats.mutable_nodes_per_rank;
    const auto preserved_cap_ms = impl_->stats.capture_ms;
    const auto preserved_inst_ms = impl_->stats.instantiate_ms;
    const auto preserved_vram_before = impl_->stats.vram_before_capture_bytes;
    const auto preserved_vram_after = impl_->stats.vram_after_instantiate_bytes;
    const auto preserved_vram_delta = impl_->stats.graph_vram_delta_bytes;
    impl_->stats = {};
    impl_->stats.graph_captures = preserved_captures;
    impl_->stats.nodes_per_rank = preserved_nodes;
    impl_->stats.mutable_nodes_per_rank = preserved_mut;
    impl_->stats.capture_ms = preserved_cap_ms;
    impl_->stats.instantiate_ms = preserved_inst_ms;
    impl_->stats.vram_before_capture_bytes = preserved_vram_before;
    impl_->stats.vram_after_instantiate_bytes = preserved_vram_after;
    impl_->stats.graph_vram_delta_bytes = preserved_vram_delta;
}

void PrefillCudaGraphCache::clear() noexcept {
    if (impl_) {
        impl_->entries.clear();
        impl_->stats = {};
    }
}

PrefillCudaGraphStats PrefillCudaGraphCache::stats() const noexcept {
    return impl_ ? impl_->stats : PrefillCudaGraphStats{};
}

}  // namespace homeengine::runtime

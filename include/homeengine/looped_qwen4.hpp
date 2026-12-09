#pragma once

// Native recurrent-depth ("Looped Qwen4-35B-A3B") execution for HomeEngine.
//
// This module reproduces the mathematical behavior of the published
// sliderforthewin/Looped-Qwen4-35B-A3B adapter (ckpt_best_alesha_v3) without any
// vLLM/Transformers dependency:
//
//   prelude  L[0, core_start)          run once per token -> anchor (4-stream HC workspace)
//   pass 0   L[core_start, core_end)   run once from the anchor, per-pass state slot 0 -> m0
//   pass p   workspace_entry(anchor, m_{p-1}) at core entry, then L[core_start, core_end)
//            with a cross-pass mixer before each layer in mixer_layers -> m_p
//   LoopCD   optional hidden extrapolation m_T + omega * (m_T - m_ref) before the coda
//   coda     L[core_end, num_layers)   run once -> final hyper-connection readout -> logits
//
// Backbone weights are shared by reference across passes (no duplication). Each pass
// owns an isolated state slot (GDN conv/recurrent state, QSA KV cache, QSA indexer
// cache); pass 0 uses the primary per-layer states, passes >= 1 use dedicated slots so
// no two passes ever alias the same recurrent state or KV cache.
//
// T=1 (d=1 control) is bit-identical to the stock single-pass model: no adapter
// module is ever invoked. Requested pass counts above the adapter's trained
// configuration (max_trained_passes / T_max) are clamped, never silently extended.

#include "homeengine/huam/block_manager.hpp"
#include "homeengine/safetensors.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace homeengine::looped {

// Loop geometry and decoding configuration, parsed from the adapter sidecar JSON
// (ckpt_best_alesha_v3.json -> "loop_config") and cross-checked against the
// safetensors tensor shapes.
struct LoopedQwen4LoopConfig {
    int num_hidden_layers = 40;
    int core_start = 12;
    int core_end = 28;
    int num_passes = 3;            // adapter default (serving T)
    int max_passes = 8;            // pass-gate slot capacity
    int max_trained_passes = 3;    // T_max: passes beyond this are not trained
    int hc_count = 4;
    int hidden_size = 2048;
    int entry_rank = 128;
    int mixer_rank = 128;
    std::vector<int> mixer_layers = {15, 19, 23, 27};  // absolute layer ids inside the core
    std::string mixer_source = "core_exit";
    std::string s_hat_mode = "rms_match";
    bool delta_rms_match = true;
    bool per_pass_conditioning = true;
    double loop_cd_omega = 0.0;
    std::string loop_cd_ref = "first";
    bool loop_cd_rms_match = true;
    std::string loop_cd_rms_mode = "per_stream";

    [[nodiscard]] int hc_hidden() const noexcept { return hc_count * hidden_size; }
    // Highest pass-gate slot the adapter was trained for (t_max - 2), as in the
    // reference `_effective_max_slot`.
    [[nodiscard]] int max_trained_slot() const noexcept {
        return max_trained_passes >= 2 ? max_trained_passes - 2 : 0;
    }
    // Effective serving pass count: clamped to the trained configuration.
    [[nodiscard]] int effective_passes(int requested) const noexcept {
        if (requested < 1) return 1;
        if (requested > max_trained_passes) return max_trained_passes;
        return requested;
    }
    // Pass-gate slot indices for extra pass p in [1, T): pi = p-1, ri = T-1-p,
    // both clamped to the trained slot range.
    [[nodiscard]] std::pair<int, int> pass_slots(int p, int passes) const noexcept {
        const int cap = max_trained_slot();
        int pi = p - 1;
        int ri = passes - 1 - p;
        if (pi > cap) pi = cap;
        if (ri > cap) ri = cap;
        if (pi < 0) pi = 0;
        if (ri < 0) ri = 0;
        return {pi, ri};
    }
    // Core-relative offsets of the mixer layers, validated against the core range.
    [[nodiscard]] std::vector<int> mixer_core_offsets() const noexcept {
        std::vector<int> out;
        out.reserve(mixer_layers.size());
        for (int lid : mixer_layers) out.push_back(lid - core_start);
        return out;
    }
};

// Folded per-pass gate vectors for one extra pass. All values are pre-activated
// (gs/gm/gamma: tanh; dkappa applied as 1 + tanh when delta_rms_match is set),
// matching the reference HCPreFolded* staging.
struct FoldedPassGates {
    std::vector<float> gs_tanh;       // [hc_hidden] workspace entry state gate
    std::vector<float> gm_tanh;       // [hc_hidden] workspace entry mix gate
    // Per mixer slot (ordered as loop_config.mixer_layers):
    std::vector<std::vector<float>> mixer_gamma;       // [hc_hidden] tanh(g)
    std::vector<std::vector<float>> mixer_one_plus_dk; // [hc_hidden] 1 + tanh(dk)
};

namespace kernels {

// Device weight bundle (FP32), produced by LoopedQwen4Adapter::upload_weights.
struct LoopedQwen4DeviceWeights {
    int device_id = 0;
    int hc_count = 0;
    int hidden_size = 0;
    int entry_rank = 0;
    int mixer_rank = 0;
    int max_gate_slots = 0;
    int max_trained_slot = 0;
    // workspace entry
    const float* entry_a_t = nullptr;       // [2*hc_hidden, rank]  (entry_a^T)
    const float* entry_b_t = nullptr;       // [rank, hc_hidden]    (entry_b^T)
    const float* norm_a_w = nullptr;        // [hc_hidden]
    const float* norm_s_w = nullptr;        // [hc_hidden]
    const float* g_state_base = nullptr;    // [hc_hidden]
    const float* g_mix_base = nullptr;      // [hc_hidden]
    const float* g_state_pass = nullptr;    // [max_gate_slots+1, hc_hidden] (may be null)
    const float* g_state_rem = nullptr;
    const float* g_mix_pass = nullptr;
    const float* g_mix_rem = nullptr;
    // mixers, ordered as loop_config.mixer_layers
    std::vector<const float*> mixer_a_t;    // [hc_hidden, rank]
    std::vector<const float*> mixer_b_t;    // [rank, hc_hidden]
    std::vector<const float*> mixer_norm_w; // [hc_hidden]
    std::vector<const float*> mixer_gamma_base;
    std::vector<const float*> mixer_dkappa_base;
    std::vector<const float*> mixer_gamma_pass;  // [slots, hc_hidden]
    std::vector<const float*> mixer_gamma_rem;
    std::vector<const float*> mixer_dkappa_pass;
    std::vector<const float*> mixer_dkappa_rem;
    std::size_t total_bytes = 0;
    // Owns the underlying device allocation (frees it on destruction).
    std::shared_ptr<void> allocation_owner;
};

}  // namespace kernels

// Native loader + FP32 CPU reference for the published loop adapter.
//
// Tensor layout (alesha-v3 schema, fp32 gates / raw low-rank matrices):
//   workspace_entry.entry_a [rank, 2*hc_hidden], entry_b [hc_hidden, rank]
//   workspace_entry.norm_a.weight / norm_s.weight [hc_hidden] (one-centered)
//   workspace_entry.g_{state,mix}_base [hc_hidden], g_{state,mix}_{pass,rem} [max_passes-1, hc_hidden]
//   core_steps.<i>.mixer.{mix_a [rank, hc_hidden], mix_b [hc_hidden, rank],
//       norm.weight [hc_hidden], gamma, delta_kappa [hc_hidden],
//       gamma_{pass,rem}, dkappa_{pass,rem} [max_passes-1, hc_hidden]}
// Zero LoRA pairs (lora_b == 0) are recognized and ignored, exactly like the
// reference --strip-zero-loras export.
class LoopedQwen4Adapter {
public:
    struct TensorView {
        std::string name;
        safetensors::DType dtype{};
        std::vector<std::uint64_t> shape;
        const std::byte* data = nullptr;  // mapped payload, host
    };

    // Loads and validates the adapter. `json_path` is the sidecar (ckpt_*.json);
    // when empty, geometry defaults to the 40-layer Qwen4-35B-A3B loop and the
    // tensor shapes alone drive validation.
    [[nodiscard]] static LoopedQwen4Adapter load(const std::filesystem::path& safetensors_path,
                                                 const std::filesystem::path& json_path = {});

    // Builds an adapter from an in-memory tensor map (used by tests and by the
    // CLI self-check). Keys follow the alesha-v3 schema; values are raw bytes.
    [[nodiscard]] static LoopedQwen4Adapter from_tensors(
        const LoopedQwen4LoopConfig& config,
        const std::vector<TensorView>& tensors);

    [[nodiscard]] const LoopedQwen4LoopConfig& loop_config() const noexcept { return config_; }
    [[nodiscard]] int num_tensors() const noexcept { return static_cast<int>(tensors_.size()); }
    [[nodiscard]] std::uint64_t parameter_count() const noexcept { return parameter_count_; }
    [[nodiscard]] bool zero_lora_only() const noexcept { return zero_lora_only_; }
    [[nodiscard]] const std::vector<TensorView>& tensors() const noexcept { return tensors_; }

    // Folded gates for extra pass p (1-based) under a serving pass count T.
    [[nodiscard]] FoldedPassGates fold_pass_gates(int p, int passes) const;

    // ---- FP32 CPU reference math (row-major [rows, hc_hidden] activations) ----
    // Grouped RMSNorm with one-centered weight: y = x * rsqrt(mean_group(x^2)+eps) * w.
    static void grouped_rms_norm_f32(const float* x,
                                     const float* weight,
                                     float* y,
                                     int rows,
                                     int hc_count,
                                     int hidden_size,
                                     float eps);
    // Per-(row, stream) RMS broadcast to the full width.
    static void rms_per_stream_f32(const float* x, float* out, int rows, int hc_count, int hidden_size, float eps);
    // Scale each stream of src to the per-(row, stream) RMS of ref.
    static void rms_match_per_stream_f32(const float* src,
                                         const float* ref,
                                         float* out,
                                         int rows,
                                         int hc_count,
                                         int hidden_size,
                                         float eps);

    // out = af + tanh(gs) * (s_hat - af) + tanh(gm) * rms_match(delta, af),
    // with s_hat = norm_s(s_prev) * rms_per_stream(af), delta = [norm_s(s_prev), norm_a(af)] @ entry_a^T @ entry_b^T.
    void workspace_entry_f32(const float* anchor,
                             const float* s_prev,
                             int rows,
                             int p,
                             int passes,
                             float* out) const;
    // out = x + tanh(dk) * x + tanh(g) * rms_match(delta, x),
    // with delta = norm(m_prev) @ mix_a^T @ mix_b^T. mixer_slot indexes loop_config().mixer_layers.
    void cross_pass_mixer_f32(int mixer_slot,
                              const float* x,
                              const float* m_prev,
                              int rows,
                              int p,
                              int passes,
                              float* out) const;
    // LoopCD-Hidden: out = rms_match(mf + omega*(mf - rf), mf) per stream (or global),
    // with ref = first pass output when loop_cd_ref == "first".
    void loop_cd_hidden_f32(const float* final,
                            const float* ref,
                            int rows,
                            double omega,
                            float* out) const;

    // Device-side weights (FP32) for the CUDA kernels, uploaded once.
    using DeviceWeights = kernels::LoopedQwen4DeviceWeights;
    [[nodiscard]] std::unique_ptr<DeviceWeights> upload_weights(int device_id) const;

private:
    LoopedQwen4Adapter() = default;
    void validate_shapes() const;
    // Materialized FP32 copy of a tensor, with optional exact shape check.
    const std::vector<float>& f32(std::string_view name,
                                  std::initializer_list<std::uint64_t> expect_shape = {}) const;

    LoopedQwen4LoopConfig config_;
    std::vector<TensorView> tensors_;  // views into owned_blobs_
    std::vector<std::vector<std::byte>> owned_blobs_;
    mutable std::map<std::string, std::vector<float>, std::less<>> f32_cache_;
    std::uint64_t parameter_count_ = 0;
    bool zero_lora_only_ = true;
};

// One logical sequence's per-pass core-state ownership, registered with HUAM.
// Each pass p in [0, T) owns a distinct logical block (no aliasing between passes);
// the block's compatibility domain carries the pass index so a stale handle from a
// different pass is rejected by domain mismatch.
class LoopedPassStateRegistry {
public:
    struct Config {
        std::size_t bytes_per_pass_state = 0;  // GDN conv+recurrent, QSA KV, indexer bytes
        int max_passes = 8;
        std::size_t max_sequences = 1024;
        huam::HuamBlockManagerConfig manager_config{};
    };

    explicit LoopedPassStateRegistry(Config config);

    // Allocates the per-pass logical blocks for one sequence with `passes` passes.
    // Returns false when capacity is exhausted.
    [[nodiscard]] bool create_sequence(std::uint64_t sequence_id, int passes);
    [[nodiscard]] bool release_sequence(std::uint64_t sequence_id);
    [[nodiscard]] huam::BlockHandle pass_handle(std::uint64_t sequence_id, int pass) const;
    [[nodiscard]] std::size_t accounted_bytes(std::uint64_t sequence_id) const noexcept;
    [[nodiscard]] int sequence_count() const noexcept;
    [[nodiscard]] const huam::HuamBlockManager& manager() const noexcept { return manager_; }

    static constexpr std::uint64_t kLoopedNamespace = 0x484f4d45ull;  // 'HOME'
    static constexpr std::uint64_t kPassStateFormatTag = 0x4c4f4f50u;  // 'LOOP'

private:
    struct SequenceEntry {
        std::vector<huam::BlockHandle> passes;
        std::size_t bytes = 0;
    };
    Config config_;
    huam::HuamBlockManager manager_;
    std::shared_ptr<huam::IResourcePool> pool_;
    std::vector<SequenceEntry> sequences_;  // indexed by sequence_id (dense for the session scale)
};

// Schedule of one looped forward, computed from the adapter config. Pure logic,
// unit-testable without any device or checkpoint.
struct LoopedQwen4Schedule {
    int passes = 1;                       // effective T after clamping
    bool clamped = false;                 // requested > max_trained_passes
    std::vector<int> entry_passes;        // extra passes that run the workspace entry (p >= 1)
    // Per extra pass: mixer invocations as (core_offset, p_idx, rem_idx).
    struct MixerCall {
        int core_offset = 0;
        int p_idx = 0;
        int rem_idx = 0;
    };
    std::vector<std::vector<MixerCall>> mixer_calls_per_pass;
    bool apply_loop_cd = false;
    double loop_cd_omega = 0.0;

    [[nodiscard]] static LoopedQwen4Schedule plan(const LoopedQwen4LoopConfig& config, int requested_passes);
};

// CUDA device kernels for the adapter ops. Activations are BF16 in/out (the HC
// workspace dtype); all internal math is FP32, matching the reference folded path.
namespace kernels {

// Persistent per-device scratch + cuBLAS handle for the adapter kernels. Grows on
// demand; reused across calls so per-call overhead is a few kernel launches only.
class KernelWorkspace {
public:
    explicit KernelWorkspace(int device_id);
    ~KernelWorkspace();
    KernelWorkspace(const KernelWorkspace&) = delete;
    KernelWorkspace& operator=(const KernelWorkspace&) = delete;

    // Ensures scratch for `rows` tokens of width `total` with low-rank GEMMs of rank `rank`.
    void ensure(int rows, int total, int rank);

    struct Impl;
    Impl* impl() noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// out_bf16 = workspace_entry(anchor_bf16, s_prev_bf16) for extra pass p of `passes`.
void workspace_entry_bf16(const LoopedQwen4DeviceWeights& w,
                          KernelWorkspace& ws,
                          const void* anchor_bf16,
                          const void* s_prev_bf16,
                          void* out_bf16,
                          int rows,
                          int p,
                          int passes,
                          float eps,
                          cudaStream_t stream);

// out_bf16 = cross_pass_mixer(x_bf16, m_prev_bf16) before core layer (core_start + mixer_slot).
void cross_pass_mixer_bf16(const LoopedQwen4DeviceWeights& w,
                           KernelWorkspace& ws,
                           int mixer_slot,
                           const void* x_bf16,
                           const void* m_prev_bf16,
                           void* out_bf16,
                           int rows,
                           int p,
                           int passes,
                           float eps,
                           cudaStream_t stream);

// out_bf16 = LoopCD-Hidden(final_bf16, ref_bf16, omega) with per-stream RMS match.
void loop_cd_hidden_bf16(KernelWorkspace& ws,
                         const void* final_bf16,
                         const void* ref_bf16,
                         void* out_bf16,
                         int rows,
                         int hc_count,
                         int hidden_size,
                         double omega,
                         bool rms_match,
                         bool per_stream,
                         float eps,
                         cudaStream_t stream);

}  // namespace kernels

}  // namespace homeengine::looped

#pragma once

#include "homeengine/tensor.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>

namespace homeengine::cuda {

constexpr std::uint32_t kExl3Mul1Constant = 0x83DCD12Du;

// Device-side POD descriptor for one EXL3-compressed projection [K -> N]
// using the mul1 codebook (cb = 2) and 16x16 trellis tiles.
struct Exl3GpuPtrs {
    const std::uint16_t* trellis = nullptr;
    const void* suh_f16 = nullptr;
    const void* svh_f16 = nullptr;
    int k = 0;
    int n = 0;
    int k2 = 0;  // 2 * bits + (half_k ? 1 : 0), e.g. 7 for 3.5 bpw, 8 for 4 bpw, 12 for 6 bpw
    int full_k = 0;
    int full_n = 0;
    int k_tile_offset = 0;
    int n_tile_offset = 0;
    const float* w_scales_f32 = nullptr;  // Optional per-output-column scales [n] for OTF W6A8
};

// EXL3 projection (mul1/trellis/suh/svh) with its W8A8 INT8 prepared form.
struct LoadedExl3Projection {
    cuda::DeviceTensor suh;
    cuda::DeviceTensor svh;
    cuda::DeviceTensor w8a8_prepared_i8;
    cuda::DeviceTensor w8a8_scale_f32;
    cuda::Exl3GpuPtrs ptrs;
};

enum class Exl3ShardAxis { InputK, OutputN };

// Returns a non-owning rank-local view over a full EXL3 projection.
// InputK requires a rank-local input vector and returns full output width;
// OutputN keeps the full input vector and returns one contiguous output shard.
[[nodiscard]] Exl3GpuPtrs exl3_projection_shard(const Exl3GpuPtrs& full,
                                                Exl3ShardAxis axis,
                                                int rank,
                                                int tp_size = 2);

// Returns a contiguous output-column view, useful when a projection packs
// several independently sharded head groups into one output tensor.
[[nodiscard]] Exl3GpuPtrs exl3_projection_output_range(const Exl3GpuPtrs& full,
                                                       int column_offset,
                                                       int column_count);

struct Exl3GpuExpertPtrs {
    Exl3GpuPtrs gate;
    Exl3GpuPtrs up;
    Exl3GpuPtrs down;
};

// EXL3 trellis weights decoded once to signed INT8 for an IMMA projection.
// `weights_nk_i8` is raw row-major [N,K]; each output column has one FP32 scale.
struct Exl3W8A8GpuPtrs {
    const std::int8_t* weights_nk_i8 = nullptr;
    const float* weight_scales_n_f32 = nullptr;
    const void* suh_f16 = nullptr;
    const void* svh_f16 = nullptr;
    int k = 0;
    int n = 0;
};

struct Exl3W8A8GpuExpertPtrs {
    Exl3W8A8GpuPtrs gate;
    Exl3W8A8GpuPtrs up;
    Exl3W8A8GpuPtrs down;
};

struct Exl3MoeTile {
    int exp_id;
    int sorted_start;
    int len;
};

// Bounded preallocated scratch views for dense EXL3 linear projection.
struct Exl3LinearScratch {
    void* a_had_f16 = nullptr;      // >= M * K * sizeof(uint16_t)
    float* split_c_f32 = nullptr;   // >= max_split_k * M * N * sizeof(float)
    int max_split_k = 1;
};

// Bounded preallocated scratch views for dense on-the-fly W6A8 EXL3 projection.
struct Exl3W6A8LinearScratch {
    std::int8_t* a_had_i8 = nullptr;     // >= M * K * sizeof(int8_t)
    float* act_scales_f32 = nullptr;     // >= M * sizeof(float)
    std::int32_t* split_c_i32 = nullptr; // >= max_split_k * M * N * sizeof(int32_t)
    int max_split_k = 16;
};

// Bounded preallocated scratch views for grouped GPU EXL3 MoE execution.
struct Exl3MoeScratch {
    int* exp_counts = nullptr;          // [num_experts]
    int* exp_offsets = nullptr;         // [num_experts]
    int* sorted_pairs = nullptr;        // [max_pairs]
    Exl3MoeTile* tiles = nullptr;       // [max_pairs]
    int* num_tiles = nullptr;           // [1]
    void* a_had_f16 = nullptr;          // [2 * max_pairs * hidden_dim] FP16 (reused for down [max_pairs * inter_dim])
    void* gate_bf16 = nullptr;          // [max_pairs * inter_dim] BF16
    void* up_bf16 = nullptr;            // [max_pairs * inter_dim] BF16
    void* mid_bf16 = nullptr;           // [max_pairs * inter_dim] BF16
    void* pair_out_bf16 = nullptr;      // [max_pairs * hidden_dim] BF16
};

// Scratch for grouped W8A8 EXL3 routed experts. All buffers cover max_pairs;
// transformed/INT8 activation rows are reused between gate, up, and down.
struct Exl3W8A8MoeScratch {
    int* exp_counts = nullptr;
    int* exp_offsets = nullptr;
    int* sorted_pairs = nullptr;
    Exl3MoeTile* tiles = nullptr;
    int* num_tiles = nullptr;
    void* transformed_bf16 = nullptr;  // [max_pairs, max(hidden_dim, inter_dim)]
    std::int8_t* activation_i8 = nullptr;
    float* activation_scales = nullptr; // [max_pairs]
    void* gate_bf16 = nullptr;
    void* up_bf16 = nullptr;
    void* mid_bf16 = nullptr;
    void* pair_out_bf16 = nullptr;
};

// Decode half-bit rate k2 = 2 * bits + half_k from trellis.shape[2] (16*bits or 16*bits+8).
[[nodiscard]] int exl3_k2_from_tile_width(int tile_u16);

// Recommended split-K factor for dense EXL3 linear at (m, k, n) given max_split_k.
// Small decode batches target two waves on the 82-SM RTX 3090; larger M retains
// the existing bounded split policy.
[[nodiscard]] int exl3_recommend_split_k(int m, int k, int n, int max_split_k = 16) noexcept;

// Compute worst-case split_c_f32 element count across m in [1..max_m] for projections (k, n).
[[nodiscard]] std::size_t exl3_max_split_c_elements(
    int max_m,
    std::initializer_list<std::pair<int, int>> proj_kn_shapes,
    int max_split_k = 16) noexcept;

// Execute compressed GPU-resident EXL3 linear projection:
//   output_bf16[M, N] = input_bf16[M, K] @ reconstruct(proj)
// Reconstructs tiles on demand in registers/shared memory; never expands weights persistently.
void exl3_linear_bf16(const void* input_bf16,
                      const Exl3GpuPtrs& proj,
                      const Exl3LinearScratch& scratch,
                      void* output_bf16,
                      int m,
                      cudaStream_t stream);

// FP32-output counterpart for projections consumed by FP32 post-processing.
// Runs the same EXL3 GEMM and split-K selection, but keeps H128 + svh output in FP32.
void exl3_linear_f32(const void* input_bf16,
                     const Exl3GpuPtrs& proj,
                     const Exl3LinearScratch& scratch,
                     float* output_f32,
                     int m,
                     cudaStream_t stream);

// Explicit EXL3 transforms for experimental signed-W8A8 execution. The input
// helper applies suh and normalized H128; the output helper applies H128 and svh.
void exl3_w8a8_input_transform_bf16(const void* input_bf16,
                                    const void* suh_f16,
                                    void* transformed_bf16,
                                    int m,
                                    int k,
                                    cudaStream_t stream);
// Fused variant: applies suh + normalized H128 and writes signed INT8 rows
// with FP32 per-row scales directly (no BF16 intermediate).
void exl3_w8a8_input_transform_quant_i8_bf16(const void* input_bf16,
                                              const void* suh_f16,
                                              std::int8_t* out_i8,
                                              float* row_scales,
                                              int m,
                                              int k,
                                              cudaStream_t stream);
// M=1 paired transform for gate/up: reads the BF16 input once per transform
// pass while preserving independent suh, quantization maxima, INT8 rows, and scales.
void exl3_w8a8_input_transform_quant_i8_pair_m1_bf16(const void* input_bf16,
                                                      const void* suh_a_f16,
                                                      const void* suh_b_f16,
                                                      std::int8_t* out_a_i8,
                                                      float* scale_a_f32,
                                                      std::int8_t* out_b_i8,
                                                      float* scale_b_f32,
                                                      int k,
                                                      cudaStream_t stream);
// Fused small-M (m == 1) INT8 DP4A split-K GEMV with deterministic split reduction
// and fused in-register H128 + svh output epilogue. Requires N and K multiples of 128.
void exl3_w8a8_skinny_linear_m1_bf16(const void* input_bf16,
                                     const void* suh_f16,
                                     const void* svh_f16,
                                     const std::int8_t* weights_nk_i8,
                                     const float* w_scales_f32,
                                     std::int8_t* scratch_act_i8,
                                     float* scratch_act_scale_f32,
                                     void* output_bf16,
                                     int n,
                                     int k,
                                     cudaStream_t stream);
// Row variant of the same GEMV for a small batch (2 <= rows <= 8): each weight element is
// multiplied against every row before being discarded, so the launch pays one weight pass
// instead of rows passes, and no padding row is computed. Requires N and K multiples of 128
// and the same INT8 activation layout the M=1 entry point writes.
void exl3_w8a8_skinny_linear_rows_bf16(const void* input_bf16,
                                       const void* suh_f16,
                                       const void* svh_f16,
                                       const std::int8_t* weights_nk_i8,
                                       const float* w_scales_f32,
                                       std::int8_t* scratch_act_i8,
                                       float* scratch_act_scale_f32,
                                       void* output_bf16,
                                       int rows,
                                       int n,
                                       int k,
                                       cudaStream_t stream);
// Gate/up variant using independently transformed INT8 rows from the paired
// input transform above; both projections retain the existing skinny GEMV path.
void exl3_w8a8_skinny_gate_up_m1_bf16(const void* input_bf16,
                                      const void* gate_suh_f16,
                                      const void* gate_svh_f16,
                                      const std::int8_t* gate_weights_nk_i8,
                                      const float* gate_w_scales_f32,
                                      const void* up_suh_f16,
                                      const void* up_svh_f16,
                                      const std::int8_t* up_weights_nk_i8,
                                      const float* up_w_scales_f32,
                                      std::int8_t* scratch_gate_i8,
                                      float* scratch_gate_scale_f32,
                                      std::int8_t* scratch_up_i8,
                                      float* scratch_up_scale_f32,
                                      void* gate_output_bf16,
                                      void* up_output_bf16,
                                      int n,
                                      int k,
                                      cudaStream_t stream);
void exl3_w8a8_output_transform_bf16(const void* transformed_bf16,
                                     const void* svh_f16,
                                     void* output_bf16,
                                     int m,
                                     int n,
                                     cudaStream_t stream);
// Fused INT8 epilogue: scales INT32 accumulators by act_scales * weight_scales,
// applies normalized H128 + svh, and writes BF16 outputs directly (no BF16 intermediate).
void exl3_w8a8_dequant_output_transform_bf16(const std::int32_t* accum_i32,
                                             const float* act_scales_f32,
                                             const float* weight_scales_f32,
                                             const void* svh_f16,
                                             void* output_bf16,
                                             int m,
                                             int n,
                                             cudaStream_t stream);

// FP32 variant for dense W8A8 projections. With split_k == 1, accum_i32 is
// [m, n]; otherwise it contains [split_k, m, n] INT32 partial accumulators.
// The output stores the final normalized H128 + svh result without BF16 rounding.
void exl3_w8a8_dequant_output_transform_f32(const std::int32_t* accum_i32,
                                           const float* act_scales_f32,
                                           const float* weight_scales_f32,
                                           const void* svh_f16,
                                           float* output_f32,
                                           int m,
                                           int n,
                                           int split_k,
                                           cudaStream_t stream);

// Precompute per-output-column symmetric INT8 weight scales [proj.n] directly on
// the GPU from compressed EXL3 trellis weights (no INT8 weight matrix stored).
void exl3_compute_w_scales_f32(const Exl3GpuPtrs& proj,
                               float* w_scales_f32,
                               cudaStream_t stream);

// Worst-case split_c_i32 element count across m in [1..max_m] for OTF W6A8 projections.
[[nodiscard]] std::size_t exl3_w6a8_max_split_i32_elements(
    int max_m,
    std::initializer_list<std::pair<int, int>> proj_kn_shapes,
    int max_split_k = 16) noexcept;

// Execute compressed GPU-resident W6A8 EXL3 linear projection using on-the-fly
// trellis decode -> register INT8 -> SM86 IMMA m16n8k32 -> rescaling + H128*svh -> BF16.
// Requires proj.w_scales_f32 != nullptr. Weights remain EXL3-compressed in VRAM.
void exl3_w6a8_linear_bf16(const void* input_bf16,
                           const Exl3GpuPtrs& proj,
                           const Exl3W6A8LinearScratch& scratch,
                           void* output_bf16,
                           int m,
                           cudaStream_t stream);

// Same fused OTF W6A8 IMMA GEMM + epilogue taking pre-transformed/quantized
// activations a_had_i8 [M, K] and act_scales_f32 [M].
void exl3_w6a8_gemm_only_bf16(const std::int8_t* a_had_i8,
                              const float* act_scales_f32,
                              const Exl3GpuPtrs& proj,
                              std::int32_t* split_c_i32,
                              int max_split_k,
                              void* output_bf16,
                              int m,
                              cudaStream_t stream);

// Fused SM86 IMMA + H128 epilogue using previously decompressed [N,K] INT8 weights.
// The temporary weights must use the same per-column quantization scales as proj.
void exl3_w6a8_temp_i8_fused_gemm_bf16(const std::int8_t* a_had_i8,
                                       const float* act_scales_f32,
                                       const std::int8_t* temp_w_nk_i8,
                                       const Exl3GpuPtrs& proj,
                                       void* output_bf16,
                                       int m,
                                       cudaStream_t stream,
                                       bool stage_b_in_shared_memory = false,
                                       int m_tiles_override = 0);

// Diagnostic entry point: runs OTF EXL3 decode -> register INT8 -> IMMA and
// writes raw INT32 accumulators [M, N] (before scaling or H128*svh) for
// exact INT32 parity verification against materialized W8A8.
void exl3_w6a8_gemm_int32_debug(const std::int8_t* a_had_i8,
                                const Exl3GpuPtrs& proj,
                                std::int32_t* out_i32,
                                int m,
                                bool exact_div,
                                cudaStream_t stream);

// Opt-in prefill-only EXL3 -> temporary INT8 [N, K] -> cuBLASLt INT8 GEMM -> H128*svh BF16
// runner. Uses a single reusable temp_w_nk_i8 buffer and accum_i32 buffer per GPU and
// selects zero-workspace cuBLASLt IMMA algorithms (0 B workspace).
class Exl3W6A8TempI8Context {
public:
    explicit Exl3W6A8TempI8Context(int device_id);
    ~Exl3W6A8TempI8Context();

    Exl3W6A8TempI8Context(const Exl3W6A8TempI8Context&) = delete;
    Exl3W6A8TempI8Context& operator=(const Exl3W6A8TempI8Context&) = delete;
    Exl3W6A8TempI8Context(Exl3W6A8TempI8Context&&) noexcept;
    Exl3W6A8TempI8Context& operator=(Exl3W6A8TempI8Context&&) noexcept;

    [[nodiscard]] static bool is_supported(const Exl3GpuPtrs& proj,
                                           int m,
                                           std::size_t temp_w_nk_i8_bytes,
                                           std::size_t accum_i32_bytes) noexcept;

    void prewarm_plan(int m, int n, int k);

    void decompress_only(const Exl3GpuPtrs& proj,
                         std::int8_t* temp_w_nk_i8,
                         bool exact_div,
                         cudaStream_t stream);

    void cublaslt_matmul_only(const std::int8_t* a_had_i8,
                              const std::int8_t* temp_w_nk_i8,
                              std::int32_t* accum_i32,
                              int m,
                              int n,
                              int k,
                              cudaStream_t stream);

    void epilogue_only(const std::int32_t* accum_i32,
                       const float* act_scales_f32,
                       const Exl3GpuPtrs& proj,
                       void* output_bf16,
                       int m,
                       cudaStream_t stream);

    void gemm_only_bf16(const std::int8_t* a_had_i8,
                        const float* act_scales_f32,
                        const Exl3GpuPtrs& proj,
                        std::int8_t* temp_w_nk_i8,
                        std::int32_t* accum_i32,
                        void* output_bf16,
                        int m,
                        cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Experimental SM86 warp-specialized (4 Producer + 8 Consumer warps, 384 threads)
// W6A8 OTF EXL3 linear / GEMM / INT32-debug entry points.
void exl3_w6a8_ws_linear_bf16(const void* input_bf16,
                              const Exl3GpuPtrs& proj,
                              const Exl3W6A8LinearScratch& scratch,
                              void* output_bf16,
                              int m,
                              cudaStream_t stream);

void exl3_w6a8_ws_gemm_only_bf16(const std::int8_t* a_had_i8,
                                 const float* act_scales_f32,
                                 const Exl3GpuPtrs& proj,
                                 std::int32_t* split_c_i32,
                                 int max_split_k,
                                 void* output_bf16,
                                 int m,
                                 cudaStream_t stream);

void exl3_w6a8_ws_gemm_int32_debug(const std::int8_t* a_had_i8,
                                   const Exl3GpuPtrs& proj,
                                   std::int32_t* out_i32,
                                   int m,
                                   bool exact_div,
                                   cudaStream_t stream);

// Execute GPU-resident EXL3 routed MoE forward pass for active GPU experts (topk_ids >= 0).
// If uniform_gate_k2 / uniform_up_k2 / uniform_down_k2 are > 0, uses specialized fixed-rate
// kernels; pass 0 for mixed-rate fallback across experts.
void exl3_moe_forward(const void* input_bf16,
                      const Exl3GpuExpertPtrs* d_experts,
                      const std::int32_t* d_topk_ids,
                      const float* d_topk_weights_f32,
                      const Exl3MoeScratch& scratch,
                      void* output_bf16,
                      int num_tokens,
                      int topk,
                      int num_experts,
                      int hidden_dim,
                      int inter_dim,
                      int uniform_gate_k2,
                      int uniform_up_k2,
                      int uniform_down_k2,
                      cudaStream_t stream);

void exl3_w8a8_moe_forward(const void* input_bf16,
                           const Exl3W8A8GpuExpertPtrs* d_experts,
                           const std::int32_t* d_topk_ids,
                           const float* d_topk_weights_f32,
                           const Exl3W8A8MoeScratch& scratch,
                           void* output_bf16,
                           int num_tokens,
                           int topk,
                           int num_experts,
                           int hidden_dim,
                           int inter_dim,
                           cudaStream_t stream);

}  // namespace homeengine::cuda

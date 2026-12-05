// CUDA kernels for the native Looped Qwen4-35B-A3B recurrent-depth adapter.
//
// All adapter math runs in FP32 internally (matching the reference folded path);
// activations are BF16 in/out because the HC workspace is BF16. The low-rank GEMMs
// use cuBLAS SGEMM on FP32 weights, keeping the adapter numerically faithful while
// staying negligible next to the backbone (folded adapter is 22.8 MB).

#include "homeengine/looped_qwen4.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace homeengine::looped {

namespace {

void cuda_check(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("looped_qwen4 CUDA error at ") + op + ": " +
                                 cudaGetErrorString(status));
}

void cublas_check(cublasStatus_t status, const char* op) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("looped_qwen4 cuBLAS error at ") + op);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16(v); }

constexpr int kThreads = 256;

// One block per (row, group): y = x * rsqrt(mean(x^2)+eps) * w, group = hidden_size.
__global__ void grouped_rms_norm_f32_kernel(const float* __restrict__ x,
                                            const float* __restrict__ w,
                                            float* __restrict__ y,
                                            int hc_count,
                                            int hidden_size,
                                            float eps) {
    const int row = blockIdx.x / hc_count;
    const int group = blockIdx.x % hc_count;
    const std::size_t base = static_cast<std::size_t>(row) * hc_count * hidden_size +
                             static_cast<std::size_t>(group) * hidden_size;
    const float* xg = x + base;
    float* yg = y + base;
    __shared__ float red[kThreads];
    float local = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float v = xg[i];
        local += v * v;
    }
    red[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(red[0] / static_cast<float>(hidden_size) + eps);
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x)
        yg[i] = xg[i] * inv_rms * w[static_cast<std::size_t>(group) * hidden_size + i];
}

// Per-(row, stream) RMS of x broadcast to full width (used for s_hat = ns * rms(af)).
__global__ void rms_per_stream_kernel(const float* __restrict__ x,
                                      float* __restrict__ out,
                                      int hc_count,
                                      int hidden_size,
                                      float eps) {
    const int row = blockIdx.x / hc_count;
    const int group = blockIdx.x % hc_count;
    const std::size_t base = static_cast<std::size_t>(row) * hc_count * hidden_size +
                             static_cast<std::size_t>(group) * hidden_size;
    __shared__ float red[kThreads];
    float local = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float v = x[base + i];
        local += v * v;
    }
    red[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float rms = sqrtf(red[0] / static_cast<float>(hidden_size) + eps);
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) out[base + i] = rms;
}

// One block per (row, group): out = src * (rms(ref)/rms(src)).
__global__ void rms_match_per_stream_kernel(const float* __restrict__ src,
                                            const float* __restrict__ ref,
                                            float* __restrict__ out,
                                            int hc_count,
                                            int hidden_size,
                                            float eps) {
    const int row = blockIdx.x / hc_count;
    const int group = blockIdx.x % hc_count;
    const std::size_t base = static_cast<std::size_t>(row) * hc_count * hidden_size +
                             static_cast<std::size_t>(group) * hidden_size;
    __shared__ float red[2 * kThreads];
    float ls = 0.0f, lr = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float s = src[base + i];
        const float r = ref[base + i];
        ls += s * s;
        lr += r * r;
    }
    red[threadIdx.x] = ls;
    red[kThreads + threadIdx.x] = lr;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
            red[kThreads + threadIdx.x] += red[kThreads + threadIdx.x + s];
        }
        __syncthreads();
    }
    const float scale = sqrtf(red[kThreads] / static_cast<float>(hidden_size) + eps) /
                        sqrtf(red[0] / static_cast<float>(hidden_size) + eps);
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) out[base + i] = src[base + i] * scale;
}

// cat[row, i] = (i < total) ? a[row, i] : b[row, i - total]
__global__ void cat_concat_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ cat,
                                  int rows,
                                  int total) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t n2 = static_cast<std::size_t>(rows) * 2 * total;
    if (i >= n2) return;
    const int col = static_cast<int>(i % (2 * static_cast<std::size_t>(total)));
    const std::size_t row = i / (2 * static_cast<std::size_t>(total));
    cat[i] = col < total ? a[row * total + col] : b[row * total + (col - total)];
}

// out = af + gs * (ns * rms_af - af) + gm * delta_matched  (flat, gates indexed by i % total)
__global__ void workspace_entry_combine_kernel(const float* __restrict__ af,
                                               const float* __restrict__ ns,
                                               const float* __restrict__ rms_af,
                                               const float* __restrict__ delta_m,
                                               const float* __restrict__ gs,
                                               const float* __restrict__ gm,
                                               float* __restrict__ out,
                                               std::size_t n,
                                               int total) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = static_cast<int>(i % static_cast<std::size_t>(total));
    const float s_hat = ns[i] * rms_af[i];
    out[i] = af[i] + gs[g] * (s_hat - af[i]) + gm[g] * delta_m[i];
}

// out = one_plus_dk * x + gamma * delta_matched (flat, gates indexed by i % total)
__global__ void mixer_combine_kernel(const float* __restrict__ x,
                                     const float* __restrict__ delta_m,
                                     const float* __restrict__ one_plus_dk,
                                     const float* __restrict__ gamma,
                                     float* __restrict__ out,
                                     std::size_t n,
                                     int total) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = static_cast<int>(i % static_cast<std::size_t>(total));
    out[i] = one_plus_dk[g] * x[i] + gamma[g] * delta_m[i];
}

// Fold one gate vector on device: out = act(base + pass[pi] + rem[ri]).
__global__ void fold_gate_kernel(const float* __restrict__ base,
                                 const float* __restrict__ pass,
                                 const float* __restrict__ rem,
                                 float* __restrict__ out,
                                 int pi,
                                 int ri,
                                 int total,
                                 bool apply_tanh,
                                 bool add_one) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = base[i] + pass[static_cast<std::size_t>(pi) * total + i] +
              rem[static_cast<std::size_t>(ri) * total + i];
    if (apply_tanh) v = tanhf(v);
    out[i] = add_one ? v + 1.0f : v;
}

// LoopCD-Hidden, per-stream RMS match: one block per (row, group).
__global__ void loop_cd_per_stream_kernel(const float* __restrict__ mf,
                                          const float* __restrict__ rf,
                                          __nv_bfloat16* __restrict__ out_bf16,
                                          int hc_count,
                                          int hidden_size,
                                          float omega,
                                          bool rms_match,
                                          float eps) {
    const int row = blockIdx.x / hc_count;
    const int group = blockIdx.x % hc_count;
    const std::size_t base = static_cast<std::size_t>(row) * hc_count * hidden_size +
                             static_cast<std::size_t>(group) * hidden_size;
    __shared__ float red[2 * kThreads];
    float lm = 0.0f, lf = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float m = mf[base + i];
        const float r = rf[base + i];
        const float e = m + omega * (m - r);
        lf += m * m;
        if (rms_match) lm += e * e;
    }
    red[threadIdx.x] = lm;
    red[kThreads + threadIdx.x] = lf;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
            red[kThreads + threadIdx.x] += red[kThreads + threadIdx.x + s];
        }
        __syncthreads();
    }
    const float scale =
        (!rms_match)
            ? 1.0f
            : (sqrtf(red[kThreads] / static_cast<float>(hidden_size) + eps) /
               sqrtf(red[0] / static_cast<float>(hidden_size) + eps));
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float m = mf[base + i];
        const float r = rf[base + i];
        out_bf16[base + i] = f32_to_bf16((m + omega * (m - r)) * scale);
    }
}

// LoopCD-Hidden, global per-row RMS match: one block per row.
__global__ void loop_cd_global_kernel(const float* __restrict__ mf,
                                      const float* __restrict__ rf,
                                      __nv_bfloat16* __restrict__ out_bf16,
                                      int total,
                                      float omega,
                                      float eps) {
    const int row = blockIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * total;
    __shared__ float red[2 * kThreads];
    float lm = 0.0f, lf = 0.0f;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const float m = mf[base + i];
        const float r = rf[base + i];
        const float e = m + omega * (m - r);
        lm += e * e;
        lf += m * m;
    }
    red[threadIdx.x] = lm;
    red[kThreads + threadIdx.x] = lf;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
            red[kThreads + threadIdx.x] += red[kThreads + threadIdx.x + s];
        }
        __syncthreads();
    }
    const float scale = sqrtf(red[kThreads] / static_cast<float>(total) + eps) /
                        sqrtf(red[0] / static_cast<float>(total) + eps);
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const float m = mf[base + i];
        const float r = rf[base + i];
        out_bf16[base + i] = f32_to_bf16((m + omega * (m - r)) * scale);
    }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(in[i]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(in[i]);
}

// Row-major C[m,n] = A[m,k] @ B[k,n] in FP32 via cuBLAS (column-major trick).
void sgemm_rowmajor(cublasHandle_t handle,
                    const float* a,
                    const float* b,
                    float* c,
                    int m,
                    int k,
                    int n,
                    cudaStream_t stream) {
    const float alpha = 1.0f, beta = 0.0f;
    cublas_check(cublasSetStream(handle, stream), "cublasSetStream");
    // Row-major C[m,n] = A[m,k] @ B[k,n] equals col-major C^T[n,m] = B^T[n,k] @ A^T[k,m],
    // where the row-major A/B/C buffers are already valid col-major B^T/A^T/C^T operands.
    cublas_check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b, n, a, k, &beta, c, n),
                 "cublasSgemm");
}

}  // namespace

namespace kernels {

// Persistent per-device scratch arena + cuBLAS handle.
struct KernelWorkspace::Impl {
    int device_id = 0;
    cublasHandle_t cublas = nullptr;
    int ensured_rows = 0;
    int ensured_total = 0;
    int ensured_rank = 0;
    // scratch buffers (fp32), grown in ensure()
    float *af = nullptr, *sf = nullptr, *ns = nullptr, *na = nullptr, *rms_af = nullptr,
          *cat = nullptr, *mid = nullptr, *delta = nullptr, *delta_m = nullptr, *outf = nullptr,
          *gate_a = nullptr, *gate_b = nullptr, *xf = nullptr, *mf = nullptr, *u = nullptr;
    std::size_t cap_floats = 0;

    explicit Impl(int device) : device_id(device) {
        cuda_check(cudaSetDevice(device_id), "cudaSetDevice");
        cublas_check(cublasCreate(&cublas), "cublasCreate");
    }
    ~Impl() {
        if (cublas) cublasDestroy(cublas);
        if (cap_floats) {
            cudaSetDevice(device_id);
            cudaFree(af);
        }
    }
    void ensure(int rows, int total, int rank) {
        if (rows <= ensured_rows && total <= ensured_total && rank <= ensured_rank && af) return;
        if (af) {
            cudaSetDevice(device_id);
            cudaFree(af);
            af = nullptr;
        }
        const std::size_t n = static_cast<std::size_t>(rows) * total;
        // one arena: [af sf ns na rms_af delta delta_m outf xf mf u] (11 * n) + cat (2n) + mid (rows*rank) + gates (2*total)
        const std::size_t need = 11 * n + 2 * n + static_cast<std::size_t>(rows) * rank + 2 * static_cast<std::size_t>(total);
        cuda_check(cudaSetDevice(device_id), "cudaSetDevice");
        cuda_check(cudaMalloc(&af, need * sizeof(float)), "workspace scratch");
        float* p = af + n;  // af occupies the first n floats
        auto take = [&](std::size_t c) {
            float* r = p;
            p += c;
            return r;
        };
        sf = take(n); ns = take(n); na = take(n); rms_af = take(n); delta = take(n); delta_m = take(n);
        outf = take(n); xf = take(n); mf = take(n); u = take(n); cat = take(2 * n);
        mid = take(static_cast<std::size_t>(rows) * rank);
        gate_a = take(total); gate_b = take(total);
        cap_floats = need;
        ensured_rows = rows;
        ensured_total = total;
        ensured_rank = rank;
    }
};

KernelWorkspace::KernelWorkspace(int device_id) : impl_(std::make_unique<Impl>(device_id)) {}
KernelWorkspace::~KernelWorkspace() = default;
void KernelWorkspace::ensure(int rows, int total, int rank) { impl_->ensure(rows, total, rank); }

}  // namespace kernels

namespace {

std::pair<int, int> clamped_slots(const kernels::LoopedQwen4DeviceWeights& w, int p, int passes) {
    const int cap = std::min(w.max_gate_slots, w.max_trained_slot);
    int pi = p - 1;
    int ri = passes - 1 - p;
    pi = std::max(0, std::min(pi, cap));
    ri = std::max(0, std::min(ri, cap));
    return {pi, ri};
}

}  // namespace

// ---------------------------------------------------------------------------
// upload_weights
// ---------------------------------------------------------------------------

std::unique_ptr<LoopedQwen4Adapter::DeviceWeights> LoopedQwen4Adapter::upload_weights(
    int device_id) const {
    const int hc = config_.hc_count;
    const int hidden = config_.hidden_size;
    const int total = hc * hidden;
    const int slots = config_.max_passes - 1;
    const auto offsets = config_.mixer_core_offsets();
    const int n_mixers = static_cast<int>(offsets.size());

    struct Pending {
        std::vector<float> host;
        const float** device_slot = nullptr;
    };
    std::vector<Pending> pending;
    auto add = [&](std::vector<float> v, const float** slot) {
        pending.push_back(Pending{std::move(v), slot});
    };

    auto w = std::make_unique<DeviceWeights>();
    w->device_id = device_id;
    w->hc_count = hc;
    w->hidden_size = hidden;
    w->entry_rank = config_.entry_rank;
    w->mixer_rank = config_.mixer_rank;
    w->max_gate_slots = slots;
    w->max_trained_slot = config_.max_trained_slot();

    // Transpose the raw [rank, cols] matrices into row-major [cols, rank] GEMM operands.
    const auto& entry_a = f32("workspace_entry.entry_a");  // [rank, 2*total]
    const auto& entry_b = f32("workspace_entry.entry_b");  // [total, rank]
    std::vector<float> entry_a_t(static_cast<std::size_t>(2 * total) * config_.entry_rank);
    for (int k = 0; k < config_.entry_rank; ++k)
        for (int i = 0; i < 2 * total; ++i)
            entry_a_t[static_cast<std::size_t>(i) * config_.entry_rank + k] =
                entry_a[static_cast<std::size_t>(k) * 2 * total + i];
    std::vector<float> entry_b_t(static_cast<std::size_t>(config_.entry_rank) * total);
    for (int j = 0; j < total; ++j)
        for (int k = 0; k < config_.entry_rank; ++k)
            entry_b_t[static_cast<std::size_t>(k) * total + j] =
                entry_b[static_cast<std::size_t>(j) * config_.entry_rank + k];

    add(std::move(entry_a_t), &w->entry_a_t);
    add(std::move(entry_b_t), &w->entry_b_t);
    add(f32("workspace_entry.norm_a.weight"), &w->norm_a_w);
    add(f32("workspace_entry.norm_s.weight"), &w->norm_s_w);
    add(f32("workspace_entry.g_state_base"), &w->g_state_base);
    add(f32("workspace_entry.g_mix_base"), &w->g_mix_base);
    if (config_.per_pass_conditioning) {
        add(f32("workspace_entry.g_state_pass"), &w->g_state_pass);
        add(f32("workspace_entry.g_state_rem"), &w->g_state_rem);
        add(f32("workspace_entry.g_mix_pass"), &w->g_mix_pass);
        add(f32("workspace_entry.g_mix_rem"), &w->g_mix_rem);
    }
    w->mixer_a_t.resize(n_mixers);
    w->mixer_b_t.resize(n_mixers);
    w->mixer_norm_w.resize(n_mixers);
    w->mixer_gamma_base.resize(n_mixers);
    w->mixer_dkappa_base.resize(n_mixers);
    w->mixer_gamma_pass.resize(n_mixers);
    w->mixer_gamma_rem.resize(n_mixers);
    w->mixer_dkappa_pass.resize(n_mixers);
    w->mixer_dkappa_rem.resize(n_mixers);
    for (int slot = 0; slot < n_mixers; ++slot) {
        const std::string pfx = "core_steps." + std::to_string(offsets[slot]) + ".mixer.";
        const auto& mix_a = f32(pfx + "mix_a");  // [rank, total]
        const auto& mix_b = f32(pfx + "mix_b");  // [total, rank]
        std::vector<float> mix_a_t(static_cast<std::size_t>(total) * config_.mixer_rank);
        for (int k = 0; k < config_.mixer_rank; ++k)
            for (int i = 0; i < total; ++i)
                mix_a_t[static_cast<std::size_t>(i) * config_.mixer_rank + k] =
                    mix_a[static_cast<std::size_t>(k) * total + i];
        std::vector<float> mix_b_t(static_cast<std::size_t>(config_.mixer_rank) * total);
        for (int j = 0; j < total; ++j)
            for (int k = 0; k < config_.mixer_rank; ++k)
                mix_b_t[static_cast<std::size_t>(k) * total + j] =
                    mix_b[static_cast<std::size_t>(j) * config_.mixer_rank + k];
        add(std::move(mix_a_t), &w->mixer_a_t[slot]);
        add(std::move(mix_b_t), &w->mixer_b_t[slot]);
        add(f32(pfx + "norm.weight"), &w->mixer_norm_w[slot]);
        add(f32(pfx + "gamma"), &w->mixer_gamma_base[slot]);
        add(f32(pfx + "delta_kappa"), &w->mixer_dkappa_base[slot]);
        if (config_.per_pass_conditioning) {
            add(f32(pfx + "gamma_pass"), &w->mixer_gamma_pass[slot]);
            add(f32(pfx + "gamma_rem"), &w->mixer_gamma_rem[slot]);
            add(f32(pfx + "dkappa_pass"), &w->mixer_dkappa_pass[slot]);
            add(f32(pfx + "dkappa_rem"), &w->mixer_dkappa_rem[slot]);
        }
    }

    std::size_t total_bytes = 0;
    for (const auto& p : pending) total_bytes += p.host.size() * sizeof(float);
    w->total_bytes = total_bytes;

    cuda_check(cudaSetDevice(device_id), "cudaSetDevice");
    void* raw = nullptr;
    cuda_check(cudaMalloc(&raw, total_bytes), "cudaMalloc adapter weights");
    float* base = static_cast<float*>(raw);
    std::size_t offset_floats = 0;
    for (auto& p : pending) {
        cuda_check(cudaMemcpy(base + offset_floats, p.host.data(), p.host.size() * sizeof(float),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy adapter weights");
        *p.device_slot = base + offset_floats;
        offset_floats += p.host.size();
    }
    w->allocation_owner = std::shared_ptr<void>(raw, [device_id](void* p) {
        cudaSetDevice(device_id);
        cudaFree(p);
    });
    return w;
}

// ---------------------------------------------------------------------------
// kernels
// ---------------------------------------------------------------------------

namespace kernels {

void workspace_entry_bf16(const LoopedQwen4DeviceWeights& w,
                          KernelWorkspace& ws,
                          const void* anchor_bf16,
                          const void* s_prev_bf16,
                          void* out_bf16,
                          int rows,
                          int p,
                          int passes,
                          float eps,
                          cudaStream_t stream) {
    const int hc = w.hc_count;
    const int hidden = w.hidden_size;
    const int total = hc * hidden;
    const int rank = w.entry_rank;
    const std::size_t n = static_cast<std::size_t>(rows) * total;
    cuda_check(cudaSetDevice(w.device_id), "cudaSetDevice");
    const auto [pi, ri] = clamped_slots(w, p, passes);

    ws.ensure(rows, total, rank);
    auto* I = ws.impl();
    float *af = I->af, *sf = I->sf, *ns = I->ns, *na = I->na, *rms_af = I->rms_af, *cat = I->cat,
          *mid = I->mid, *delta = I->delta, *delta_m = I->delta_m, *outf = I->outf,
          *gs = I->gate_a, *gm = I->gate_b;

    const unsigned int blocks_n = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
    bf16_to_f32_kernel<<<blocks_n, kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(anchor_bf16), af, n);
    bf16_to_f32_kernel<<<blocks_n, kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(s_prev_bf16), sf, n);

    grouped_rms_norm_f32_kernel<<<rows * hc, kThreads, 0, stream>>>(sf, w.norm_s_w, ns, hc, hidden, eps);
    grouped_rms_norm_f32_kernel<<<rows * hc, kThreads, 0, stream>>>(af, w.norm_a_w, na, hc, hidden, eps);
    rms_per_stream_kernel<<<rows * hc, kThreads, 0, stream>>>(af, rms_af, hc, hidden, eps);

    const unsigned int blocks_cat = static_cast<unsigned int>((n * 2 + kThreads - 1) / kThreads);
    cat_concat_kernel<<<blocks_cat, kThreads, 0, stream>>>(ns, na, cat, rows, total);

    sgemm_rowmajor(I->cublas, cat, w.entry_a_t, mid, rows, 2 * total, rank, stream);
    sgemm_rowmajor(I->cublas, mid, w.entry_b_t, delta, rows, rank, total, stream);

    rms_match_per_stream_kernel<<<rows * hc, kThreads, 0, stream>>>(delta, af, delta_m, hc, hidden, eps);

    const unsigned int blocks_total = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    fold_gate_kernel<<<blocks_total, kThreads, 0, stream>>>(w.g_state_base, w.g_state_pass,
                                                            w.g_state_rem, gs, pi, ri, total, true, false);
    fold_gate_kernel<<<blocks_total, kThreads, 0, stream>>>(w.g_mix_base, w.g_mix_pass, w.g_mix_rem,
                                                            gm, pi, ri, total, true, false);

    workspace_entry_combine_kernel<<<blocks_n, kThreads, 0, stream>>>(af, ns, rms_af, delta_m, gs, gm,
                                                                       outf, n, total);
    f32_to_bf16_kernel<<<blocks_n, kThreads, 0, stream>>>(outf, static_cast<__nv_bfloat16*>(out_bf16), n);
    cuda_check(cudaGetLastError(), "workspace_entry launch");
}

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
                           cudaStream_t stream) {
    const int hc = w.hc_count;
    const int hidden = w.hidden_size;
    const int total = hc * hidden;
    const int rank = w.mixer_rank;
    const std::size_t n = static_cast<std::size_t>(rows) * total;
    cuda_check(cudaSetDevice(w.device_id), "cudaSetDevice");
    const auto [pi, ri] = clamped_slots(w, p, passes);

    ws.ensure(rows, total, rank);
    auto* I = ws.impl();
    float *xf = I->xf, *mf = I->mf, *u = I->u, *mid = I->mid, *delta = I->delta, *delta_m = I->delta_m,
          *outf = I->outf, *gamma = I->gate_a, *one_plus_dk = I->gate_b;

    const unsigned int blocks_n = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
    bf16_to_f32_kernel<<<blocks_n, kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x_bf16), xf, n);
    bf16_to_f32_kernel<<<blocks_n, kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(m_prev_bf16), mf, n);

    grouped_rms_norm_f32_kernel<<<rows * hc, kThreads, 0, stream>>>(mf, w.mixer_norm_w[mixer_slot], u, hc,
                                                                     hidden, eps);

    sgemm_rowmajor(I->cublas, u, w.mixer_a_t[mixer_slot], mid, rows, total, rank, stream);
    sgemm_rowmajor(I->cublas, mid, w.mixer_b_t[mixer_slot], delta, rows, rank, total, stream);

    rms_match_per_stream_kernel<<<rows * hc, kThreads, 0, stream>>>(delta, xf, delta_m, hc, hidden, eps);

    const unsigned int blocks_total = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    fold_gate_kernel<<<blocks_total, kThreads, 0, stream>>>(w.mixer_gamma_base[mixer_slot],
                                                            w.mixer_gamma_pass[mixer_slot],
                                                            w.mixer_gamma_rem[mixer_slot], gamma, pi, ri,
                                                            total, true, false);
    fold_gate_kernel<<<blocks_total, kThreads, 0, stream>>>(w.mixer_dkappa_base[mixer_slot],
                                                            w.mixer_dkappa_pass[mixer_slot],
                                                            w.mixer_dkappa_rem[mixer_slot], one_plus_dk,
                                                            pi, ri, total, true, true);
    mixer_combine_kernel<<<blocks_n, kThreads, 0, stream>>>(xf, delta_m, one_plus_dk, gamma, outf, n,
                                                             total);
    f32_to_bf16_kernel<<<blocks_n, kThreads, 0, stream>>>(outf, static_cast<__nv_bfloat16*>(out_bf16), n);
    cuda_check(cudaGetLastError(), "cross_pass_mixer launch");
}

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
                         cudaStream_t stream) {
    const int total = hc_count * hidden_size;
    const std::size_t n = static_cast<std::size_t>(rows) * total;
    if (omega == 0.0) {
        cuda_check(cudaMemcpyAsync(out_bf16, final_bf16, n * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream),
                   "loop_cd copy");
        return;
    }
    ws.ensure(rows, total, 1);
    auto* I = ws.impl();
    float* mf = I->mf;
    float* rf = I->sf;
    const unsigned int blocks_n = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
    bf16_to_f32_kernel<<<blocks_n, kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(final_bf16), mf, n);
    bf16_to_f32_kernel<<<blocks_n, kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(ref_bf16), rf, n);
    if (per_stream) {
        loop_cd_per_stream_kernel<<<rows * hc_count, kThreads, 0, stream>>>(
            mf, rf, static_cast<__nv_bfloat16*>(out_bf16), hc_count, hidden_size,
            static_cast<float>(omega), rms_match, eps);
    } else {
        loop_cd_global_kernel<<<rows, kThreads, 0, stream>>>(
            mf, rf, static_cast<__nv_bfloat16*>(out_bf16), total, static_cast<float>(omega), eps);
    }
    cuda_check(cudaGetLastError(), "loop_cd launch");
}

}  // namespace kernels
}  // namespace homeengine::looped

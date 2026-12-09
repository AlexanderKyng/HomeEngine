#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace homeengine::cuda {
namespace {

__global__ __launch_bounds__(256)
void dequantize_int32_to_bf16_kernel(const std::int32_t* __restrict__ accumulators,
                                    const float* __restrict__ activation_scales,
                                    const float* __restrict__ weight_scales,
                                    __nv_bfloat16* __restrict__ output,
                                    int n) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n) return;
    const std::size_t index = static_cast<std::size_t>(row) * n + col;
    const float accumulator = __int2float_rn(accumulators[index]);
    const float activation_scaled = accumulator * activation_scales[row];
    const float dequantized = activation_scaled * weight_scales[col];
    output[index] = __float2bfloat16_rn(dequantized);
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream message;
        message << operation << " failed with cuBLASLt status " << static_cast<int>(status);
        throw std::runtime_error(message.str());
    }
}

class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
        if (previous_ != device) {
            check_cuda(cudaSetDevice(device), "cudaSetDevice");
            changed_ = true;
        }
    }
    ~DeviceGuard() {
        if (changed_) cudaSetDevice(previous_);
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int previous_ = 0;
    bool changed_ = false;
};

constexpr std::uint64_t kRequiredImplFlags =
    CUBLASLT_NUMERICAL_IMPL_FLAGS_IMMA |
    CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32I |
    CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8I;

// Transposes row-major B [K, N] into row-major B^T [N, K] (equivalent to
// column-major [K, N]) using 128x128-byte shared tiles without bank conflicts.
// Requires K and N divisible by 4 and 4-byte aligned pointers.
__global__ __launch_bounds__(256)
void transpose_b_kn_to_nk_kernel(const std::int8_t* __restrict__ src,
                                 std::int8_t* __restrict__ dst,
                                 int k,
                                 int n) {
    __shared__ std::uint32_t smem[4][32][33];
    const int n4 = n >> 2;
    const int k4 = k >> 2;
    const int bx4 = static_cast<int>(blockIdx.x) * 32;
    const int by4 = static_cast<int>(blockIdx.y) * 32;
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);

    const auto* __restrict__ src4 = reinterpret_cast<const std::uint32_t*>(src);
    auto* __restrict__ dst4 = reinterpret_cast<std::uint32_t*>(dst);

    const int nx4 = bx4 + tx;
    if (nx4 < n4) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int ky4 = by4 + ty + j;
            if (ky4 < k4) {
                const std::size_t k_base = static_cast<std::size_t>(ky4) << 2;
                const std::uint32_t r0 = __ldg(&src4[(k_base + 0) * static_cast<std::size_t>(n4) + nx4]);
                const std::uint32_t r1 = __ldg(&src4[(k_base + 1) * static_cast<std::size_t>(n4) + nx4]);
                const std::uint32_t r2 = __ldg(&src4[(k_base + 2) * static_cast<std::size_t>(n4) + nx4]);
                const std::uint32_t r3 = __ldg(&src4[(k_base + 3) * static_cast<std::size_t>(n4) + nx4]);

                const std::uint32_t t0 = __byte_perm(r0, r1, 0x5140);
                const std::uint32_t t1 = __byte_perm(r0, r1, 0x7362);
                const std::uint32_t t2 = __byte_perm(r2, r3, 0x5140);
                const std::uint32_t t3 = __byte_perm(r2, r3, 0x7362);

                smem[0][tx][ty + j] = __byte_perm(t0, t2, 0x5410);
                smem[1][tx][ty + j] = __byte_perm(t0, t2, 0x7632);
                smem[2][tx][ty + j] = __byte_perm(t1, t3, 0x5410);
                smem[3][tx][ty + j] = __byte_perm(t1, t3, 0x7632);
            }
        }
    }
    __syncthreads();

    const int ky4_out = by4 + tx;
    if (ky4_out < k4) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int nx4_out = bx4 + ty + j;
            if (nx4_out < n4) {
                const std::size_t n_base = static_cast<std::size_t>(nx4_out) << 2;
                dst4[(n_base + 0) * static_cast<std::size_t>(k4) + ky4_out] = smem[0][ty + j][tx];
                dst4[(n_base + 1) * static_cast<std::size_t>(k4) + ky4_out] = smem[1][ty + j][tx];
                dst4[(n_base + 2) * static_cast<std::size_t>(k4) + ky4_out] = smem[2][ty + j][tx];
                dst4[(n_base + 3) * static_cast<std::size_t>(k4) + ky4_out] = smem[3][ty + j][tx];
            }
        }
    }
}

struct Plan {
    Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    Plan(Plan&& other) noexcept
        : operation(std::exchange(other.operation, nullptr)),
          a(std::exchange(other.a, nullptr)),
          b(std::exchange(other.b, nullptr)),
          c(std::exchange(other.c, nullptr)),
          d(std::exchange(other.d, nullptr)),
          algorithms(std::move(other.algorithms)) {}
    Plan& operator=(Plan&&) = delete;

    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    std::vector<cublasLtMatmulHeuristicResult_t> algorithms;

    ~Plan() {
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (d) cublasLtMatrixLayoutDestroy(d);
    }
};

using Shape = std::tuple<int, int, int>;

bool has_required_imma_flags(const cublasLtMatmulAlgo_t& algo) {
    std::uint64_t flags = 0;
    std::size_t written = 0;
    return cublasLtMatmulAlgoCapGetAttribute(&algo,
                                           CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                           &flags, sizeof(flags), &written) == CUBLAS_STATUS_SUCCESS &&
           written == sizeof(flags) &&
           (flags & kRequiredImplFlags) == kRequiredImplFlags;
}

void try_add_algo(cublasLtHandle_t handle,
                  const Plan& plan,
                  const cublasLtMatmulAlgo_t& algo,
                  std::size_t workspace_bytes,
                  std::vector<cublasLtMatmulHeuristicResult_t>& out) {
    if (!has_required_imma_flags(algo)) return;
    cublasLtMatmulHeuristicResult_t checked{};
    if (cublasLtMatmulAlgoCheck(handle, plan.operation,
                               plan.a, plan.b, plan.c, plan.d,
                               &algo, &checked) == CUBLAS_STATUS_SUCCESS &&
        checked.state == CUBLAS_STATUS_SUCCESS &&
        checked.workspaceSize <= workspace_bytes) {
        checked.algo = algo;
        out.push_back(checked);
    }
}

Plan make_plan(cublasLtHandle_t handle, int m, int n, int k, std::size_t workspace_bytes) {
    Plan plan;
    check_cublas(cublasLtMatmulDescCreate(&plan.operation, CUBLAS_COMPUTE_32I, CUDA_R_32I),
                 "cublasLtMatmulDescCreate(INT32)");

    // Map row-major C[M, N] = A[M, K] * B[K, N] onto column-major TN:
    // C_col[N, M] = (B_T_col[K, N])^T * A_col[K, M].
    // This consumes A and writes C directly in row-major order without transforms.
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    check_cublas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSA,
                                                &op_t, sizeof(op_t)),
                 "cublasLtMatmulDescSetAttribute(transa)");
    check_cublas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSB,
                                                &op_n, sizeof(op_n)),
                 "cublasLtMatmulDescSetAttribute(transb)");

    check_cublas(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_8I, k, n, k), "IMMA A layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_8I, k, m, k), "IMMA B layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_32I, n, m, n), "IMMA C layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.d, CUDA_R_32I, n, m, n), "IMMA D layout");

    // Prefer SM86-tuned regular TN IMMA configurations when 16-byte aligned.
    if ((n % 16) == 0) {
        cublasLtMatmulAlgo_t tuned{};
        if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32I, CUDA_R_32I,
                                   CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, CUDA_R_32I,
                                   21, &tuned) == CUBLAS_STATUS_SUCCESS) {
            std::uint32_t tile = CUBLASLT_MATMUL_TILE_128x128;
            std::uint32_t stages = CUBLASLT_MATMUL_STAGES_64x5;
            std::int32_t split_k = 1;
            if (m <= 16) {
                tile = CUBLASLT_MATMUL_TILE_64x64;
                stages = n >= 16384 ? CUBLASLT_MATMUL_STAGES_64x5 : CUBLASLT_MATMUL_STAGES_128x5;
                split_k = n >= 16384 ? 8 : 1;
            } else if (m <= 256) {
                tile = n >= 16384 ? CUBLASLT_MATMUL_TILE_256x128 : CUBLASLT_MATMUL_TILE_128x64;
                stages = n >= 16384 ? CUBLASLT_MATMUL_STAGES_64x3 : CUBLASLT_MATMUL_STAGES_64x6;
                split_k = n >= 16384 ? 4 : 2;
            }
            bool configured =
                cublasLtMatmulAlgoConfigSetAttribute(&tuned, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                     &tile, sizeof(tile)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoConfigSetAttribute(&tuned, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                     &stages, sizeof(stages)) == CUBLAS_STATUS_SUCCESS;
            if (configured && split_k > 1) {
                configured = cublasLtMatmulAlgoConfigSetAttribute(
                                 &tuned, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                 &split_k, sizeof(split_k)) == CUBLAS_STATUS_SUCCESS;
            }
            if (configured) {
                try_add_algo(handle, plan, tuned, workspace_bytes, plan.algorithms);
            }
        }
    }

    cublasLtMatmulPreference_t preference = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&preference), "cublasLtMatmulPreferenceCreate");
    try {
        check_cublas(cublasLtMatmulPreferenceSetAttribute(
                         preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                         &workspace_bytes, sizeof(workspace_bytes)),
                     "cublasLtMatmulPreferenceSetAttribute(workspace)");
        const std::uint32_t min_align = 4;
        for (const auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
            check_cublas(cublasLtMatmulPreferenceSetAttribute(
                             preference, attr, &min_align, sizeof(min_align)),
                         "cublasLtMatmulPreferenceSetAttribute(min_alignment)");
        }
        std::array<cublasLtMatmulHeuristicResult_t, 16> candidates{};
        int returned = 0;
        check_cublas(cublasLtMatmulAlgoGetHeuristic(handle, plan.operation,
                                                   plan.a, plan.b, plan.c, plan.d,
                                                   preference,
                                                   static_cast<int>(candidates.size()),
                                                   candidates.data(), &returned),
                     "cublasLtMatmulAlgoGetHeuristic");
        for (int i = 0; i < returned; ++i) {
            const auto& candidate = candidates[i];
            if (candidate.state != CUBLAS_STATUS_SUCCESS || candidate.workspaceSize > workspace_bytes) continue;
            if (has_required_imma_flags(candidate.algo)) {
                plan.algorithms.push_back(candidate);
            }
        }
        cublasLtMatmulPreferenceDestroy(preference);
        preference = nullptr;
    } catch (...) {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        throw;
    }

    // Fallback search over IMMA algorithms when heuristics only surface dp4a on small shapes.
    if (plan.algorithms.empty()) {
        for (const int id : {21, 23}) {
            cublasLtMatmulAlgo_t base_algo{};
            if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32I, CUDA_R_32I,
                                       CUDA_R_8I, CUDA_R_8I, CUDA_R_32I, CUDA_R_32I,
                                       id, &base_algo) != CUBLAS_STATUS_SUCCESS ||
                !has_required_imma_flags(base_algo)) {
                continue;
            }
            std::size_t tiles_bytes = 0;
            std::size_t stages_bytes = 0;
            if (cublasLtMatmulAlgoCapGetAttribute(&base_algo, CUBLASLT_ALGO_CAP_TILE_IDS,
                                                  nullptr, 0, &tiles_bytes) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoCapGetAttribute(&base_algo, CUBLASLT_ALGO_CAP_STAGES_IDS,
                                                  nullptr, 0, &stages_bytes) != CUBLAS_STATUS_SUCCESS ||
                tiles_bytes == 0 || stages_bytes == 0) {
                continue;
            }
            std::vector<std::uint32_t> tiles(tiles_bytes / sizeof(std::uint32_t));
            std::vector<std::uint32_t> stages(stages_bytes / sizeof(std::uint32_t));
            if (cublasLtMatmulAlgoCapGetAttribute(&base_algo, CUBLASLT_ALGO_CAP_TILE_IDS,
                                                  tiles.data(), tiles_bytes, &tiles_bytes) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoCapGetAttribute(&base_algo, CUBLASLT_ALGO_CAP_STAGES_IDS,
                                                  stages.data(), stages_bytes, &stages_bytes) != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            for (const std::uint32_t tile : tiles) {
                for (const std::uint32_t stage : stages) {
                    cublasLtMatmulAlgo_t algo = base_algo;
                    if (cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                             &tile, sizeof(tile)) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                             &stage, sizeof(stage)) == CUBLAS_STATUS_SUCCESS) {
                        try_add_algo(handle, plan, algo, workspace_bytes, plan.algorithms);
                    }
                    if (plan.algorithms.size() >= 4) break;
                }
                if (plan.algorithms.size() >= 4) break;
            }
            if (!plan.algorithms.empty()) break;
        }
    }

    if (plan.algorithms.empty()) {
        std::ostringstream message;
        message << "cuBLASLt found no IMMA INT8->INT32 algorithm for M=" << m
                << ", N=" << n << ", K=" << k << " within " << workspace_bytes
                << " workspace bytes";
        throw std::runtime_error(message.str());
    }
    return plan;
}

std::size_t round_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

cudaError_t launch_transpose_b(const void* src,
                               void* dst,
                               int k,
                               int n,
                               cudaStream_t stream) {
    const dim3 transpose_block(32, 8);
    const dim3 transpose_grid(static_cast<unsigned int>((n / 4 + 31) / 32),
                              static_cast<unsigned int>((k / 4 + 31) / 32));
    transpose_b_kn_to_nk_kernel<<<transpose_grid, transpose_block, 0, stream>>>(
        static_cast<const std::int8_t*>(src),
        static_cast<std::int8_t*>(dst),
        k, n);
    return cudaGetLastError();
}

std::size_t checked_product(std::size_t lhs, std::size_t rhs, const char* context) {
    if (lhs != 0 && rhs > SIZE_MAX / lhs) {
        throw std::overflow_error(std::string(context) + " byte size overflows size_t");
    }
    return lhs * rhs;
}

std::size_t validated_weight_bytes(int n, int k) {
    if (n <= 0 || k <= 0) {
        throw std::invalid_argument("GEMM weight dimensions must be positive");
    }
    if ((n % 4) != 0 || (k % 32) != 0) {
        throw std::invalid_argument("SM86 INT8 IMMA layouts require N divisible by 4 and K divisible by 32");
    }
    if (n > INT32_MAX / 32 - 7) {
        throw std::invalid_argument("GEMM N dimension exceeds the cuBLASLt IMMA leading-dimension range");
    }
    if (k > INT32_MAX / (128 * 128)) {
        throw std::invalid_argument("K is too large to guarantee INT32 accumulation without overflow");
    }
    return checked_product(static_cast<std::size_t>(k), static_cast<std::size_t>(n), "W8A8 weight");
}

void validate_matmul_dims(int m, int n, int k) {
    if (m <= 0) throw std::invalid_argument("GEMM M dimension must be positive");
    if (m > INT32_MAX / 32) {
        throw std::invalid_argument("GEMM M dimension exceeds the cuBLASLt IMMA leading-dimension range");
    }
    (void)validated_weight_bytes(n, k);
}

void check_operand_aliasing(const void* a_ptr,
                            const void* b_ptr,
                            const void* c_ptr,
                            const void* workspace_ptr) {
    if (a_ptr == c_ptr || b_ptr == c_ptr || a_ptr == workspace_ptr ||
        b_ptr == workspace_ptr || c_ptr == workspace_ptr) {
        throw std::invalid_argument("GEMM operands, output, and workspace must not alias");
    }
}

}  // namespace

struct W8A8Gemm::Impl {
    explicit Impl(BufferLease& workspace_lease)
        : workspace(workspace_lease),
          device(workspace_lease.device()),
          workspace_size(workspace_lease.capacity()) {
        if (!workspace) {
            throw std::invalid_argument("W8A8 GEMM requires a valid pooled workspace lease");
        }
        init_handle();
    }

    Impl(BufferLease& workspace_lease, BufferLease& tensor_a_lease,
         BufferLease& tensor_b_lease, BufferLease& tensor_c_lease)
        : workspace(workspace_lease),
          tensor_a(&tensor_a_lease),
          tensor_b(&tensor_b_lease),
          tensor_c(&tensor_c_lease),
          device(workspace_lease.device()),
          workspace_size(workspace_lease.capacity()) {
        if (!workspace || !tensor_a_lease || !tensor_b_lease || !tensor_c_lease) {
            throw std::invalid_argument("W8A8 GEMM requires valid pooled workspace and transform leases");
        }
        if (tensor_a_lease.device() != device || tensor_b_lease.device() != device ||
            tensor_c_lease.device() != device) {
            throw std::invalid_argument("W8A8 GEMM leases must belong to the same CUDA device");
        }
        if (workspace.data() == tensor_a_lease.data() || workspace.data() == tensor_b_lease.data() ||
            workspace.data() == tensor_c_lease.data() || tensor_a_lease.data() == tensor_b_lease.data() ||
            tensor_a_lease.data() == tensor_c_lease.data() || tensor_b_lease.data() == tensor_c_lease.data()) {
            throw std::invalid_argument("W8A8 GEMM workspace and transform leases must be distinct");
        }
        init_handle();
    }

    ~Impl() {
        int previous = 0;
        const bool have_previous = cudaGetDevice(&previous) == cudaSuccess;
        if (have_previous && previous != device) cudaSetDevice(device);
        plans.clear();
        if (handle) cublasLtDestroy(handle);
        if (have_previous && previous != device) cudaSetDevice(previous);
    }

    void init_handle() {
        DeviceGuard guard(device);
        check_cublas(cublasLtCreate(&handle), "cublasLtCreate");
    }

    Plan& get_or_create_plan(int m, int n, int k) {
        const Shape shape{m, n, k};
        auto found = plans.find(shape);
        if (found == plans.end()) {
            auto plan = make_plan(handle, m, n, k, workspace_size);
            found = plans.emplace(shape, std::move(plan)).first;
        }
        return found->second;
    }

    cublasStatus_t execute_prepared_matmul_raw(const Plan& plan,
                                             const void* a_ptr,
                                             const void* prepared_b_ptr,
                                             void* c_ptr,
                                             cudaStream_t stream,
                                             bool* out_used_workspace) {
        const std::int32_t alpha = 1;
        const std::int32_t beta = 0;
        cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
        bool used_workspace = false;
        for (const auto& candidate : plan.algorithms) {
            status = cublasLtMatmul(handle, plan.operation,
                                    &alpha,
                                    prepared_b_ptr, plan.a,
                                    a_ptr, plan.b,
                                    &beta,
                                    c_ptr, plan.c,
                                    c_ptr, plan.d,
                                    &candidate.algo,
                                    workspace.data(), workspace_size,
                                    stream);
            if (status == CUBLAS_STATUS_SUCCESS) {
                used_workspace = candidate.workspaceSize > 0;
                break;
            }
        }
        if (out_used_workspace) *out_used_workspace = used_workspace;
        return status;
    }

    void execute_prepared_matmul(Plan& plan,
                                 BufferLease& a,
                                 BufferLease& prepared_b,
                                 BufferLease& c,
                                 cudaStream_t stream,
                                 bool wait_prepared_b,
                                 BufferLease* source_b_to_record) {
        a.wait_for_uses_on(stream);
        if (wait_prepared_b) prepared_b.wait_for_uses_on(stream);
        c.wait_for_uses_on(stream);
        workspace.wait_for_uses_on(stream);

        bool used_workspace = false;
        const cublasStatus_t status = execute_prepared_matmul_raw(
            plan, a.data(), prepared_b.data(), c.data(), stream, &used_workspace);

        // Record stream uses once per accessed buffer; on failure quarantine workspace too.
        a.record_use(stream);
        if (source_b_to_record) source_b_to_record->record_use(stream);
        prepared_b.record_use(stream);
        c.record_use(stream);
        if (used_workspace || status != CUBLAS_STATUS_SUCCESS) {
            workspace.record_use(stream);
        }
        check_cublas(status, "cublasLtMatmul(IMMA INT8->INT32)");
    }

    BufferLease& workspace;
    BufferLease* tensor_a = nullptr;
    BufferLease* tensor_b = nullptr;
    BufferLease* tensor_c = nullptr;
    int device;
    std::size_t workspace_size;
    cublasLtHandle_t handle = nullptr;
    std::map<Shape, Plan> plans;
};

W8A8Gemm::W8A8Gemm(BufferLease& workspace)
    : impl_(std::make_unique<Impl>(workspace)) {}
W8A8Gemm::W8A8Gemm(BufferLease& workspace, BufferLease& tensor_a,
                   BufferLease& tensor_b, BufferLease& tensor_c)
    : impl_(std::make_unique<Impl>(workspace, tensor_a, tensor_b, tensor_c)) {}
W8A8Gemm::~W8A8Gemm() = default;
W8A8Gemm::W8A8Gemm(W8A8Gemm&&) noexcept = default;
W8A8Gemm& W8A8Gemm::operator=(W8A8Gemm&&) noexcept = default;

std::size_t W8A8Gemm::prepared_weight_bytes(int n, int k) {
    return validated_weight_bytes(n, k);
}

void W8A8Gemm::prepare_weights(BufferLease& b,
                               BufferLease& prepared_b,
                               int n,
                               int k,
                               cudaStream_t stream) {
    if (!impl_) throw std::logic_error("cannot use a moved-from W8A8 GEMM");
    const std::size_t bytes = validated_weight_bytes(n, k);
    if (!b || !prepared_b) {
        throw std::invalid_argument("W8A8 prepare_weights requires valid pooled leases");
    }
    if (b.device() != impl_->device || prepared_b.device() != impl_->device) {
        throw std::invalid_argument("W8A8 prepare_weights leases must belong to the GEMM CUDA device");
    }
    if (b.data() == prepared_b.data()) {
        throw std::invalid_argument("W8A8 prepare_weights requires distinct source and destination leases; use prepare_weights_in_place");
    }
    if (b.capacity() < bytes || prepared_b.capacity() < bytes) {
        throw std::invalid_argument("W8A8 prepare_weights lease capacity is too small");
    }

    DeviceGuard guard(impl_->device);
    b.wait_for_uses_on(stream);
    prepared_b.wait_for_uses_on(stream);
    const cudaError_t status = launch_transpose_b(b.data(), prepared_b.data(), k, n, stream);
    b.record_use(stream);
    prepared_b.record_use(stream);
    check_cuda(status, "transpose_b_kn_to_nk_kernel");
}

void W8A8Gemm::prepare_weights_in_place(BufferLease& b,
                                        int n,
                                        int k,
                                        cudaStream_t stream) {
    if (!impl_) throw std::logic_error("cannot use a moved-from W8A8 GEMM");
    if (!impl_->tensor_b) {
        throw std::logic_error("W8A8 prepare_weights_in_place requires a tensor_b scratch lease");
    }
    const std::size_t bytes = validated_weight_bytes(n, k);
    if (!b) {
        throw std::invalid_argument("W8A8 prepare_weights_in_place requires a valid pooled lease");
    }
    if (b.device() != impl_->device) {
        throw std::invalid_argument("W8A8 prepare_weights_in_place lease must belong to the GEMM CUDA device");
    }
    if (b.data() == impl_->tensor_b->data()) {
        throw std::invalid_argument("W8A8 prepare_weights_in_place target must not alias tensor_b scratch");
    }
    if (b.capacity() < bytes || impl_->tensor_b->capacity() < bytes) {
        throw std::invalid_argument("W8A8 prepare_weights_in_place lease capacity is too small");
    }

    DeviceGuard guard(impl_->device);
    b.wait_for_uses_on(stream);
    impl_->tensor_b->wait_for_uses_on(stream);
    cudaError_t status = launch_transpose_b(b.data(), impl_->tensor_b->data(), k, n, stream);
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(b.data(), impl_->tensor_b->data(), bytes, cudaMemcpyDeviceToDevice, stream);
    }
    b.record_use(stream);
    impl_->tensor_b->record_use(stream);
    check_cuda(status, "prepare_weights_in_place");
}

void W8A8Gemm::matmul(BufferLease& a, BufferLease& b, BufferLease& c,
                      int m, int n, int k, cudaStream_t stream) {
    if (!impl_) throw std::logic_error("cannot use a moved-from W8A8 GEMM");
    if (!impl_->tensor_a || !impl_->tensor_b || !impl_->tensor_c) {
        throw std::logic_error("W8A8 matmul with unprepared weights requires transform scratch leases");
    }
    validate_matmul_dims(m, n, k);
    if (!a || !b || !c) {
        throw std::invalid_argument("GEMM operands must be valid pooled leases");
    }
    if (a.device() != impl_->device || b.device() != impl_->device || c.device() != impl_->device) {
        throw std::invalid_argument("GEMM operands and workspace must belong to the same CUDA device");
    }
    const auto a_bytes = checked_product(static_cast<std::size_t>(m), static_cast<std::size_t>(k), "W8A8 A");
    const auto b_bytes = checked_product(static_cast<std::size_t>(k), static_cast<std::size_t>(n), "W8A8 B");
    const auto c_bytes = checked_product(
        checked_product(static_cast<std::size_t>(m), static_cast<std::size_t>(n), "W8A8 C"),
        sizeof(std::int32_t), "W8A8 C bytes");
    const auto tensor_a_bytes = a_bytes;
    const auto tensor_b_bytes = checked_product(static_cast<std::size_t>(k), round_up(n, 8), "W8A8 scratch B");
    const auto tensor_c_bytes = checked_product(
        checked_product(static_cast<std::size_t>(m), round_up(n, 32), "W8A8 scratch C"),
        sizeof(std::int32_t), "W8A8 scratch C bytes");
    if (a_bytes > a.capacity() || b_bytes > b.capacity() || c_bytes > c.capacity() ||
        tensor_a_bytes > impl_->tensor_a->capacity() || tensor_b_bytes > impl_->tensor_b->capacity() ||
        tensor_c_bytes > impl_->tensor_c->capacity()) {
        throw std::invalid_argument("GEMM input, output, or transform lease capacity is too small");
    }
    check_operand_aliasing(a.data(), b.data(), c.data(), impl_->workspace.data());
    if (impl_->tensor_a->data() == a.data() || impl_->tensor_a->data() == b.data() || impl_->tensor_a->data() == c.data() ||
        impl_->tensor_b->data() == a.data() || impl_->tensor_b->data() == b.data() || impl_->tensor_b->data() == c.data() ||
        impl_->tensor_c->data() == a.data() || impl_->tensor_c->data() == b.data() || impl_->tensor_c->data() == c.data()) {
        throw std::invalid_argument("GEMM transform buffers must not alias operands or output");
    }

    DeviceGuard guard(impl_->device);
    Plan& plan = impl_->get_or_create_plan(m, n, k);

    b.wait_for_uses_on(stream);
    impl_->tensor_b->wait_for_uses_on(stream);
    const cudaError_t transpose_status = launch_transpose_b(b.data(), impl_->tensor_b->data(), k, n, stream);
    if (transpose_status != cudaSuccess) {
        b.record_use(stream);
        impl_->tensor_b->record_use(stream);
        check_cuda(transpose_status, "transpose_b_kn_to_nk_kernel");
    }

    impl_->execute_prepared_matmul(plan, a, *impl_->tensor_b, c, stream, false, &b);
}

void W8A8Gemm::matmul_prepared(BufferLease& a, BufferLease& prepared_b, BufferLease& c,
                               int m, int n, int k, cudaStream_t stream) {
    if (!impl_) throw std::logic_error("cannot use a moved-from W8A8 GEMM");
    validate_matmul_dims(m, n, k);
    if (!a || !prepared_b || !c) {
        throw std::invalid_argument("GEMM operands must be valid pooled leases");
    }
    if (a.device() != impl_->device || prepared_b.device() != impl_->device || c.device() != impl_->device) {
        throw std::invalid_argument("GEMM operands and workspace must belong to the same CUDA device");
    }
    const auto a_bytes = checked_product(static_cast<std::size_t>(m), static_cast<std::size_t>(k), "W8A8 A");
    const auto b_bytes = checked_product(static_cast<std::size_t>(k), static_cast<std::size_t>(n), "W8A8 prepared B");
    const auto c_bytes = checked_product(
        checked_product(static_cast<std::size_t>(m), static_cast<std::size_t>(n), "W8A8 C"),
        sizeof(std::int32_t), "W8A8 C bytes");
    if (a_bytes > a.capacity() || b_bytes > prepared_b.capacity() || c_bytes > c.capacity()) {
        throw std::invalid_argument("GEMM input, prepared weight, or output lease capacity is too small");
    }
    check_operand_aliasing(a.data(), prepared_b.data(), c.data(), impl_->workspace.data());

    DeviceGuard guard(impl_->device);
    Plan& plan = impl_->get_or_create_plan(m, n, k);
    impl_->execute_prepared_matmul(plan, a, prepared_b, c, stream, true, nullptr);
}

void W8A8Gemm::matmul_prepared_raw(const void* a_i8,
                                   const void* prepared_b_i8,
                                   void* c_i32,
                                   int m,
                                   int n,
                                   int k,
                                   cudaStream_t stream) {
    if (!impl_) throw std::logic_error("cannot use a moved-from W8A8 GEMM");
    validate_matmul_dims(m, n, k);
    if (!a_i8 || !prepared_b_i8 || !c_i32) {
        throw std::invalid_argument("W8A8Gemm::matmul_prepared_raw requires non-null device pointers");
    }
    check_operand_aliasing(a_i8, prepared_b_i8, c_i32, impl_->workspace.data());

    DeviceGuard guard(impl_->device);
    Plan& plan = impl_->get_or_create_plan(m, n, k);
    const cublasStatus_t status = impl_->execute_prepared_matmul_raw(
        plan, a_i8, prepared_b_i8, c_i32, stream, nullptr);
    check_cublas(status, "cublasLtMatmul(IMMA INT8->INT32)");
}

void W8A8Gemm::matmul_prepared_dequantized(BufferLease& a,
                                           BufferLease& prepared_b,
                                           BufferLease& c_int32,
                                           BufferLease& activation_scales,
                                           BufferLease& weight_scales,
                                           BufferLease& output_bf16,
                                           int m,
                                           int n,
                                           int k,
                                           cudaStream_t stream) {
    matmul_prepared(a, prepared_b, c_int32, m, n, k, stream);
    dequantize_int32_to_bf16(c_int32, activation_scales, weight_scales, output_bf16, m, n, stream);
}

void W8A8Gemm::matmul_dequantized(BufferLease& a,
                                  BufferLease& b,
                                  BufferLease& c_int32,
                                  BufferLease& activation_scales,
                                  BufferLease& weight_scales,
                                  BufferLease& output_bf16,
                                  int m,
                                  int n,
                                  int k,
                                  cudaStream_t stream) {
    matmul(a, b, c_int32, m, n, k, stream);
    dequantize_int32_to_bf16(c_int32, activation_scales, weight_scales, output_bf16, m, n, stream);
}

std::size_t W8A8Gemm::workspace_bytes() const noexcept {
    return impl_ ? impl_->workspace_size : 0;
}

void dequantize_int32_to_bf16(BufferLease& accumulators,
                              BufferLease& activation_scales,
                              BufferLease& weight_scales,
                              BufferLease& output,
                              int m,
                              int n,
                              cudaStream_t stream) {
    if (m <= 0 || n <= 0) {
        throw std::invalid_argument("W8A8 dequantization dimensions must be positive");
    }
    if (!accumulators || !activation_scales || !weight_scales || !output) {
        throw std::invalid_argument("W8A8 dequantization requires valid pooled leases");
    }
    const int device = accumulators.device();
    if (activation_scales.device() != device || weight_scales.device() != device || output.device() != device) {
        throw std::invalid_argument("W8A8 dequantization leases must belong to the same CUDA device");
    }
    const auto elements = checked_product(static_cast<std::size_t>(m), static_cast<std::size_t>(n),
                                          "W8A8 dequantization output");
    const auto accumulator_bytes = checked_product(elements, sizeof(std::int32_t), "W8A8 accumulator");
    const auto output_bytes = checked_product(elements, sizeof(__nv_bfloat16), "W8A8 BF16 output");
    const auto activation_scale_bytes = checked_product(static_cast<std::size_t>(m), sizeof(float),
                                                        "W8A8 activation scales");
    const auto weight_scale_bytes = checked_product(static_cast<std::size_t>(n), sizeof(float),
                                                    "W8A8 weight scales");
    if (accumulators.capacity() < accumulator_bytes || output.capacity() < output_bytes ||
        activation_scales.capacity() < activation_scale_bytes || weight_scales.capacity() < weight_scale_bytes) {
        throw std::invalid_argument("W8A8 dequantization lease capacity is too small");
    }
    if (accumulators.data() == output.data() || accumulators.data() == activation_scales.data() ||
        accumulators.data() == weight_scales.data() || output.data() == activation_scales.data() ||
        output.data() == weight_scales.data() || activation_scales.data() == weight_scales.data()) {
        throw std::invalid_argument("W8A8 dequantization leases must not alias");
    }

    DeviceGuard guard(device);
    accumulators.wait_for_uses_on(stream);
    activation_scales.wait_for_uses_on(stream);
    weight_scales.wait_for_uses_on(stream);
    output.wait_for_uses_on(stream);
    constexpr int threads = 256;
    const dim3 block(threads);
    const dim3 grid(static_cast<unsigned int>((n + threads - 1) / threads),
                    static_cast<unsigned int>(m));
    dequantize_int32_to_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const std::int32_t*>(accumulators.data()),
        static_cast<const float*>(activation_scales.data()),
        static_cast<const float*>(weight_scales.data()),
        static_cast<__nv_bfloat16*>(output.data()), n);
    const cudaError_t status = cudaGetLastError();
    accumulators.record_use(stream);
    activation_scales.record_use(stream);
    weight_scales.record_use(stream);
    output.record_use(stream);
    check_cuda(status, "dequantize_int32_to_bf16_kernel");
}

void dequantize_int32_to_bf16_raw(const std::int32_t* accumulators,
                                  const float* activation_scales,
                                  const float* weight_scales,
                                  void* output_bf16,
                                  int m,
                                  int n,
                                  cudaStream_t stream) {
    if (m <= 0 || n <= 0) {
        throw std::invalid_argument("W8A8 dequantization dimensions must be positive");
    }
    if (!accumulators || !activation_scales || !weight_scales || !output_bf16) {
        throw std::invalid_argument("dequantize_int32_to_bf16_raw requires non-null pointers");
    }
    if (static_cast<const void*>(accumulators) == output_bf16 ||
        static_cast<const void*>(accumulators) == static_cast<const void*>(activation_scales) ||
        static_cast<const void*>(accumulators) == static_cast<const void*>(weight_scales) ||
        output_bf16 == static_cast<const void*>(activation_scales) ||
        output_bf16 == static_cast<const void*>(weight_scales) ||
        activation_scales == weight_scales) {
        throw std::invalid_argument("W8A8 dequantization pointers must not alias");
    }
    constexpr int threads = 256;
    const dim3 block(threads);
    const dim3 grid(static_cast<unsigned int>((n + threads - 1) / threads),
                    static_cast<unsigned int>(m));
    dequantize_int32_to_bf16_kernel<<<grid, block, 0, stream>>>(
        accumulators, activation_scales, weight_scales,
        static_cast<__nv_bfloat16*>(output_bf16), n);
    check_cuda(cudaGetLastError(), "dequantize_int32_to_bf16_kernel");
}

}  // namespace homeengine::cuda

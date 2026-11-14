#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime.h>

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

}  // namespace

struct W8A8Gemm::Impl {
    Impl(BufferLease& workspace_lease, BufferLease& tensor_a_lease,
         BufferLease& tensor_b_lease, BufferLease& tensor_c_lease)
        : workspace(workspace_lease), tensor_a(tensor_a_lease), tensor_b(tensor_b_lease),
          tensor_c(tensor_c_lease), device(workspace_lease.device()),
          workspace_size(workspace_lease.capacity()) {
        if (!workspace || !tensor_a || !tensor_b || !tensor_c) {
            throw std::invalid_argument("W8A8 GEMM requires valid pooled workspace and transform leases");
        }
        if (tensor_a.device() != device || tensor_b.device() != device || tensor_c.device() != device) {
            throw std::invalid_argument("W8A8 GEMM leases must belong to the same CUDA device");
        }
        if (workspace.data() == tensor_a.data() || workspace.data() == tensor_b.data() ||
            workspace.data() == tensor_c.data() || tensor_a.data() == tensor_b.data() ||
            tensor_a.data() == tensor_c.data() || tensor_b.data() == tensor_c.data()) {
            throw std::invalid_argument("W8A8 GEMM workspace and transform leases must be distinct");
        }
        DeviceGuard guard(device);
        check_cublas(cublasLtCreate(&handle), "cublasLtCreate");
    }

    ~Impl() {
        int previous = 0;
        const bool have_previous = cudaGetDevice(&previous) == cudaSuccess;
        if (have_previous && previous != device) cudaSetDevice(device);
        plans.clear();
        if (handle) cublasLtDestroy(handle);
        if (have_previous && previous != device) cudaSetDevice(previous);
    }

    BufferLease& workspace;
    BufferLease& tensor_a;
    BufferLease& tensor_b;
    BufferLease& tensor_c;
    int device;
    std::size_t workspace_size;
    cublasLtHandle_t handle = nullptr;
    std::map<Shape, Plan> plans;
};

W8A8Gemm::W8A8Gemm(BufferLease& workspace, BufferLease& tensor_a,
                   BufferLease& tensor_b, BufferLease& tensor_c)
    : impl_(std::make_unique<Impl>(workspace, tensor_a, tensor_b, tensor_c)) {}
W8A8Gemm::~W8A8Gemm() = default;
W8A8Gemm::W8A8Gemm(W8A8Gemm&&) noexcept = default;
W8A8Gemm& W8A8Gemm::operator=(W8A8Gemm&&) noexcept = default;

void W8A8Gemm::matmul(BufferLease& a, BufferLease& b, BufferLease& c,
                     int m, int n, int k, cudaStream_t stream) {
    if (!impl_) throw std::logic_error("cannot use a moved-from W8A8 GEMM");
    if (m <= 0 || n <= 0 || k <= 0) throw std::invalid_argument("GEMM dimensions must be positive");
    if ((n % 4) != 0 || (k % 32) != 0) {
        throw std::invalid_argument("SM86 INT8 IMMA layouts require N divisible by 4 and K divisible by 32");
    }
    if (m > INT32_MAX / 32 || n > INT32_MAX / 32 - 7) {
        throw std::invalid_argument("GEMM dimensions exceed the cuBLASLt IMMA leading-dimension range");
    }
    if (k > INT32_MAX / (128 * 128)) {
        throw std::invalid_argument("K is too large to guarantee INT32 accumulation without overflow");
    }
    if (a.device() != impl_->device || b.device() != impl_->device || c.device() != impl_->device) {
        throw std::invalid_argument("GEMM operands and workspace must belong to the same CUDA device");
    }
    const auto a_bytes = static_cast<std::size_t>(m) * k;
    const auto b_bytes = static_cast<std::size_t>(k) * n;
    const auto c_bytes = static_cast<std::size_t>(m) * n * sizeof(std::int32_t);
    const auto tensor_a_bytes = a_bytes;
    const auto tensor_b_bytes = static_cast<std::size_t>(k) * round_up(n, 8);
    const auto tensor_c_bytes = static_cast<std::size_t>(m) * round_up(n, 32) * sizeof(std::int32_t);
    if (a_bytes > a.capacity() || b_bytes > b.capacity() || c_bytes > c.capacity() ||
        tensor_a_bytes > impl_->tensor_a.capacity() || tensor_b_bytes > impl_->tensor_b.capacity() ||
        tensor_c_bytes > impl_->tensor_c.capacity()) {
        throw std::invalid_argument("GEMM input, output, or transform lease capacity is too small");
    }
    if (a.data() == c.data() || b.data() == c.data() || a.data() == impl_->workspace.data() ||
        b.data() == impl_->workspace.data() || c.data() == impl_->workspace.data() ||
        impl_->tensor_a.data() == impl_->tensor_b.data() ||
        impl_->tensor_a.data() == impl_->tensor_c.data() || impl_->tensor_b.data() == impl_->tensor_c.data() ||
        impl_->tensor_a.data() == a.data() || impl_->tensor_a.data() == b.data() || impl_->tensor_a.data() == c.data() ||
        impl_->tensor_b.data() == a.data() || impl_->tensor_b.data() == b.data() || impl_->tensor_b.data() == c.data() ||
        impl_->tensor_c.data() == a.data() || impl_->tensor_c.data() == b.data() || impl_->tensor_c.data() == c.data()) {
        throw std::invalid_argument("GEMM transform buffers must not alias operands, output, or each other");
    }

    DeviceGuard guard(impl_->device);
    const Shape shape{m, n, k};
    auto found = impl_->plans.find(shape);
    if (found == impl_->plans.end()) {
        auto plan = make_plan(impl_->handle, m, n, k, impl_->workspace_size);
        found = impl_->plans.emplace(shape, std::move(plan)).first;
    }
    Plan& plan = found->second;

    a.wait_for_uses_on(stream);
    b.wait_for_uses_on(stream);
    c.wait_for_uses_on(stream);
    impl_->tensor_b.wait_for_uses_on(stream);
    impl_->workspace.wait_for_uses_on(stream);

    const dim3 transpose_block(32, 8);
    const dim3 transpose_grid(static_cast<unsigned int>((n / 4 + 31) / 32),
                              static_cast<unsigned int>((k / 4 + 31) / 32));
    transpose_b_kn_to_nk_kernel<<<transpose_grid, transpose_block, 0, stream>>>(
        static_cast<const std::int8_t*>(b.data()),
        static_cast<std::int8_t*>(impl_->tensor_b.data()),
        k, n);
    const cudaError_t transpose_status = cudaGetLastError();
    if (transpose_status != cudaSuccess) {
        b.record_use(stream);
        impl_->tensor_b.record_use(stream);
        check_cuda(transpose_status, "transpose_b_kn_to_nk_kernel");
    }

    const std::int32_t alpha = 1;
    const std::int32_t beta = 0;
    cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
    bool used_workspace = false;
    for (const auto& candidate : plan.algorithms) {
        status = cublasLtMatmul(impl_->handle, plan.operation,
                                &alpha,
                                impl_->tensor_b.data(), plan.a,
                                a.data(), plan.b,
                                &beta,
                                c.data(), plan.c,
                                c.data(), plan.d,
                                &candidate.algo,
                                impl_->workspace.data(), impl_->workspace_size,
                                stream);
        if (status == CUBLAS_STATUS_SUCCESS) {
            used_workspace = candidate.workspaceSize > 0;
            break;
        }
    }
    // Record stream uses once per accessed buffer; on failure quarantine workspace too.
    a.record_use(stream);
    b.record_use(stream);
    c.record_use(stream);
    impl_->tensor_b.record_use(stream);
    if (used_workspace || status != CUBLAS_STATUS_SUCCESS) {
        impl_->workspace.record_use(stream);
    }
    check_cublas(status, "cublasLtMatmul(IMMA INT8->INT32)");
}

std::size_t W8A8Gemm::workspace_bytes() const noexcept {
    return impl_ ? impl_->workspace_size : 0;
}

}  // namespace homeengine::cuda

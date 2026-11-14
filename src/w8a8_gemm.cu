#include "homeengine/w8a8_gemm.hpp"

#include <cuda_runtime.h>

#include <array>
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

struct Plan {
    Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    Plan(Plan&& other) noexcept
        : operation(std::exchange(other.operation, nullptr)),
          transform(std::exchange(other.transform, nullptr)),
          source_a(std::exchange(other.source_a, nullptr)),
          source_b(std::exchange(other.source_b, nullptr)),
          a(std::exchange(other.a, nullptr)), b(std::exchange(other.b, nullptr)),
          c(std::exchange(other.c, nullptr)), d(std::exchange(other.d, nullptr)),
          output(std::exchange(other.output, nullptr)),
          algorithms(std::move(other.algorithms)) {}
    Plan& operator=(Plan&&) = delete;

    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixTransformDesc_t transform = nullptr;
    cublasLtMatrixLayout_t source_a = nullptr;
    cublasLtMatrixLayout_t source_b = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    cublasLtMatrixLayout_t output = nullptr;
    std::vector<cublasLtMatmulHeuristicResult_t> algorithms;

    ~Plan() {
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (transform) cublasLtMatrixTransformDescDestroy(transform);
        if (source_a) cublasLtMatrixLayoutDestroy(source_a);
        if (source_b) cublasLtMatrixLayoutDestroy(source_b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (d) cublasLtMatrixLayoutDestroy(d);
        if (output) cublasLtMatrixLayoutDestroy(output);
    }
};

using Shape = std::tuple<int, int, int>;

template <typename T>
void set_layout_order(cublasLtMatrixLayout_t layout, T order, const char* operation) {
    check_cublas(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                                 &order, sizeof(order)), operation);
}

Plan make_plan(cublasLtHandle_t handle, int m, int n, int k, std::size_t workspace_bytes) {
    Plan plan;
    check_cublas(cublasLtMatmulDescCreate(&plan.operation, CUBLAS_COMPUTE_32I, CUDA_R_32I),
                 "cublasLtMatmulDescCreate(INT32)");
    check_cublas(cublasLtMatrixTransformDescCreate(&plan.transform, CUDA_R_32F),
                 "cublasLtMatrixTransformDescCreate");

    // The public buffers are row-major. Reorder A to COL32 and transpose B
    // into the Ampere COL32_2R_4R4 layout; cuBLASLt's IMMA path then runs NT.
    // These transforms move INT8/INT32 values only and never dequantize them.
    const cublasOperation_t op_n = CUBLAS_OP_N;
    const cublasOperation_t op_t = CUBLAS_OP_T;
    check_cublas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSA,
                                                &op_n, sizeof(op_n)),
                 "cublasLtMatmulDescSetAttribute(transa)");
    check_cublas(cublasLtMatmulDescSetAttribute(plan.operation, CUBLASLT_MATMUL_DESC_TRANSB,
                                                &op_t, sizeof(op_t)),
                 "cublasLtMatmulDescSetAttribute(transb)");

    const cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
    const cublasLtOrder_t col32 = CUBLASLT_ORDER_COL32;
    const cublasLtOrder_t col32_ampere = CUBLASLT_ORDER_COL32_2R_4R4;
    check_cublas(cublasLtMatrixLayoutCreate(&plan.source_a, CUDA_R_8I, m, k, k), "source A layout");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.source_b, CUDA_R_8I, k, n, n), "source B layout");
    set_layout_order(plan.source_a, row, "source A order");
    set_layout_order(plan.source_b, row, "source B order");

    const int a_ld = 32 * m;
    const int b_ld = 32 * ((n + 7) / 8 * 8);
    const int c_ld = 32 * m;
    check_cublas(cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_8I, m, k, a_ld), "IMMA A layout");
    set_layout_order(plan.a, col32, "IMMA A order");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_8I, n, k, b_ld), "IMMA B layout");
    set_layout_order(plan.b, col32_ampere, "IMMA B order");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_32I, m, n, c_ld), "IMMA C layout");
    set_layout_order(plan.c, col32, "IMMA C order");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.d, CUDA_R_32I, m, n, c_ld), "IMMA D layout");
    set_layout_order(plan.d, col32, "IMMA D order");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.output, CUDA_R_32I, m, n, n), "output layout");
    set_layout_order(plan.output, row, "output order");

    cublasLtMatmulPreference_t preference = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&preference), "cublasLtMatmulPreferenceCreate");
    try {
        check_cublas(cublasLtMatmulPreferenceSetAttribute(
                         preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                         &workspace_bytes, sizeof(workspace_bytes)),
                     "cublasLtMatmulPreferenceSetAttribute(workspace)");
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
            std::uint64_t flags = 0;
            std::size_t written = 0;
            if (cublasLtMatmulAlgoCapGetAttribute(&candidate.algo,
                                                  CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                                  &flags, sizeof(flags), &written) == CUBLAS_STATUS_SUCCESS &&
                written == sizeof(flags) && (flags & kRequiredImplFlags) == kRequiredImplFlags) {
                plan.algorithms.push_back(candidate);
            }
        }
        cublasLtMatmulPreferenceDestroy(preference);
        preference = nullptr;
    } catch (...) {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        throw;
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
    impl_->tensor_a.wait_for_uses_on(stream);
    impl_->tensor_b.wait_for_uses_on(stream);
    impl_->tensor_c.wait_for_uses_on(stream);
    impl_->workspace.wait_for_uses_on(stream);

    const float transform_alpha = 1.0f;
    const float transform_beta = 0.0f;
    const auto transform_a_status = cublasLtMatrixTransform(impl_->handle, plan.transform,
                                                            &transform_alpha, a.data(), plan.source_a,
                                                            &transform_beta, nullptr, nullptr,
                                                            impl_->tensor_a.data(), plan.a,
                                                            stream);
    a.record_use(stream);
    impl_->tensor_a.record_use(stream);
    check_cublas(transform_a_status, "cublasLtMatrixTransform(A to COL32)");
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_cublas(cublasLtMatrixTransformDescSetAttribute(plan.transform,
                                                          CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,
                                                          &transpose, sizeof(transpose)),
                 "cublasLtMatrixTransformDescSetAttribute(B transpose)");
    const auto transform_b_status = cublasLtMatrixTransform(impl_->handle, plan.transform,
                                                            &transform_alpha, b.data(), plan.source_b,
                                                            &transform_beta, nullptr, nullptr,
                                                            impl_->tensor_b.data(), plan.b,
                                                            stream);
    b.record_use(stream);
    impl_->tensor_b.record_use(stream);
    const cublasOperation_t no_transpose = CUBLAS_OP_N;
    check_cublas(cublasLtMatrixTransformDescSetAttribute(plan.transform,
                                                          CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,
                                                          &no_transpose, sizeof(no_transpose)),
                 "cublasLtMatrixTransformDescSetAttribute(reset transpose)");
    check_cublas(transform_b_status, "cublasLtMatrixTransform(B to COL32_2R_4R4)");

    const std::int32_t alpha = 1;
    const std::int32_t beta = 0;
    cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
    for (const auto& candidate : plan.algorithms) {
        status = cublasLtMatmul(impl_->handle, plan.operation,
                                &alpha, impl_->tensor_a.data(), plan.a,
                                impl_->tensor_b.data(), plan.b,
                                &beta, impl_->tensor_c.data(), plan.c,
                                impl_->tensor_c.data(), plan.d,
                                &candidate.algo,
                                impl_->workspace.data(), impl_->workspace_size,
                                stream);
        // Record even a failed attempt: this keeps all buffers quarantined if
        // the library reports an error after placing work on the stream.
        impl_->tensor_a.record_use(stream);
        impl_->tensor_b.record_use(stream);
        impl_->tensor_c.record_use(stream);
        impl_->workspace.record_use(stream);
        if (status == CUBLAS_STATUS_SUCCESS) break;
    }
    check_cublas(status, "cublasLtMatmul(IMMA INT8->INT32)");
    const auto transform_output_status = cublasLtMatrixTransform(impl_->handle, plan.transform,
                                                                 &transform_alpha, impl_->tensor_c.data(), plan.d,
                                                                 &transform_beta, nullptr, nullptr,
                                                                 c.data(), plan.output,
                                                                 stream);
    c.record_use(stream);
    impl_->tensor_c.record_use(stream);
    check_cublas(transform_output_status, "cublasLtMatrixTransform(D to row-major)");
}

std::size_t W8A8Gemm::workspace_bytes() const noexcept {
    return impl_ ? impl_->workspace_size : 0;
}

}  // namespace homeengine::cuda

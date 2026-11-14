#include "homeengine/activation_quantization.hpp"
#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using homeengine::cuda::DeviceBufferPool;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS status=" + std::to_string(status));
}

std::uint16_t bf16_rne(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}
std::uint16_t dense_bf16_rne(float value) {
    const auto rounded = bf16_rne(value);
    if ((rounded & 0x7fffU) != 0) return rounded;
    // Preserve matrix density when a rare near-zero random sample underflows BF16.
    return static_cast<std::uint16_t>((rounded & 0x8000U) | 0x0001U);
}
float as_float(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}
std::int8_t quantize(float value, float scale) {
    const int rounded = static_cast<int>(std::nearbyint(value / scale));
    return static_cast<std::int8_t>(std::clamp(rounded, -127, 127));
}

enum class Distribution { gaussian, extreme, outlier, variable };
const char* name(Distribution distribution) {
    switch (distribution) {
        case Distribution::gaussian: return "gaussian";
        case Distribution::extreme: return "extreme";
        case Distribution::outlier: return "outlier";
        case Distribution::variable: return "variable_amplitude";
    }
    return "unknown";
}

float log_amplitude(std::mt19937& rng) {
    std::uniform_real_distribution<float> exponent(-3.0F, 2.0F);
    return std::pow(10.0F, exponent(rng));
}

void fill_dense(std::vector<std::uint16_t>& x, std::vector<std::uint16_t>& w,
                int m, int n, int k, Distribution distribution, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> activation(0.0F, 0.5F);
    std::normal_distribution<float> weight(0.0F, 0.02F);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::vector<float> row_amplitude(m, 1.0F), col_amplitude(n, 1.0F);
    if (distribution == Distribution::variable) {
        for (auto& scale : row_amplitude) scale = log_amplitude(rng);
        for (auto& scale : col_amplitude) scale = log_amplitude(rng);
    }
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < k; ++col) {
            float value = activation(rng) * row_amplitude[row];
            if (distribution == Distribution::extreme && unit(rng) < 0.002F) value *= (unit(rng) < 0.5F ? -48.0F : 48.0F);
            if (distribution == Distribution::outlier && unit(rng) < 0.001F) value *= (unit(rng) < 0.5F ? -32.0F : 32.0F);
            x[static_cast<std::size_t>(row) * k + col] = dense_bf16_rne(value);
        }
    }
    for (int row = 0; row < k; ++row) {
        for (int col = 0; col < n; ++col) {
            float value = weight(rng) * col_amplitude[col];
            if (distribution == Distribution::extreme && unit(rng) < 0.002F) value *= (unit(rng) < 0.5F ? -48.0F : 48.0F);
            if (distribution == Distribution::outlier && unit(rng) < 0.001F) value *= (unit(rng) < 0.5F ? -32.0F : 32.0F);
            w[static_cast<std::size_t>(row) * n + col] = dense_bf16_rne(value);
        }
    }
}

void reference_sgemm(cublasHandle_t handle, const float* a_row_major, const float* b_row_major,
                     float* c_row_major, int m, int n, int k) {
    constexpr float alpha = 1.0F, beta = 0.0F;
    // C^T = B^T * A^T in column-major cuBLAS; FP32 path is independent of W8A8 IMMA.
    check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                      b_row_major, n, a_row_major, k, &beta, c_row_major, n), "FP32 reference SGEMM");
}
void reference_dgemm(cublasHandle_t handle, const double* a_row_major, const double* b_row_major,
                     double* c_row_major, int m, int n, int k) {
    constexpr double alpha = 1.0, beta = 0.0;
    check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                      b_row_major, n, a_row_major, k, &beta, c_row_major, n), "FP64 exact-INT32 oracle DGEMM");
}

struct Metrics {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double p50_abs = 0.0, p90_abs = 0.0, p99_abs = 0.0, p999_abs = 0.0;
    double p50_rel = 0.0, p90_rel = 0.0, p99_rel = 0.0, p999_rel = 0.0;
    double bf16_mismatch_pct = 0.0;
    double sign_divergence_pct = 0.0;
    double top1_divergence_pct = 0.0;
    std::size_t int32_mismatches = 0;
    std::size_t bf16_mismatches = 0;
    std::size_t bf16_rounding_mismatches = 0;
};

double percentile(std::vector<float>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const auto index = static_cast<std::size_t>(std::ceil(p * static_cast<double>(sorted.size()))) - 1U;
    return sorted[std::min(index, sorted.size() - 1U)];
}

Metrics evaluate(const std::vector<float>& reference, const std::vector<float>& quantized,
                 const std::vector<std::int32_t>& accumulators, const std::vector<double>& int32_reference,
                 const std::vector<std::uint16_t>& actual_bf16, const std::vector<float>& row_scales,
                 const std::vector<float>& col_scales, int m, int n) {
    Metrics result;
    double error2 = 0.0, reference2 = 0.0;
    std::vector<float> absolute_errors, relative_errors;
    absolute_errors.reserve(reference.size()); relative_errors.reserve(reference.size());
    std::size_t sign_mismatches = 0, top1_mismatches = 0;
    for (std::size_t index = 0; index < reference.size(); ++index) {
        const float ref = reference[index], got = quantized[index];
        const float abs_error = std::abs(got - ref);
        const float rel_error = abs_error / std::max(std::abs(ref), 1.0e-6F);
        absolute_errors.push_back(abs_error); relative_errors.push_back(rel_error);
        error2 += static_cast<double>(got - ref) * static_cast<double>(got - ref);
        reference2 += static_cast<double>(ref) * static_cast<double>(ref);
        result.max_abs = std::max(result.max_abs, static_cast<double>(abs_error));
        if (int32_reference[index] != static_cast<double>(accumulators[index])) ++result.int32_mismatches;
        if (actual_bf16[index] != bf16_rne(ref)) ++result.bf16_mismatches;
        const int row = static_cast<int>(index / n), col = static_cast<int>(index % n);
        const float expected_pipeline = (static_cast<float>(accumulators[index]) * row_scales[row]) * col_scales[col];
        if (actual_bf16[index] != bf16_rne(expected_pipeline)) ++result.bf16_rounding_mismatches;
        if ((ref < 0.0F) != (got < 0.0F)) ++sign_mismatches;
    }
    for (int row = 0; row < m; ++row) {
        int ref_argmax = 0, got_argmax = 0;
        for (int col = 1; col < n; ++col) {
            const auto a = static_cast<std::size_t>(row) * n + col;
            const auto b = static_cast<std::size_t>(row) * n + ref_argmax;
            const auto c = static_cast<std::size_t>(row) * n + got_argmax;
            if (reference[a] > reference[b]) ref_argmax = col;
            if (quantized[a] > quantized[c]) got_argmax = col;
        }
        if (ref_argmax != got_argmax) ++top1_mismatches;
    }
    result.rel_l2 = std::sqrt(error2 / std::max(reference2, 1.0e-30));
    std::sort(absolute_errors.begin(), absolute_errors.end());
    std::sort(relative_errors.begin(), relative_errors.end());
    result.p50_abs = percentile(absolute_errors, .50); result.p90_abs = percentile(absolute_errors, .90);
    result.p99_abs = percentile(absolute_errors, .99); result.p999_abs = percentile(absolute_errors, .999);
    result.p50_rel = percentile(relative_errors, .50); result.p90_rel = percentile(relative_errors, .90);
    result.p99_rel = percentile(relative_errors, .99); result.p999_rel = percentile(relative_errors, .999);
    result.bf16_mismatch_pct = 100.0 * static_cast<double>(result.bf16_mismatches) / reference.size();
    result.sign_divergence_pct = 100.0 * static_cast<double>(sign_mismatches) / reference.size();
    result.top1_divergence_pct = 100.0 * static_cast<double>(top1_mismatches) / m;
    return result;
}

void run_case(int device, int m, int n, int k, Distribution distribution, std::uint32_t seed) {
    check(cudaSetDevice(device), "cudaSetDevice");
    const std::size_t x_count = static_cast<std::size_t>(m) * k;
    const std::size_t w_count = static_cast<std::size_t>(k) * n;
    const std::size_t y_count = static_cast<std::size_t>(m) * n;
    const auto prep_bytes = homeengine::cuda::W8A8Gemm::prepared_weight_bytes(n, k);
    const auto x_bytes = x_count * sizeof(std::uint16_t), w_bytes = w_count * sizeof(std::int8_t);
    const auto x_i8_bytes = x_count * sizeof(std::int8_t), row_scales_bytes = static_cast<std::size_t>(m) * sizeof(float);
    const auto col_scales_bytes = static_cast<std::size_t>(n) * sizeof(float);
    const auto accum_bytes = y_count * sizeof(std::int32_t), y_bytes = y_count * sizeof(std::uint16_t);
    constexpr std::size_t workspace_bytes = 32U * 1024U * 1024U;
    DeviceBufferPool x_pool(device, {x_bytes}), x_i8_pool(device, {x_i8_bytes}), row_scale_pool(device, {row_scales_bytes});
    DeviceBufferPool raw_w_pool(device, {w_bytes}), prep_w_pool(device, {prep_bytes}), col_scale_pool(device, {col_scales_bytes});
    DeviceBufferPool acc_pool(device, {accum_bytes}), y_pool(device, {y_bytes}), ws_pool(device, {workspace_bytes});
    auto x_dev = x_pool.acquire(x_bytes); auto x_i8 = x_i8_pool.acquire(x_i8_bytes); auto row_scales = row_scale_pool.acquire(row_scales_bytes);
    auto raw_w = raw_w_pool.acquire(w_bytes); auto prep_w = prep_w_pool.acquire(prep_bytes); auto col_scales = col_scale_pool.acquire(col_scales_bytes);
    auto acc = acc_pool.acquire(accum_bytes); auto y = y_pool.acquire(y_bytes); auto ws = ws_pool.acquire(workspace_bytes);
    homeengine::cuda::W8A8Gemm gemm(ws);

    std::vector<std::uint16_t> host_x(x_count), host_w(w_count);
    fill_dense(host_x, host_w, m, n, k, distribution, seed);
    if (std::any_of(host_x.begin(), host_x.end(), [](std::uint16_t value) { return (value & 0x7fffU) == 0; }) ||
        std::any_of(host_w.begin(), host_w.end(), [](std::uint16_t value) { return (value & 0x7fffU) == 0; })) {
        throw std::runtime_error("generated BF16 inputs are not fully dense");
    }
    std::vector<std::int8_t> host_w_i8(w_count), host_x_i8(x_count);
    std::vector<float> host_x_scale(m, 1.0F), host_w_scale(n, 1.0F);
    for (int col = 0; col < n; ++col) {
        float max_abs = 0.0F;
        for (int inner = 0; inner < k; ++inner) max_abs = std::max(max_abs, std::abs(as_float(host_w[static_cast<std::size_t>(inner) * n + col])));
        host_w_scale[col] = max_abs == 0.0F ? 1.0F : max_abs / 127.0F;
        for (int inner = 0; inner < k; ++inner) {
            const auto index = static_cast<std::size_t>(inner) * n + col;
            host_w_i8[index] = quantize(as_float(host_w[index]), host_w_scale[col]);
        }
    }
    for (int row = 0; row < m; ++row) {
        float max_abs = 0.0F;
        for (int inner = 0; inner < k; ++inner) max_abs = std::max(max_abs, std::abs(as_float(host_x[static_cast<std::size_t>(row) * k + inner])));
        host_x_scale[row] = max_abs == 0.0F ? 1.0F : max_abs / 127.0F;
        for (int inner = 0; inner < k; ++inner) {
            const auto index = static_cast<std::size_t>(row) * k + inner;
            host_x_i8[index] = quantize(as_float(host_x[index]), host_x_scale[row]);
        }
    }

    // Independent FP32 references: original BF16 values and the same quantized INT8 operands.
    std::vector<float> x_fp32(x_count), w_fp32(w_count);
    std::vector<double> qx_fp64(x_count), qw_fp64(w_count), int32_reference(y_count);
    for (std::size_t i = 0; i < x_count; ++i) { x_fp32[i] = as_float(host_x[i]); qx_fp64[i] = static_cast<double>(host_x_i8[i]); }
    for (std::size_t i = 0; i < w_count; ++i) { w_fp32[i] = as_float(host_w[i]); qw_fp64[i] = static_cast<double>(host_w_i8[i]); }
    std::vector<float> fp32_reference(y_count), fp32_output(y_count);
    cublasHandle_t blas = nullptr;
    check(cublasCreate(&blas), "create reference cuBLAS handle");
    check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "set pedantic FP32 reference math mode");
    try {
        float *dev_x = nullptr, *dev_w = nullptr, *dev_ref = nullptr;
        double *dev_qx = nullptr, *dev_qw = nullptr, *dev_i32_ref = nullptr;
        check(cudaMalloc(&dev_x, x_count * sizeof(float)), "allocate FP32 reference X");
        check(cudaMalloc(&dev_w, w_count * sizeof(float)), "allocate FP32 reference W");
        check(cudaMalloc(&dev_ref, y_count * sizeof(float)), "allocate FP32 reference output");
        check(cudaMalloc(&dev_qx, x_count * sizeof(double)), "allocate FP64 INT32-oracle X");
        check(cudaMalloc(&dev_qw, w_count * sizeof(double)), "allocate FP64 INT32-oracle W");
        check(cudaMalloc(&dev_i32_ref, y_count * sizeof(double)), "allocate FP64 INT32-oracle output");
        check(cudaMemcpy(dev_x, x_fp32.data(), x_count * sizeof(float), cudaMemcpyHostToDevice), "upload FP32 reference X");
        check(cudaMemcpy(dev_w, w_fp32.data(), w_count * sizeof(float), cudaMemcpyHostToDevice), "upload FP32 reference W");
        check(cudaMemcpy(dev_qx, qx_fp64.data(), x_count * sizeof(double), cudaMemcpyHostToDevice), "upload FP64 INT32-oracle X");
        check(cudaMemcpy(dev_qw, qw_fp64.data(), w_count * sizeof(double), cudaMemcpyHostToDevice), "upload FP64 INT32-oracle W");
        reference_sgemm(blas, dev_x, dev_w, dev_ref, m, n, k);
        check(cudaMemcpy(fp32_reference.data(), dev_ref, y_count * sizeof(float), cudaMemcpyDeviceToHost), "download FP32 reference");
        reference_dgemm(blas, dev_qx, dev_qw, dev_i32_ref, m, n, k);
        check(cudaMemcpy(int32_reference.data(), dev_i32_ref, y_count * sizeof(double), cudaMemcpyDeviceToHost), "download FP64 INT32 oracle");
        check(cudaFree(dev_i32_ref), "free FP64 INT32-oracle output");
        check(cudaFree(dev_ref), "free FP32 reference output");
        check(cudaFree(dev_qw), "free FP32 INT32-oracle W");
        check(cudaFree(dev_qx), "free FP32 INT32-oracle X");
        check(cudaFree(dev_w), "free FP32 reference W");
        check(cudaFree(dev_x), "free FP32 reference X");

        cudaStream_t stream = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create compute stream");
        try {
            check(cudaMemcpyAsync(x_dev.data(), host_x.data(), x_bytes, cudaMemcpyHostToDevice, stream), "upload BF16 activations");
            check(cudaMemcpyAsync(raw_w.data(), host_w_i8.data(), w_bytes, cudaMemcpyHostToDevice, stream), "upload INT8 weights");
            check(cudaMemcpyAsync(col_scales.data(), host_w_scale.data(), col_scales_bytes, cudaMemcpyHostToDevice, stream), "upload weight scales");
            x_dev.record_use(stream); raw_w.record_use(stream); col_scales.record_use(stream);
            gemm.prepare_weights(raw_w, prep_w, n, k, stream);
            homeengine::cuda::w8a8_linear_prepared(gemm, x_dev, x_i8, row_scales, prep_w, col_scales, acc, y, m, n, k, stream);
            std::vector<std::uint16_t> actual_bf16(y_count);
            std::vector<std::int32_t> actual_acc(y_count);
            check(cudaMemcpyAsync(actual_bf16.data(), y.data(), y_bytes, cudaMemcpyDeviceToHost, stream), "download BF16 result");
            check(cudaMemcpyAsync(actual_acc.data(), acc.data(), accum_bytes, cudaMemcpyDeviceToHost, stream), "download INT32 accumulators");
            y.record_use(stream); acc.record_use(stream);
            check(cudaStreamSynchronize(stream), "synchronize W8A8 pipeline");
            for (std::size_t i = 0; i < y_count; ++i) {
                fp32_output[i] = as_float(actual_bf16[i]);
                if (!std::isfinite(fp32_reference[i]) || !std::isfinite(fp32_output[i])) throw std::runtime_error("non-finite matrix output");
            }
            const Metrics metrics = evaluate(fp32_reference, fp32_output, actual_acc, int32_reference,
                                             actual_bf16, host_x_scale, host_w_scale, m, n);
            if (metrics.int32_mismatches != 0) throw std::runtime_error("INT32 accumulator mismatch against independent FP32 GEMM");
            std::cout << std::setprecision(7) << "RESULT gpu=" << device << " distribution=" << name(distribution)
                      << " seed=" << seed << " M=" << m << " N=" << n << " K=" << k
                      << " dense_nonzero_x=" << x_count << " dense_nonzero_w=" << w_count
                      << " int32_mismatches=" << metrics.int32_mismatches
                      << " bf16_rounding_mismatches=" << metrics.bf16_rounding_mismatches
                      << " rel_l2=" << metrics.rel_l2 << " max_abs=" << metrics.max_abs
                      << " abs_p50=" << metrics.p50_abs << " abs_p90=" << metrics.p90_abs
                      << " abs_p99=" << metrics.p99_abs << " abs_p999=" << metrics.p999_abs
                      << " rel_p50=" << metrics.p50_rel << " rel_p90=" << metrics.p90_rel
                      << " rel_p99=" << metrics.p99_rel << " rel_p999=" << metrics.p999_rel
                      << " bf16_mismatch_pct=" << metrics.bf16_mismatch_pct
                      << " sign_divergence_pct=" << metrics.sign_divergence_pct
                      << " top1_divergence_pct=" << metrics.top1_divergence_pct << '\n';
        } catch (...) { cudaStreamDestroy(stream); throw; }
        check(cudaStreamDestroy(stream), "destroy compute stream");
    } catch (...) { cublasDestroy(blas); throw; }
    check(cublasDestroy(blas), "destroy reference cuBLAS handle");
}

} // namespace

int main() {
    try {
        int count = 0;
        check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count < 2) throw std::runtime_error("fidelity campaign requires both RTX 3090 devices");
        const Distribution distributions[] = {Distribution::gaussian, Distribution::extreme, Distribution::outlier, Distribution::variable};
        for (int device = 0; device < 2; ++device) {
            for (const auto distribution : distributions) {
                for (const int m : {1, 128, 2048}) {
                    for (const auto [n, k] : {std::pair{5120, 5120}, std::pair{17408, 5120}, std::pair{5120, 17408}}) {
                        const std::uint32_t seed = 0x38a827U + static_cast<unsigned>(device * 1009 + m * 17 + n + k + static_cast<int>(distribution) * 65537);
                        run_case(device, m, n, k, distribution, seed);
                    }
                }
            }
        }
        std::cout << "W8A8_FIDELITY_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "W8A8_FIDELITY_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}

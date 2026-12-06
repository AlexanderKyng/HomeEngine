#include "homeengine/exl3_kernel.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
T* device_copy(const std::vector<T>& values) {
    T* result = nullptr;
    check(cudaMalloc(&result, values.size() * sizeof(T)), "allocate test buffer");
    check(cudaMemcpy(result, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "copy test buffer");
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const int k = argc > 1 ? std::atoi(argv[1]) : 2048;
        std::mt19937 rng(27619);
        std::uniform_real_distribution<float> input_dist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> scale_dist(0.7f, 1.3f);
        std::vector<__nv_bfloat16> input(k);
        std::vector<__half> suh_a(k), suh_b(k);
        for (int i = 0; i < k; ++i) {
            input[static_cast<std::size_t>(i)] = __float2bfloat16_rn(input_dist(rng));
            suh_a[static_cast<std::size_t>(i)] = __float2half_rn(scale_dist(rng));
            suh_b[static_cast<std::size_t>(i)] = __float2half_rn(scale_dist(rng));
        }

        auto* d_input = device_copy(input);
        auto* d_suh_a = device_copy(suh_a);
        auto* d_suh_b = device_copy(suh_b);
        std::int8_t *d_ref_a = nullptr, *d_ref_b = nullptr, *d_pair_a = nullptr, *d_pair_b = nullptr;
        float *d_ref_scale_a = nullptr, *d_ref_scale_b = nullptr, *d_pair_scale_a = nullptr, *d_pair_scale_b = nullptr;
        check(cudaMalloc(&d_ref_a, k), "allocate reference activation A");
        check(cudaMalloc(&d_ref_b, k), "allocate reference activation B");
        check(cudaMalloc(&d_pair_a, k), "allocate paired activation A");
        check(cudaMalloc(&d_pair_b, k), "allocate paired activation B");
        check(cudaMalloc(&d_ref_scale_a, sizeof(float)), "allocate reference scale A");
        check(cudaMalloc(&d_ref_scale_b, sizeof(float)), "allocate reference scale B");
        check(cudaMalloc(&d_pair_scale_a, sizeof(float)), "allocate paired scale A");
        check(cudaMalloc(&d_pair_scale_b, sizeof(float)), "allocate paired scale B");

        auto run_reference = [&] {
            homeengine::cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                d_input, d_suh_a, d_ref_a, d_ref_scale_a, 1, k, nullptr);
            homeengine::cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                d_input, d_suh_b, d_ref_b, d_ref_scale_b, 1, k, nullptr);
        };
        auto run_paired = [&] {
            homeengine::cuda::exl3_w8a8_input_transform_quant_i8_pair_m1_bf16(
                d_input, d_suh_a, d_suh_b, d_pair_a, d_pair_scale_a,
                d_pair_b, d_pair_scale_b, k, nullptr);
        };
        run_reference();
        cudaStream_t stream{};
        cudaGraph_t graph{};
        cudaGraphExec_t executable{};
        check(cudaStreamCreate(&stream), "create graph stream");
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
        homeengine::cuda::exl3_w8a8_input_transform_quant_i8_pair_m1_bf16(
            d_input, d_suh_a, d_suh_b, d_pair_a, d_pair_scale_a,
            d_pair_b, d_pair_scale_b, k, stream);
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        check(cudaGraphInstantiate(&executable, graph, 0), "instantiate graph");
        check(cudaGraphLaunch(executable, stream), "launch graph");
        check(cudaStreamSynchronize(stream), "synchronize transform parity");
        check(cudaGraphExecDestroy(executable), "destroy graph executable");
        check(cudaGraphDestroy(graph), "destroy graph");
        check(cudaStreamDestroy(stream), "destroy graph stream");

        std::vector<std::int8_t> ref_a(k), ref_b(k), pair_a(k), pair_b(k);
        float ref_scale_a = 0.0f, ref_scale_b = 0.0f, pair_scale_a = 0.0f, pair_scale_b = 0.0f;
        check(cudaMemcpy(ref_a.data(), d_ref_a, k, cudaMemcpyDeviceToHost), "copy reference activation A");
        check(cudaMemcpy(ref_b.data(), d_ref_b, k, cudaMemcpyDeviceToHost), "copy reference activation B");
        check(cudaMemcpy(pair_a.data(), d_pair_a, k, cudaMemcpyDeviceToHost), "copy paired activation A");
        check(cudaMemcpy(pair_b.data(), d_pair_b, k, cudaMemcpyDeviceToHost), "copy paired activation B");
        check(cudaMemcpy(&ref_scale_a, d_ref_scale_a, sizeof(float), cudaMemcpyDeviceToHost), "copy reference scale A");
        check(cudaMemcpy(&ref_scale_b, d_ref_scale_b, sizeof(float), cudaMemcpyDeviceToHost), "copy reference scale B");
        check(cudaMemcpy(&pair_scale_a, d_pair_scale_a, sizeof(float), cudaMemcpyDeviceToHost), "copy paired scale A");
        check(cudaMemcpy(&pair_scale_b, d_pair_scale_b, sizeof(float), cudaMemcpyDeviceToHost), "copy paired scale B");
        if (ref_a != pair_a || ref_b != pair_b ||
            std::memcmp(&ref_scale_a, &pair_scale_a, sizeof(float)) != 0 ||
            std::memcmp(&ref_scale_b, &pair_scale_b, sizeof(float)) != 0) {
            throw std::runtime_error("paired transform differs from two independent transforms");
        }

        cudaEvent_t start{}, stop{};
        check(cudaEventCreate(&start), "create start event");
        check(cudaEventCreate(&stop), "create stop event");
        constexpr int iterations = 200;
        check(cudaEventRecord(start), "record reference start");
        for (int i = 0; i < iterations; ++i) run_reference();
        check(cudaEventRecord(stop), "record reference stop");
        check(cudaEventSynchronize(stop), "wait for reference timing");
        float reference_ms = 0.0f;
        check(cudaEventElapsedTime(&reference_ms, start, stop), "measure reference transforms");
        check(cudaEventRecord(start), "record paired start");
        for (int i = 0; i < iterations; ++i) run_paired();
        check(cudaEventRecord(stop), "record paired stop");
        check(cudaEventSynchronize(stop), "wait for paired timing");
        float paired_ms = 0.0f;
        check(cudaEventElapsedTime(&paired_ms, start, stop), "measure paired transform");
        std::cout << "transform_us_per_pair reference=" << (reference_ms * 1000.0f / iterations)
                  << " paired=" << (paired_ms * 1000.0f / iterations) << '\n';
        check(cudaEventDestroy(start), "destroy start event");
        check(cudaEventDestroy(stop), "destroy stop event");

        cudaFree(d_input);
        cudaFree(d_suh_a);
        cudaFree(d_suh_b);
        cudaFree(d_ref_a);
        cudaFree(d_ref_b);
        cudaFree(d_pair_a);
        cudaFree(d_pair_b);
        cudaFree(d_ref_scale_a);
        cudaFree(d_ref_scale_b);
        cudaFree(d_pair_scale_a);
        cudaFree(d_pair_scale_b);
        std::cout << "EXL3_W8A8_DUAL_TRANSFORM_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXL3_W8A8_DUAL_TRANSFORM_TEST_STATUS: FAIL: " << e.what() << '\n';
        return 1;
    }
}

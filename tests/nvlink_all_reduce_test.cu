#include "homeengine/nvlink_all_reduce.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct RankBuffers {
    int device = 0;
    __nv_bfloat16* input = nullptr;
    __nv_bfloat16* gather_input = nullptr;
    __nv_bfloat16* output = nullptr;
    __nv_bfloat16* residual = nullptr;
    __nv_bfloat16* norm = nullptr;
    cudaStream_t stream = nullptr;

    RankBuffers(int id, std::size_t elements) : device(id) {
        check(cudaSetDevice(device), "set test device");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create test stream");
        check(cudaMalloc(&input, elements * sizeof(__nv_bfloat16)), "allocate test input");
        check(cudaMalloc(&gather_input, elements * sizeof(__nv_bfloat16)), "allocate AllGather input");
        check(cudaMalloc(&output, elements * sizeof(__nv_bfloat16)), "allocate test output");
        check(cudaMalloc(&residual, elements * sizeof(__nv_bfloat16)), "allocate test residual");
        check(cudaMalloc(&norm, 5120 * sizeof(__nv_bfloat16)), "allocate test norm");
    }

    ~RankBuffers() {
        (void)cudaSetDevice(device);
        (void)cudaDeviceSynchronize();
        if (norm) (void)cudaFree(norm);
        if (residual) (void)cudaFree(residual);
        if (output) (void)cudaFree(output);
        if (gather_input) (void)cudaFree(gather_input);
        if (input) (void)cudaFree(input);
        if (stream) (void)cudaStreamDestroy(stream);
    }
};

void check_results(const std::array<std::vector<__nv_bfloat16>, 2>& actual,
                   const std::array<std::vector<__nv_bfloat16>, 2>& source,
                   const std::array<std::vector<__nv_bfloat16>, 2>& residual,
                   const std::vector<__nv_bfloat16>& norm,
                   int tokens,
                   bool fused) {
    constexpr int hidden = 5120;
    for (int token = 0; token < tokens; ++token) {
        float square_sum = 0.0f;
        std::vector<float> sums(static_cast<std::size_t>(hidden));
        for (int col = 0; col < hidden; ++col) {
            float sum = __bfloat162float(source[0][static_cast<std::size_t>(token) * hidden + col]) +
                        __bfloat162float(source[1][static_cast<std::size_t>(token) * hidden + col]);
            if (fused) sum += __bfloat162float(residual[0][static_cast<std::size_t>(token) * hidden + col]);
            sums[static_cast<std::size_t>(col)] = sum;
            if (fused) square_sum = std::fma(sum, sum, square_sum);
        }
        const float inv_rms = fused ? 1.0f / std::sqrt(square_sum / hidden + 1e-6f) : 1.0f;
        for (int col = 0; col < hidden; ++col) {
            float value = sums[static_cast<std::size_t>(col)];
            if (fused) value *= inv_rms * (1.0f + __bfloat162float(norm[static_cast<std::size_t>(col)]));
            const __nv_bfloat16 expected = __float2bfloat16_rn(value);
            for (int rank = 0; rank < 2; ++rank) {
                const auto index = static_cast<std::size_t>(token) * hidden + col;
                const float error = std::abs(__bfloat162float(actual[static_cast<std::size_t>(rank)][index]) -
                                             __bfloat162float(expected));
                if (error > 0.04f) throw std::runtime_error("AllReduce output exceeded BF16 reference tolerance");
                if (std::memcmp(&actual[0][index], &actual[1][index], sizeof(__nv_bfloat16)) != 0)
                    throw std::runtime_error("AllReduce ranks produced different BF16 results");
            }
        }
    }
}

}  // namespace

int main() {
    try {
        constexpr int hidden = 5120;
        constexpr int tokens = 2;
        const std::size_t elements = static_cast<std::size_t>(hidden) * tokens;
        std::array<std::vector<__nv_bfloat16>, 2> source{
            std::vector<__nv_bfloat16>(elements), std::vector<__nv_bfloat16>(elements)};
        std::array<std::vector<__nv_bfloat16>, 2> gather_source{
            std::vector<__nv_bfloat16>(elements / 2), std::vector<__nv_bfloat16>(elements / 2)};
        std::array<std::vector<__nv_bfloat16>, 2> residual{
            std::vector<__nv_bfloat16>(elements), std::vector<__nv_bfloat16>(elements)};
        std::vector<__nv_bfloat16> norm(hidden);
        for (std::size_t i = 0; i < elements; ++i) {
            source[0][i] = __float2bfloat16_rn(std::sin(static_cast<float>(i) * 0.001f));
            source[1][i] = __float2bfloat16_rn(std::cos(static_cast<float>(i) * 0.002f));
            residual[0][i] = residual[1][i] = __float2bfloat16_rn(0.1f * std::sin(static_cast<float>(i) * 0.003f));
        }
        for (int rank = 0; rank < 2; ++rank) {
            for (int token = 0; token < tokens; ++token) {
                std::copy_n(source[static_cast<std::size_t>(rank)].begin() +
                                static_cast<std::size_t>(token) * hidden,
                            hidden / 2,
                            gather_source[static_cast<std::size_t>(rank)].begin() +
                                static_cast<std::size_t>(token) * (hidden / 2));
            }
        }
        for (int i = 0; i < hidden; ++i) norm[static_cast<std::size_t>(i)] =
            __float2bfloat16_rn(0.02f * std::cos(static_cast<float>(i) * 0.01f));

        std::array<RankBuffers*, 2> buffers{};
        auto rank0 = std::make_unique<RankBuffers>(0, elements);
        auto rank1 = std::make_unique<RankBuffers>(1, elements);
        buffers = {rank0.get(), rank1.get()};
        for (int rank = 0; rank < 2; ++rank) {
            auto& b = *buffers[static_cast<std::size_t>(rank)];
            check(cudaMemcpy(b.input, source[static_cast<std::size_t>(rank)].data(), elements * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice), "copy test input");
            check(cudaMemcpy(b.gather_input, gather_source[static_cast<std::size_t>(rank)].data(),
                             elements / 2 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy AllGather input");
            check(cudaMemcpy(b.residual, residual[static_cast<std::size_t>(rank)].data(), elements * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice), "copy test residual");
            check(cudaMemcpy(b.norm, norm.data(), hidden * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy test norm");
        }

        homeengine::cuda::NvlinkAllReduceBf16 all_reduce({{0, 1}, hidden, 0, 4, 128});
        const std::array<const void*, 2> inputs{rank0->input, rank1->input};
        const std::array<void*, 2> outputs{rank0->output, rank1->output};
        const std::array<cudaStream_t, 2> streams{rank0->stream, rank1->stream};
        const std::array<const void*, 2> residuals{rank0->residual, rank1->residual};
        const std::array<const void*, 2> norms{rank0->norm, rank1->norm};
        all_reduce.all_reduce(inputs, outputs, tokens, streams, residuals, norms);
        for (auto* b : buffers) {
            check(cudaSetDevice(b->device), "set result device");
            check(cudaStreamSynchronize(b->stream), "wait for first AllReduce");
        }
        std::array<std::vector<__nv_bfloat16>, 2> actual{
            std::vector<__nv_bfloat16>(elements), std::vector<__nv_bfloat16>(elements)};
        for (int rank = 0; rank < 2; ++rank) {
            auto& b = *buffers[static_cast<std::size_t>(rank)];
            check(cudaSetDevice(b.device), "set result device");
            check(cudaMemcpy(actual[static_cast<std::size_t>(rank)].data(), b.output,
                             elements * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy AllReduce output");
        }
        check_results(actual, source, residual, norm, tokens, true);

        const std::array<const void*, 2> gather_inputs{rank0->gather_input, rank1->gather_input};
        all_reduce.all_gather(gather_inputs, outputs, tokens, hidden / 2, streams);
        for (auto* b : buffers) {
            check(cudaSetDevice(b->device), "select AllGather result device");
            check(cudaStreamSynchronize(b->stream), "wait for AllGather");
        }
        for (int rank = 0; rank < 2; ++rank) {
            auto& b = *buffers[static_cast<std::size_t>(rank)];
            check(cudaSetDevice(b.device), "select AllGather output device");
            check(cudaMemcpy(actual[static_cast<std::size_t>(rank)].data(), b.output,
                             elements * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy AllGather output");
        }
        for (std::size_t i = 0; i < elements; ++i) {
            const int token = static_cast<int>(i / hidden);
            const int column = static_cast<int>(i % hidden);
            const auto& expected = source[static_cast<std::size_t>(column / (hidden / 2))]
                                         [static_cast<std::size_t>(token) * hidden + column % (hidden / 2)];
            for (int rank = 0; rank < 2; ++rank) {
                const auto& value = actual[static_cast<std::size_t>(rank)][i];
                if (std::memcmp(&value, &expected, sizeof(__nv_bfloat16)) != 0)
                    throw std::runtime_error("AllGather mismatch rank=" + std::to_string(rank) +
                        " index=" + std::to_string(i) + " got=" +
                        std::to_string(__bfloat162float(value)) + " expected=" +
                        std::to_string(__bfloat162float(expected)));
            }
        }

        // Capture one rank-local graph per device and replay it repeatedly. The
        // device-side counters must advance on replay without host-side resets.
        std::array<cudaGraph_t, 2> graphs{};
        std::array<cudaGraphExec_t, 2> execs{};
        check(cudaSetDevice(0), "select rank 0 for graph capture");
        check(cudaStreamBeginCapture(rank0->stream, cudaStreamCaptureModeThreadLocal), "begin rank 0 graph capture");
        check(cudaSetDevice(1), "select rank 1 for graph capture");
        check(cudaStreamBeginCapture(rank1->stream, cudaStreamCaptureModeThreadLocal), "begin rank 1 graph capture");
        all_reduce.all_reduce(inputs, outputs, tokens, streams, residuals, norms);
        check(cudaSetDevice(0), "select rank 0 to end graph capture");
        check(cudaStreamEndCapture(rank0->stream, &graphs[0]), "end rank 0 graph capture");
        check(cudaSetDevice(1), "select rank 1 to end graph capture");
        check(cudaStreamEndCapture(rank1->stream, &graphs[1]), "end rank 1 graph capture");
        check(cudaSetDevice(0), "select rank 0 for graph instantiate");
        check(cudaGraphInstantiate(&execs[0], graphs[0], nullptr, nullptr, 0), "instantiate rank 0 graph");
        check(cudaSetDevice(1), "select rank 1 for graph instantiate");
        check(cudaGraphInstantiate(&execs[1], graphs[1], nullptr, nullptr, 0), "instantiate rank 1 graph");

        for (int replay = 0; replay < 4; ++replay) {
            check(cudaSetDevice(0), "launch rank 0 graph");
            check(cudaGraphLaunch(execs[0], rank0->stream), "launch rank 0 graph");
            check(cudaSetDevice(1), "launch rank 1 graph");
            check(cudaGraphLaunch(execs[1], rank1->stream), "launch rank 1 graph");
        }
        for (auto* b : buffers) {
            check(cudaSetDevice(b->device), "select graph result device");
            check(cudaStreamSynchronize(b->stream), "wait for graph replay");
        }
        for (int rank = 0; rank < 2; ++rank) {
            auto& b = *buffers[static_cast<std::size_t>(rank)];
            check(cudaSetDevice(b.device), "select graph output device");
            check(cudaMemcpy(actual[static_cast<std::size_t>(rank)].data(), b.output,
                             elements * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy graph output");
        }
        check_results(actual, source, residual, norm, tokens, true);

        for (int rank = 0; rank < 2; ++rank) {
            check(cudaSetDevice(rank), "select device to destroy graph");
            check(cudaGraphExecDestroy(execs[static_cast<std::size_t>(rank)]), "destroy graph executable");
            check(cudaGraphDestroy(graphs[static_cast<std::size_t>(rank)]), "destroy graph");
        }
        std::cout << "NVLINK_ALL_REDUCE_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "NVLINK_ALL_REDUCE_TEST_STATUS: FAIL: " << e.what() << '\n';
        return 1;
    }
}

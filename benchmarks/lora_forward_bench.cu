// Cost of the LoRA delta at the shapes policy_s0001 produces on Qwen4-35B-A3B.
//
// The serving forward launches four deltas per full-attention layer, ten layers per token,
// so the per-step cost is 40 launches at the widths this table covers. Timed with CUDA
// events around a back-to-back batch of launches, so the figure includes launch overhead --
// which is the part that matters, since the arithmetic is tiny next to the EXL3 projection.
//
//   lora_forward_bench [device] [repeats]

#include "homeengine/lora_forward.hpp"
#include "homeengine/tensor.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using homeengine::cuda::cuda_check;

std::uint16_t bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

struct Shape {
    const char* name;
    int k;  // input width of one tensor-parallel rank
    int n;  // output width of one tensor-parallel rank
};

// The four self-attention projections as the TP=2 forward sees them: hidden 2048,
// 16 q heads and 2 kv heads of head_dim 256, so q is 2*16*256 wide in total and 8 heads
// wide per rank, k/v are 2*256 wide in total and 256 per rank, o takes 8*256 in and gives
// the hidden state back.
constexpr Shape kShapes[] = {
    {"q_proj", 2048, 4096},
    {"k_proj", 2048, 256},
    {"v_proj", 2048, 256},
    {"o_proj", 2048, 2048},
};
constexpr int kRank = 32;
constexpr int kLayers = 10;

void* upload(const std::vector<std::uint16_t>& host, int device) {
    void* device_ptr = nullptr;
    cuda_check(cudaSetDevice(device), "setDevice");
    cuda_check(cudaMalloc(&device_ptr, host.size() * sizeof(std::uint16_t)), "cudaMalloc");
    cuda_check(cudaMemcpy(device_ptr, host.data(), host.size() * sizeof(std::uint16_t),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy");
    return device_ptr;
}

// Times one shape in isolation so a slow projection cannot hide behind a cheap one.
double time_shape(int m, int repeats, int device, const Shape& shape, int& out_launches) {
    std::vector<std::uint16_t> xh(static_cast<std::size_t>(m) * shape.k);
    for (std::size_t i = 0; i < xh.size(); ++i) xh[i] = bf16(0.02f * static_cast<float>(i % 37));
    std::vector<std::uint16_t> ah(static_cast<std::size_t>(kRank) * shape.k);
    for (std::size_t i = 0; i < ah.size(); ++i) ah[i] = bf16(0.01f * static_cast<float>(i % 53));
    std::vector<std::uint16_t> bh(static_cast<std::size_t>(kRank) * shape.n);
    for (std::size_t i = 0; i < bh.size(); ++i) bh[i] = bf16(0.03f * static_cast<float>(i % 41));
    std::vector<std::uint16_t> yh(static_cast<std::size_t>(m) * shape.n);
    void* x = upload(xh, device);
    void* a = upload(ah, device);
    void* b = upload(bh, device);
    void* y = upload(yh, device);
    float* scratch = nullptr;
    cuda_check(cudaMalloc(&scratch, 64ull * 16ull * kRank * sizeof(float)), "cudaMalloc(scratch)");

    homeengine::cuda::CudaStream stream(device);
    // CudaEvent is created timing-disabled for the engine's own bookkeeping, so the bench
    // makes its own timing events.
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cuda_check(cudaEventCreate(&start), "cudaEventCreate");
    cuda_check(cudaEventCreate(&stop), "cudaEventCreate");
    // Warm the path so the first timed batch does not pay one-off setup.
    for (int i = 0; i < 200; ++i)
        homeengine::lora::launch_lora_delta(x, a, b, y, m, shape.n, shape.k, kRank, 1.0f, false,
                                            scratch, stream.get());
    cuda_check(cudaStreamSynchronize(stream.get()), "warmup sync");

    cuda_check(cudaEventRecord(start, stream.get()), "record start");
    for (int repeat = 0; repeat < repeats; ++repeat)
        homeengine::lora::launch_lora_delta(x, a, b, y, m, shape.n, shape.k, kRank, 1.0f, false,
                                            scratch, stream.get());
    cuda_check(cudaEventRecord(stop, stream.get()), "record stop");
    cuda_check(cudaStreamSynchronize(stream.get()), "timed sync");
    float millis = 0.0f;
    cuda_check(cudaEventElapsedTime(&millis, start, stop), "elapsed");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    out_launches = repeats;
    const double micros = static_cast<double>(millis) * 1000.0 / static_cast<double>(repeats);
    cudaFree(x);
    cudaFree(a);
    cudaFree(b);
    cudaFree(y);
    cudaFree(scratch);
    return micros;
}

}  // namespace

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    const int repeats = argc > 2 ? std::max(1, std::atoi(argv[2])) : 200;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= device) {
        std::fprintf(stderr, "lora_forward_bench: no CUDA device %d\n", device);
        return 2;
    }
    cudaFree(nullptr);

    char name[256] = {0};
    cudaDeviceProp properties{};
    cudaGetDeviceProperties(&properties, device);
    std::snprintf(name, sizeof(name), "%s", properties.name);
    std::printf("device=%d name=%s repeats=%d rank=%d layers=%d\n", device, name, repeats, kRank,
                kLayers);
    std::printf("%5s %10s %10s %10s %10s %14s\n", "m", "q_proj", "k_proj", "v_proj", "o_proj",
                "us/decode-step");
    std::printf("%5s %10s %10s %10s %10s %14s\n", "", "us", "us", "us", "us", "(40 launches)");

    for (int m : {1, 2, 4, 8, 128, 256}) {
        double per_step = 0.0;
        double per_shape[4] = {0, 0, 0, 0};
        for (int s = 0; s < 4; ++s) {
            int launches = 0;
            per_shape[s] = time_shape(m, repeats, device, kShapes[s], launches);
            // Ten full-attention layers per token, each projecting four ways.
            per_step += per_shape[s] * kLayers;
        }
        std::printf("%5d %10.2f %10.2f %10.2f %10.2f %14.2f\n", m, per_shape[0], per_shape[1],
                    per_shape[2], per_shape[3], per_step);
    }
    std::printf("LORA_FORWARD_BENCH: DONE\n");
    return 0;
}

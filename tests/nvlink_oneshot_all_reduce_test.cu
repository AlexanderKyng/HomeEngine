// Correctness and robustness of the two-rank one-shot NVLink AllReduce.
//
// The suite checks three things the engine depends on: both ranks must publish
// bit-identical BF16 results, those results must match an FP32 reference with
// the exact rounding sequence the engine's collective applies, and repeated use
// (thousands of back-to-back collectives, hundreds of graph replays) must not
// drift the device-side sequence counters or overwrite a slot still in use.
//
// The reference depends on which of the engine's collective variants handles a
// given shape, so the suite derives it with the same rule the library uses
// instead of assuming a single rounding order.
#include "homeengine/nvlink_all_reduce.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

constexpr int kHidden = 2048;
constexpr int kHcCount = 4;
constexpr int kMaxTokens = 2048;

enum class Epilogue { Plain, Residual, Inject };
enum class Variant { Fused, Packet };

// Which rounding an epilogue sees. A residual without hyper-connection weights
// never qualifies for a fused variant, so it keeps the FP32 sum intact until the
// single final rounding; every other shape rounds the sum to BF16 first, which is
// what both the engine's small and bulk paths do.
Variant variant_for(int tokens, Epilogue epilogue) {
    (void)tokens;
    return epilogue == Epilogue::Residual ? Variant::Packet : Variant::Fused;
}

// Deterministic pseudo-random BF16 payload that includes negatives, zeros and
// small magnitudes, so ordering and rounding mistakes surface.
__nv_bfloat16 pattern(int seed, int index) {
    std::uint32_t state = static_cast<std::uint32_t>(index) * 2654435761u ^
                          static_cast<std::uint32_t>(seed) * 40503u;
    state ^= state >> 15;
    state *= 2246822519u;
    state ^= state >> 13;
    const int sign = (state & 1u) ? -1 : 1;
    const int magnitude = static_cast<int>((state >> 8) % 2001u) - 1000;
    if (magnitude == 0) return __float2bfloat16_rn(0.0f);
    return __float2bfloat16_rn(static_cast<float>(sign * magnitude) / 512.0f);
}

struct Device {
    int id = 0;
    cudaStream_t stream = nullptr;
    __nv_bfloat16* input = nullptr;
    __nv_bfloat16* residual = nullptr;
    __nv_bfloat16* inject = nullptr;
    __nv_bfloat16* output = nullptr;

    Device(int device, std::size_t elements) : id(device) {
        check(cudaSetDevice(id), "select device");
        const std::size_t hc_elements = elements * static_cast<std::size_t>(kHcCount);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        check(cudaMalloc(&input, elements * sizeof(__nv_bfloat16)), "allocate input");
        check(cudaMalloc(&residual, hc_elements * sizeof(__nv_bfloat16)), "allocate residual");
        check(cudaMalloc(&inject, hc_elements * sizeof(__nv_bfloat16)), "allocate inject");
        check(cudaMalloc(&output, hc_elements * sizeof(__nv_bfloat16)), "allocate output");
    }

    ~Device() {
        (void)cudaSetDevice(id);
        (void)cudaDeviceSynchronize();
        (void)cudaFree(input);
        (void)cudaFree(residual);
        (void)cudaFree(inject);
        (void)cudaFree(output);
        (void)cudaStreamDestroy(stream);
    }

    // Fills every buffer from a seed so a fresh run cannot inherit a previous
    // shape's leftover payload in the slots it does not cover.
    void upload(int tokens, int seed) {
        const std::size_t elements = static_cast<std::size_t>(tokens) * kHidden;
        const std::size_t hc_elements = elements * static_cast<std::size_t>(kHcCount);
        std::vector<__nv_bfloat16> host_input(elements);
        std::vector<__nv_bfloat16> host_hc(hc_elements);
        for (std::size_t i = 0; i < elements; ++i) host_input[i] = pattern(id + seed, static_cast<int>(i));
        // The residual and the hyper-connection weights are replicated: both
        // ranks must start from the same values or the replicas legitimately
        // diverge. Only the input shard is rank-dependent.
        for (std::size_t i = 0; i < hc_elements; ++i) {
            const float raw = __bfloat162float(pattern(seed + 1000, static_cast<int>(i) + 100000));
            // Small weights keep the injected term where BF16 rounding is visible.
            host_hc[i] = __float2bfloat16_rn(0.03f * raw);
        }
        // Everything goes through this rank's non-blocking stream: the legacy
        // default stream does not order itself against non-blocking streams, so a
        // synchronous memset here could land after the collective it precedes.
        check(cudaSetDevice(id), "select device for upload");
        check(cudaMemcpyAsync(input, host_input.data(), elements * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice, stream),
              "upload input");
        check(cudaMemcpyAsync(residual, host_hc.data(), hc_elements * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice, stream),
              "upload residual");
        check(cudaMemcpyAsync(inject, host_hc.data(), hc_elements * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice, stream),
              "upload inject weights");
        check(cudaMemsetAsync(output, 0x7f, hc_elements * sizeof(__nv_bfloat16), stream),
              "clear output");
        check(cudaStreamSynchronize(stream), "drain upload");
    }

    void read(std::vector<__nv_bfloat16>& dst, const __nv_bfloat16* src, std::size_t count) {
        check(cudaSetDevice(id), "select device for readback");
        dst.resize(count);
        check(cudaMemcpyAsync(dst.data(), src, count * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost, stream),
              "read back buffer");
        check(cudaStreamSynchronize(stream), "drain readback");
    }
};

__nv_bfloat16 bf16(float value) { return __float2bfloat16_rn(value); }

// Mirrors the engine's collective arithmetic for the dispatched variant.
std::vector<__nv_bfloat16> reference(const std::array<std::vector<__nv_bfloat16>, 2>& inputs,
                                     const std::vector<__nv_bfloat16>& residual,
                                     const std::vector<__nv_bfloat16>& inject,
                                     int tokens, Epilogue epilogue, Variant variant) {
    const std::size_t elements = static_cast<std::size_t>(tokens) * kHidden;
    const bool hc = epilogue == Epilogue::Inject;
    const bool fused_residual = epilogue != Epilogue::Plain;
    const bool packet = variant == Variant::Packet;
    std::vector<__nv_bfloat16> out(elements * (hc ? static_cast<std::size_t>(kHcCount) : 1u));
    for (std::size_t element = 0; element < elements; ++element) {
        // Rank order: rank0's operand first, so both replicas round identically.
        const float sum = __bfloat162float(inputs[0][element]) + __bfloat162float(inputs[1][element]);
        // The packet kernel keeps the sum in FP32 through the residual add; the
        // small and bulk variants round it to BF16 first.
        const float rounded = packet ? sum : __bfloat162float(bf16(sum));
        if (!hc) {
            out[element] =
                bf16(fused_residual ? rounded + __bfloat162float(residual[element]) : rounded);
            continue;
        }
        const std::size_t row = element / kHidden;
        const std::size_t column = element % kHidden;
        for (int stream = 0; stream < kHcCount; ++stream) {
            const std::size_t weight = row * kHcCount + static_cast<std::size_t>(stream);
            const std::size_t target = weight * kHidden + column;
            const float injected = __bfloat162float(bf16(rounded * __bfloat162float(inject[weight])));
            out[target] = bf16(__bfloat162float(residual[target]) + injected);
        }
    }
    return out;
}

void launch(homeengine::cuda::NvlinkAllReduceBf16& comm, const std::array<Device*, 2>& devices,
            int tokens, Epilogue epilogue) {
    const bool hc = epilogue == Epilogue::Inject;
    const bool with_residual = epilogue != Epilogue::Plain;
    for (int rank = 0; rank < 2; ++rank) {
        Device& device = *devices[static_cast<std::size_t>(rank)];
        check(cudaSetDevice(device.id), "select device for collective");
        comm.all_reduce_rank(rank, device.input, device.output, tokens, device.stream,
                             with_residual ? device.residual : nullptr, nullptr, 1e-6f, nullptr,
                             hc ? device.inject : nullptr, hc ? kHcCount : 0);
    }
}

std::array<std::vector<__nv_bfloat16>, 2> download(const std::array<Device*, 2>& devices,
                                                   std::size_t elements) {
    std::array<std::vector<__nv_bfloat16>, 2> results;
    for (int rank = 0; rank < 2; ++rank) {
        Device& device = *devices[static_cast<std::size_t>(rank)];
        check(cudaSetDevice(device.id), "select device for download");
        check(cudaStreamSynchronize(device.stream), "wait for collective");
        device.read(results[static_cast<std::size_t>(rank)], device.output, elements);
    }
    return results;
}

// Both replicas must agree bit for bit, and both must match the reference.
void verify(const std::array<std::vector<__nv_bfloat16>, 2>& actual,
            const std::vector<__nv_bfloat16>& expected, const std::string& label) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(&actual[0][i], &actual[1][i], sizeof(__nv_bfloat16)) != 0) {
            throw std::runtime_error(label + ": replicas differ at index " + std::to_string(i) +
                                     " (" + std::to_string(__bfloat162float(actual[0][i])) + " vs " +
                                     std::to_string(__bfloat162float(actual[1][i])) + ")");
        }
        if (std::memcmp(&actual[0][i], &expected[i], sizeof(__nv_bfloat16)) != 0) {
            throw std::runtime_error(label + ": rank0 differs from reference at index " +
                                     std::to_string(i) + " (" +
                                     std::to_string(__bfloat162float(actual[0][i])) + " vs " +
                                     std::to_string(__bfloat162float(expected[i])) + ")");
        }
    }
}

// Reads back the buffers a given epilogue consumes and builds the reference.
void prepare_reference(const std::array<Device*, 2>& devices, int tokens, Epilogue epilogue,
                       std::array<std::vector<__nv_bfloat16>, 2>& inputs,
                       std::vector<__nv_bfloat16>& residual,
                       std::vector<__nv_bfloat16>& inject) {
    const bool hc = epilogue == Epilogue::Inject;
    const bool with_residual = epilogue != Epilogue::Plain;
    const std::size_t payload = static_cast<std::size_t>(tokens) * kHidden;
    const std::size_t elements = payload * (hc ? static_cast<std::size_t>(kHcCount) : 1u);
    for (int rank = 0; rank < 2; ++rank) {
        Device& device = *devices[static_cast<std::size_t>(rank)];
        device.read(inputs[static_cast<std::size_t>(rank)], device.input, payload);
        if (with_residual) device.read(residual, device.residual, elements);
        if (hc) device.read(inject, device.inject, elements);
    }
}

void run_shape_suite(homeengine::cuda::NvlinkAllReduceBf16& comm,
                     const std::array<Device*, 2>& devices) {
    for (const Epilogue epilogue : {Epilogue::Plain, Epilogue::Residual, Epilogue::Inject}) {
        for (const int tokens : {1, 2, 3, 4, 7, 16, 17, 64, 256, 1024, 2048}) {
            const bool hc = epilogue == Epilogue::Inject;
            const std::size_t elements = static_cast<std::size_t>(tokens) * kHidden *
                                         (hc ? static_cast<std::size_t>(kHcCount) : 1u);
            for (int rank = 0; rank < 2; ++rank) {
                devices[static_cast<std::size_t>(rank)]->upload(tokens, tokens);
            }
            launch(comm, devices, tokens, epilogue);
            const auto actual = download(devices, elements);

            std::array<std::vector<__nv_bfloat16>, 2> inputs;
            std::vector<__nv_bfloat16> residual;
            std::vector<__nv_bfloat16> inject;
            prepare_reference(devices, tokens, epilogue, inputs, residual, inject);
            const auto expected =
                reference(inputs, residual, inject, tokens, epilogue, variant_for(tokens, epilogue));
            const char* name = epilogue == Epilogue::Plain
                                   ? "plain"
                                   : (epilogue == Epilogue::Residual ? "residual" : "hc-inject");
            verify(actual, expected,
                   std::string("tokens=") + std::to_string(tokens) + " epilogue=" + name);
        }
    }
    std::cout << "  shapes: PASS\n";
}

// Thousands of back-to-back collectives: any counter drift or stale-slot read
// shows up as a mismatch long before the loop ends.
void run_stress_suite(homeengine::cuda::NvlinkAllReduceBf16& comm,
                      const std::array<Device*, 2>& devices) {
    constexpr int kIterations = 2000;
    const int tokens = 1;
    const std::size_t elements = static_cast<std::size_t>(tokens) * kHidden * kHcCount;
    devices[0]->upload(tokens, 11);
    devices[1]->upload(tokens, 11);

    std::array<std::vector<__nv_bfloat16>, 2> inputs;
    std::vector<__nv_bfloat16> residual;
    std::vector<__nv_bfloat16> inject;
    prepare_reference(devices, tokens, Epilogue::Inject, inputs, residual, inject);
    const auto expected =
        reference(inputs, residual, inject, tokens, Epilogue::Inject,
                  variant_for(tokens, Epilogue::Inject));

    for (int iteration = 0; iteration < kIterations; ++iteration) {
        launch(comm, devices, tokens, Epilogue::Inject);
        if ((iteration + 1) % 250 != 0) continue;
        const auto actual = download(devices, elements);
        verify(actual, expected, "stress iteration " + std::to_string(iteration + 1));
    }
    std::cout << "  stress: PASS (" << kIterations << " consecutive collectives)\n";
}

// Graph replay: the sequence counters must advance on the device, and the slot
// parity must keep a replay from overwriting payload its peer still needs.
void run_graph_suite(homeengine::cuda::NvlinkAllReduceBf16& comm,
                     const std::array<Device*, 2>& devices) {
    constexpr int kCaptured = 40;
    constexpr int kReplays = 500;
    const int tokens = 1;
    const std::size_t elements = static_cast<std::size_t>(tokens) * kHidden * kHcCount;
    devices[0]->upload(tokens, 21);
    devices[1]->upload(tokens, 21);

    for (int warm = 0; warm < 4; ++warm) launch(comm, devices, tokens, Epilogue::Inject);
    for (Device* device : devices) {
        check(cudaSetDevice(device->id), "select device for graph sync");
        check(cudaStreamSynchronize(device->stream), "drain warmup");
    }

    // Both ranks must be captured in the same pass. Capturing one rank while the
    // other runs for real would advance only one device-side counter and leave
    // the pair permanently out of step.
    std::array<cudaGraph_t, 2> graphs{};
    std::array<cudaGraphExec_t, 2> execs{};
    for (int rank = 0; rank < 2; ++rank) {
        Device& device = *devices[static_cast<std::size_t>(rank)];
        check(cudaSetDevice(device.id), "select device for capture");
        check(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal),
              "begin capture");
    }
    for (int call = 0; call < kCaptured; ++call) launch(comm, devices, tokens, Epilogue::Inject);
    // Both streams must leave capture before either graph is instantiated.
    for (int rank = 0; rank < 2; ++rank) {
        Device& device = *devices[static_cast<std::size_t>(rank)];
        check(cudaSetDevice(device.id), "select device to finish capture");
        check(cudaStreamEndCapture(device.stream, &graphs[static_cast<std::size_t>(rank)]),
              "end capture");
    }
    for (int rank = 0; rank < 2; ++rank) {
        Device& device = *devices[static_cast<std::size_t>(rank)];
        check(cudaSetDevice(device.id), "select device to instantiate");
        check(cudaGraphInstantiate(&execs[static_cast<std::size_t>(rank)],
                                   graphs[static_cast<std::size_t>(rank)], nullptr, nullptr, 0),
              "instantiate graph");
    }

    std::array<std::vector<__nv_bfloat16>, 2> inputs;
    std::vector<__nv_bfloat16> residual;
    std::vector<__nv_bfloat16> inject;
    prepare_reference(devices, tokens, Epilogue::Inject, inputs, residual, inject);
    const auto expected =
        reference(inputs, residual, inject, tokens, Epilogue::Inject,
                  variant_for(tokens, Epilogue::Inject));

    for (int replay = 0; replay < kReplays; ++replay) {
        for (int rank = 0; rank < 2; ++rank) {
            Device& device = *devices[static_cast<std::size_t>(rank)];
            check(cudaSetDevice(device.id), "select device for replay");
            check(cudaGraphLaunch(execs[static_cast<std::size_t>(rank)], device.stream),
                  "launch graph");
        }
    }
    const auto actual = download(devices, elements);
    verify(actual, expected,
           "graph replay of " + std::to_string(kReplays) + " x " + std::to_string(kCaptured));

    for (int rank = 0; rank < 2; ++rank) {
        check(cudaSetDevice(devices[static_cast<std::size_t>(rank)]->id),
              "select device to destroy");
        check(cudaGraphExecDestroy(execs[static_cast<std::size_t>(rank)]), "destroy graph exec");
        check(cudaGraphDestroy(graphs[static_cast<std::size_t>(rank)]), "destroy graph");
    }
    std::cout << "  graph replay: PASS (" << kReplays << " replays x " << kCaptured
              << " collectives)\n";
}

}  // namespace

int main() {
    try {
        const char* value = std::getenv("HOMEENGINE_CUSTOM_ALLREDUCE");
        const bool custom = value != nullptr && std::strcmp(value, "0") != 0;
        std::cout << "two-rank one-shot AllReduce suite, custom_path=" << (custom ? 1 : 0) << "\n";

        const std::size_t elements = static_cast<std::size_t>(kMaxTokens) * kHidden;
        auto rank0 = std::make_unique<Device>(0, elements);
        auto rank1 = std::make_unique<Device>(1, elements);
        const std::array<Device*, 2> devices{rank0.get(), rank1.get()};

        homeengine::cuda::NvlinkAllReduceBf16 comm({{0, 1}, kHidden, 0, kMaxTokens, 128});
        run_shape_suite(comm, devices);
        run_stress_suite(comm, devices);
        run_graph_suite(comm, devices);
        std::cout << "NVLINK_ONESHOT_ALL_REDUCE_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "NVLINK_ONESHOT_ALL_REDUCE_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}

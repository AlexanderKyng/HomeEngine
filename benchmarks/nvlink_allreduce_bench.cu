// Two-GPU NVLink AllReduce microbenchmark and ceiling probe.
//
// The engine issues 80 dependent two-rank AllReduces per forward pass, so this
// tool answers two questions the engine cannot answer on its own: how fast the
// raw link can move a given payload, and how fast the engine's own collective
// path moves the same payload when 80 of them are issued back to back. Every
// number is reported per AllReduce in microseconds and as payload bytes per
// direction over time.
//
// One persistent thread owns each GPU, mirroring how the engine drives rank 1
// from its own launcher thread. Timing comes from CUDA events on both rank
// streams so host scheduling jitter cannot inflate a kernel measurement; the
// slower of the two ranks is reported because an AllReduce is complete only
// when both sides are.
//
// Usage: nvlink_allreduce_bench [--hidden 2048] [--reps 80] [--hc-count 4]
//                               [--only ceiling|kernel|ar|graph|isolated]
#include "homeengine/nvlink_all_reduce.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "FAILED %s: %s\n", operation, cudaGetErrorString(status));
        std::exit(1);
    }
}

struct Timing {
    double us_per_call = 0.0;
    double gbps_direction = 0.0;
};

Timing make_timing(double seconds, int calls, std::size_t payload_bytes) {
    Timing timing;
    if (calls <= 0 || seconds <= 0.0) return timing;
    timing.us_per_call = seconds / static_cast<double>(calls) * 1e6;
    timing.gbps_direction = static_cast<double>(payload_bytes) * static_cast<double>(calls) /
                            seconds / 1e9;
    return timing;
}

void print_header() {
    std::printf("%-28s %6s %10s %12s %10s %9s\n", "case", "M", "bytes", "us/call", "GB/s dir",
                "GB/s agg");
}

void print_row(const char* label, int tokens, std::size_t bytes, const Timing& timing) {
    std::printf("%-28s %6d %10zu %12.3f %10.2f %9.2f\n", label, tokens, bytes, timing.us_per_call,
                timing.gbps_direction, timing.gbps_direction * 2.0);
}

// One thread per GPU. Tasks are submitted from the main thread and both workers
// run them concurrently; run() returns only after both have executed it, which
// matters because the task is a temporary that dies with the call.
class RankWorkers {
public:
    RankWorkers() {
        for (int rank = 0; rank < 2; ++rank) {
            workers_[static_cast<std::size_t>(rank)] = std::thread([this, rank] { worker(rank); });
        }
    }

    ~RankWorkers() {
        stop_.store(true, std::memory_order_release);
        for (auto& worker_thread : workers_) worker_thread.join();
    }

    RankWorkers(const RankWorkers&) = delete;
    RankWorkers& operator=(const RankWorkers&) = delete;

    void run(const std::function<void(int)>& task) {
        task_ = &task;
        const int generation = issued_.fetch_add(1, std::memory_order_acq_rel) + 1;
        while (ack_[0].load(std::memory_order_acquire) < generation ||
               ack_[1].load(std::memory_order_acquire) < generation) {
            std::this_thread::yield();
        }
    }

private:
    void worker(int rank) {
        check(cudaSetDevice(rank), "select rank device");
        int handled = 0;
        while (true) {
            const int generation = issued_.load(std::memory_order_acquire);
            if (generation == handled) {
                if (stop_.load(std::memory_order_acquire)) return;
                std::this_thread::yield();
                continue;
            }
            if (stop_.load(std::memory_order_acquire)) return;
            (*task_)(rank);
            handled = generation;
            ack_[static_cast<std::size_t>(rank)].store(generation, std::memory_order_release);
        }
    }

    std::array<std::thread, 2> workers_{};
    const std::function<void(int)>* task_ = nullptr;
    std::atomic<int> issued_{0};
    std::array<std::atomic<int>, 2> ack_{};
    std::atomic<bool> stop_{false};
};

// ---------------------------------------------------------------------------
// Raw link probes: the write-only, read-only and read+write shapes an AllReduce
// can take. These bound what any implementation could reach on this pair.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void peer_store_u4(uint4* address, const uint4& value) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(address), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
                 : "memory");
}

__device__ __forceinline__ uint4 peer_load_u4(const uint4* address) {
    uint4 value;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ void store_stream_u4(uint4* address, const uint4& value) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(address), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
                 : "memory");
}

__device__ __forceinline__ void store_plain_u4(uint4* address, const uint4& value) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(address), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
                 : "memory");
}

// mode 0: write only (volatile), mode 1: read only, mode 2: interleaved read+write,
// mode 3: write the slice then read it back (the AllReduce shape),
// mode 4: write only with plain stores, mode 5: write only with streaming stores.
template <int kMode>
__global__ __launch_bounds__(256)
void probe_kernel(const uint4* __restrict__ local_src,
                  uint4* __restrict__ peer_dst,
                  const uint4* __restrict__ peer_src,
                  uint4* __restrict__ local_dst,
                  std::size_t total_u4) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    if (kMode == 0) {
        for (std::size_t i = tid; i < total_u4; i += stride) peer_store_u4(peer_dst + i, local_src[i]);
    } else if (kMode == 1) {
        uint4 sink = make_uint4(0u, 0u, 0u, 0u);
        for (std::size_t i = tid; i < total_u4; i += stride) {
            const uint4 value = peer_load_u4(peer_src + i);
            sink.x ^= value.x; sink.y ^= value.y; sink.z ^= value.z; sink.w ^= value.w;
        }
        if (sink.x == 0xffffffffu) local_dst[tid] = sink;
    } else if (kMode == 2) {
        for (std::size_t i = tid; i < total_u4; i += stride) {
            const uint4 value = peer_load_u4(peer_src + i);
            peer_store_u4(peer_dst + i, value);
            local_dst[i] = value;
        }
    } else if (kMode == 3) {
        for (std::size_t i = tid; i < total_u4; i += stride) peer_store_u4(peer_dst + i, local_src[i]);
        __syncthreads();
        __threadfence_system();
        for (std::size_t i = tid; i < total_u4; i += stride) local_dst[i] = peer_load_u4(peer_src + i);
    } else if (kMode == 4) {
        for (std::size_t i = tid; i < total_u4; i += stride) store_plain_u4(peer_dst + i, local_src[i]);
    } else {
        for (std::size_t i = tid; i < total_u4; i += stride) store_stream_u4(peer_dst + i, local_src[i]);
    }
}

const char* probe_name(int mode) {
    switch (mode) {
        case 0: return "write-volatile";
        case 1: return "peer-read";
        case 2: return "interleaved-rw";
        case 3: return "write-then-read";
        case 4: return "write-plain";
        default: return "write-streaming";
    }
}

const char* path_name() {
    const char* value = std::getenv("HOMEENGINE_CUSTOM_ALLREDUCE");
    if (value == nullptr) return "default";
    return std::strcmp(value, "0") == 0 ? "legacy(=0)" : "custom(=1)";
}

struct Options {
    int hidden = 2048;
    int reps = 80;
    int hc_count = 4;
    std::string only;
};

// ---------------------------------------------------------------------------

class Bench {
public:
    explicit Bench(const Options& options) : options_(options), workers_() {
        const std::size_t max_bytes = static_cast<std::size_t>(2048) *
                                      static_cast<std::size_t>(options_.hidden) *
                                      sizeof(__nv_bfloat16);
        workers_.run([&](int rank) {
            check(cudaStreamCreateWithFlags(&streams_[static_cast<std::size_t>(rank)],
                                            cudaStreamNonBlocking),
                  "create rank stream");
            check(cudaEventCreate(&events_[static_cast<std::size_t>(rank)][0]), "create start event");
            check(cudaEventCreate(&events_[static_cast<std::size_t>(rank)][1]), "create stop event");
            check(cudaMalloc(&input_[static_cast<std::size_t>(rank)], max_bytes), "alloc input");
            const std::size_t hc_bytes = max_bytes * static_cast<std::size_t>(options_.hc_count);
            check(cudaMalloc(&output_[static_cast<std::size_t>(rank)], hc_bytes), "alloc output");
            check(cudaMalloc(&residual_[static_cast<std::size_t>(rank)], hc_bytes), "alloc residual");
            check(cudaMalloc(&hc_inject_[static_cast<std::size_t>(rank)], hc_bytes),
                  "alloc hc inject");
            check(cudaMemset(input_[static_cast<std::size_t>(rank)], 0x3c, max_bytes), "init input");
            check(cudaMemset(residual_[static_cast<std::size_t>(rank)], 0x3c, hc_bytes),
                  "init residual");
            check(cudaMemset(hc_inject_[static_cast<std::size_t>(rank)], 0x3c, hc_bytes),
                  "init hc inject");
            check(cudaDeviceSynchronize(), "sync after init");
        });
        all_reduce_ = std::make_unique<homeengine::cuda::NvlinkAllReduceBf16>(
            homeengine::cuda::NvlinkAllReduceConfig{{0, 1}, options_.hidden, 0, 2048, 128});
    }

    ~Bench() {
        workers_.run([&](int rank) {
            check(cudaDeviceSynchronize(), "sync before teardown");
            (void)cudaStreamDestroy(streams_[static_cast<std::size_t>(rank)]);
            (void)cudaEventDestroy(events_[static_cast<std::size_t>(rank)][0]);
            (void)cudaEventDestroy(events_[static_cast<std::size_t>(rank)][1]);
            (void)cudaFree(input_[static_cast<std::size_t>(rank)]);
            (void)cudaFree(output_[static_cast<std::size_t>(rank)]);
            (void)cudaFree(residual_[static_cast<std::size_t>(rank)]);
            (void)cudaFree(hc_inject_[static_cast<std::size_t>(rank)]);
        });
        all_reduce_.reset();
    }

    void report_topology() {
        std::printf("== topology ==\n");
        int count = 0;
        check(cudaGetDeviceCount(&count), "device count");
        for (int device = 0; device < std::min(count, 2); ++device) {
            cudaDeviceProp prop{};
            check(cudaGetDeviceProperties(&prop, device), "device properties");
            std::printf("gpu%d %s sm_%d%d SMs=%d mem=%.0f MiB\n", device, prop.name, prop.major,
                        prop.minor, prop.multiProcessorCount,
                        static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));
        }
        int can01 = 0;
        int can10 = 0;
        check(cudaDeviceCanAccessPeer(&can01, 0, 1), "peer access 0->1");
        check(cudaDeviceCanAccessPeer(&can10, 1, 0), "peer access 1->0");
        std::printf("peer_access 0->1=%d 1->0=%d\n", can01, can10);
        std::printf("allreduce_path=%s hidden=%d reps=%d hc_count=%d\n", path_name(),
                    options_.hidden, options_.reps, options_.hc_count);
        std::printf("\n");
    }

    // Copy-engine ceiling: both ranks pull the peer's buffer simultaneously, the
    // same shape an AllReduce uses.
    void run_copy_ceiling() {
        std::printf("== cudaMemcpyPeerAsync ceiling (bidirectional pull) ==\n");
        print_header();
        for (const std::size_t bytes : {std::size_t{4096}, std::size_t{65536}, std::size_t{1} << 20,
                                        std::size_t{4} << 20, std::size_t{8} << 20}) {
            auto launch = [&](int rank) {
                check(cudaMemcpyPeerAsync(output_[static_cast<std::size_t>(rank)], rank,
                                          input_[static_cast<std::size_t>(1 - rank)], 1 - rank,
                                          bytes, streams_[static_cast<std::size_t>(rank)]),
                      "peer copy");
            };
            elapsed_seconds(launch, 5, 40, bytes, "memcpy_peer", 0);
        }
        std::printf("\n");
    }

    void run_kernel_ceiling() {
        std::printf("== kernel ceiling (grid-stride uint4) ==\n");
        for (int mode = 0; mode < 6; ++mode) {
            for (const int ctas : {32, 64, 128, 256}) {
                for (const std::size_t bytes : {std::size_t{4096}, std::size_t{64} << 10,
                                                std::size_t{1} << 20, std::size_t{8} << 20}) {
                    const std::size_t total_u4 = bytes / sizeof(uint4);
                    auto launch = [&](int rank) {
                        const auto* local_src =
                            reinterpret_cast<const uint4*>(input_[static_cast<std::size_t>(rank)]);
                        auto* peer_dst =
                            reinterpret_cast<uint4*>(output_[static_cast<std::size_t>(1 - rank)]);
                        const auto* peer_src =
                            reinterpret_cast<const uint4*>(input_[static_cast<std::size_t>(1 - rank)]);
                        auto* local_dst =
                            reinterpret_cast<uint4*>(output_[static_cast<std::size_t>(rank)]);
                        cudaStream_t stream = streams_[static_cast<std::size_t>(rank)];
                        switch (mode) {
                            case 0: probe_kernel<0><<<ctas, 256, 0, stream>>>(
                                        local_src, peer_dst, peer_src, local_dst, total_u4); break;
                            case 1: probe_kernel<1><<<ctas, 256, 0, stream>>>(
                                        local_src, peer_dst, peer_src, local_dst, total_u4); break;
                            case 2: probe_kernel<2><<<ctas, 256, 0, stream>>>(
                                        local_src, peer_dst, peer_src, local_dst, total_u4); break;
                            case 3: probe_kernel<3><<<ctas, 256, 0, stream>>>(
                                        local_src, peer_dst, peer_src, local_dst, total_u4); break;
                            case 4: probe_kernel<4><<<ctas, 256, 0, stream>>>(
                                        local_src, peer_dst, peer_src, local_dst, total_u4); break;
                            default: probe_kernel<5><<<ctas, 256, 0, stream>>>(
                                        local_src, peer_dst, peer_src, local_dst, total_u4); break;
                        }
                        check(cudaGetLastError(), "probe launch");
                    };
                    char label[64];
                    std::snprintf(label, sizeof(label), "%s ctas=%d", probe_name(mode), ctas);
                    elapsed_seconds(launch, 3, 20, bytes, label, 0);
                }
            }
        }
        std::printf("\n");
    }

    // One collective per batch, synchronised: isolated latency including the hang.
    void run_isolated() {
        std::printf("== all_reduce isolated (one call, then sync) ==\n");
        print_header();
        for (const int tokens : {1, 16, 256, 1024, 2048}) {
            const std::size_t bytes = payload_bytes(tokens);
            elapsed_seconds(all_reduce_task(tokens), 8, 30, bytes, "all_reduce_isolated", tokens);
        }
        std::printf("\n");
    }

    // The engine enqueues the collectives back to back inside one decode graph,
    // so this is the regime that matters.
    void run_all_reduce_eager() {
        std::printf("== all_reduce eager (%d back-to-back calls per batch) ==\n", options_.reps);
        print_header();
        for (const int tokens : {1, 16, 256, 1024, 2048}) {
            const std::size_t bytes = payload_bytes(tokens);
            elapsed_seconds(all_reduce_task(tokens), 3, 12, bytes, "all_reduce_eager", tokens,
                            options_.reps);
        }
        std::printf("\n");
    }

    void run_all_reduce_graph() {
        std::printf("== all_reduce CUDA graph (%d collectives per graph) ==\n", options_.reps);
        print_header();
        std::array<cudaGraph_t, 2> graphs{};
        std::array<cudaGraphExec_t, 2> execs{};
        const int tokens = 1;
        const std::size_t bytes = payload_bytes(tokens);

        const auto task = all_reduce_task(tokens);
        for (int warm = 0; warm < 4; ++warm) {
            workers_.run(task);
            sync_both();
        }
        workers_.run([&](int rank) {
            check(cudaStreamBeginCapture(streams_[static_cast<std::size_t>(rank)],
                                         cudaStreamCaptureModeThreadLocal),
                  "begin capture");
            for (int call = 0; call < options_.reps; ++call) task(rank);
            check(cudaStreamEndCapture(streams_[static_cast<std::size_t>(rank)],
                                       &graphs[static_cast<std::size_t>(rank)]),
                  "end capture");
            check(cudaGraphInstantiate(&execs[static_cast<std::size_t>(rank)],
                                       graphs[static_cast<std::size_t>(rank)], nullptr, nullptr, 0),
                  "instantiate");
        });
        auto replay = [&](int rank) {
            check(cudaGraphLaunch(execs[static_cast<std::size_t>(rank)],
                                  streams_[static_cast<std::size_t>(rank)]),
                  "graph launch");
        };
        elapsed_seconds(replay, 4, 10, bytes, "all_reduce_graph", tokens, 1, options_.reps);
        workers_.run([&](int rank) {
            check(cudaGraphExecDestroy(execs[static_cast<std::size_t>(rank)]), "destroy exec");
            check(cudaGraphDestroy(graphs[static_cast<std::size_t>(rank)]), "destroy graph");
        });
        std::printf("\n");
    }

private:
    std::size_t payload_bytes(int tokens) const {
        return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(options_.hidden) *
               sizeof(__nv_bfloat16);
    }

    std::function<void(int)> all_reduce_task(int tokens) const {
        return [this, tokens](int rank) {
            all_reduce_->all_reduce_rank(
                rank, input_[static_cast<std::size_t>(rank)],
                output_[static_cast<std::size_t>(rank)], tokens,
                streams_[static_cast<std::size_t>(rank)],
                residual_[static_cast<std::size_t>(rank)], nullptr, 1e-6f, nullptr,
                hc_inject_[static_cast<std::size_t>(rank)], options_.hc_count);
        };
    }

    void sync_both() {
        workers_.run([&](int rank) {
            check(cudaStreamSynchronize(streams_[static_cast<std::size_t>(rank)]), "sync rank");
        });
    }

    // Times `invocations` back-to-back submissions of `task` with events on both
    // rank streams and reports the slower rank, which is when an AllReduce is
    // done. `per_invocation` is how many collectives each submission contains, so
    // a graph of 80 collectives divided by its replay time yields one collective.
    void elapsed_seconds(const std::function<void(int)>& task, int warmup, int batches,
                         std::size_t payload, const char* label, int tokens, int invocations = 1,
                         int per_invocation = 1) {
        for (int warm = 0; warm < warmup; ++warm) {
            workers_.run(task);
            sync_both();
        }
        double slowest = 0.0;
        for (int batch = 0; batch < batches; ++batch) {
            std::array<float, 2> elapsed_ms{0.0f, 0.0f};
            workers_.run([&](int rank) {
                const auto index = static_cast<std::size_t>(rank);
                check(cudaEventRecord(events_[index][0], streams_[index]), "record start");
                for (int call = 0; call < invocations; ++call) task(rank);
                check(cudaEventRecord(events_[index][1], streams_[index]), "record stop");
            });
            workers_.run([&](int rank) {
                const auto index = static_cast<std::size_t>(rank);
                check(cudaStreamSynchronize(streams_[index]), "sync timed");
                check(cudaEventElapsedTime(&elapsed_ms[index], events_[index][0], events_[index][1]),
                      "elapsed");
            });
            slowest = std::max(slowest, static_cast<double>(std::max(elapsed_ms[0], elapsed_ms[1])));
        }
        print_row(label, tokens, payload,
                  make_timing(slowest / 1000.0, invocations * per_invocation, payload));
    }

    Options options_;
    RankWorkers workers_;
    std::array<cudaStream_t, 2> streams_{nullptr, nullptr};
    std::array<std::array<cudaEvent_t, 2>, 2> events_{};
    std::array<void*, 2> input_{nullptr, nullptr};
    std::array<void*, 2> output_{nullptr, nullptr};
    std::array<void*, 2> residual_{nullptr, nullptr};
    std::array<void*, 2> hc_inject_{nullptr, nullptr};
    std::unique_ptr<homeengine::cuda::NvlinkAllReduceBf16> all_reduce_;
};

}  // namespace

int main(int argc, char** argv) {
    Options options;
    for (int arg = 1; arg < argc; ++arg) {
        const std::string flag = argv[arg];
        auto next = [&]() -> const char* {
            if (arg + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag.c_str());
                std::exit(2);
            }
            return argv[++arg];
        };
        if (flag == "--hidden") options.hidden = std::atoi(next());
        else if (flag == "--reps") options.reps = std::atoi(next());
        else if (flag == "--hc-count") options.hc_count = std::atoi(next());
        else if (flag == "--only") options.only = next();
        else {
            std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
            return 2;
        }
    }

    auto selected = [&](const char* section) {
        return options.only.empty() || options.only == section;
    };

    try {
        Bench bench(options);
        bench.report_topology();
        if (selected("ceiling")) bench.run_copy_ceiling();
        if (selected("kernel")) bench.run_kernel_ceiling();
        if (selected("isolated")) bench.run_isolated();
        if (selected("ar")) bench.run_all_reduce_eager();
        if (selected("graph")) bench.run_all_reduce_graph();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "NVLINK_ALLREDUCE_BENCH_STATUS: FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("NVLINK_ALLREDUCE_BENCH_STATUS: PASS\n");
    return 0;
}

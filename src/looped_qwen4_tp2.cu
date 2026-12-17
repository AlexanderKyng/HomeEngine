#include "homeengine/looped_qwen4_tp2.hpp"

#include "homeengine/nvlink_all_reduce.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace homeengine::looped {

namespace {

void cuda_check(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("looped_qwen4_tp2 CUDA error at ") + op + ": " +
                                 cudaGetErrorString(status));
}

class CudaDeviceRestore {
public:
    CudaDeviceRestore() {
        cuda_check(cudaGetDevice(&previous_), "cudaGetDevice before slot allocation");
    }
    ~CudaDeviceRestore() {
        if (previous_ >= 0) (void)cudaSetDevice(previous_);
    }
    CudaDeviceRestore(const CudaDeviceRestore&) = delete;
    CudaDeviceRestore& operator=(const CudaDeviceRestore&) = delete;

private:
    int previous_ = -1;
};

bool tp2_trace_on() {
    static const bool enabled = std::getenv("HOMEENGINE_TP2_TRACE") != nullptr;
    return enabled;
}

void tp2_trace(int rank, const char* what, int tokens) {
    if (!tp2_trace_on()) return;
    std::fprintf(stderr, "[tp2] rank%d %s tokens=%d\n", rank, what, tokens);
    std::fflush(stderr);
}

void enable_peer_access(int from, int to) {
    int can = 0;
    cuda_check(cudaDeviceCanAccessPeer(&can, to, from), "cudaDeviceCanAccessPeer");
    if (!can)
        throw std::runtime_error("looped_qwen4_tp2: devices do not support peer access (NVLink required)");
    cuda_check(cudaSetDevice(from), "cudaSetDevice");
    const cudaError_t status = cudaDeviceEnablePeerAccess(to, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    } else if (status != cudaSuccess) {
        throw std::runtime_error(std::string("looped_qwen4_tp2: cudaDeviceEnablePeerAccess: ") +
                                 cudaGetErrorString(status));
    }
}

// Rendezvous channel between the two ranks. Both ranks execute the identical
// executor schedule, so the k-th range invocation on rank 0 and the k-th on
// rank 1 refer to the same layer range; the owning rank computes it locally,
// the other rank proxies it over NVLink through slot k.
struct Tp2Channel {
    struct Slot {
        std::array<void*, 2> buf{};  // per-rank rendezvous buffer (device memory)
        std::array<cudaEvent_t, 2> push_ev{};  // recorded by the requesting rank after the input copy
        std::array<cudaEvent_t, 2> pull_ev{};  // recorded by the owning rank after the output copy
        std::array<std::atomic<bool>, 2> push_done{};
        std::array<std::atomic<bool>, 2> pull_done{};
        bool allocated = false;
    };

    std::array<int, 2> devices;
    int hc_hidden = 0;
    std::size_t max_tokens = 0;
    std::deque<Slot> slots;
    std::array<std::atomic<int>, 2> calls{0, 0};
    std::atomic<bool> aborted{false};
    std::mutex mu;
    std::mutex error_mu;
    std::exception_ptr first_error;

    void reset_calls() {
        aborted.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(error_mu);
            first_error = nullptr;
        }
        calls[0].store(0, std::memory_order_relaxed);
        calls[1].store(0, std::memory_order_relaxed);
        for (auto& s : slots) {
            s.push_done[0].store(false, std::memory_order_relaxed);
            s.push_done[1].store(false, std::memory_order_relaxed);
            s.pull_done[0].store(false, std::memory_order_relaxed);
            s.pull_done[1].store(false, std::memory_order_relaxed);
        }
    }

    void abort(std::exception_ptr error) noexcept {
        const bool first = !aborted.exchange(true, std::memory_order_acq_rel);
        if (first) {
            std::lock_guard<std::mutex> lock(error_mu);
            first_error = std::move(error);
        }
    }

    void rethrow_first_error() {
        std::exception_ptr error;
        {
            std::lock_guard<std::mutex> lock(error_mu);
            error = first_error;
        }
        if (error) std::rethrow_exception(error);
    }

    int next_call(int rank) { return calls[static_cast<std::size_t>(rank)].fetch_add(1, std::memory_order_relaxed); }

    // Lazily allocates both ranks' rendezvous buffers and events for slot k.
    void ensure(std::size_t k) {
        if (aborted.load(std::memory_order_acquire))
            throw std::runtime_error("looped_qwen4_tp2: peer rank aborted forward");
        std::lock_guard<std::mutex> lock(mu);
        if (k >= slots.size()) slots.resize(k + 1);
        Slot& s = slots[k];
        if (s.allocated) return;
        CudaDeviceRestore restore_device;
        const std::size_t bytes = max_tokens * static_cast<std::size_t>(hc_hidden) * 2;
        for (int r = 0; r < 2; ++r) {
            cuda_check(cudaSetDevice(devices[static_cast<std::size_t>(r)]), "cudaSetDevice");
            if (!s.buf[static_cast<std::size_t>(r)])
                cuda_check(cudaMalloc(&s.buf[static_cast<std::size_t>(r)], bytes), "slot buffer");
            if (!s.push_ev[static_cast<std::size_t>(r)])
                cuda_check(cudaEventCreateWithFlags(&s.push_ev[static_cast<std::size_t>(r)], cudaEventDisableTiming),
                           "push event");
            if (!s.pull_ev[static_cast<std::size_t>(r)])
                cuda_check(cudaEventCreateWithFlags(&s.pull_ev[static_cast<std::size_t>(r)], cudaEventDisableTiming),
                           "pull event");
        }
        s.allocated = true;
    }
};

// Range owned by the local rank: waits for the peer's input, computes locally,
// pushes the output back to the peer.
class Tp2LocalRange : public ILoopRange {
public:
    Tp2LocalRange(std::unique_ptr<ILoopRange> local, int rank, Tp2Channel* ch, std::array<int, 2> devices)
        : local_(std::move(local)), rank_(rank), ch_(ch), devices_(devices) {
        if (!local_) throw std::runtime_error("Tp2LocalRange: null local range");
    }

    [[nodiscard]] int start_layer() const override { return local_->start_layer(); }
    [[nodiscard]] int layer_count() const override { return local_->layer_count(); }
    [[nodiscard]] int create_state(
        int batch_size, const std::shared_ptr<runtime::QsaRopeTables>& rope = nullptr) override {
        return local_->create_state(batch_size, rope);
    }
    void destroy_state(int state_id) override { local_->destroy_state(state_id); }
    void reset_state(int state_id, cudaStream_t stream) override { local_->reset_state(state_id, stream); }
    [[nodiscard]] std::size_t state_bytes(int state_id) const override { return local_->state_bytes(state_id); }

    void swap_row(int state_id, int row_a, int row_b, cudaStream_t stream) override {
        local_->swap_row(state_id, row_a, row_b, stream);
    }

    void grow_for_step(int state_id, int tokens_per_row, int rows,
                       cudaStream_t stream) override {
        local_->grow_for_step(state_id, tokens_per_row, rows, stream);
    }

    void forward(int state_id, const void* in, void* out, int batch, int seq, cudaStream_t stream) override {
        (void)in;  // input arrives via the channel slot, not via this pointer
        const int peer = 1 - rank_;
        const int k = ch_->next_call(rank_);
        ch_->ensure(static_cast<std::size_t>(k));
        Tp2Channel::Slot& slot = ch_->slots[static_cast<std::size_t>(k)];
        const std::size_t bytes =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(seq) * static_cast<std::size_t>(ch_->hc_hidden) * 2;

        // The peer's proxy has already enqueued (and flagged) the input copy into
        // our slot buffer; wait for it on this stream, then compute locally.
        while (!slot.push_done[static_cast<std::size_t>(peer)].load(std::memory_order_acquire) &&
               !ch_->aborted.load(std::memory_order_acquire))
            std::this_thread::yield();
        if (ch_->aborted.load(std::memory_order_acquire))
            throw std::runtime_error("looped_qwen4_tp2: peer rank aborted while waiting for input");
        cuda_check(cudaStreamWaitEvent(stream, slot.push_ev[static_cast<std::size_t>(peer)], 0), "wait push");
        local_->forward(state_id, slot.buf[static_cast<std::size_t>(rank_)], out, batch, seq, stream);

        // Push the output back to the peer's slot buffer and flag it.
        cuda_check(cudaMemcpyPeerAsync(slot.buf[static_cast<std::size_t>(peer)], devices_[static_cast<std::size_t>(peer)],
                                       out, devices_[static_cast<std::size_t>(rank_)], bytes, stream),
                   "push output");
        cuda_check(cudaEventRecord(slot.pull_ev[static_cast<std::size_t>(rank_)], stream), "record pull");
        slot.pull_done[static_cast<std::size_t>(rank_)].store(true, std::memory_order_release);
    }

private:
    std::unique_ptr<ILoopRange> local_;
    int rank_;
    Tp2Channel* ch_;
    std::array<int, 2> devices_;
};

// Range owned by the peer rank: pushes the input to the owner, waits for the
// computed output, and copies it into the executor-provided output buffer.
class Tp2RemoteRange : public ILoopRange {
public:
    Tp2RemoteRange(int rank, int start, int count, Tp2Channel* ch, std::array<int, 2> devices)
        : rank_(rank), start_(start), count_(count), ch_(ch), devices_(devices) {}

    [[nodiscard]] int start_layer() const override { return start_; }
    [[nodiscard]] int layer_count() const override { return count_; }
    // Recurrent state lives on the owning rank; the proxy holds a dummy id.
    [[nodiscard]] int create_state(
        int, const std::shared_ptr<runtime::QsaRopeTables>& = nullptr) override {
        return -1;
    }
    void destroy_state(int) override {}
    void reset_state(int, cudaStream_t) override {}
    [[nodiscard]] std::size_t state_bytes(int) const override { return 0; }

    void forward(int, const void* in, void* out, int batch, int seq, cudaStream_t stream) override {
        const int peer = 1 - rank_;
        const int k = ch_->next_call(rank_);
        ch_->ensure(static_cast<std::size_t>(k));
        Tp2Channel::Slot& slot = ch_->slots[static_cast<std::size_t>(k)];
        const std::size_t bytes =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(seq) * static_cast<std::size_t>(ch_->hc_hidden) * 2;

        cuda_check(cudaMemcpyPeerAsync(slot.buf[static_cast<std::size_t>(peer)], devices_[static_cast<std::size_t>(peer)],
                                       in, devices_[static_cast<std::size_t>(rank_)], bytes, stream),
                   "push input");
        cuda_check(cudaEventRecord(slot.push_ev[static_cast<std::size_t>(rank_)], stream), "record push");
        slot.push_done[static_cast<std::size_t>(rank_)].store(true, std::memory_order_release);

        while (!slot.pull_done[static_cast<std::size_t>(peer)].load(std::memory_order_acquire) &&
               !ch_->aborted.load(std::memory_order_acquire))
            std::this_thread::yield();
        if (ch_->aborted.load(std::memory_order_acquire))
            throw std::runtime_error("looped_qwen4_tp2: peer rank aborted while waiting for output");
        cuda_check(cudaStreamWaitEvent(stream, slot.pull_ev[static_cast<std::size_t>(peer)], 0), "wait pull");
        cuda_check(cudaMemcpyAsync(out, slot.buf[static_cast<std::size_t>(rank_)], bytes, cudaMemcpyDeviceToDevice, stream),
                   "gather output");
    }

private:
    int rank_, start_, count_;
    Tp2Channel* ch_;
    std::array<int, 2> devices_;
};

}  // namespace

struct LoopedQwen4Tp2Executor::Impl {
    struct WorkerTask {
        const void* input_bf16 = nullptr;
        void* output_bf16 = nullptr;
        int batch_size = 0;
        int seq_len = 0;
        LoopedSequenceState* state = nullptr;
        bool wait_ev_in = false;
        bool record_rank1_done = false;
        bool use_nvlink_bcast = false;
    };

    struct RankWorker {
        std::mutex mu;
        std::condition_variable cv_req;
        std::condition_variable cv_done;
        bool stop = false;
        bool has_work = false;
        bool busy = false;
        WorkerTask work{};
        std::exception_ptr err;
        std::thread thread;
    };

    LoopedQwen4Tp2Config cfg;
    std::shared_ptr<LoopedQwen4Adapter> adapter;
    std::array<int, 2> devices;
    int split = 0;
    Tp2Channel ch;
    std::array<std::unique_ptr<LoopedQwen4Executor>, 2> exec;
    std::array<cudaStream_t, 2> streams{nullptr, nullptr};
    void* dev_in1 = nullptr;       // rank-1 input replica (device 1)
    void* dev_out0 = nullptr;      // rank-0 scratch output (device 0, PP mode only)
    void* dev_out1 = nullptr;      // rank-1 output (device 1)
    const void* last_out0 = nullptr;
    std::size_t io_capacity_tokens = 0;
    cudaEvent_t ev_in = nullptr;
    cudaEvent_t ev_rank1_done = nullptr;
    std::array<RankWorker, 2> workers;

    void start_workers() {
        for (int r = 0; r < 2; ++r) {
            auto& w = workers[static_cast<std::size_t>(r)];
            w.thread = std::thread([this, r, &w] {
                cudaSetDevice(devices[static_cast<std::size_t>(r)]);
                for (;;) {
                    WorkerTask task;
                    {
                        std::unique_lock<std::mutex> lk(w.mu);
                        w.cv_req.wait(lk, [&] { return w.stop || w.has_work; });
                        if (w.stop && !w.has_work) return;
                        task = w.work;
                        w.has_work = false;
                    }
                    std::exception_ptr err;
                    try {
                        const int elems = task.batch_size * task.seq_len * ch.hc_hidden;
                        tp2_trace(r, "task", elems);
                        if (task.use_nvlink_bcast) {
                            cfg.nvlink_all_reduce->broadcast_from_rank0(
                                r, const_cast<void*>(task.input_bf16), elems,
                                streams[static_cast<std::size_t>(r)]);
                            tp2_trace(r, "input bcast launched", elems);
                        } else if (task.wait_ev_in) {
                            cuda_check(cudaStreamWaitEvent(streams[static_cast<std::size_t>(r)], ev_in, 0),
                                       "wait ev_in");
                            tp2_trace(r, "ev_in awaited", elems);
                        }
                        exec[static_cast<std::size_t>(r)]->forward(
                            task.input_bf16, task.output_bf16,
                            task.batch_size, task.seq_len, *task.state,
                            streams[static_cast<std::size_t>(r)]);
                        if (task.record_rank1_done) {
                            cuda_check(cudaEventRecord(ev_rank1_done, streams[1]),
                                       "record ev_rank1_done");
                        }
                    } catch (...) {
                        err = std::current_exception();
                        if (!cfg.tensor_parallel) {
                            ch.abort(err);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(w.mu);
                        w.err = err;
                        w.busy = false;
                    }
                    w.cv_done.notify_one();
                }
            });
        }
    }

    Impl(LoopedQwen4Tp2Config config, std::shared_ptr<LoopedQwen4Adapter> a) : cfg(std::move(config)), adapter(std::move(a)) {
        if (!cfg.range_factory) throw std::runtime_error("looped_qwen4_tp2: range_factory required");
        if (cfg.devices[0] == cfg.devices[1]) throw std::runtime_error("looped_qwen4_tp2: devices must differ");
        devices = cfg.devices;
        if (adapter) {
            cfg.loop = adapter->loop_config();
        } else {
            const int requested = cfg.requested_passes > 0 ? cfg.requested_passes : cfg.loop.num_passes;
            if (requested != 1)
                throw std::invalid_argument("looped_qwen4_tp2: recurrent passes require an adapter");
        }

        if (!cfg.tensor_parallel) {
            // Snap the split to the nearest core-segment boundary inside [core_start, core_end].
            const int cs = cfg.loop.core_start;
            const int ce = cfg.loop.core_end;
            std::vector<int> bounds{cs};
            auto offs = cfg.loop.mixer_core_offsets();
            for (int o : offs) bounds.push_back(cs + o);
            bounds.push_back(ce);
            int requested = cfg.split_layer;
            if (requested < cs) requested = cs;
            if (requested > ce) requested = ce;
            split = bounds[0];
            for (int b : bounds)
                if (std::abs(b - requested) < std::abs(split - requested)) split = b;
        } else {
            split = cfg.split_layer;
        }

        ch.devices = devices;
        ch.hc_hidden = cfg.loop.hc_hidden();
        ch.max_tokens = static_cast<std::size_t>(cfg.max_tokens > 0 ? cfg.max_tokens : 2048);

        enable_peer_access(devices[0], devices[1]);
        enable_peer_access(devices[1], devices[0]);

        for (int r = 0; r < 2; ++r) {
            cuda_check(cudaSetDevice(devices[static_cast<std::size_t>(r)]), "cudaSetDevice");
            cuda_check(cudaStreamCreateWithFlags(&streams[static_cast<std::size_t>(r)], cudaStreamNonBlocking), "stream");
        }
        // Events are created on the device whose stream records them; cross-device
        // waits (DisableTiming) carry the ordering over NVLink.
        cuda_check(cudaSetDevice(devices[0]), "cudaSetDevice");
        cuda_check(cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming), "ev_in");
        cuda_check(cudaSetDevice(devices[1]), "cudaSetDevice");
        cuda_check(cudaEventCreateWithFlags(&ev_rank1_done, cudaEventDisableTiming), "ev_rank1_done");

        for (int r = 0; r < 2; ++r) {
            LoopedQwen4ExecutorConfig ec;
            ec.loop = cfg.loop;
            ec.requested_passes = cfg.requested_passes;
            ec.loop_cd_omega_override = cfg.loop_cd_omega_override;
            ec.device_id = devices[static_cast<std::size_t>(r)];
            ec.shared_rope = cfg.shared_rope[static_cast<std::size_t>(r)];
            const int rank = r;
            if (cfg.tensor_parallel) {
                ec.range_factory = [this, rank](int start, int count) -> std::unique_ptr<ILoopRange> {
                    return cfg.range_factory(rank, start, count);
                };
            } else {
                ec.range_factory = [this, rank](int start, int count) -> std::unique_ptr<ILoopRange> {
                    const int owner = (start < split) ? 0 : 1;
                    if (owner == rank)
                        return std::make_unique<Tp2LocalRange>(cfg.range_factory(rank, start, count), rank, &ch, devices);
                    return std::make_unique<Tp2RemoteRange>(rank, start, count, &ch, devices);
                };
            }
            exec[static_cast<std::size_t>(r)] = std::make_unique<LoopedQwen4Executor>(ec, adapter);
        }

        if (!cfg.tensor_parallel) {
            // Rendezvous slot count: prelude + passes * core_segments + coda, identical on both ranks.
            const int passes = exec[0]->schedule().passes;
            const int segs = exec[0]->core_segment_count();
            ch.slots.resize(static_cast<std::size_t>(2 + passes * segs));
            for (auto& s : ch.slots) {
                s.push_done[0].store(false);
                s.push_done[1].store(false);
                s.pull_done[0].store(false);
                s.pull_done[1].store(false);
            }
        }
        start_workers();
    }

    ~Impl() {
        for (int r = 0; r < 2; ++r) {
            auto& w = workers[static_cast<std::size_t>(r)];
            if (w.thread.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(w.mu);
                    w.stop = true;
                }
                w.cv_req.notify_one();
                w.thread.join();
            }
        }
        for (int r = 0; r < 2; ++r) {
            if (streams[static_cast<std::size_t>(r)]) {
                cudaSetDevice(devices[static_cast<std::size_t>(r)]);
                cudaStreamDestroy(streams[static_cast<std::size_t>(r)]);
            }
            cudaSetDevice(devices[static_cast<std::size_t>(r)]);
            for (auto& s : ch.slots) {
                if (s.buf[static_cast<std::size_t>(r)]) cudaFree(s.buf[static_cast<std::size_t>(r)]);
                if (s.push_ev[static_cast<std::size_t>(r)]) cudaEventDestroy(s.push_ev[static_cast<std::size_t>(r)]);
                if (s.pull_ev[static_cast<std::size_t>(r)]) cudaEventDestroy(s.pull_ev[static_cast<std::size_t>(r)]);
            }
        }
        if (dev_in1) {
            cudaSetDevice(devices[1]);
            cudaFree(dev_in1);
            cudaFree(dev_out1);
        }
        cudaSetDevice(devices[1]);
        if (ev_rank1_done) cudaEventDestroy(ev_rank1_done);
        if (dev_out0) {
            cudaSetDevice(devices[0]);
            cudaFree(dev_out0);
        }
        cudaSetDevice(devices[0]);
        if (ev_in) cudaEventDestroy(ev_in);
    }

    void ensure_io(int batch, int seq) {
        const std::size_t tokens = static_cast<std::size_t>(batch) * static_cast<std::size_t>(seq);
        if (tokens <= io_capacity_tokens) return;
        const std::size_t bytes = tokens * static_cast<std::size_t>(ch.hc_hidden) * 2;
        if (dev_in1) {
            cudaSetDevice(devices[1]);
            cudaFree(dev_in1);
            dev_in1 = nullptr;
        }
        if (dev_out1) {
            cudaSetDevice(devices[1]);
            cudaFree(dev_out1);
            dev_out1 = nullptr;
        }
        if (dev_out0) {
            cudaSetDevice(devices[0]);
            cudaFree(dev_out0);
            dev_out0 = nullptr;
        }
        cuda_check(cudaSetDevice(devices[1]), "cudaSetDevice");
        cuda_check(cudaMalloc(&dev_in1, bytes), "dev_in1");
        cuda_check(cudaMalloc(&dev_out1, bytes), "dev_out1");
        if (!cfg.tensor_parallel) {
            cuda_check(cudaSetDevice(devices[0]), "cudaSetDevice");
            cuda_check(cudaMalloc(&dev_out0, bytes), "dev_out0");
        }
        io_capacity_tokens = tokens;
    }
};

LoopedQwen4Tp2Executor::LoopedQwen4Tp2Executor(LoopedQwen4Tp2Config config,
                                               std::shared_ptr<LoopedQwen4Adapter> adapter)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(adapter))) {}

LoopedQwen4Tp2Executor::~LoopedQwen4Tp2Executor() = default;

LoopedQwen4Tp2Executor::State LoopedQwen4Tp2Executor::create_state(int batch_size) {
    State s;
    s.rank[0] = impl_->exec[0]->create_state(batch_size);
    s.rank[1] = impl_->exec[1]->create_state(batch_size);
    return s;
}

void LoopedQwen4Tp2Executor::destroy_state(State& state) {
    impl_->exec[0]->destroy_state(state.rank[0]);
    impl_->exec[1]->destroy_state(state.rank[1]);
}

void LoopedQwen4Tp2Executor::reset_state(State& state) {
    impl_->exec[0]->reset_state(state.rank[0], impl_->streams[0]);
    impl_->exec[1]->reset_state(state.rank[1], impl_->streams[1]);
}

void LoopedQwen4Tp2Executor::forward(const void* input_bf16,
                                     void* output_bf16,
                                     int batch_size,
                                     int seq_len,
                                     State& state) {
    Impl& impl = *impl_;
    impl.ensure_io(batch_size, seq_len);
    // One step: both ranks' QSA layers see the same positions, so each rank writes its table once.
    for (auto& rope : impl.cfg.shared_rope) {
        if (rope) rope->begin_step();
    }
    const std::size_t bytes = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(seq_len) *
                              static_cast<std::size_t>(impl.ch.hc_hidden) * 2;

    if (!impl.cfg.tensor_parallel) {
        impl.ch.reset_calls();
    }

    cuda_check(cudaSetDevice(impl.devices[0]), "cudaSetDevice");
    const int m = batch_size * seq_len;
    const bool use_nvlink_bcast =
        (impl.cfg.tensor_parallel && impl.cfg.nvlink_all_reduce != nullptr && m <= 4 &&
         (impl.ch.hc_hidden % 128) == 0 && m * impl.ch.hc_hidden <= 32768);
    if (!use_nvlink_bcast) {
        // Replicate the input to rank 1; rank 1's stream waits on ev_in.
        cuda_check(cudaMemcpyPeerAsync(impl.dev_in1, impl.devices[1], input_bf16, impl.devices[0], bytes, impl.streams[0]),
                   "input replicate");
        cuda_check(cudaEventRecord(impl.ev_in, impl.streams[0]), "record ev_in");
    }

    void* rank0_out = impl.cfg.tensor_parallel ? output_bf16 : impl.dev_out0;
    impl.last_out0 = rank0_out;

    auto dispatch = [&](int r, const Impl::WorkerTask& task) {
        auto& w = impl.workers[static_cast<std::size_t>(r)];
        {
            std::lock_guard<std::mutex> lk(w.mu);
            w.work = task;
            w.err = nullptr;
            w.has_work = true;
            w.busy = true;
        }
        w.cv_req.notify_one();
    };
    dispatch(0, Impl::WorkerTask{
        input_bf16, rank0_out, batch_size, seq_len, &state.rank[0], false, false, use_nvlink_bcast});
    dispatch(1, Impl::WorkerTask{
        impl.dev_in1, impl.dev_out1, batch_size, seq_len, &state.rank[1],
        !use_nvlink_bcast, !impl.cfg.tensor_parallel, use_nvlink_bcast});

    std::exception_ptr err0, err1;
    for (int r = 0; r < 2; ++r) {
        auto& w = impl.workers[static_cast<std::size_t>(r)];
        std::unique_lock<std::mutex> lk(w.mu);
        w.cv_done.wait(lk, [&] { return !w.busy; });
        if (r == 0) err0 = w.err;
        else err1 = w.err;
    }
    if (!impl.cfg.tensor_parallel) {
        impl.ch.rethrow_first_error();
    }
    if (err0) std::rethrow_exception(err0);
    if (err1) std::rethrow_exception(err1);

    if (!impl.cfg.tensor_parallel) {
        // Gather the coda output (always produced on rank 1: split <= core_end) back to devices[0].
        cuda_check(cudaSetDevice(impl.devices[0]), "cudaSetDevice");
        cuda_check(cudaStreamWaitEvent(impl.streams[0], impl.ev_rank1_done, 0), "wait rank1");
        cuda_check(cudaMemcpyPeerAsync(output_bf16, impl.devices[0], impl.dev_out1, impl.devices[1], bytes, impl.streams[0]),
                   "output gather");
    }
}

void LoopedQwen4Tp2Executor::forward_rank(int rank,
                                          const void* input_bf16,
                                          void* output_bf16,
                                          int batch_size,
                                          int seq_len,
                                          State& state,
                                          bool input_already_replicated) {
    Impl& impl = *impl_;
    if (rank < 0 || rank > 1) {
        throw std::invalid_argument("LoopedQwen4Tp2Executor::forward_rank: invalid rank");
    }
    if (!impl.cfg.tensor_parallel || impl.cfg.nvlink_all_reduce == nullptr) {
        throw std::logic_error("LoopedQwen4Tp2Executor::forward_rank requires tensor_parallel + nvlink_all_reduce");
    }
    const int m = batch_size * seq_len;
    const int elems = m * impl.ch.hc_hidden;
    const int max_elems = input_already_replicated ? impl.ch.hc_hidden * impl.cfg.max_tokens : 32768;
    if ((impl.ch.hc_hidden % 128) != 0 || elems > max_elems || (!input_already_replicated && m > 4)) {
        throw std::invalid_argument(
            "LoopedQwen4Tp2Executor::forward_rank: input exceeds the replication path capacity");
    }
    cuda_check(cudaSetDevice(impl.devices[static_cast<std::size_t>(rank)]), "forward_rank setDevice");
    impl.ensure_io(batch_size, seq_len);
    if (impl.cfg.shared_rope[static_cast<std::size_t>(rank)]) {
        impl.cfg.shared_rope[static_cast<std::size_t>(rank)]->begin_step();
    }
    cudaStream_t s = impl.streams[static_cast<std::size_t>(rank)];
    if (rank == 0) {
        impl.last_out0 = output_bf16;
        if (!input_already_replicated) {
            impl.cfg.nvlink_all_reduce->broadcast_from_rank0(
                0, const_cast<void*>(input_bf16), elems, s);
        }
        impl.exec[0]->forward(input_bf16, output_bf16, batch_size, seq_len, state.rank[0], s);
    } else {
        void* dst = (output_bf16 != nullptr) ? output_bf16 : impl.dev_out1;
        const void* src = impl.dev_in1;
        if (!input_already_replicated) {
            impl.cfg.nvlink_all_reduce->broadcast_from_rank0(1, impl.dev_in1, elems, s);
        } else {
            src = input_bf16;
        }
        impl.exec[1]->forward(src, dst, batch_size, seq_len, state.rank[1], s);
    }
}

void LoopedQwen4Tp2Executor::advance_replayed_state(State& state, int delta, int rows) {
    impl_->exec[0]->advance_replayed_state(state.rank[0], delta, rows);
    impl_->exec[1]->advance_replayed_state(state.rank[1], delta, rows);
}

void LoopedQwen4Tp2Executor::prefetch_decode_rows(State& state, const std::int32_t* token_ids,
                                                  int rows) {
    // Rank 0 owns the PLE prelude; the rank-1 range is a pass-through proxy for it.
    Impl& impl = *impl_;
    for (int rank = 0; rank < 2; ++rank) {
        cudaSetDevice(impl.devices[static_cast<std::size_t>(rank)]);
        impl.exec[rank]->prefetch_decode_rows(state.rank[rank], token_ids, rows,
                                              impl.streams[static_cast<std::size_t>(rank)]);
    }
    cudaSetDevice(impl.devices[0]);
}

void LoopedQwen4Tp2Executor::copy_row(State& dst, int dst_row, const State& src, int src_row) {
    Impl& impl = *impl_;
    for (int rank = 0; rank < 2; ++rank) {
        cudaSetDevice(impl.devices[static_cast<std::size_t>(rank)]);
        cudaStream_t s = impl.streams[static_cast<std::size_t>(rank)];
        impl.exec[rank]->copy_row(dst.rank[rank], dst_row, src.rank[rank], src_row, s);
        cuda_check(cudaStreamSynchronize(s), "copy_row drain");
    }
    cudaSetDevice(impl.devices[0]);
}

void LoopedQwen4Tp2Executor::move_row(State& dst, int dst_row, State& src, int src_row) {
    Impl& impl = *impl_;
    int moved = 0;
    try {
        for (; moved < 2; ++moved) {
            cudaSetDevice(impl.devices[static_cast<std::size_t>(moved)]);
            cudaStream_t s = impl.streams[static_cast<std::size_t>(moved)];
            impl.exec[static_cast<std::size_t>(moved)]->move_row(dst.rank[static_cast<std::size_t>(moved)],
                                                                 dst_row,
                                                                 src.rank[static_cast<std::size_t>(moved)],
                                                                 src_row, s);
            cuda_check(cudaStreamSynchronize(s), "move_row drain");
        }
    } catch (...) {
        // The ranks are two halves of one state set, so a rank that moved and a rank that did not
        // is a sequence whose attention and whose MLP disagree about its own history. The rank that
        // moved is put back before the failure travels.
        for (int undo = moved; undo-- > 0;) {
            try {
                cudaSetDevice(impl.devices[static_cast<std::size_t>(undo)]);
                cudaStream_t s = impl.streams[static_cast<std::size_t>(undo)];
                impl.exec[static_cast<std::size_t>(undo)]->move_row(src.rank[static_cast<std::size_t>(undo)],
                                                                   src_row,
                                                                   dst.rank[static_cast<std::size_t>(undo)],
                                                                   dst_row, s);
                cudaStreamSynchronize(s);
            } catch (...) {
            }
        }
        cudaSetDevice(impl.devices[0]);
        throw;
    }
    cudaSetDevice(impl.devices[0]);
}

void LoopedQwen4Tp2Executor::grow_for_step(State& state, int tokens_per_row, int rows) {
    if (tokens_per_row <= 0 || rows <= 0) return;
    Impl& impl = *impl_;
    for (int rank = 0; rank < 2; ++rank) {
        cudaSetDevice(impl.devices[static_cast<std::size_t>(rank)]);
        cudaStream_t s = impl.streams[static_cast<std::size_t>(rank)];
        impl.exec[rank]->grow_for_step(state.rank[rank], tokens_per_row, rows, s);
        // Growth is a driver mapping plus a memset of the pages it took, so it is drained here
        // rather than left to the step that follows: the launch that reads those pages is not
        // ordered against a host-side cuMemMap.
        cuda_check(cudaStreamSynchronize(s), "grow_for_step drain");
    }
    cudaSetDevice(impl.devices[0]);
}

void LoopedQwen4Tp2Executor::swap_row(State& state, int row_a, int row_b) {
    if (row_a == row_b) return;
    Impl& impl = *impl_;
    for (int rank = 0; rank < 2; ++rank) {
        cudaSetDevice(impl.devices[static_cast<std::size_t>(rank)]);
        cudaStream_t s = impl.streams[static_cast<std::size_t>(rank)];
        impl.exec[rank]->swap_row(state.rank[rank], row_a, row_b, s);
        cuda_check(cudaStreamSynchronize(s), "swap_row drain");
    }
    cudaSetDevice(impl.devices[0]);
}

void LoopedQwen4Tp2Executor::reset_row(State& state, int row) {
    Impl& impl = *impl_;
    for (int rank = 0; rank < 2; ++rank) {
        cudaSetDevice(impl.devices[static_cast<std::size_t>(rank)]);
        cudaStream_t s = impl.streams[static_cast<std::size_t>(rank)];
        impl.exec[rank]->reset_row(state.rank[rank], row, s);
        cuda_check(cudaStreamSynchronize(s), "reset_row drain");
    }
    cudaSetDevice(impl.devices[0]);
}

cudaStream_t LoopedQwen4Tp2Executor::stream(int rank) const noexcept {
    return impl_->streams[static_cast<std::size_t>(rank)];
}

const void* LoopedQwen4Tp2Executor::rank_output_bf16(int rank) const noexcept {
    return rank == 0 ? impl_->last_out0 : impl_->dev_out1;
}

const LoopedQwen4Schedule& LoopedQwen4Tp2Executor::schedule() const noexcept {
    return impl_->exec[0]->schedule();
}

int LoopedQwen4Tp2Executor::effective_passes() const noexcept {
    return impl_->exec[0]->schedule().passes;
}

int LoopedQwen4Tp2Executor::split_layer() const noexcept {
    return impl_->split;
}

std::size_t LoopedQwen4Tp2Executor::accounted_state_bytes(const State& state) const noexcept {
    return impl_->exec[0]->accounted_state_bytes(state.rank[0]) +
           impl_->exec[1]->accounted_state_bytes(state.rank[1]);
}

}  // namespace homeengine::looped

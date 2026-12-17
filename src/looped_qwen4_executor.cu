#include "homeengine/looped_qwen4_executor.hpp"
#include "homeengine/qsa_attention.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace homeengine::looped {

namespace {

void cuda_check(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("looped_qwen4_executor CUDA error at ") + op + ": " +
                                 cudaGetErrorString(status));
}

}  // namespace

LoopedQwen4Executor::LoopedQwen4Executor(LoopedQwen4ExecutorConfig config,
                                         std::shared_ptr<LoopedQwen4Adapter> adapter)
    : config_(std::move(config)), adapter_(std::move(adapter)) {
    if (!config_.range_factory) throw std::runtime_error("looped_qwen4: range_factory required");
    if (adapter_) {
        if (adapter_->loop_config().hc_count != config_.loop.hc_count ||
            adapter_->loop_config().hidden_size != config_.loop.hidden_size)
            throw std::runtime_error("looped_qwen4: adapter/config dimension mismatch");
        config_.loop = adapter_->loop_config();
    } else {
        const int requested = config_.requested_passes > 0
            ? config_.requested_passes
            : config_.loop.num_passes;
        if (requested != 1)
            throw std::invalid_argument("looped_qwen4: recurrent passes require an adapter");
    }
    if (config_.loop_cd_omega_override >= 0.0) {
        config_.loop.loop_cd_omega = config_.loop_cd_omega_override;
    }

    const int requested = config_.requested_passes > 0 ? config_.requested_passes
                                                       : config_.loop.num_passes;
    schedule_ = LoopedQwen4Schedule::plan(config_.loop, requested);

    // Split the core [core_start, core_end) into segments at mixer layer boundaries.
    const int cs = config_.loop.core_start;
    const int ce = config_.loop.core_end;
    auto mixers = config_.loop.mixer_core_offsets();  // core-relative
    std::sort(mixers.begin(), mixers.end());
    int cursor = cs;
    for (int off : mixers) {
        const int lid = cs + off;
        if (lid > cursor) {
            core_segments_.push_back(config_.range_factory(cursor, lid - cursor));
            cursor = lid;
        }
    }
    if (cursor < ce) core_segments_.push_back(config_.range_factory(cursor, ce - cursor));
    if (core_segments_.empty()) throw std::runtime_error("looped_qwen4: empty core range");

    prelude_ = config_.range_factory(0, cs);
    coda_ = config_.range_factory(ce, config_.loop.num_hidden_layers - ce);

    if (adapter_) device_weights_ = adapter_->upload_weights(config_.device_id);
    kernel_ws_ = std::make_unique<kernels::KernelWorkspace>(config_.device_id);

    // HUAM registry: per-pass core state bytes estimated from the segment states is
    // not knowable before create_state; register with the executor-level estimate of
    // one state set per pass and refine on create_state via accounted bytes.
    LoopedPassStateRegistry::Config reg_cfg;
    reg_cfg.max_passes = config_.loop.max_passes;
    reg_cfg.bytes_per_pass_state = 1;  // logical slot granularity; accounting below
    registry_ = std::make_unique<LoopedPassStateRegistry>(reg_cfg);
}

LoopedQwen4Executor::~LoopedQwen4Executor() {
    if (scratch_anchor_) cudaFree(scratch_anchor_);
    if (scratch_m_prev_) cudaFree(scratch_m_prev_);
    if (scratch_m0_) cudaFree(scratch_m0_);
    if (scratch_x_) cudaFree(scratch_x_);
    if (scratch_x2_) cudaFree(scratch_x2_);
}

int LoopedQwen4Executor::core_segment_start(int segment) const noexcept {
    return core_segments_[static_cast<std::size_t>(segment)]->start_layer();
}

int LoopedQwen4Executor::segment_mixer_slot(int segment) const noexcept {
    const int lid = core_segment_start(segment);
    const auto& mixers = config_.loop.mixer_layers;
    for (int i = 0; i < static_cast<int>(mixers.size()); ++i)
        if (mixers[i] == lid) return i;
    return -1;
}

void LoopedQwen4Executor::ensure_scratch(int batch_size, int seq_len) {
    const std::size_t tokens = static_cast<std::size_t>(batch_size) * seq_len;
    if (tokens <= scratch_capacity_tokens_) return;
    const std::size_t bytes = tokens * config_.loop.hc_hidden() * sizeof(__nv_bfloat16);
    if (scratch_anchor_) cudaFree(scratch_anchor_);
    if (scratch_m_prev_) cudaFree(scratch_m_prev_);
    if (scratch_m0_) cudaFree(scratch_m0_);
    if (scratch_x_) cudaFree(scratch_x_);
    if (scratch_x2_) cudaFree(scratch_x2_);
    cuda_check(cudaSetDevice(config_.device_id), "cudaSetDevice");
    cuda_check(cudaMalloc(&scratch_anchor_, bytes), "scratch anchor");
    cuda_check(cudaMalloc(&scratch_m_prev_, bytes), "scratch m_prev");
    cuda_check(cudaMalloc(&scratch_m0_, bytes), "scratch m0");
    cuda_check(cudaMalloc(&scratch_x_, bytes), "scratch x");
    cuda_check(cudaMalloc(&scratch_x2_, bytes), "scratch x2");
    scratch_capacity_tokens_ = tokens;
}

LoopedSequenceState LoopedQwen4Executor::create_state(int batch_size) {
    LoopedSequenceState state;
    // One M-RoPE table for this state set, taken once here: the ranges of this rank each hold a
    // single full-attention layer, so a per-range table would restore the ten copies.
    const auto rope = config_.shared_rope ? config_.shared_rope->take(batch_size) : nullptr;
    state.prelude_state = prelude_->create_state(batch_size, rope);
    state.coda_state = coda_->create_state(batch_size, rope);
    state.pass_core_states.resize(schedule_.passes);
    std::size_t per_pass_bytes = 0;
    for (int p = 0; p < schedule_.passes; ++p) {
        for (const auto& seg : core_segments_) {
            int id = seg->create_state(batch_size, rope);
            state.pass_core_states[p].push_back(id);
            per_pass_bytes += seg->state_bytes(id);
        }
    }
    // Register one HUAM logical block per pass; the compatibility domain carries the
    // pass index, so a handle from another pass is rejected on inspection.
    state.huam_sequence_id = next_sequence_id_++;
    if (!registry_->create_sequence(state.huam_sequence_id, schedule_.passes)) {
        // Pool exhausted: roll back and fail loudly (no silent aliasing).
        for (int p = 0; p < schedule_.passes; ++p)
            for (int id : state.pass_core_states[p]) core_segments_[0]->destroy_state(id);
        prelude_->destroy_state(state.prelude_state);
        coda_->destroy_state(state.coda_state);
        state = LoopedSequenceState{};
        throw std::runtime_error("looped_qwen4: HUAM pass-state pool exhausted");
    }
    state.huam_registered = true;
    return state;
}

void LoopedQwen4Executor::destroy_state(LoopedSequenceState& state) {
    if (state.huam_registered) registry_->release_sequence(state.huam_sequence_id);
    for (auto& per_pass : state.pass_core_states)
        for (std::size_t s = 0; s < per_pass.size(); ++s)
            core_segments_[s]->destroy_state(per_pass[s]);
    if (state.prelude_state >= 0) prelude_->destroy_state(state.prelude_state);
    if (state.coda_state >= 0) coda_->destroy_state(state.coda_state);
    state = LoopedSequenceState{};
}

void LoopedQwen4Executor::reset_state(LoopedSequenceState& state, cudaStream_t stream) {
    prelude_->reset_state(state.prelude_state, stream);
    coda_->reset_state(state.coda_state, stream);
    for (auto& per_pass : state.pass_core_states)
        for (std::size_t s = 0; s < per_pass.size(); ++s)
            core_segments_[s]->reset_state(per_pass[s], stream);
}

std::size_t LoopedQwen4Executor::accounted_state_bytes(const LoopedSequenceState& state) const noexcept {
    std::size_t bytes = 0;
    if (state.prelude_state >= 0) bytes += prelude_->state_bytes(state.prelude_state);
    if (state.coda_state >= 0) bytes += coda_->state_bytes(state.coda_state);
    for (const auto& per_pass : state.pass_core_states)
        for (std::size_t s = 0; s < per_pass.size(); ++s)
            bytes += core_segments_[s]->state_bytes(per_pass[s]);
    return bytes;
}

void LoopedQwen4Executor::forward(const void* input_hyper_bf16,
                                  void* output_hyper_bf16,
                                  int batch_size,
                                  int seq_len,
                                  LoopedSequenceState& state,
                                  cudaStream_t stream) {
    cuda_check(cudaSetDevice(config_.device_id), "cudaSetDevice");
    ensure_scratch(batch_size, seq_len);
    const int rows = batch_size * seq_len;
    const float eps = 1e-6f;

    // Prelude runs once per token; its output is the loop anchor.
    runtime::qsa_phase0_set_pass(-1);
    prelude_->forward(state.prelude_state, input_hyper_bf16, scratch_anchor_, batch_size, seq_len, stream);

    const void* anchor = scratch_anchor_;
    void* m_prev = scratch_m_prev_;
    const int passes = schedule_.passes;
    void* buf_a = scratch_x_;
    void* buf_b = scratch_x2_;

    for (int p = 0; p < passes; ++p) {
        runtime::qsa_phase0_set_pass(p);
        const void* cur = anchor;
        if (p > 0) {
            kernels::workspace_entry_bf16(*device_weights_, *kernel_ws_, anchor, m_prev, buf_a, rows, p,
                                           passes, eps, stream);
            cur = buf_a;
        }
        for (int s = 0; s < static_cast<int>(core_segments_.size()); ++s) {
            // Alternate between the two scratch buffers so no adapter or range
            // forward ever runs in-place.
            void* next = (cur == buf_a) ? buf_b : buf_a;
            const int mixer_slot = segment_mixer_slot(s);
            if (p > 0 && mixer_slot >= 0) {
                // Cross-pass mixer reads the previous pass's core exit (m_prev) and is
                // applied to the running stream before the mixer layer.
                kernels::cross_pass_mixer_bf16(*device_weights_, *kernel_ws_, mixer_slot, cur, m_prev, next,
                                               rows, p, passes, eps, stream);
                cur = next;
                next = (cur == buf_a) ? buf_b : buf_a;
            }
            const bool last = (s + 1 == static_cast<int>(core_segments_.size()));
            void* seg_out = last ? m_prev : next;
            core_segments_[s]->forward(state.pass_core_states[p][s], cur, seg_out, batch_size, seq_len,
                                       stream);
            cur = seg_out;
        }
        if (p == 0) {
            // Keep the pass-0 core exit as the LoopCD reference (loop_cd_ref = "first").
            cuda_check(cudaMemcpyAsync(scratch_m0_, m_prev,
                                       static_cast<std::size_t>(rows) * config_.loop.hc_hidden() *
                                           sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream),
                       "m0 copy");
        }
    }

    const void* head_in = m_prev;
    if (schedule_.apply_loop_cd) {
        kernels::loop_cd_hidden_bf16(*kernel_ws_, m_prev, scratch_m0_, scratch_x_, rows, config_.loop.hc_count,
                                     config_.loop.hidden_size, schedule_.loop_cd_omega,
                                     config_.loop.loop_cd_rms_match,
                                     config_.loop.loop_cd_rms_mode == "per_stream", eps, stream);
        head_in = scratch_x_;
    }

    runtime::qsa_phase0_set_pass(-1);
    coda_->forward(state.coda_state, head_in, output_hyper_bf16, batch_size, seq_len, stream);
}

void LoopedQwen4Executor::advance_replayed_state(LoopedSequenceState& state, int delta, int rows) {
    if (delta <= 0) return;
    if (state.prelude_state >= 0) prelude_->advance_replayed_state(state.prelude_state, delta, rows);
    if (state.coda_state >= 0) coda_->advance_replayed_state(state.coda_state, delta, rows);
    for (auto& per_pass : state.pass_core_states) {
        for (std::size_t s = 0; s < per_pass.size(); ++s) {
            core_segments_[s]->advance_replayed_state(per_pass[s], delta, rows);
        }
    }
}

void LoopedQwen4Executor::copy_row(LoopedSequenceState& dst, int dst_row,
                                  const LoopedSequenceState& src, int src_row,
                                  cudaStream_t stream) {
    if (src.prelude_state >= 0 && dst.prelude_state >= 0) {
        prelude_->copy_row(dst.prelude_state, dst_row, src.prelude_state, src_row, stream);
    }
    if (src.coda_state >= 0 && dst.coda_state >= 0) {
        coda_->copy_row(dst.coda_state, dst_row, src.coda_state, src_row, stream);
    }
    const std::size_t passes = std::min(dst.pass_core_states.size(), src.pass_core_states.size());
    for (std::size_t p = 0; p < passes; ++p) {
        const std::size_t segments =
            std::min(dst.pass_core_states[p].size(), src.pass_core_states[p].size());
        for (std::size_t s = 0; s < segments; ++s) {
            const int dst_id = dst.pass_core_states[p][s];
            const int src_id = src.pass_core_states[p][s];
            if (dst_id < 0 || src_id < 0) continue;
            core_segments_[s]->copy_row(dst_id, dst_row, src_id, src_row, stream);
        }
    }
}

void LoopedQwen4Executor::move_row(LoopedSequenceState& dst, int dst_row,
                                   LoopedSequenceState& src, int src_row,
                                   cudaStream_t stream) {
    // A whole sequence moves or none of it does: a row that landed on the destination for the
    // prelude and stayed on the source for the core passes is a state set that describes two
    // sequences at once, and it would decode as if the prompt had been cut in half. The ranges are
    // therefore moved in order and put back in reverse if one of them refuses.
    std::vector<std::pair<ILoopRange*, std::pair<int, int>>> moved;
    auto move = [&](ILoopRange* range, int dst_id, int src_id) {
        if (dst_id < 0 || src_id < 0) return;
        range->move_row(dst_id, dst_row, src_id, src_row, stream);
        moved.push_back({range, {dst_id, src_id}});
    };
    try {
        if (src.prelude_state >= 0 && dst.prelude_state >= 0) {
            move(prelude_.get(), dst.prelude_state, src.prelude_state);
        }
        if (src.coda_state >= 0 && dst.coda_state >= 0) {
            move(coda_.get(), dst.coda_state, src.coda_state);
        }
        const std::size_t passes =
            std::min(dst.pass_core_states.size(), src.pass_core_states.size());
        for (std::size_t p = 0; p < passes; ++p) {
            const std::size_t segments =
                std::min(dst.pass_core_states[p].size(), src.pass_core_states[p].size());
            for (std::size_t s = 0; s < segments; ++s) {
                move(core_segments_[s].get(), dst.pass_core_states[p][s], src.pass_core_states[p][s]);
            }
        }
    } catch (...) {
        // The reverse move needs the source to be able to address what it gave away, which it can:
        // a range that refused the forward move left its own state untouched.
        for (auto it = moved.rbegin(); it != moved.rend(); ++it) {
            try {
                it->first->move_row(it->second.second, src_row, it->second.first, dst_row, stream);
            } catch (...) {
            }
        }
        throw;
    }
}

void LoopedQwen4Executor::prefetch_decode_rows(LoopedSequenceState& state,
                                              const std::int32_t* token_ids,
                                              int rows,
                                              cudaStream_t stream) {
    if (state.prelude_state >= 0) {
        prelude_->prefetch_decode_rows(state.prelude_state, token_ids, rows, stream);
    }
}

void LoopedQwen4Executor::grow_for_step(LoopedSequenceState& state, int tokens_per_row, int rows,
                                       cudaStream_t stream) {
    if (state.prelude_state >= 0) {
        prelude_->grow_for_step(state.prelude_state, tokens_per_row, rows, stream);
    }
    if (state.coda_state >= 0) {
        coda_->grow_for_step(state.coda_state, tokens_per_row, rows, stream);
    }
    for (auto& per_pass : state.pass_core_states) {
        for (std::size_t s = 0; s < per_pass.size(); ++s) {
            if (per_pass[s] < 0) continue;
            core_segments_[s]->grow_for_step(per_pass[s], tokens_per_row, rows, stream);
        }
    }
}

void LoopedQwen4Executor::swap_row(LoopedSequenceState& state, int row_a, int row_b,
                                  cudaStream_t stream) {
    if (row_a == row_b) return;
    if (state.prelude_state >= 0) prelude_->swap_row(state.prelude_state, row_a, row_b, stream);
    if (state.coda_state >= 0) coda_->swap_row(state.coda_state, row_a, row_b, stream);
    for (auto& per_pass : state.pass_core_states) {
        for (std::size_t s = 0; s < per_pass.size(); ++s) {
            if (per_pass[s] < 0) continue;
            core_segments_[s]->swap_row(per_pass[s], row_a, row_b, stream);
        }
    }
}

void LoopedQwen4Executor::reset_row(LoopedSequenceState& state, int row, cudaStream_t stream) {
    if (state.prelude_state >= 0) prelude_->reset_row(state.prelude_state, row, stream);
    if (state.coda_state >= 0) coda_->reset_row(state.coda_state, row, stream);
    for (auto& per_pass : state.pass_core_states) {
        for (std::size_t s = 0; s < per_pass.size(); ++s) {
            if (per_pass[s] < 0) continue;
            core_segments_[s]->reset_row(per_pass[s], row, stream);
        }
    }
}

}  // namespace homeengine::looped

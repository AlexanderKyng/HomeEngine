#pragma once

// Serving backend that runs native Looped Qwen4-35B-A3B (qwen4_moe) on the
// 2-rank NVLink executor behind the OpenAI-compatible server.
//
// Pipeline per forward: embedding lookup -> HC stream expansion ->
// LoopedQwen4Tp2Executor (prelude / T core passes / coda over NVLink P2P) ->
// final HC readout -> EXL3 W8A8 lm_head -> logits.
//
// Requires the EXL3 W6A8 checkpoint (LIN-59): the BF16 shards (~70 GB) do not
// fit 2x24 GB. When the checkpoint includes PLE/Engram (layers.1.ple +
// ngram_embedding.safetensors), enable_ple=true wires it after layer 0.

#include "homeengine/openai_server.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace homeengine::server {

struct Qwen4LoopedBackendConfig {
    std::filesystem::path checkpoint_dir;  // EXL3 qwen4_moe checkpoint directory
    std::filesystem::path adapter_path;    // optional; required for recurrent passes
    std::filesystem::path adapter_json;    // optional sidecar JSON when adapter_path is set
    std::filesystem::path tokenizer_dir;   // Qwen4 checkpoint (tokenizer-compat)
    // Optional PEFT LoRA directory (adapter_config.json + .safetensors). Applied to the four
    // self-attention projections of the full-attention layers, on top of the EXL3 W8A8
    // projection the backbone already computes. The adapter is installed as the startup
    // policy of a swappable set, so it can be replaced at runtime without a restart.
    std::filesystem::path lora_dir;
    // Start a swappable policy set with base installed, ready to receive adapters. Implied by
    // a non-empty `lora_dir`. Without either, no policy set exists, the delta launch never
    // enters a graph, and the forward is bit-identical to the run without an adapter.
    bool lora_hot_swap = false;
    // Adapters that can be held in device memory at once. A swap needs the outgoing and the
    // incoming one, so two is the useful default; each costs about 9.5 MiB per rank for a
    // rank-32 attention adapter.
    int lora_resident = 2;
    std::string model_id;
    int loop_passes = 0;                   // 0 uses adapter default or vanilla T=1
    int max_context = 16384;               // server-side context cap (model: 1M); sizes QSA state pools
    // Logical capacity a session gets when it does not ask for one. 0 means `max_context`.
    // A session may declare anything up to `max_context`, and the limit is enforced against that
    // session alone: a batch can hold a 512K main sequence next to 128K subagents, each paying for
    // its own cursor and none reserving for the others.
    int default_context_limit = 0;
    int prefill_chunk = 256;               // tokens per executor forward; per-layer scratch pools
                                           // scale with this (~0.85 GiB/layer at 2048), and resident
                                           // EXL3 weights (~32 GiB over both GPUs) plus scratch/state
                                           // must fit 2x24 GiB
    std::array<int, 2> devices{0, 1};
    int split_layer = 20;                  // snapped to a core-segment boundary
    std::size_t gpu_memory_limit_mib = 0;  // 0 -> available VRAM policy
    bool enable_ple = true;                // PLE/Engram (layers.1.ple + ngram_embedding.safetensors)
    double loop_cd_omega = -1.0;           // < 0 -> adapter JSON default; >= 0 -> override LoopCD omega
    int max_sessions = 1;                  // concurrent sessions; per-layer state pools are sized
                                           // (max_passes+1) * max_sessions — raise together with
                                           // lowering max_context if more concurrency is needed
    // Candidate width the device sampler reserves per decode step. A request asking for
    // more captured candidates than this falls back to the host sampler rather than
    // silently truncating its logprob list.
    int capture_top_k = 8;
    // Native multi-sequence execution: several independent sequences share one forward,
    // each owning a batch row with its own context length, KV cursor and recurrent state.
    // Off by default; the single-sequence path is unchanged when it is off.
    bool multi_sequence = false;
    // Batch rows (concurrent sequences) to provision. Every per-layer state slot is sized
    // for this many rows at `max_context`, so this is what mostly bounds VRAM.
    int multi_sequence_batch = 4;
};

[[nodiscard]] std::unique_ptr<IServingBackend> create_qwen4_looped_backend(Qwen4LoopedBackendConfig config);

// Identity of the attached policy adapter, or an empty string when none is loaded. Stable
// across processes for the same directory, so a rollout can name the policy it was scored on.
[[nodiscard]] std::string qwen4_lora_identity(const IServingBackend& backend);
// Device bytes the attached adapter's factors occupy on one rank.
[[nodiscard]] std::size_t qwen4_lora_bytes(const IServingBackend& backend);

// Qualification-only accessors for the native multi-sequence path. They let a harness or a
// benchmark compare a batch row's logits against the single-sequence path without widening
// IServingBackend. All of them are no-ops on a single-sequence or foreign backend.
[[nodiscard]] bool qwen4_multi_sequence_enabled(const IServingBackend& backend);
[[nodiscard]] bool qwen4_multi_sequence_logits_enabled(const IServingBackend& backend);
[[nodiscard]] int qwen4_multi_sequence_rows(const IServingBackend& backend);
[[nodiscard]] int qwen4_multi_sequence_active(const IServingBackend& backend);
// How many times the scheduler moved rows so a sequence that is not decoding could not hold up
// the ones that are, and what those moves cost. A parked sequence's state is exchanged with the
// row it moves to, in place, so a resumption continues from exactly the state it left and the
// batch needs no row of its own to do it.
[[nodiscard]] int qwen4_multi_sequence_parks(const IServingBackend& backend);
[[nodiscard]] long long qwen4_multi_sequence_park_micros(const IServingBackend& backend);
// Steps the device cut short because it had no page for the next row. Zero in a run that stayed
// inside the device's memory, so an admission that ran out of VRAM is distinguishable from one
// that was merely slow.
[[nodiscard]] int qwen4_multi_sequence_denials(const IServingBackend& backend);
// The sequence's own logical capacity, as the backend granted it. 0 on a session that asked for
// the default or on a foreign backend.
[[nodiscard]] int qwen4_session_context_limit(const IServingBackend::Session& session);
// What the page-mapped state actually holds, per rank. A declared window costs address space;
// these are the bytes the device is backing right now, the ones it retains for the next row, and
// the peak it has reached. `chunks_denied` counts the page requests a full device refused, which
// is how an admission that ran out of VRAM is distinguishable from one that was merely slow.
struct Qwen4PageMemory {
    std::size_t reserved_bytes = 0;   // address space the paged caches reserved, backed or not
    std::size_t mapped_bytes = 0;     // device bytes those caches hold behind a reservation
    std::size_t idle_bytes = 0;       // device bytes retained for the next row
    std::size_t peak_bytes = 0;       // most the device ever held for them
    std::uint64_t chunks_created = 0;
    std::uint64_t chunks_reused = 0;
    std::uint64_t pages_mapped = 0;
    std::uint64_t chunks_denied = 0;
};
[[nodiscard]] std::array<Qwen4PageMemory, 2> qwen4_multi_sequence_memory(const IServingBackend& backend);
// Hands the page pool's retained chunks back to the driver and returns the bytes released. The pool
// keeps a retired row's pages so the next admission costs a page-table update instead of a physical
// allocation, which is the right production behaviour and the wrong thing for a capacity
// measurement: with the pool holding nothing, the frontier a run reports is the driver's and not
// the pool's. Mapped pages are untouched, so calling this under a live batch costs the batch
// nothing. A qualification control; nothing in the engine calls it.
[[nodiscard]] std::size_t qwen4_release_idle_pages(IServingBackend& backend);
// Tokens the single-row prefill lane is holding. Every admission goes through that lane and copies
// its prompt into a batch row, so between admissions it must read zero: a prompt that failed to
// become a row has to leave nothing of itself in front of the next sequence's prompt. A
// qualification accessor; nothing in the engine calls it.
[[nodiscard]] int qwen4_prefill_lane_tokens(const IServingBackend& backend);
[[nodiscard]] std::vector<float> qwen4_multi_sequence_take_step_logits(IServingBackend& backend,
                                                                       int step, int row);
[[nodiscard]] int qwen4_multi_sequence_step_logits_count(const IServingBackend& backend);
// Which session a dumped row carried. The dump is indexed by row because that is how the step
// wrote it, but a row is a slot, not a sequence: retiring a sequence compacts the survivors
// down into the freed rows and parking one swaps it above the rows that decode, so the session
// a row holds changes between steps. A reader that pairs rows with sessions by the order it
// admitted them is wrong exactly in the phases that move a row, and reads the mismatch it
// created as a numerical divergence. Null when the dump is off or the step or row is out of
// range.
[[nodiscard]] const IServingBackend::Session* qwen4_multi_sequence_step_row_session(
    const IServingBackend& backend, int step, int row);

// Qualification-only control: disable or re-enable single-sequence CUDA graph capture/replay
// on an existing backend instance so a harness can compare graph-replayed stateful decode
// against an eager fresh-session reference without loading the model twice. No-op on foreign backends.
void qwen4_set_mono_decode_graph_disabled(IServingBackend& backend, bool disabled);

}  // namespace homeengine::server

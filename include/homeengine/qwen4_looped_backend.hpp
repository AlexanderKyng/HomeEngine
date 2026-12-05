#pragma once

// Serving backend that runs native Looped Qwen4-35B-A3B (qwen4_moe) on the
// 2-rank NVLink executor behind the OpenAI-compatible server.
//
// Pipeline per forward: embedding lookup -> HC stream expansion ->
// LoopedQwen4Tp2Executor (prelude / T core passes / coda over NVLink P2P) ->
// final HC readout -> EXL3 W8A8 lm_head -> logits.
//
// Requires the EXL3 W6A8 checkpoint (LIN-59): the BF16 shards (~70 GB) do not
// fit 2x24 GB. The PLE/Engram term (layers.1.ple + ngram table) is wired as a
// hook but disabled until the LIN-59 INT8 PLE table lands; both Terminal-Bench
// arms use the same backend, so the T=1 vs T=3 comparison is unaffected.

#include "homeengine/openai_server.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace homeengine::server {

struct Qwen4LoopedBackendConfig {
    std::filesystem::path checkpoint_dir;  // EXL3 qwen4_moe checkpoint directory
    std::filesystem::path adapter_path;    // ckpt_best_alesha_v3.safetensors
    std::filesystem::path adapter_json;    // optional sidecar JSON
    std::filesystem::path tokenizer_dir;   // Qwen4 checkpoint (tokenizer-compat)
    std::string model_id = "Qwen4-35B-A3B-looped";
    int loop_passes = 3;                   // serving T; clamped to max_trained_passes
    int max_context = 16384;               // server-side context cap (model: 1M); sizes QSA state pools
    int prefill_chunk = 256;               // tokens per executor forward; per-layer scratch pools
                                           // scale with this (~0.85 GiB/layer at 2048), and resident
                                           // EXL3 weights (~32 GiB over both GPUs) plus scratch/state
                                           // must fit 2x24 GiB
    std::array<int, 2> devices{0, 1};
    int split_layer = 20;                  // snapped to a core-segment boundary
    std::size_t gpu_memory_limit_mib = 0;  // 0 -> available VRAM policy
    bool enable_ple = false;               // PLE hook (pending LIN-59 INT8 table)
    int max_sessions = 1;                  // concurrent sessions; per-layer state pools are sized
                                           // (max_passes+1) * max_sessions — raise together with
                                           // lowering max_context if more concurrency is needed
};

[[nodiscard]] std::unique_ptr<IServingBackend> create_qwen4_looped_backend(Qwen4LoopedBackendConfig config);

}  // namespace homeengine::server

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

namespace homeengine::server {

struct Qwen4LoopedBackendConfig {
    std::filesystem::path checkpoint_dir;  // EXL3 qwen4_moe checkpoint directory
    std::filesystem::path adapter_path;    // optional; required for recurrent passes
    std::filesystem::path adapter_json;    // optional sidecar JSON when adapter_path is set
    std::filesystem::path tokenizer_dir;   // Qwen4 checkpoint (tokenizer-compat)
    std::string model_id;
    int loop_passes = 0;                   // 0 uses adapter default or vanilla T=1
    int max_context = 16384;               // server-side context cap (model: 1M); sizes QSA state pools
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
};

[[nodiscard]] std::unique_ptr<IServingBackend> create_qwen4_looped_backend(Qwen4LoopedBackendConfig config);

}  // namespace homeengine::server

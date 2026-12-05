#pragma once

// Deterministic mock IServingBackend for exercising the OpenAI-compatible server
// end-to-end without a model checkpoint (HTTP/SSE/sampling/chat-template/metrics).
// When a tokenizer directory is provided, chat templating and decoding use the
// real Qwen4 tokenizer worker; otherwise a naive whitespace tokenizer is used.

#include "homeengine/openai_server.hpp"

#include <filesystem>
#include <memory>
#include <string>

namespace homeengine::server {

struct MockBackendConfig {
    std::string model_id = "homeengine-mock";
    int vocab_size = 248320;
    std::vector<std::int32_t> eos_token_ids{248046, 248044};
    int context_window = 32768;
    std::filesystem::path tokenizer_dir;  // empty -> naive tokenizer
    std::string reply_prefix = "Mock reply: you said \"";
    std::string reply_suffix = "\".";
};

[[nodiscard]] std::unique_ptr<IServingBackend> create_mock_backend(MockBackendConfig config);

}  // namespace homeengine::server

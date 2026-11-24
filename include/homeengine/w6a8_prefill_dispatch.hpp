#pragma once

#include <cstdint>

namespace homeengine::runtime {

inline constexpr bool w6a8_temp_i8_chunk_length_eligible(int request_context_tokens,
                                                         int past_context_tokens,
                                                         int chunk_tokens,
                                                         int m_rows) noexcept {
    constexpr int max_context_tokens = 32768;
    return request_context_tokens >= 0 && request_context_tokens <= max_context_tokens &&
           past_context_tokens >= 0 && chunk_tokens > 0 && m_rows >= 1024 &&
           static_cast<std::int64_t>(past_context_tokens) + chunk_tokens <= max_context_tokens;
}

}  // namespace homeengine::runtime

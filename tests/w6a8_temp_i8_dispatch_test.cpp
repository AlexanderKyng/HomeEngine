#include "homeengine/w6a8_prefill_dispatch.hpp"

#include <algorithm>
#include <iostream>
#include <string_view>

namespace {

bool check_request(std::string_view name, int initial_context, int appended_tokens,
                   int chunk_size, bool expected_eligible) {
    const int total_context = initial_context + appended_tokens;
    int past_context = initial_context;
    int chunks = 0;
    int eligible_chunks = 0;
    while (past_context < total_context) {
        const int chunk_tokens = std::min(chunk_size, total_context - past_context);
        const bool eligible = homeengine::runtime::w6a8_temp_i8_chunk_length_eligible(
            total_context, past_context, chunk_tokens, chunk_tokens);
        ++chunks;
        eligible_chunks += eligible;
        if (eligible != expected_eligible) {
            std::cerr << "W6A8_TEMP_I8_DISPATCH_TEST_STATUS: FAIL " << name
                      << " chunk_start=" << past_context << " chunk_tokens=" << chunk_tokens
                      << " eligible=" << eligible << '\n';
            return false;
        }
        past_context += chunk_tokens;
    }
    std::cout << name << " chunks=" << chunks << " temp_i8_chunks=" << eligible_chunks << '\n';
    return true;
}

}  // namespace

int main() {
    if (!check_request("context_32767", 0, 32767, 2048, true) ||
        !check_request("context_32768", 0, 32768, 2048, true) ||
        !check_request("context_32769", 0, 32769, 2048, false) ||
        !check_request("context_65536", 0, 65536, 2048, false) ||
        !check_request("resumed_context_32768", 16384, 16384, 2048, true) ||
        !check_request("resumed_context_33000", 16000, 17000, 2048, false) ||
        !check_request("guard_only_context_524288", 0, 524288, 2048, false) ||
        homeengine::runtime::w6a8_temp_i8_chunk_length_eligible(32768, 0, 2048, 1)) {
        std::cerr << "W6A8_TEMP_I8_DISPATCH_TEST_STATUS: FAIL\n";
        return 1;
    }
    std::cout << "W6A8_TEMP_I8_DISPATCH_TEST_STATUS: PASS\n";
    return 0;
}

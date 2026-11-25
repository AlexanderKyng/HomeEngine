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
    using namespace homeengine::runtime;

    if (!check_request("context_32767", 0, 32767, 2048, true) ||
        !check_request("context_32768", 0, 32768, 2048, true) ||
        !check_request("context_32769", 0, 32769, 2048, false) ||
        !check_request("context_65536", 0, 65536, 2048, false) ||
        !check_request("resumed_context_32768", 16384, 16384, 2048, true) ||
        !check_request("resumed_context_33000", 16000, 17000, 2048, false) ||
        !check_request("guard_only_context_524288", 0, 524288, 2048, false) ||
        !check_request("short_chunk_512", 0, 512, 2048, false) ||
        w6a8_temp_i8_chunk_length_eligible(32768, 0, 2048, 1)) {
        std::cerr << "W6A8_TEMP_I8_DISPATCH_TEST_STATUS: FAIL chunk length checks\n";
        return 1;
    }

    const W6A8TempI8ModelQuery base_model{
        .enable_w6a8_otf = true,
        .force_w6a8_opt3a_prefill = false,
        .enable_tp2 = true,
        .contiguous_bf16_kv = true,
        .native_rope_only = true,
        .allow_sage_int8_prefill = true,
        .enable_prefill_cuda_graph = false,
        .max_context_tokens = 32768,
        .max_forward_tokens = 2048,
    };
    auto fail_if = [](bool cond, const char* msg) {
        if (cond) {
            std::cerr << "W6A8_TEMP_I8_DISPATCH_TEST_STATUS: FAIL " << msg << '\n';
            return true;
        }
        return false;
    };

    if (fail_if(!w6a8_temp_i8_model_eligible(base_model), "base_model") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.enable_w6a8_otf = false; return q; }()), "otf_off") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.force_w6a8_opt3a_prefill = true; return q; }()), "force_opt3a") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.enable_tp2 = false; return q; }()), "tp1") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.contiguous_bf16_kv = false; return q; }()), "non_bf16_kv") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.native_rope_only = false; return q; }()), "non_native_rope") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.allow_sage_int8_prefill = false; return q; }()), "fa2_bf16") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.enable_prefill_cuda_graph = true; return q; }()), "cuda_graph") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.max_context_tokens = 32769; return q; }()), "ctx_32769") ||
        fail_if(w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.max_forward_tokens = 1023; return q; }()), "fwd_1023") ||
        fail_if(!w6a8_temp_i8_model_eligible([&]{ auto q = base_model; q.max_forward_tokens = 1024; return q; }()), "fwd_1024")) {
        return 1;
    }

    const W6A8TempI8ChunkQuery base_chunk{
        .enable_w6a8_temp_i8_prefill = true,
        .force_w6a8_opt3a_prefill = false,
        .enable_tp2 = true,
        .contiguous_bf16_kv = true,
        .native_rope_state = true,
        .resolved_sage_int8_prefill = true,
        .enable_prefill_cuda_graph = false,
        .request_context_tokens = 32768,
        .past_context_tokens = 30720,
        .chunk_tokens = 2048,
        .m_rows = 2048,
    };
    if (fail_if(!w6a8_temp_i8_chunk_eligible(base_chunk), "base_chunk") ||
        fail_if(w6a8_temp_i8_chunk_eligible([&]{ auto q = base_chunk; q.enable_w6a8_temp_i8_prefill = false; return q; }()), "chunk_disabled") ||
        fail_if(w6a8_temp_i8_chunk_eligible([&]{ auto q = base_chunk; q.force_w6a8_opt3a_prefill = true; return q; }()), "chunk_force_opt3a") ||
        fail_if(w6a8_temp_i8_chunk_eligible([&]{ auto q = base_chunk; q.native_rope_state = false; return q; }()), "chunk_yarn2") ||
        fail_if(w6a8_temp_i8_chunk_eligible([&]{ auto q = base_chunk; q.enable_prefill_cuda_graph = true; return q; }()), "chunk_graph") ||
        fail_if(w6a8_temp_i8_chunk_eligible([&]{ auto q = base_chunk; q.request_context_tokens = 32769; return q; }()), "chunk_32769") ||
        fail_if(w6a8_temp_i8_chunk_eligible([&]{ auto q = base_chunk; q.chunk_tokens = 1; q.m_rows = 1; q.request_context_tokens = 32769; q.past_context_tokens = 32768; return q; }()), "decode_after_32k") ||
        fail_if(!w6a8_temp_i8_chunk_eligible([&]{ auto q = base_chunk; q.chunk_tokens = 256; q.m_rows = 1024; return q; }()), "batched_1024")) {
        return 1;
    }

    std::cout << "W6A8_TEMP_I8_DISPATCH_TEST_STATUS: PASS\n";
    return 0;
}

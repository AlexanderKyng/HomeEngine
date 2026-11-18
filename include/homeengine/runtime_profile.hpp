#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string_view>

namespace homeengine::runtime::profile {

inline thread_local std::uint64_t call_id = 0;
inline thread_local int layer_id = -1;
struct SafetensorsProfile {
    double cpu_us = 0.0;
    double device_us = 0.0;
    double pool_us = 0.0;
    double memcpy_us = 0.0;
    double external_exl3_cpu_us = 0.0;
    std::uint64_t cpu_calls = 0;
    std::uint64_t device_calls = 0;
    std::uint64_t pool_calls = 0;
    std::uint64_t memcpy_calls = 0;
    std::uint64_t cpu_bytes = 0;
    std::uint64_t device_bytes = 0;
    std::uint64_t routed_expert_bytes = 0;
    std::uint64_t shared_expert_bytes = 0;
    std::uint64_t other_weight_bytes = 0;
    std::uint64_t routed_expert_calls = 0;
    std::uint64_t shared_expert_calls = 0;
    std::uint64_t other_weight_calls = 0;
    std::uint64_t external_exl3_cpu_calls = 0;
    std::uint64_t external_exl3_cpu_bytes = 0;
};
inline thread_local SafetensorsProfile safetensors_profile;

inline bool safetensors_enabled() noexcept {
    static const bool enabled = [] {
        const char* path = std::getenv("HOMEENGINE_DECODE_SAFETENSORS_PROFILE_CSV");
        return path != nullptr && *path != '\0';
    }();
    return enabled;
}

inline void set_context(std::uint64_t call, int layer) noexcept {
    call_id = call;
    layer_id = layer;
    safetensors_profile = {};
}

inline void clear_context() noexcept {
    call_id = 0;
    layer_id = -1;
}

inline void record_safetensors_cpu(std::uint64_t bytes,
                                   std::chrono::steady_clock::duration duration) noexcept {
    safetensors_profile.cpu_us += std::chrono::duration<double, std::micro>(duration).count();
    ++safetensors_profile.cpu_calls;
    safetensors_profile.cpu_bytes += bytes;
}

inline void record_safetensors_device(std::uint64_t bytes,
                                      std::chrono::steady_clock::duration duration,
                                      std::string_view tensor_name) noexcept {
    safetensors_profile.device_us += std::chrono::duration<double, std::micro>(duration).count();
    ++safetensors_profile.device_calls;
    safetensors_profile.device_bytes += bytes;
    if (tensor_name.find(".mlp.experts.") != std::string_view::npos) {
        safetensors_profile.routed_expert_bytes += bytes;
        ++safetensors_profile.routed_expert_calls;
    } else if (tensor_name.find(".mlp.shared_expert.") != std::string_view::npos) {
        safetensors_profile.shared_expert_bytes += bytes;
        ++safetensors_profile.shared_expert_calls;
    } else {
        safetensors_profile.other_weight_bytes += bytes;
        ++safetensors_profile.other_weight_calls;
    }
}

inline void record_safetensors_pool(std::chrono::steady_clock::duration duration) noexcept {
    safetensors_profile.pool_us += std::chrono::duration<double, std::micro>(duration).count();
    ++safetensors_profile.pool_calls;
}

inline void record_safetensors_memcpy(std::chrono::steady_clock::duration duration) noexcept {
    safetensors_profile.memcpy_us += std::chrono::duration<double, std::micro>(duration).count();
    ++safetensors_profile.memcpy_calls;
}

inline void record_external_exl3_cpu(std::uint64_t bytes,
                                     std::chrono::steady_clock::duration duration) noexcept {
    safetensors_profile.external_exl3_cpu_us +=
        std::chrono::duration<double, std::micro>(duration).count();
    ++safetensors_profile.external_exl3_cpu_calls;
    safetensors_profile.external_exl3_cpu_bytes += bytes;
}

inline void flush_safetensors_profile() {
    const char* path = std::getenv("HOMEENGINE_DECODE_SAFETENSORS_PROFILE_CSV");
    if (path == nullptr || *path == '\0') return;
    static std::ofstream out(path, std::ios::out | std::ios::trunc);
    static bool header = false;
    if (!out) return;
    if (!header) {
        out << "call,layer,cpu_calls,cpu_bytes,cpu_us,device_calls,device_bytes,device_us,routed_expert_calls,routed_expert_bytes,shared_expert_calls,shared_expert_bytes,other_weight_calls,other_weight_bytes,pool_calls,pool_us,memcpy_calls,memcpy_us,external_exl3_cpu_calls,external_exl3_cpu_bytes,external_exl3_cpu_us\n";
        header = true;
    }
    const auto& p = safetensors_profile;
    out << call_id << ',' << layer_id << ',' << p.cpu_calls << ',' << p.cpu_bytes << ',' << p.cpu_us
        << ',' << p.device_calls << ',' << p.device_bytes << ',' << p.device_us
        << ',' << p.routed_expert_calls << ',' << p.routed_expert_bytes
        << ',' << p.shared_expert_calls << ',' << p.shared_expert_bytes
        << ',' << p.other_weight_calls << ',' << p.other_weight_bytes
        << ',' << p.pool_calls << ',' << p.pool_us << ',' << p.memcpy_calls << ',' << p.memcpy_us
        << ',' << p.external_exl3_cpu_calls << ',' << p.external_exl3_cpu_bytes
        << ',' << p.external_exl3_cpu_us << '\n';
    out.flush();
}

inline void record_cpu_moe(std::uint64_t cpu_slots,
                           std::chrono::steady_clock::duration duration,
                           std::uint64_t h2d_bytes = 0) {
    const char* path = std::getenv("HOMEENGINE_DECODE_MOE_PROFILE_CSV");
    if (path == nullptr || *path == '\0') return;
    static std::ofstream out(path, std::ios::out | std::ios::trunc);
    static bool header = false;
    if (!out) return;
    if (!header) {
        out << "call,layer,cpu_slots,cpu_us,cpu_output_h2d_bytes\n";
        header = true;
    }
    const auto us = std::chrono::duration<double, std::micro>(duration).count();
    out << call_id << ',' << layer_id << ',' << cpu_slots << ',' << us << ',' << h2d_bytes << '\n';
    out.flush();
}

}  // namespace homeengine::runtime::profile

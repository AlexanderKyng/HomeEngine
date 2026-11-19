#include "homeengine/exl3_kernel.hpp"
#include "homeengine/cpu_exl3_expert.hpp"
#include "homeengine/model_loader.hpp"
#include "homeengine/qwen38_flash_next_layer.hpp"
#include "homeengine/tensor.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using homeengine::cuda::cuda_check;
using homeengine::runtime::CheckpointStore;
using homeengine::runtime::GdnLayerState;
using homeengine::runtime::Layer0Config;
using homeengine::runtime::LayerMemoryReport;
using homeengine::runtime::LayerPrecisionMode;
using homeengine::runtime::MoeExecutionStats;
using homeengine::runtime::Qwen38FlashNextLayer0;

struct ErrorMetrics {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rmse = 0.0;
    double relative_l2 = 0.0;
    double cosine = 0.0;
};

template <typename T>
std::vector<T> read_bin(const std::filesystem::path& path, std::size_t expected_elems = 0) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open fixture file: " + path.string());
    }
    const std::streamsize bytes = ifs.tellg();
    if (bytes < 0 || (static_cast<std::size_t>(bytes) % sizeof(T)) != 0) {
        throw std::runtime_error("Invalid fixture file byte size: " + path.string());
    }
    const std::size_t count = static_cast<std::size_t>(bytes) / sizeof(T);
    if (expected_elems != 0 && count != expected_elems) {
        throw std::runtime_error("Fixture element count mismatch in " + path.string() +
                                 ": got " + std::to_string(count) +
                                 ", expected " + std::to_string(expected_elems));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<T> out(count);
    if (bytes > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), bytes)) {
        throw std::runtime_error("Failed reading fixture file: " + path.string());
    }
    return out;
}

std::vector<float> bf16_to_f32(const std::vector<std::uint16_t>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        __nv_bfloat16 b;
        const std::uint16_t raw = src[i];
        static_assert(sizeof(b) == sizeof(raw));
        __builtin_memcpy(&b, &raw, sizeof(raw));
        out[i] = __bfloat162float(b);
    }
    return out;
}

ErrorMetrics compute_metrics(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) {
        throw std::invalid_argument("compute_metrics: size mismatch or empty");
    }
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            throw std::runtime_error("Non-finite value encountered at index " + std::to_string(i));
        }
        const double d = std::abs(va - vb);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
        sum_sq += d * d;
        dot += va * vb;
        norm_a += va * va;
        norm_b += vb * vb;
    }
    const double n = static_cast<double>(a.size());
    const double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
    ErrorMetrics m;
    m.max_abs = max_abs;
    m.mean_abs = sum_abs / n;
    m.rmse = std::sqrt(sum_sq / n);
    m.relative_l2 = norm_b > 0.0 ? std::sqrt(sum_sq / norm_b) :
                    (sum_sq == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
    m.cosine = denom > 0.0 ? (dot / denom) : (norm_a == norm_b ? 1.0 : 0.0);
    return m;
}

std::size_t read_host_vmrss_bytes() {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            std::size_t kb = 0;
            iss >> kb;
            return kb * 1024ull;
        }
    }
    return 0;
}

void print_metrics(const std::string& label, const ErrorMetrics& m) {
    std::cout << "  " << std::left << std::setw(42) << label
              << " cos=" << std::fixed << std::setprecision(6) << m.cosine
              << " rmse=" << std::setprecision(6) << m.rmse
              << " rL2=" << std::setprecision(6) << m.relative_l2
              << " mean_abs=" << std::setprecision(6) << m.mean_abs
              << " max_abs=" << std::setprecision(6) << m.max_abs << "\n";
}

bool check_exl3_linear_unit(const std::filesystem::path& exl3_model_dir,
                            const std::filesystem::path& exl3_fixtures_dir) {
    std::cout << "[Unit] SM86 exl3_linear_bf16 direct projection parity (real checkpoint weights)\n";
    const CheckpointStore store(exl3_model_dir);
    const auto h_in = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_in_16x2560.bin", 16 * 2560);
    const auto ref_qkv = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_qkv_out_16x10240.bin", 16 * 10240);
    const auto ref_e0_gate = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_e0_gate_out_16x640.bin", 16 * 640);

    auto run_proj = [&](const std::string& base_key,
                        int k,
                        int n,
                        const std::vector<std::uint16_t>& ref_u16,
                        const std::string& name) -> bool {
        const auto& tinfo = store.info(base_key + ".trellis");
        const int k2 = homeengine::cuda::exl3_k2_from_tile_width(static_cast<int>(tinfo.shape[2]));

        homeengine::cuda::DeviceBufferPool wpool(0, {
            store.info(base_key + ".trellis").byte_size,
            store.info(base_key + ".suh").byte_size,
            store.info(base_key + ".svh").byte_size,
        });
        homeengine::cuda::DeviceBufferPool spool(0, {
            16ull * static_cast<std::size_t>(k) * sizeof(std::uint16_t),
            16ull * 16ull * static_cast<std::size_t>(n) * sizeof(float),
            16ull * static_cast<std::size_t>(k) * sizeof(std::uint16_t),
            16ull * static_cast<std::size_t>(n) * sizeof(std::uint16_t),
        });

        auto d_trellis = store.load_device(base_key + ".trellis", wpool);
        auto d_suh = store.load_device(base_key + ".suh", wpool);
        auto d_svh = store.load_device(base_key + ".svh", wpool);
        auto d_a_had = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::F16, {16, k});
        auto d_split_c = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::F32, {16, 16, n});
        auto d_in = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::BF16, {16, k});
        auto d_out = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::BF16, {16, n});

        homeengine::cuda::CudaStream stream(0);
        d_in.copy_from_host(h_in.data(), h_in.size() * sizeof(std::uint16_t), stream.get());

        homeengine::cuda::Exl3GpuPtrs ptrs{
            static_cast<const std::uint16_t*>(d_trellis.data()),
            d_suh.data(),
            d_svh.data(),
            k,
            n,
            k2,
        };
        homeengine::cuda::Exl3LinearScratch scratch{
            d_a_had.data(),
            d_split_c.data_as<float>(),
            16,
        };

        // Prefill M=16
        homeengine::cuda::exl3_linear_bf16(d_in.data(), ptrs, scratch, d_out.data(), 16, stream.get());
        std::vector<std::uint16_t> out_m16(static_cast<std::size_t>(16) * n);
        d_out.copy_to_host(out_m16.data(), out_m16.size() * sizeof(std::uint16_t), stream.get());
        stream.synchronize();
        const auto m16_metrics = compute_metrics(bf16_to_f32(out_m16), bf16_to_f32(ref_u16));
        print_metrics(name + " M=16 (k2=" + std::to_string(k2) + ")", m16_metrics);

        // Decode M=1 (row 13)
        const void* d_in_row13 = static_cast<const std::uint16_t*>(d_in.data()) + static_cast<std::size_t>(13) * k;
        homeengine::cuda::exl3_linear_bf16(d_in_row13, ptrs, scratch, d_out.data(), 1, stream.get());
        std::vector<std::uint16_t> out_m1(static_cast<std::size_t>(n));
        cuda_check(cudaMemcpyAsync(out_m1.data(), d_out.data(),
                                   out_m1.size() * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "copy decode row13");
        stream.synchronize();
        std::vector<std::uint16_t> ref_row13(
            ref_u16.begin() + static_cast<std::ptrdiff_t>(13) * n,
            ref_u16.begin() + static_cast<std::ptrdiff_t>(14) * n);
        const auto m1_metrics = compute_metrics(bf16_to_f32(out_m1), bf16_to_f32(ref_row13));
        print_metrics(name + " M=1  (row 13)", m1_metrics);

        // Verify compressed residency ratio (< BF16 uncompressed size).
        const std::size_t comp_bytes = d_trellis.byte_size() + d_suh.byte_size() + d_svh.byte_size();
        const std::size_t bf16_bytes = static_cast<std::size_t>(k) * n * sizeof(std::uint16_t);
        std::cout << "    compressed_bytes=" << comp_bytes
                  << " vs uncompressed_bf16=" << bf16_bytes
                  << " (ratio=" << std::setprecision(3) << (static_cast<double>(comp_bytes) / bf16_bytes) << "x)\n";
        return m16_metrics.cosine >= 0.9999 && m1_metrics.cosine >= 0.9999 && comp_bytes < bf16_bytes;
    };

    bool ok = true;
    ok &= run_proj("model.language_model.layers.0.linear_attn.in_proj_qkv", 2560, 10240, ref_qkv, "in_proj_qkv 6bpw");
    ok &= run_proj("model.language_model.layers.0.mlp.experts.0.gate_proj", 2560, 640, ref_e0_gate, "expert0.gate 5bpw");
    return ok;
}

bool check_exl3_6bpw_w8a8(const std::filesystem::path& exl3_model_dir,
                          const std::filesystem::path& exl3_fixtures_dir) {
    using namespace homeengine::cuda;
    using homeengine::cpu::Exl3ProjectionView;
    std::cout << "[Unit] EXL3 6bpw explicit transforms around signed W8A8 IMMA\n";
    constexpr int k = 2560;
    constexpr int n = 10240;
    constexpr int max_m = 16;
    constexpr std::size_t workspace_bytes = 32u * 1024u * 1024u;
    const std::string key = "model.language_model.layers.0.linear_attn.in_proj_qkv";
    const CheckpointStore store(exl3_model_dir);
    const auto h_input = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_in_16x2560.bin", max_m * k);

    const auto raw_trellis = store.load_cpu(key + ".trellis");
    Exl3ProjectionView cpu_proj{
        reinterpret_cast<const std::uint16_t*>(raw_trellis.data()), nullptr, nullptr, k, n, 6, false};
    std::vector<std::int8_t> host_weights(static_cast<std::size_t>(k) * n);
    std::vector<float> host_weight_scales(n);
    const auto prep_start = std::chrono::steady_clock::now();
    homeengine::cpu::exl3_prepare_w8a8_6bpw(cpu_proj, host_weights.data(), host_weight_scales.data());
    const auto prep_stop = std::chrono::steady_clock::now();
    const double prep_ms = std::chrono::duration<double, std::milli>(prep_stop - prep_start).count();

    const auto& trellis_info = store.info(key + ".trellis");
    const auto& suh_info = store.info(key + ".suh");
    const auto& svh_info = store.info(key + ".svh");
    const auto prepared_bytes = W8A8Gemm::prepared_weight_bytes(n, k);
    const std::size_t max_input_bytes = static_cast<std::size_t>(max_m) * k * sizeof(std::uint16_t);
    const std::size_t max_i8_bytes = static_cast<std::size_t>(max_m) * k;
    const std::size_t max_scale_a_bytes = static_cast<std::size_t>(max_m) * sizeof(float);
    const std::size_t raw_weight_bytes = static_cast<std::size_t>(k) * n;
    const std::size_t scale_w_bytes = static_cast<std::size_t>(n) * sizeof(float);
    const std::size_t max_acc_bytes = static_cast<std::size_t>(max_m) * n * sizeof(std::int32_t);
    const std::size_t max_output_bytes = static_cast<std::size_t>(max_m) * n * sizeof(std::uint16_t);
    const std::size_t split_elems = exl3_max_split_c_elements(max_m, {{k, n}}, 16);

    DeviceBufferPool weight_pool(0, {trellis_info.byte_size, suh_info.byte_size, svh_info.byte_size});
    DeviceBufferPool scratch_pool(0, {
        max_input_bytes, max_input_bytes, max_i8_bytes, max_scale_a_bytes,
        raw_weight_bytes, prepared_bytes, scale_w_bytes, max_acc_bytes,
        max_output_bytes, max_output_bytes, max_output_bytes, max_input_bytes,
        static_cast<std::size_t>(k) * max_m * sizeof(std::uint16_t),
        split_elems * sizeof(float), workspace_bytes,
    });
    auto d_trellis = store.load_device(key + ".trellis", weight_pool);
    auto d_suh = store.load_device(key + ".suh", weight_pool);
    auto d_svh = store.load_device(key + ".svh", weight_pool);
    auto input = scratch_pool.acquire(max_input_bytes);
    auto transformed_input = scratch_pool.acquire(max_input_bytes);
    auto activation_i8 = scratch_pool.acquire(max_i8_bytes);
    auto activation_scales = scratch_pool.acquire(max_scale_a_bytes);
    auto raw_weights = scratch_pool.acquire(raw_weight_bytes);
    auto prepared_weights = scratch_pool.acquire(prepared_bytes);
    auto weight_scales = scratch_pool.acquire(scale_w_bytes);
    auto accumulators = scratch_pool.acquire(max_acc_bytes);
    auto transformed_output = scratch_pool.acquire(max_output_bytes);
    auto output = scratch_pool.acquire(max_output_bytes);
    auto exl3_reference = scratch_pool.acquire(max_output_bytes);
    auto a_had = scratch_pool.acquire(max_input_bytes);
    auto split_c = scratch_pool.acquire(split_elems * sizeof(float));
    auto workspace = scratch_pool.acquire(workspace_bytes);
    W8A8Gemm gemm(workspace);
    CudaStream stream(0);

    cuda_check(cudaMemcpyAsync(raw_weights.data(), host_weights.data(), raw_weight_bytes,
                               cudaMemcpyHostToDevice, stream.get()), "upload EXL3-derived INT8 weights");
    cuda_check(cudaMemcpyAsync(weight_scales.data(), host_weight_scales.data(), scale_w_bytes,
                               cudaMemcpyHostToDevice, stream.get()), "upload EXL3-derived weight scales");
    raw_weights.record_use(stream.get());
    weight_scales.record_use(stream.get());
    gemm.prepare_weights(raw_weights, prepared_weights, n, k, stream.get());

    Exl3GpuPtrs gpu_proj{};
    gpu_proj.trellis = static_cast<const std::uint16_t*>(d_trellis.data());
    gpu_proj.suh_f16 = d_suh.data();
    gpu_proj.svh_f16 = d_svh.data();
    gpu_proj.k = k;
    gpu_proj.n = n;
    gpu_proj.k2 = 12;
    Exl3LinearScratch exl3_scratch{a_had.data(), static_cast<float*>(split_c.data()), 16};

    std::vector<std::uint16_t> in_host(max_m * k);
    std::copy(h_input.begin(), h_input.end(), in_host.begin());
    auto run_w8a8 = [&](int m) {
        const std::size_t input_bytes = static_cast<std::size_t>(m) * k * sizeof(std::uint16_t);
        cuda_check(cudaMemcpyAsync(input.data(), in_host.data(), input_bytes, cudaMemcpyHostToDevice, stream.get()),
                   "upload EXL3 W8A8 input");
        exl3_w8a8_input_transform_bf16(input.data(), d_suh.data(), transformed_input.data(), m, k, stream.get());
        transformed_input.record_use(stream.get());
        w8a8_linear_prepared(gemm, transformed_input, activation_i8, activation_scales,
                             prepared_weights, weight_scales, accumulators, transformed_output,
                             m, n, k, stream.get());
        transformed_output.record_use(stream.get());
        exl3_w8a8_output_transform_bf16(transformed_output.data(), d_svh.data(), output.data(), m, n, stream.get());
        output.record_use(stream.get());
    };
    auto run_exl3 = [&](int m, void* out) {
        const std::size_t input_bytes = static_cast<std::size_t>(m) * k * sizeof(std::uint16_t);
        cuda_check(cudaMemcpyAsync(input.data(), in_host.data(), input_bytes, cudaMemcpyHostToDevice, stream.get()),
                   "upload EXL3 reference input");
        exl3_linear_bf16(input.data(), gpu_proj, exl3_scratch, out, m, stream.get());
    };

    bool ok = true;
    for (const int m : {1, 16}) {
        run_exl3(m, exl3_reference.data());
        run_w8a8(m);
        std::vector<std::uint16_t> ref(static_cast<std::size_t>(m) * n), actual(ref.size());
        cuda_check(cudaMemcpyAsync(ref.data(), exl3_reference.data(), ref.size() * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream.get()), "download EXL3 W8A8 oracle");
        cuda_check(cudaMemcpyAsync(actual.data(), output.data(), actual.size() * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream.get()), "download EXL3 W8A8 output");
        stream.synchronize();
        const auto metrics = compute_metrics(bf16_to_f32(actual), bf16_to_f32(ref));
        print_metrics("6bpw W8A8 vs EXL3 M=" + std::to_string(m), metrics);
        ok &= metrics.cosine >= 0.999 && metrics.rmse <= 0.005;
    }

    // Warm both routes and take alternating event samples. Weight preparation
    // is deliberately excluded because prepared weights are reused per layer.
    for (int i = 0; i < 3; ++i) {
        run_exl3(1, transformed_output.data());
        run_w8a8(1);
    }
    stream.synchronize();
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda_check(cudaEventCreate(&start), "create EXL3 W8A8 timing event");
    cuda_check(cudaEventCreate(&stop), "create EXL3 W8A8 timing event");
    auto time_route = [&](bool use_w8a8) {
        constexpr int iterations = 20;
        cuda_check(cudaEventRecord(start, stream.get()), "record EXL3 W8A8 timing start");
        for (int i = 0; i < iterations; ++i) {
            if (use_w8a8) run_w8a8(1);
            else run_exl3(1, transformed_output.data());
        }
        cuda_check(cudaEventRecord(stop, stream.get()), "record EXL3 W8A8 timing stop");
        cuda_check(cudaEventSynchronize(stop), "synchronize EXL3 W8A8 timing");
        float ms = 0.0f;
        cuda_check(cudaEventElapsedTime(&ms, start, stop), "measure EXL3 W8A8 timing");
        return ms * 1000.0f / iterations;
    };
    std::vector<float> exl3_us, w8a8_us;
    for (int r = 0; r < 5; ++r) {
        if ((r & 1) == 0) {
            exl3_us.push_back(time_route(false));
            w8a8_us.push_back(time_route(true));
        } else {
            w8a8_us.push_back(time_route(true));
            exl3_us.push_back(time_route(false));
        }
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    auto median = [](std::vector<float>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::cout << "  M=1 CUDA-event latency exl3=" << median(exl3_us)
              << " us w8a8=" << median(w8a8_us) << " us prep_cpu=" << prep_ms << " ms\n";
    return ok;
}

struct ModeRunResult {
    std::vector<std::uint16_t> prefill_out;
    std::vector<std::uint16_t> prefill_repeat_out;
    std::vector<std::uint16_t> prefill_conv;
    std::vector<float> prefill_rec;
    std::vector<std::uint16_t> decode_out;
    std::vector<std::uint16_t> decode_conv;
    std::vector<float> decode_rec;
    LayerMemoryReport mem_before{};
    LayerMemoryReport mem_after{};
    MoeExecutionStats stats{};
    bool pools_unchanged = false;
    double prefill_ms = 0.0;
    double decode1_ms = 0.0;
    double prefill_cuda_event_ms = 0.0;
    double decode1_cuda_event_ms = 0.0;
    std::size_t host_vmrss_bytes = 0;
    std::size_t vram_baseline_bytes = 0;
    std::size_t vram_delta_bytes = 0;
};

ModeRunResult run_layer0_exl3_mode(const Layer0Config& cfg,
                                   const std::vector<std::uint16_t>& input_hyper,
                                   int batch_size,
                                   int seq_len,
                                   int split_len) {
    cuda_check(cudaSetDevice(cfg.device_id), "cudaSetDevice");
    cuda_check(cudaFree(nullptr), "cuda context init");
    std::size_t free_base = 0;
    std::size_t total_vram = 0;
    cuda_check(cudaMemGetInfo(&free_base, &total_vram), "cudaMemGetInfo baseline");
    const std::size_t vram_baseline = total_vram - free_base;

    homeengine::cuda::CudaStream stream(cfg.device_id);

    const std::size_t hc_dim = static_cast<std::size_t>(cfg.hc_count) * cfg.hidden_size;
    const std::size_t total_elems = static_cast<std::size_t>(batch_size) * seq_len * hc_dim;
    const std::size_t total_bytes = total_elems * sizeof(std::uint16_t);

    void* d_in = nullptr;
    void* d_out = nullptr;
    cuda_check(cudaMalloc(&d_in, total_bytes), "cudaMalloc d_in");
    cuda_check(cudaMalloc(&d_out, total_bytes), "cudaMalloc d_out");
    auto cleanup = [&]() noexcept {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
    };

    try {
        cuda_check(cudaMemcpyAsync(d_in, input_hyper.data(), total_bytes,
                                   cudaMemcpyHostToDevice, stream.get()),
                   "upload input_hyper");

        Qwen38FlashNextLayer0 layer(cfg);
        layer.load();

        GdnLayerState state_pre = layer.create_state(batch_size);
        GdnLayerState state_rep = layer.create_state(batch_size);

        ModeRunResult res;
        res.mem_before = layer.memory_report();

        // 1. Prefill B=1, T=16
        layer.forward(d_in, d_out, batch_size, seq_len, state_pre, nullptr, stream.get());
        stream.synchronize();

        res.prefill_out.resize(total_elems);
        res.prefill_conv.resize(state_pre.conv_state.numel());
        res.prefill_rec.resize(state_pre.recurrent_state.numel());
        cuda_check(cudaMemcpyAsync(res.prefill_out.data(), d_out, total_bytes,
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "download prefill_out");
        state_pre.conv_state.copy_to_host(res.prefill_conv.data(),
                                          state_pre.conv_state.byte_size(), stream.get());
        state_pre.recurrent_state.copy_to_host(res.prefill_rec.data(),
                                               state_pre.recurrent_state.byte_size(), stream.get());

        // 2. Determinism repeat check
        layer.forward(d_in, d_out, batch_size, seq_len, state_rep, nullptr, stream.get());
        res.prefill_repeat_out.resize(total_elems);
        cuda_check(cudaMemcpyAsync(res.prefill_repeat_out.data(), d_out, total_bytes,
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "download repeat_out");
        stream.synchronize();

        // 3. Chunked (12) + Stateful Single-Token Decode (4x1)
        state_pre.reset(stream.get());
        res.decode_out.resize(total_elems);
        const std::size_t split_elems = static_cast<std::size_t>(batch_size) * split_len * hc_dim;
        layer.forward(d_in, d_out, batch_size, split_len, state_pre, nullptr, stream.get());
        cuda_check(cudaMemcpyAsync(res.decode_out.data(), d_out, split_elems * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "download split chunk out");
        for (int t = split_len; t < seq_len; ++t) {
            const auto* d_tok_in = static_cast<const std::uint16_t*>(d_in) + static_cast<std::size_t>(t) * hc_dim;
            auto* d_tok_out = static_cast<std::uint16_t*>(d_out) + static_cast<std::size_t>(t) * hc_dim;
            layer.forward(d_tok_in, d_tok_out, batch_size, 1, state_pre, nullptr, stream.get());
            cuda_check(cudaMemcpyAsync(res.decode_out.data() + static_cast<std::size_t>(t) * hc_dim,
                                       d_tok_out, hc_dim * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToHost, stream.get()),
                       "download decode token out");
        }
        res.decode_conv.resize(state_pre.conv_state.numel());
        res.decode_rec.resize(state_pre.recurrent_state.numel());
        state_pre.conv_state.copy_to_host(res.decode_conv.data(),
                                          state_pre.conv_state.byte_size(), stream.get());
        state_pre.recurrent_state.copy_to_host(res.decode_rec.data(),
                                               state_pre.recurrent_state.byte_size(), stream.get());
        stream.synchronize();

        res.mem_after = layer.memory_report();
        res.stats = layer.moe_stats();
        res.pools_unchanged =
            (res.mem_before.weight_pool_reserved_bytes == res.mem_after.weight_pool_reserved_bytes) &&
            (res.mem_before.scratch_pool_reserved_bytes == res.mem_after.scratch_pool_reserved_bytes) &&
            (res.mem_before.state_pool_reserved_bytes == res.mem_after.state_pool_reserved_bytes);
        res.host_vmrss_bytes = read_host_vmrss_bytes();
        res.vram_baseline_bytes = vram_baseline;
        res.vram_delta_bytes =
            (res.mem_after.cuda_vram_used_bytes > vram_baseline)
                ? (res.mem_after.cuda_vram_used_bytes - vram_baseline)
                : 0;

        // 4. Latency measurement (warmup + 10 timed iterations)
        for (int w = 0; w < 2; ++w) {
            state_rep.reset(stream.get());
            layer.forward(d_in, d_out, batch_size, seq_len, state_rep, nullptr, stream.get());
            layer.forward(d_in, d_out, batch_size, 1, state_rep, nullptr, stream.get());
        }
        stream.synchronize();

        constexpr int ITERS = 10;
        constexpr int ROUNDS = 5;
        cudaEvent_t event_start = nullptr;
        cudaEvent_t event_stop = nullptr;
        cuda_check(cudaEventCreate(&event_start), "create full-layer timing start event");
        cuda_check(cudaEventCreate(&event_stop), "create full-layer timing stop event");
        std::vector<double> prefill_event_samples;
        std::vector<double> decode_event_samples;
        prefill_event_samples.reserve(ROUNDS);
        decode_event_samples.reserve(ROUNDS);
        const auto t0 = std::chrono::steady_clock::now();
        for (int round = 0; round < ROUNDS; ++round) {
            cuda_check(cudaEventRecord(event_start, stream.get()), "record full-layer prefill start");
            for (int it = 0; it < ITERS; ++it) {
                state_rep.reset(stream.get());
                layer.forward(d_in, d_out, batch_size, seq_len, state_rep, nullptr, stream.get());
            }
            cuda_check(cudaEventRecord(event_stop, stream.get()), "record full-layer prefill stop");
            cuda_check(cudaEventSynchronize(event_stop), "synchronize full-layer prefill event");
            float round_ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&round_ms, event_start, event_stop), "measure full-layer prefill event");
            prefill_event_samples.push_back(round_ms / ITERS);
        }
        stream.synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (ITERS * ROUNDS);
        std::sort(prefill_event_samples.begin(), prefill_event_samples.end());
        res.prefill_cuda_event_ms = prefill_event_samples[ROUNDS / 2];

        const auto d0 = std::chrono::steady_clock::now();
        for (int round = 0; round < ROUNDS; ++round) {
            cuda_check(cudaEventRecord(event_start, stream.get()), "record full-layer decode start");
            for (int it = 0; it < ITERS; ++it) {
                layer.forward(d_in, d_out, batch_size, 1, state_rep, nullptr, stream.get());
            }
            cuda_check(cudaEventRecord(event_stop, stream.get()), "record full-layer decode stop");
            cuda_check(cudaEventSynchronize(event_stop), "synchronize full-layer decode event");
            float round_ms = 0.0f;
            cuda_check(cudaEventElapsedTime(&round_ms, event_start, event_stop), "measure full-layer decode event");
            decode_event_samples.push_back(round_ms / ITERS);
        }
        stream.synchronize();
        const auto d1 = std::chrono::steady_clock::now();
        res.decode1_ms = std::chrono::duration<double, std::milli>(d1 - d0).count() / (ITERS * ROUNDS);
        std::sort(decode_event_samples.begin(), decode_event_samples.end());
        res.decode1_cuda_event_ms = decode_event_samples[ROUNDS / 2];
        cudaEventDestroy(event_start);
        cudaEventDestroy(event_stop);

        cleanup();
        return res;
    } catch (...) {
        cleanup();
        throw;
    }
}

void print_report(const std::string& label, const ModeRunResult& r) {
    const double mib = 1024.0 * 1024.0;
    std::cout << "  [" << label << " stats & memory]\n"
              << "    moe_calls=" << r.stats.forward_calls
              << " gpu_routed_slots=" << r.stats.gpu_routed_slots
              << " cpu_routed_slots=" << r.stats.cpu_routed_slots
              << " pools_unchanged=" << (r.pools_unchanged ? "true" : "false") << "\n"
              << "    weight_pool=" << std::setprecision(2) << (r.mem_after.weight_pool_reserved_bytes / mib) << " MiB"
              << " scratch_pool=" << (r.mem_after.scratch_pool_reserved_bytes / mib) << " MiB"
              << " state_pool=" << (r.mem_after.state_pool_reserved_bytes / mib) << " MiB"
              << " gpu_routed_compressed=" << (r.mem_after.gpu_routed_expert_bytes / mib) << " MiB\n"
              << "    cpu_exl3_compressed=" << (r.mem_after.cpu_exl3_compressed_bytes / mib) << " MiB"
              << " host_vmrss=" << (r.host_vmrss_bytes / mib) << " MiB"
              << " cuda_vram_delta=" << (r.vram_delta_bytes / mib) << " MiB"
              << " cuda_vram_used=" << (r.mem_after.cuda_vram_used_bytes / mib) << " MiB\n"
              << "    latency_prefill_t16=" << std::setprecision(2) << r.prefill_ms << " ms"
              << " latency_decode_t1=" << std::setprecision(2) << r.decode1_ms << " ms"
              << " cuda_event_prefill_t16=" << r.prefill_cuda_event_ms << " ms"
              << " cuda_event_decode_t1=" << r.decode1_cuda_event_ms << " ms\n";
}

bool check_exl3_6bpw_w8a8_full_layer(const std::filesystem::path& exl3_dir,
                                     const std::filesystem::path& parity_dir,
                                     const std::filesystem::path& exl3_fixtures_dir) {
    constexpr int batch = 1;
    constexpr int seq_len = 16;
    constexpr int split_len = 12;
    constexpr int hidden = 2560;
    constexpr int hc_count = 4;
    const auto input = read_bin<std::uint16_t>(
        parity_dir / "input_hyper_b1_t16.bin", batch * seq_len * hc_count * hidden);
    const auto ref_prefill = read_bin<std::uint16_t>(
        exl3_fixtures_dir / "exl3_prefill_out.bin", batch * seq_len * hc_count * hidden);
    const auto ref_prefill_conv = read_bin<std::uint16_t>(
        exl3_fixtures_dir / "exl3_prefill_conv_state.bin", 10240 * 4);
    const auto ref_prefill_rec = read_bin<float>(
        exl3_fixtures_dir / "exl3_prefill_rec_state.bin", 48 * 128 * 128);
    const auto ref_decode = read_bin<std::uint16_t>(
        exl3_fixtures_dir / "exl3_decode_out.bin", batch * seq_len * hc_count * hidden);
    const auto ref_decode_conv = read_bin<std::uint16_t>(
        exl3_fixtures_dir / "exl3_decode_conv_state.bin", 10240 * 4);
    const auto ref_decode_rec = read_bin<float>(
        exl3_fixtures_dir / "exl3_decode_rec_state.bin", 48 * 128 * 128);

    Layer0Config baseline_cfg;
    baseline_cfg.checkpoint_dir = exl3_dir;
    baseline_cfg.precision_mode = LayerPrecisionMode::Exl3;
    baseline_cfg.device_id = 0;
    baseline_cfg.max_batch_size = batch;
    baseline_cfg.max_seq_len = seq_len;
    baseline_cfg.max_forward_seq_len = seq_len;
    baseline_cfg.max_state_slots = 2;

    std::cout << "[Unit] Complete EXL3 layer-0 W8A8 opt-in forward (all dense GDN projections)\n";
    const auto baseline = run_layer0_exl3_mode(baseline_cfg, input, batch, seq_len, split_len);
    Layer0Config w8a8_cfg = baseline_cfg;
    w8a8_cfg.enable_exl3_w8a8_gdn_dense = true;
    const auto candidate = run_layer0_exl3_mode(w8a8_cfg, input, batch, seq_len, split_len);

    const auto prefill = compute_metrics(bf16_to_f32(candidate.prefill_out),
                                         bf16_to_f32(baseline.prefill_out));
    const auto decode = compute_metrics(bf16_to_f32(candidate.decode_out),
                                        bf16_to_f32(baseline.decode_out));
    const auto conv = compute_metrics(bf16_to_f32(candidate.prefill_conv),
                                      bf16_to_f32(baseline.prefill_conv));
    const auto recurrent = compute_metrics(candidate.prefill_rec, baseline.prefill_rec);
    const auto prefill_vs_ref = compute_metrics(bf16_to_f32(candidate.prefill_out),
                                                bf16_to_f32(ref_prefill));
    const auto baseline_prefill_vs_ref = compute_metrics(bf16_to_f32(baseline.prefill_out),
                                                         bf16_to_f32(ref_prefill));
    const auto decode_vs_ref = compute_metrics(bf16_to_f32(candidate.decode_out),
                                               bf16_to_f32(ref_decode));
    const auto baseline_decode_vs_ref = compute_metrics(bf16_to_f32(baseline.decode_out),
                                                        bf16_to_f32(ref_decode));
    const auto conv_vs_ref = compute_metrics(bf16_to_f32(candidate.prefill_conv),
                                             bf16_to_f32(ref_prefill_conv));
    const auto baseline_conv_vs_ref = compute_metrics(bf16_to_f32(baseline.prefill_conv),
                                                      bf16_to_f32(ref_prefill_conv));
    const auto recurrent_vs_ref = compute_metrics(candidate.prefill_rec, ref_prefill_rec);
    const auto baseline_recurrent_vs_ref = compute_metrics(baseline.prefill_rec, ref_prefill_rec);
    const auto decode_conv = compute_metrics(bf16_to_f32(candidate.decode_conv),
                                             bf16_to_f32(baseline.decode_conv));
    const auto decode_recurrent = compute_metrics(candidate.decode_rec, baseline.decode_rec);
    const auto decode_conv_vs_ref = compute_metrics(bf16_to_f32(candidate.decode_conv),
                                                    bf16_to_f32(ref_decode_conv));
    const auto decode_recurrent_vs_ref = compute_metrics(candidate.decode_rec, ref_decode_rec);
    const auto baseline_decode_conv_vs_ref = compute_metrics(bf16_to_f32(baseline.decode_conv),
                                                             bf16_to_f32(ref_decode_conv));
    const auto baseline_decode_recurrent_vs_ref = compute_metrics(baseline.decode_rec, ref_decode_rec);
    print_metrics("Layer0 W8A8 dense GDN prefill T=16 vs EXL3", prefill);
    print_metrics("Layer0 W8A8 dense GDN stateful decode vs EXL3", decode);
    print_metrics("Layer0 conv state vs EXL3", conv);
    print_metrics("Layer0 recurrent state vs EXL3", recurrent);
    print_metrics("Layer0 decode conv state vs EXL3", decode_conv);
    print_metrics("Layer0 decode recurrent vs EXL3", decode_recurrent);
    print_metrics("W8A8 prefill vs EXL3 fixture", prefill_vs_ref);
    print_metrics("EXL3 baseline prefill vs fixture", baseline_prefill_vs_ref);
    print_metrics("W8A8 decode vs EXL3 fixture", decode_vs_ref);
    print_metrics("EXL3 baseline decode vs fixture", baseline_decode_vs_ref);
    print_metrics("W8A8 conv state vs EXL3 fixture", conv_vs_ref);
    print_metrics("EXL3 baseline conv vs fixture", baseline_conv_vs_ref);
    print_metrics("W8A8 recurrent vs EXL3 fixture", recurrent_vs_ref);
    print_metrics("EXL3 baseline recurrent vs fixture", baseline_recurrent_vs_ref);
    print_metrics("W8A8 decode conv vs EXL3 fixture", decode_conv_vs_ref);
    print_metrics("EXL3 baseline decode conv vs fixture", baseline_decode_conv_vs_ref);
    print_metrics("W8A8 decode recurrent vs EXL3 fixture", decode_recurrent_vs_ref);
    print_metrics("EXL3 baseline decode rec vs fixture", baseline_decode_recurrent_vs_ref);

    auto print_error_distribution = [](const char* label,
                                       const std::vector<float>& actual,
                                       const std::vector<float>& reference) {
        std::vector<double> errors(actual.size());
        for (std::size_t i = 0; i < actual.size(); ++i) {
            errors[i] = std::abs(static_cast<double>(actual[i]) - reference[i]);
        }
        std::sort(errors.begin(), errors.end());
        const auto at = [&](double q) {
            return errors[static_cast<std::size_t>(q * (errors.size() - 1))];
        };
        std::cout << "  " << label << " abs_error_p50=" << at(0.50)
                  << " p90=" << at(0.90) << " p99=" << at(0.99)
                  << " max=" << errors.back() << "\n";
    };
    auto print_amplitudes = [](const char* label,
                               const std::vector<float>& actual,
                               const std::vector<float>& reference) {
        const auto range = [](const std::vector<float>& values) {
            float lo = std::numeric_limits<float>::infinity();
            float hi = -std::numeric_limits<float>::infinity();
            double sum_sq = 0.0;
            for (const float value : values) {
                lo = std::min(lo, value);
                hi = std::max(hi, value);
                sum_sq += static_cast<double>(value) * value;
            }
            return std::array<double, 3>{lo, hi, std::sqrt(sum_sq / values.size())};
        };
        const auto a = range(actual);
        const auto r = range(reference);
        std::cout << "  " << label << " candidate[min,max,rms]=" << a[0] << ',' << a[1] << ',' << a[2]
                  << " EXL3[min,max,rms]=" << r[0] << ',' << r[1] << ',' << r[2] << "\n";
    };
    const auto candidate_conv_f32 = bf16_to_f32(candidate.prefill_conv);
    const auto baseline_conv_f32 = bf16_to_f32(baseline.prefill_conv);
    const auto candidate_ref_conv_f32 = bf16_to_f32(ref_prefill_conv);
    print_error_distribution("conv state W8A8-vs-EXL3", candidate_conv_f32, baseline_conv_f32);
    print_error_distribution("conv state baseline-vs-fixture", baseline_conv_f32, bf16_to_f32(ref_prefill_conv));
    print_error_distribution("conv state W8A8-vs-fixture", candidate_conv_f32, candidate_ref_conv_f32);
    print_error_distribution("recurrent state W8A8-vs-EXL3", candidate.prefill_rec, baseline.prefill_rec);
    print_error_distribution("recurrent state baseline-vs-fixture", baseline.prefill_rec, ref_prefill_rec);
    print_error_distribution("recurrent state W8A8-vs-fixture", candidate.prefill_rec, ref_prefill_rec);
    print_amplitudes("conv state", candidate_conv_f32, candidate_ref_conv_f32);
    print_amplitudes("conv state baseline", baseline_conv_f32, candidate_ref_conv_f32);
    print_amplitudes("recurrent state", candidate.prefill_rec, ref_prefill_rec);
    print_amplitudes("recurrent state baseline", baseline.prefill_rec, ref_prefill_rec);
    print_report("Layer0 EXL3 baseline", baseline);
    print_report("Layer0 EXL3 W8A8-QKV opt-in", candidate);

    const auto weight_delta = candidate.mem_after.weight_pool_reserved_bytes -
                              baseline.mem_after.weight_pool_reserved_bytes;
    std::cout << "  W8A8 prepared QKV weight-pool delta=" << weight_delta / (1024.0 * 1024.0)
              << " MiB; preparation runs in load(), before repeated forwards\n";

    return prefill.cosine >= 0.9999 && prefill.rmse <= 0.002 &&
           decode.cosine >= 0.9999 && decode.rmse <= 0.002 &&
           prefill_vs_ref.cosine >= 0.9999 && prefill_vs_ref.rmse <= 0.002 &&
           decode_vs_ref.cosine >= 0.9999 && decode_vs_ref.rmse <= 0.002 &&
           conv.cosine >= 0.99999 && recurrent.cosine >= 0.99999 &&
           decode_conv.cosine >= 0.99999 && decode_recurrent.cosine >= 0.99999 &&
           conv_vs_ref.cosine >= 0.99999 && recurrent_vs_ref.cosine >= 0.99999 &&
           decode_conv_vs_ref.cosine >= 0.99999 && decode_recurrent_vs_ref.cosine >= 0.99999 &&
           candidate.pools_unchanged &&
           weight_delta >= static_cast<std::size_t>(2560) * 10240 &&
           candidate.mem_after.w8a8_workspace_bytes > 0;
}

bool check_layer1_compatible_hybrid_cpu_exl3(const std::filesystem::path& exl3_dir,
                                             const std::filesystem::path& exl3_fixtures_dir) {
    std::cout << "[Hybrid Check] Real compatible 4-bpw checkpoint experts (layers.1.mlp.experts.{0..3}): GPU EXL3 vs CPU EXL3->U8A8 AVX-512 VNNI\n";
    const CheckpointStore store(exl3_dir);
    const auto h_in_raw = read_bin<std::uint16_t>(exl3_fixtures_dir / "unit_in_16x2560.bin", 16 * 2560);
    std::vector<std::uint16_t> h_in(h_in_raw.size());
    {
        const auto f_raw = bf16_to_f32(h_in_raw);
        for (int t = 0; t < 16; ++t) {
            double ss = 0.0;
            for (int i = 0; i < 2560; ++i) {
                const double v = f_raw[static_cast<std::size_t>(t) * 2560 + i];
                ss += v * v;
            }
            const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / 2560.0 + 1e-6));
            for (int i = 0; i < 2560; ++i) {
                const std::size_t idx = static_cast<std::size_t>(t) * 2560 + i;
                const __nv_bfloat16 b = __float2bfloat16_rn(f_raw[idx] * inv_rms);
                std::memcpy(&h_in[idx], &b, sizeof(b));
            }
        }
    }
    constexpr int num_experts = 4;
    constexpr int topk = 2;
    constexpr int hidden = 2560;
    constexpr int inter = 640;
    constexpr int tokens = 4;

    auto load_gpu_proj = [&](const std::string& key, int k, int n, homeengine::cuda::DeviceBufferPool& wp) {
        homeengine::runtime::OwnedGpuExl3Projection p;
        p.trellis = store.load_device(key + ".trellis", wp);
        p.suh = store.load_device(key + ".suh", wp);
        p.svh = store.load_device(key + ".svh", wp);
        p.k = k;
        p.n = n;
        p.k2 = homeengine::cuda::exl3_k2_from_tile_width(static_cast<int>(store.info(key + ".trellis").shape[2]));
        return p;
    };
    auto load_cpu_proj = [&](const std::string& key, int k, int n) {
        auto to_u16 = [&](const std::string& s) {
            const auto b = store.load_cpu(s);
            std::vector<std::uint16_t> out(b.size() / sizeof(std::uint16_t));
            std::memcpy(out.data(), b.data(), b.size());
            return out;
        };
        homeengine::runtime::OwnedExl3Projection p;
        p.trellis = to_u16(key + ".trellis");
        p.suh = to_u16(key + ".suh");
        p.svh = to_u16(key + ".svh");
        p.k = k;
        p.n = n;
        p.bpw = static_cast<int>(store.info(key + ".trellis").shape[2]) / 16;
        return p;
    };

    auto run_hybrid = [&](bool cpu_expert0) -> std::pair<std::vector<std::uint16_t>, MoeExecutionStats> {
        std::vector<std::size_t> wcaps = {
            store.info("model.language_model.layers.0.mlp.shared_expert.gate_proj.trellis").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.gate_proj.suh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.gate_proj.svh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.up_proj.trellis").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.up_proj.suh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.up_proj.svh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.down_proj.trellis").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.down_proj.suh").byte_size,
            store.info("model.language_model.layers.0.mlp.shared_expert.down_proj.svh").byte_size,
            static_cast<std::size_t>(hidden) * sizeof(std::uint16_t),
            static_cast<std::size_t>(num_experts),
            static_cast<std::size_t>(num_experts) * sizeof(std::int32_t),
            static_cast<std::size_t>(num_experts) * sizeof(homeengine::cuda::W4A16ExpertPtrs),
            static_cast<std::size_t>(num_experts) * sizeof(homeengine::cuda::Bf16ExpertPtrs),
            static_cast<std::size_t>(num_experts) * sizeof(homeengine::cuda::Exl3GpuExpertPtrs),
        };
        for (int e = (cpu_expert0 ? 1 : 0); e < num_experts; ++e) {
            const std::string ep = "model.language_model.layers.1.mlp.experts." + std::to_string(e) + ".";
            for (const char* p : {"gate_proj", "up_proj", "down_proj"}) {
                wcaps.push_back(store.info(ep + p + ".trellis").byte_size);
                wcaps.push_back(store.info(ep + p + ".suh").byte_size);
                wcaps.push_back(store.info(ep + p + ".svh").byte_size);
            }
        }
        const std::size_t pairs = static_cast<std::size_t>(tokens) * topk;
        std::vector<std::size_t> scaps = {
            pairs * sizeof(std::int32_t), pairs * sizeof(std::int32_t), pairs * inter * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(float),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * inter * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * inter * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * inter * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * sizeof(std::uint16_t),
            static_cast<std::size_t>(num_experts) * sizeof(std::int32_t),
            static_cast<std::size_t>(num_experts) * sizeof(std::int32_t),
            pairs * sizeof(std::int32_t),
            pairs * sizeof(homeengine::cuda::Exl3MoeTile),
            static_cast<std::size_t>(num_experts) * sizeof(homeengine::cuda::Exl3GpuExpertPtrs),
            sizeof(std::int32_t),
            2 * pairs * hidden * sizeof(std::uint16_t),
            pairs * inter * sizeof(std::uint16_t),
            pairs * inter * sizeof(std::uint16_t),
            pairs * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            16ull * tokens * hidden * sizeof(float),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t),
            pairs * sizeof(std::int32_t),
            pairs * sizeof(float),
            // EXL3 shared-expert scratch can be larger than the legacy 4-bpw fixture caps.
            4ull * 1024 * 1024, 4ull * 1024 * 1024,
            4ull * 1024 * 1024, 4ull * 1024 * 1024,
        };
        homeengine::cuda::DeviceBufferPool wpool(0, wcaps);
        homeengine::cuda::DeviceBufferPool spool(0, scaps);
        homeengine::cuda::CublasBf16Gemm gemm(0, 8ull * 1024 * 1024);
        homeengine::runtime::HybridMoeExecutor moe(0, num_experts, topk, hidden, inter, tokens, wpool, spool);

        auto sg = load_gpu_proj("model.language_model.layers.0.mlp.shared_expert.gate_proj", hidden, inter, wpool);
        auto su = load_gpu_proj("model.language_model.layers.0.mlp.shared_expert.up_proj", hidden, inter, wpool);
        auto sd = load_gpu_proj("model.language_model.layers.0.mlp.shared_expert.down_proj", inter, hidden, wpool);
        auto seg = store.load_device("model.language_model.layers.0.mlp.shared_expert_gate.weight", wpool);
        moe.enable_exl3_shared_expert();

        for (int e = 0; e < num_experts; ++e) {
            const std::string ep = "model.language_model.layers.1.mlp.experts." + std::to_string(e) + ".";
            if (cpu_expert0 && e == 0) {
                homeengine::runtime::OwnedExl3Expert ce;
                ce.gate = load_cpu_proj(ep + "gate_proj", hidden, inter);
                ce.up = load_cpu_proj(ep + "up_proj", hidden, inter);
                ce.down = load_cpu_proj(ep + "down_proj", inter, hidden);
                moe.set_cpu_exl3_expert(e, std::move(ce));
            } else {
                homeengine::runtime::OwnedGpuExl3Expert ge;
                ge.gate = load_gpu_proj(ep + "gate_proj", hidden, inter, wpool);
                ge.up = load_gpu_proj(ep + "up_proj", hidden, inter, wpool);
                ge.down = load_gpu_proj(ep + "down_proj", inter, hidden, wpool);
                moe.set_gpu_exl3_expert(e, std::move(ge));
            }
        }
        moe.finalize();

        auto d_in = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::BF16, {tokens, hidden});
        auto d_out = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::BF16, {tokens, hidden});
        auto d_ids = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::I32, {tokens, topk});
        auto d_wts = homeengine::cuda::DeviceTensor::allocate(spool, homeengine::safetensors::DType::F32, {tokens, topk});
        std::vector<std::int32_t> h_ids = {0, 1, 2, 3, 0, 2, 1, 3};
        std::vector<float> h_wts(pairs, 0.5f);
        homeengine::cuda::CudaStream stream(0);
        d_in.copy_from_host(h_in.data(), static_cast<std::size_t>(tokens) * hidden * sizeof(std::uint16_t), stream.get());
        d_ids.copy_from_host(h_ids.data(), h_ids.size() * sizeof(std::int32_t), stream.get());
        d_wts.copy_from_host(h_wts.data(), h_wts.size() * sizeof(float), stream.get());

        homeengine::runtime::SharedExpertExecParams sp;
        sp.use_exl3 = true;
        sp.exl3_gate = sg.ptrs();
        sp.exl3_up = su.ptrs();
        sp.exl3_down = sd.ptrs();
        sp.f16_expert_gate_w = seg.data();
        moe.forward(gemm, d_in.data(), d_ids.data_as<std::int32_t>(), d_wts.data_as<float>(), sp, d_out.data(), tokens, stream.get());
        std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * hidden);
        d_out.copy_to_host(out.data(), out.size() * sizeof(std::uint16_t), stream.get());
        stream.synchronize();
        return {out, moe.stats()};
    };

    const auto [gpu_out, gpu_stats] = run_hybrid(false);
    const auto [hyb_out, hyb_stats] = run_hybrid(true);
    const auto m = compute_metrics(bf16_to_f32(hyb_out), bf16_to_f32(gpu_out));
    print_metrics("4bpw Hybrid (CPU+GPU) vs 100% GPU EXL3", m);
    std::cout << "  gpu_routed_slots=" << hyb_stats.gpu_routed_slots
              << " cpu_routed_slots=" << hyb_stats.cpu_routed_slots
              << " cpu_compressed_bytes=" << hyb_stats.cpu_compressed_bytes
              << " gpu_compressed_bytes=" << hyb_stats.gpu_compressed_bytes << "\n";
    return hyb_stats.gpu_routed_slots == 6 && hyb_stats.cpu_routed_slots == 2 &&
           hyb_stats.cpu_compressed_bytes > 0 && hyb_stats.gpu_compressed_bytes > 0 &&
           m.cosine >= 0.999;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path exl3_dir;
        if (const char* env = std::getenv("HOMEENGINE_EXL3_MODEL_DIR"); env != nullptr && *env != '\0') {
            exl3_dir = env;
        }
        std::filesystem::path parity_dir =
            std::filesystem::path(HOMEENGINE_BINARY_DIR) / "layer0_parity_fixtures";
        std::filesystem::path exl3_fixtures_dir =
            std::filesystem::path(HOMEENGINE_BINARY_DIR) / "layer0_exl3_fixtures";
        bool w8a8_only = false;
        bool w8a8_layer0_only = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--exl3-dir" && i + 1 < argc) exl3_dir = argv[++i];
            else if (arg == "--parity-fixtures" && i + 1 < argc) parity_dir = argv[++i];
            else if (arg == "--exl3-fixtures" && i + 1 < argc) exl3_fixtures_dir = argv[++i];
            else if (arg == "--w8a8-only") w8a8_only = true;
            else if (arg == "--w8a8-layer0-only") w8a8_layer0_only = true;
        }

        if (exl3_dir.empty()) {
            std::cerr << "Missing EXL3 model directory: pass --exl3-dir or set HOMEENGINE_EXL3_MODEL_DIR.\n";
            return 2;
        }
        if (!std::filesystem::exists(exl3_dir) ||
            !std::filesystem::exists(parity_dir / "input_hyper_b1_t16.bin") ||
            !std::filesystem::exists(exl3_fixtures_dir / "exl3_prefill_out.bin")) {
            std::cerr << "Missing checkpoint or fixture files.\n";
            return 2;
        }

        bool all_ok = true;
        if (w8a8_only || w8a8_layer0_only) {
            const bool operator_ok = w8a8_layer0_only ||
                check_exl3_6bpw_w8a8(exl3_dir, exl3_fixtures_dir);
            const bool layer0_ok = check_exl3_6bpw_w8a8_full_layer(
                exl3_dir, parity_dir, exl3_fixtures_dir);
            std::cout << "EXL3_W8A8_OPERATOR_STATUS: "
                      << (operator_ok ? "PASS" : "FAIL") << "\n";
            std::cout << "EXL3_W8A8_LAYER0_QUALIFICATION: "
                      << (layer0_ok ? "PASS" : "HOLD") << "\n";
            if (w8a8_layer0_only) return 0;
            return operator_ok && layer0_ok ? 0 : 1;
        }
        all_ok &= check_exl3_linear_unit(exl3_dir, exl3_fixtures_dir);

        constexpr int B = 1;
        constexpr int T = 16;
        constexpr int SPLIT = 12;
        constexpr int HC_DIM = 4 * 2560;
        constexpr int CONV_DIM = 10240;
        constexpr int CONV_K = 4;
        constexpr int REC_ELEMS = 48 * 128 * 128;

        const auto input_hyper = read_bin<std::uint16_t>(parity_dir / "input_hyper_b1_t16.bin", B * T * HC_DIM);
        const auto ref_exl3_pre = read_bin<std::uint16_t>(exl3_fixtures_dir / "exl3_prefill_out.bin", B * T * HC_DIM);
        const auto ref_exl3_pre_conv = read_bin<std::uint16_t>(exl3_fixtures_dir / "exl3_prefill_conv_state.bin", CONV_DIM * CONV_K);
        const auto ref_exl3_pre_rec = read_bin<float>(exl3_fixtures_dir / "exl3_prefill_rec_state.bin", REC_ELEMS);
        const auto ref_exl3_dec = read_bin<std::uint16_t>(exl3_fixtures_dir / "exl3_decode_out.bin", B * T * HC_DIM);
        const auto ref_exl3_dec_conv = read_bin<std::uint16_t>(exl3_fixtures_dir / "exl3_decode_conv_state.bin", CONV_DIM * CONV_K);
        const auto ref_exl3_dec_rec = read_bin<float>(exl3_fixtures_dir / "exl3_decode_rec_state.bin", REC_ELEMS);
        const auto ref_off_pre = read_bin<std::uint16_t>(parity_dir / "official_prefill_out.bin", B * T * HC_DIM);

        auto verify_mode = [&](const std::string& title, const ModeRunResult& r, bool expect_cpu) -> bool {
            std::cout << title << "\n";
            const auto m_pre = compute_metrics(bf16_to_f32(r.prefill_out), bf16_to_f32(ref_exl3_pre));
            const auto m_rep = compute_metrics(bf16_to_f32(r.prefill_repeat_out), bf16_to_f32(r.prefill_out));
            const auto m_pre_conv = compute_metrics(bf16_to_f32(r.prefill_conv), bf16_to_f32(ref_exl3_pre_conv));
            const auto m_pre_rec = compute_metrics(r.prefill_rec, ref_exl3_pre_rec);
            const auto m_dec = compute_metrics(bf16_to_f32(r.decode_out), bf16_to_f32(ref_exl3_dec));
            const auto m_dec_conv = compute_metrics(bf16_to_f32(r.decode_conv), bf16_to_f32(ref_exl3_dec_conv));
            const auto m_dec_rec = compute_metrics(r.decode_rec, ref_exl3_dec_rec);
            const auto m_self = compute_metrics(bf16_to_f32(r.decode_out), bf16_to_f32(r.prefill_out));
            const auto m_vs_bf16 = compute_metrics(bf16_to_f32(r.prefill_out), bf16_to_f32(ref_off_pre));

            print_metrics("Prefill out vs ExLlamaV3 EXL3", m_pre);
            print_metrics("Prefill determinism repeat", m_rep);
            print_metrics("Prefill conv_state vs EXL3 ref", m_pre_conv);
            print_metrics("Prefill rec_state  vs EXL3 ref", m_pre_rec);
            print_metrics("Chunked+Decode out vs EXL3 ref", m_dec);
            print_metrics("Decode conv_state  vs EXL3 ref", m_dec_conv);
            print_metrics("Decode rec_state   vs EXL3 ref", m_dec_rec);
            print_metrics("Self prefill vs chunked+decode", m_self);
            print_metrics("EXL3 out vs Official BF16 (quant err)", m_vs_bf16);
            print_report(title, r);

            bool ok = true;
            ok &= r.pools_unchanged;
            ok &= (m_rep.max_abs == 0.0);
            ok &= (r.stats.gpu_routed_slots > 0);
            if (expect_cpu) {
                ok &= (r.stats.cpu_routed_slots > 0);
                ok &= (r.stats.cpu_compressed_bytes > 0);
            } else {
                ok &= (r.stats.cpu_routed_slots == 0);
            }
            ok &= (m_pre.cosine >= 0.9999 && m_pre.rmse <= 0.002);
            ok &= (m_pre_conv.cosine >= 0.99999);
            ok &= (m_pre_rec.cosine >= 0.99999);
            ok &= (m_dec.cosine >= 0.9999 && m_dec.rmse <= 0.002);
            ok &= (m_dec_conv.cosine >= 0.99999);
            ok &= (m_dec_rec.cosine >= 0.99999);
            ok &= (m_self.cosine >= 0.99999);
            ok &= (m_vs_bf16.cosine >= 0.9985);
            return ok;
        };

        // Mode A: 100% GPU-resident Complete Layer 0 EXL3 (all 512 5-bpw experts + 6-bpw GDN & shared)
        Layer0Config cfg_gpu;
        cfg_gpu.checkpoint_dir = exl3_dir;
        cfg_gpu.precision_mode = LayerPrecisionMode::Exl3;
        cfg_gpu.device_id = 0;
        cfg_gpu.max_batch_size = B;
        cfg_gpu.max_seq_len = 32;
        const auto res_gpu = run_layer0_exl3_mode(cfg_gpu, input_hyper, B, T, SPLIT);
        all_ok &= verify_mode("[Mode A] Layer0 Complete EXL3 (100% GPU-Resident)", res_gpu, false);

        // Mode B1: Verify the required 5-bpw CPU backend accepts Layer 0 expert placement.
        std::cout << "[CPU Check] Loading a real 5-bpw Layer0 expert into compressed CPU residency\n";
        bool accepted_5bpw = false;
        try {
            Layer0Config cfg_cpu = cfg_gpu;
            cfg_cpu.cpu_exl3_expert_ids = {0};
            Qwen38FlashNextLayer0 layer_cpu(cfg_cpu);
            layer_cpu.load();
            const auto cpu_memory = layer_cpu.memory_report();
            accepted_5bpw = cpu_memory.cpu_exl3_compressed_bytes > 0 &&
                            cpu_memory.gpu_routed_expert_bytes > 0;
            std::cout << "  cpu_exl3_compressed_mib="
                      << cpu_memory.cpu_exl3_compressed_bytes / (1024.0 * 1024.0)
                      << " gpu_routed_compressed_mib="
                      << cpu_memory.gpu_routed_expert_bytes / (1024.0 * 1024.0) << '\n';
        } catch (const std::exception& ex) {
            std::cout << "  5-bpw CPU placement failed: " << ex.what() << "\n";
        }
        all_ok &= accepted_5bpw;

        // Mode B2: Verify real Hybrid GPU EXL3 + CPU EXL3->U8A8 on compatible 4-bpw checkpoint experts
        all_ok &= check_layer1_compatible_hybrid_cpu_exl3(exl3_dir, exl3_fixtures_dir);

        std::cout << "QWEN38_FLASH_NEXT_LAYER0_EXL3_TEST_STATUS: " << (all_ok ? "PASS" : "FAIL") << "\n";
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        std::cout << "QWEN38_FLASH_NEXT_LAYER0_EXL3_TEST_STATUS: FAIL\n";
        return 1;
    }
}

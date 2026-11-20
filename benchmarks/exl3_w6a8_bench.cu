// EXL3 6-bpw -> W6A8 (INT8 tensor-core) projection benchmark and fidelity probe
// for Qwen3.8-27B on RTX 3090 (SM86), single GPU and TP=2 over two GPUs.
//
// Compares, per real projection and M in {1,16,128,512,2048}:
//   exl3       : native EXL3 decode + FP16 MMA (exl3_linear_bf16)
//   w8a8_had   : suh+H128 transform -> BF16, quant INT8, IMMA GEMM, dequant, H128+svh
//   w8a8_fused : fused suh+H128+INT8-quant kernel -> IMMA GEMM -> dequant -> H128+svh
//   w8a8_orig  : original-basis INT8 weights (reconstructed once), plain quant+GEMM
//   gemm_only  : IMMA GEMM alone on pre-transformed INT8 input (isolates GEMM cost)
//
// Fidelity dumps (real captured activations, M=48 prefill and M=1 decode) are
// written to --out as BF16 for offline comparison against an ExLlamaV3 oracle.

#include "homeengine/activation_quantization.hpp"
#include "homeengine/cpu_exl3_expert.hpp"
#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/exl3_kernel.hpp"
#include "homeengine/model_loader.hpp"
#include "homeengine/nvlink_all_reduce.hpp"
#include "homeengine/tensor.hpp"
#include "homeengine/w8a8_gemm.hpp"
#include "homeengine/w8a8_linear.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace homeengine;

constexpr std::size_t kW8A8WorkspaceBytes = 32u * 1024u * 1024u;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

struct ProjCfg {
    std::string name;
    std::string key;       // checkpoint base key
    int k = 0;
    int n = 0;
    std::string input_file;  // dumped real activations [m_real, k] BF16
    bool row_parallel = false;  // InputK shard in TP2 (needs all-reduce)
};

const std::vector<ProjCfg> kProjs = {
    {"L0_qkv",    "model.language_model.layers.0.linear_attn.in_proj_qkv", 5120, 10240, "norm_in_l0_m48.bf16", false},
    {"L0_z",      "model.language_model.layers.0.linear_attn.in_proj_z",    5120,  6144, "norm_in_l0_m48.bf16", false},
    {"L0_gdn_out","model.language_model.layers.0.linear_attn.out_proj",      6144,  5120, "gated_in_l0_m48.bf16", true},
    {"L3_q",      "model.language_model.layers.3.self_attn.q_proj",           5120, 12288, "norm_in_l0_m48.bf16", false},
    {"L3_k",      "model.language_model.layers.3.self_attn.k_proj",           5120,  1024, "norm_in_l0_m48.bf16", false},
    {"L3_o",      "model.language_model.layers.3.self_attn.o_proj",           6144,  5120, "attn_out_in_l3_m48.bf16", true},
    {"L0_gate",   "model.language_model.layers.0.mlp.gate_proj",              5120, 17408, "norm_in_l0_m48.bf16", false},
    {"L0_up",     "model.language_model.layers.0.mlp.up_proj",                5120, 17408, "norm_in_l0_m48.bf16", false},
    {"L0_down",   "model.language_model.layers.0.mlp.down_proj",             17408,  5120, "mlp_mid_in_l0_m48.bf16", true},
    {"L8_gdn_out_7bpw", "model.language_model.layers.8.linear_attn.out_proj", 6144,  5120, "gated_in_l0_m48.bf16", true},
};

struct GpuProj {
    cuda::DeviceTensor trellis;
    cuda::DeviceTensor suh;
    cuda::DeviceTensor svh;
    cuda::DeviceTensor w_otf_scales;
    cuda::Exl3GpuPtrs ptrs{};
    int bpw = 0;
    bool half = false;
    cuda::DeviceTensor w_had_nk;     // [N,K] INT8 (Hadamard base), scales [N]
    cuda::DeviceTensor w_had_scales;
    cuda::DeviceTensor w_orig_nk;    // [N,K] INT8 (original base), scales [N]
    cuda::DeviceTensor w_orig_scales;
    std::vector<std::int8_t> host_nk_had;   // [N,K] for TP2 sharding
    std::vector<std::int8_t> host_nk_orig;
    std::vector<float> host_scales;
};

GpuProj load_proj(const runtime::CheckpointStore& store,
                  cuda::DeviceBufferPool& pool,
                  const ProjCfg& cfg,
                  cudaStream_t stream) {
    const std::string base = cfg.key;
    const auto& ti = store.info(base + ".trellis");
    if (ti.dtype != safetensors::DType::I16 || ti.shape.size() != 3 ||
        ti.shape[0] != static_cast<std::uint64_t>(cfg.k / 16) ||
        ti.shape[1] != static_cast<std::uint64_t>(cfg.n / 16)) {
        throw std::runtime_error("trellis geometry mismatch for " + base);
    }
    const int k2 = cuda::exl3_k2_from_tile_width(static_cast<int>(ti.shape[2]));
    GpuProj p;
    p.half = (k2 & 1) != 0;
    p.bpw = p.half ? (k2 - 1) / 2 : k2 / 2;

    p.trellis = store.load_device(base + ".trellis", pool);
    p.suh = store.load_device(base + ".suh", pool);
    p.svh = store.load_device(base + ".svh", pool);
    p.w_otf_scales = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {cfg.n});
    p.ptrs = {p.trellis.data_as<const std::uint16_t>(), p.suh.data(), p.svh.data(),
              cfg.k, cfg.n, k2, 0, 0, 0, 0, p.w_otf_scales.data_as<const float>()};
    cuda::exl3_compute_w_scales_f32(p.ptrs, p.w_otf_scales.data_as<float>(), stream);
    p.w_otf_scales.lease().record_use(stream);

    auto tr = store.load_cpu(base + ".trellis");
    auto suh = store.load_cpu(base + ".suh");
    auto svh = store.load_cpu(base + ".svh");
    const auto* tr_u16 = reinterpret_cast<const std::uint16_t*>(tr.data());
    const auto* suh_u16 = reinterpret_cast<const std::uint16_t*>(suh.data());
    const auto* svh_u16 = reinterpret_cast<const std::uint16_t*>(svh.data());
    cpu::Exl3ProjectionView view{tr_u16, suh_u16, svh_u16, cfg.k, cfg.n, p.bpw, p.half};

    p.host_nk_had.assign(static_cast<std::size_t>(cfg.n) * cfg.k, 0);
    p.host_nk_orig.assign(static_cast<std::size_t>(cfg.n) * cfg.k, 0);
    p.host_scales.assign(cfg.n, 0.0f);
    std::vector<float> scales_orig(cfg.n);
    cpu::exl3_prepare_w8a8_prepared(view, p.host_nk_had.data(), p.host_scales.data());
    cpu::exl3_prepare_w8a8_orig_base_prepared(view, p.host_nk_orig.data(), scales_orig.data());

    p.w_had_nk = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {cfg.n, cfg.k});
    p.w_had_scales = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {cfg.n});
    p.w_orig_nk = cuda::DeviceTensor::allocate(pool, safetensors::DType::I8, {cfg.n, cfg.k});
    p.w_orig_scales = cuda::DeviceTensor::allocate(pool, safetensors::DType::F32, {cfg.n});
    check(cudaMemcpyAsync(p.w_had_nk.data(), p.host_nk_had.data(), p.host_nk_had.size(),
                          cudaMemcpyHostToDevice, stream), "upload had nk");
    check(cudaMemcpyAsync(p.w_had_scales.data(), p.host_scales.data(), p.host_scales.size() * 4,
                          cudaMemcpyHostToDevice, stream), "upload had scales");
    check(cudaMemcpyAsync(p.w_orig_nk.data(), p.host_nk_orig.data(), p.host_nk_orig.size(),
                          cudaMemcpyHostToDevice, stream), "upload orig nk");
    check(cudaMemcpyAsync(p.w_orig_scales.data(), scales_orig.data(), scales_orig.size() * 4,
                          cudaMemcpyHostToDevice, stream), "upload orig scales");
    p.w_had_nk.lease().record_use(stream);
    p.w_had_scales.lease().record_use(stream);
    p.w_orig_nk.lease().record_use(stream);
    p.w_orig_scales.lease().record_use(stream);
    check(cudaStreamSynchronize(stream), "prep sync");
    return p;
}

std::vector<std::uint16_t> read_bf16_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    const auto bytes = f.tellg();
    std::vector<std::uint16_t> v(static_cast<std::size_t>(bytes) / 2);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), bytes);
    return v;
}

void write_bf16_file(const std::filesystem::path& p, const std::vector<std::uint16_t>& v) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), v.size() * 2);
}

// Builds an [M,K] BF16 input by tiling the real captured rows.
cuda::DeviceTensor make_input(const std::vector<std::uint16_t>& real, int m_real, int k,
                              int m, cuda::DeviceBufferPool& pool, cudaStream_t stream) {
    std::vector<std::uint16_t> tiled(static_cast<std::size_t>(m) * k);
    for (int row = 0; row < m; ++row)
        std::memcpy(&tiled[static_cast<std::size_t>(row) * k], &real[static_cast<std::size_t>(row % m_real) * k],
                    static_cast<std::size_t>(k) * 2);
    auto t = cuda::DeviceTensor::allocate(pool, safetensors::DType::BF16, {m, k});
    check(cudaMemcpyAsync(t.data(), tiled.data(), tiled.size() * 2, cudaMemcpyHostToDevice, stream),
          "upload input");
    t.lease().record_use(stream);
    check(cudaStreamSynchronize(stream), "input sync");
    return t;
}

struct Stats {
    float p50_us = 0.0f;
    float p95_us = 0.0f;
};

template <typename Fn>
Stats time_path(cudaStream_t stream, int warmups, int iters, bool flush_l2,
                cuda::DeviceTensor& flush_buf, Fn&& fn) {
    for (int i = 0; i < warmups; ++i) fn();
    check(cudaStreamSynchronize(stream), "warmup sync");
    std::vector<float> samples;
    samples.reserve(iters);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    for (int i = 0; i < iters; ++i) {
        if (flush_l2) {
            check(cudaMemsetAsync(flush_buf.data(), 0xAB, flush_buf.lease().capacity(), stream), "flush");
        }
        check(cudaEventRecord(start, stream), "rec start");
        fn();
        check(cudaEventRecord(stop, stream), "rec stop");
        check(cudaEventSynchronize(stop), "ev sync");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        samples.push_back(ms * 1000.0f);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::sort(samples.begin(), samples.end());
    return {samples[samples.size() / 2],
            samples[(samples.size() * 95) / 100 < samples.size() ? (samples.size() * 95) / 100 : samples.size() - 1]};
}

enum class Path { Exl3, Had, Fused, Orig, GemmOnly, W6a8Otf, W6a8OtfGemm };

const char* path_name(Path p) {
    switch (p) {
        case Path::Exl3: return "exl3";
        case Path::Had: return "w8a8_had";
        case Path::Fused: return "w8a8_fused";
        case Path::Orig: return "w8a8_orig";
        case Path::GemmOnly: return "gemm_only";
        case Path::W6a8Otf: return "w6a8_otf";
        case Path::W6a8OtfGemm: return "w6a8_otf_gemm";
    }
    return "?";
}

struct Scratch {
    cuda::DeviceTensor a_had;       // [M,K] BF16 (transformed)
    cuda::DeviceTensor act_i8;      // [M,K]
    cuda::DeviceTensor act_scales;  // [M] F32
    cuda::DeviceTensor accum;       // [M,N] I32
    cuda::DeviceTensor out;         // [M,N] BF16
    cuda::DeviceTensor out2;        // [M,N] BF16
    cuda::DeviceTensor a_had_f16;   // [M,K] F16 for native EXL3
    cuda::DeviceTensor split_c;     // EXL3 split-K scratch
    cuda::DeviceTensor flush;       // L2 flush buffer
};

struct BenchCtx {
    int device = 0;
    cudaStream_t stream = nullptr;
    cuda::DeviceBufferPool* pool = nullptr;
    cuda::W8A8Gemm* gemm = nullptr;
    Scratch* scratch = nullptr;
    std::filesystem::path out_dir;
};

void run_path(BenchCtx& ctx, GpuProj& p, const ProjCfg& cfg,
              cuda::DeviceTensor& input, int m, Path path, bool dump) {
    auto* s = ctx.scratch;
    const int k = cfg.k, n = cfg.n;
    auto stream = ctx.stream;
    switch (path) {
        case Path::Exl3: {
            cuda::Exl3LinearScratch lin{s->a_had_f16.data(), s->split_c.data_as<float>(), 16};
            cuda::exl3_linear_bf16(input.data(), p.ptrs, lin, s->out.data(), m, stream);
            break;
        }
        case Path::Had: {
            cuda::exl3_w8a8_input_transform_bf16(input.data(), p.ptrs.suh_f16, s->a_had.data(), m, k, stream);
            cuda::w8a8_linear_prepared(*ctx.gemm, s->a_had.lease(), s->act_i8.lease(),
                                       s->act_scales.lease(), p.w_had_nk.lease(), p.w_had_scales.lease(),
                                       s->accum.lease(), s->out.lease(), m, n, k, stream);
            cuda::exl3_w8a8_output_transform_bf16(s->out.data(), p.ptrs.svh_f16, s->out2.data(), m, n, stream);
            break;
        }
        case Path::Fused: {
            cuda::exl3_w8a8_input_transform_quant_i8_bf16(input.data(), p.ptrs.suh_f16,
                                                          s->act_i8.data_as<std::int8_t>(),
                                                          s->act_scales.data_as<float>(), m, k, stream);
            ctx.gemm->matmul_prepared(s->act_i8.lease(), p.w_had_nk.lease(), s->accum.lease(), m, n, k, stream);
            cuda::dequantize_int32_to_bf16(s->accum.lease(), s->act_scales.lease(), p.w_had_scales.lease(),
                                           s->out.lease(), m, n, stream);
            cuda::exl3_w8a8_output_transform_bf16(s->out.data(), p.ptrs.svh_f16, s->out2.data(), m, n, stream);
            break;
        }
        case Path::Orig: {
            cuda::quantize_bf16_to_int8(input.lease(), s->act_i8.lease(), s->act_scales.lease(), m, k, stream);
            ctx.gemm->matmul_prepared(s->act_i8.lease(), p.w_orig_nk.lease(), s->accum.lease(), m, n, k, stream);
            cuda::dequantize_int32_to_bf16(s->accum.lease(), s->act_scales.lease(), p.w_orig_scales.lease(),
                                           s->out2.lease(), m, n, stream);
            break;
        }
        case Path::GemmOnly: {
            // input must already be the transformed+quantized INT8 buffer
            ctx.gemm->matmul_prepared(s->act_i8.lease(), p.w_had_nk.lease(), s->accum.lease(), m, n, k, stream);
            cuda::dequantize_int32_to_bf16(s->accum.lease(), s->act_scales.lease(), p.w_had_scales.lease(),
                                           s->out.lease(), m, n, stream);
            break;
        }
        case Path::W6a8Otf: {
            cuda::Exl3W6A8LinearScratch w6_scratch{
                s->act_i8.data_as<std::int8_t>(),
                s->act_scales.data_as<float>(),
                s->split_c.data_as<std::int32_t>(),
                16};
            cuda::exl3_w6a8_linear_bf16(input.data(), p.ptrs, w6_scratch, s->out2.data(), m, stream);
            break;
        }
        case Path::W6a8OtfGemm: {
            // input must already be the transformed+quantized INT8 buffer
            cuda::exl3_w6a8_gemm_only_bf16(
                s->act_i8.data_as<std::int8_t>(),
                s->act_scales.data_as<float>(),
                p.ptrs,
                s->split_c.data_as<std::int32_t>(),
                16,
                s->out2.data(),
                m,
                stream);
            break;
        }
    }
    if (dump) {
        const void* src = (path == Path::Exl3 || path == Path::GemmOnly) ? s->out.data() : s->out2.data();
        std::vector<std::uint16_t> host(static_cast<std::size_t>(m) * n);
        check(cudaMemcpyAsync(host.data(), src, host.size() * 2, cudaMemcpyDeviceToHost, stream), "dump d2h");
        check(cudaStreamSynchronize(stream), "dump sync");
        write_bf16_file(ctx.out_dir / (cfg.name + "_" + path_name(path) + "_m" + std::to_string(m) + ".bf16"), host);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path checkpoint, act_dir, out_dir;
    int device = 0;
    bool tp2 = false;
    bool fidelity_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--checkpoint") checkpoint = argv[++i];
        else if (a == "--act") act_dir = argv[++i];
        else if (a == "--out") out_dir = argv[++i];
        else if (a == "--device") device = std::atoi(argv[++i]);
        else if (a == "--tp2") tp2 = true;
        else if (a == "--fidelity-only") fidelity_only = true;
        else { std::cerr << "unknown arg " << a << "\n"; return 2; }
    }
    if (checkpoint.empty() || act_dir.empty() || out_dir.empty()) {
        std::cerr << "Usage: exl3_w6a8_bench --checkpoint DIR --act DIR --out DIR [--device N] [--tp2] [--fidelity-only]\n";
        return 2;
    }
    std::filesystem::create_directories(out_dir);

    const int max_m = 2048;
    const std::vector<int> m_list = {1, 16, 128, 512, 2048};
    const std::vector<int> fid_m = {48, 1};

    runtime::CheckpointStore store(checkpoint);

    // ---- pool sizing -------------------------------------------------------
    std::vector<std::size_t> weight_caps;
    std::size_t max_split_c = 0;
    {
        for (const auto& c : kProjs) {
            const auto& ti = store.info(c.key + ".trellis");
            weight_caps.push_back(ti.byte_size);
            weight_caps.push_back(c.k * 2);  // suh
            weight_caps.push_back(c.n * 2);  // svh
            weight_caps.push_back(static_cast<std::size_t>(c.n) * 4);         // w_otf_scales
            weight_caps.push_back(static_cast<std::size_t>(c.n) * c.k);       // had i8
            weight_caps.push_back(static_cast<std::size_t>(c.n) * 4);         // had scales
            weight_caps.push_back(static_cast<std::size_t>(c.n) * c.k);       // orig i8
            weight_caps.push_back(static_cast<std::size_t>(c.n) * 4);         // orig scales
        }
        const auto shapes = std::initializer_list<std::pair<int, int>>{
            {5120, 10240}, {5120, 6144}, {6144, 5120}, {5120, 12288},
            {5120, 1024}, {5120, 17408}, {17408, 5120}};
        max_split_c = std::max(
            cuda::exl3_max_split_c_elements(max_m, shapes, 16),
            cuda::exl3_w6a8_max_split_i32_elements(max_m, shapes, 16));
    }
    std::size_t max_k = 0, max_n = 0;
    for (const auto& c : kProjs) { max_k = std::max(max_k, (std::size_t)c.k); max_n = std::max(max_n, (std::size_t)c.n); }
    std::vector<std::size_t> scratch_caps = {
        (std::size_t)max_m * max_k * 2,   // a_had BF16
        (std::size_t)max_m * max_k,       // act_i8
        (std::size_t)max_m * 4,           // act_scales
        (std::size_t)max_m * max_n * 4,   // accum I32
        (std::size_t)max_m * max_n * 2,   // out BF16
        (std::size_t)max_m * max_n * 2,   // out2 BF16
        (std::size_t)max_m * max_k * 2,   // a_had_f16
        (std::size_t)max_m * max_k * 2,   // spare input BF16
        (std::size_t)max_m * max_k * 2,   // spare input BF16 (real rows)
        max_split_c * 4,                  // split_c
        kW8A8WorkspaceBytes,              // cublasLt workspace
        512u * 1024u * 1024u,             // L2 flush buffer
    };

    cuda::DeviceGuard guard(device);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "stream");
    cuda::DeviceBufferPool weight_pool(device, weight_caps);
    cuda::DeviceBufferPool scratch_pool(device, scratch_caps);

    Scratch scratch;
    scratch.a_had = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_m, (std::int64_t)max_k});
    scratch.act_i8 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::I8, {max_m, (std::int64_t)max_k});
    scratch.act_scales = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F32, {max_m});
    scratch.accum = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::I32, {max_m, (std::int64_t)max_n});
    scratch.out = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_m, (std::int64_t)max_n});
    scratch.out2 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::BF16, {max_m, (std::int64_t)max_n});
    scratch.a_had_f16 = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F16, {max_m, (std::int64_t)max_k});
    scratch.split_c = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::F32, {(std::int64_t)max_split_c});
    scratch.flush = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::U8, {512u * 1024u * 1024u});
    auto ws_tensor = cuda::DeviceTensor::allocate(scratch_pool, safetensors::DType::U8,
                                                 {(std::int64_t)kW8A8WorkspaceBytes});
    cuda::W8A8Gemm gemm(ws_tensor.lease());

    BenchCtx ctx{device, stream, &scratch_pool, &gemm, &scratch, out_dir};

    std::size_t mem_free0 = 0, mem_total = 0;
    check(cudaMemGetInfo(&mem_free0, &mem_total), "meminfo");

    std::cout << "proj,m,path,p50_us,p95_us,mode\n";
    for (const auto& cfg : kProjs) {
        GpuProj p = load_proj(store, weight_pool, cfg, stream);
        // real activations for this projection's input
        const auto real = read_bf16_file(act_dir / cfg.input_file);
        const int m_real = static_cast<int>(real.size() / cfg.k);
        cuda::DeviceTensor input_real = make_input(real, m_real, cfg.k, m_real, scratch_pool, stream);

        // Phase A verification: check GPU w_scales_f32, exact INT32 accumulators, and final BF16 parity vs w8a8_fused
        {
            std::vector<float> otf_scales(cfg.n);
            check(cudaMemcpyAsync(otf_scales.data(), p.w_otf_scales.data(), cfg.n * 4, cudaMemcpyDeviceToHost, stream), "otf scales d2h");
            check(cudaStreamSynchronize(stream), "otf scales sync");
            float max_sc_diff = 0.0f;
            for (int i = 0; i < cfg.n; ++i) {
                max_sc_diff = std::max(max_sc_diff, std::abs(otf_scales[i] - p.host_scales[i]));
            }
            for (int vm : {1, 16, 48, 128, 512}) {
                if (vm > max_m) continue;
                cuda::DeviceTensor v_in = make_input(real, m_real, cfg.k, vm, scratch_pool, stream);
                cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                    v_in.data(), p.ptrs.suh_f16, scratch.act_i8.data_as<std::int8_t>(),
                    scratch.act_scales.data_as<float>(), vm, cfg.k, stream);
                ctx.gemm->matmul_prepared(scratch.act_i8.lease(), p.w_had_nk.lease(), scratch.accum.lease(), vm, cfg.n, cfg.k, stream);
                std::vector<std::int32_t> ref_i32(static_cast<std::size_t>(vm) * cfg.n);
                check(cudaMemcpyAsync(ref_i32.data(), scratch.accum.data(), ref_i32.size() * 4, cudaMemcpyDeviceToHost, stream), "ref i32 d2h");

                auto check_i32_mode = [&](bool exact_div, const char* label) {
                    cuda::exl3_w6a8_gemm_int32_debug(
                        scratch.act_i8.data_as<std::int8_t>(), p.ptrs,
                        scratch.accum.data_as<std::int32_t>(), vm, exact_div, stream);
                    std::vector<std::int32_t> otf_i32(static_cast<std::size_t>(vm) * cfg.n);
                    check(cudaMemcpyAsync(otf_i32.data(), scratch.accum.data(), otf_i32.size() * 4, cudaMemcpyDeviceToHost, stream), "otf i32 d2h");
                    check(cudaStreamSynchronize(stream), "i32 sync");
                    std::size_t mismatches = 0;
                    std::int32_t max_diff = 0;
                    for (std::size_t idx = 0; idx < ref_i32.size(); ++idx) {
                        const std::int32_t d = std::abs(otf_i32[idx] - ref_i32[idx]);
                        if (d != 0) ++mismatches;
                        if (d > max_diff) max_diff = d;
                    }
                    std::cerr << "  [Phase A] " << cfg.name << " M=" << vm << " " << label
                              << " scale_max_diff=" << max_sc_diff
                              << " i32_mismatches=" << mismatches << "/" << ref_i32.size()
                              << " i32_max_diff=" << max_diff << "\n";
                };
                check_i32_mode(true, "exact_div");
                check_i32_mode(false, "fast_fma");

                // Final BF16 comparison (including split-K and Hadamard epilogue) vs w8a8_fused
                run_path(ctx, p, cfg, v_in, vm, Path::Fused, false);
                std::vector<std::uint16_t> ref_bf16(static_cast<std::size_t>(vm) * cfg.n);
                check(cudaMemcpyAsync(ref_bf16.data(), scratch.out2.data(), ref_bf16.size() * 2, cudaMemcpyDeviceToHost, stream), "ref bf16 d2h");
                run_path(ctx, p, cfg, v_in, vm, Path::W6a8Otf, false);
                std::vector<std::uint16_t> otf_bf16(static_cast<std::size_t>(vm) * cfg.n);
                check(cudaMemcpyAsync(otf_bf16.data(), scratch.out2.data(), otf_bf16.size() * 2, cudaMemcpyDeviceToHost, stream), "otf bf16 d2h");
                check(cudaStreamSynchronize(stream), "bf16 sync");
                double dot = 0.0, aa = 0.0, bb = 0.0, diff2 = 0.0;
                float max_abs = 0.0f;
                for (std::size_t idx = 0; idx < ref_bf16.size(); ++idx) {
                    const std::uint32_t au = static_cast<std::uint32_t>(otf_bf16[idx]) << 16;
                    const std::uint32_t bu = static_cast<std::uint32_t>(ref_bf16[idx]) << 16;
                    float a = 0.0f, b = 0.0f;
                    std::memcpy(&a, &au, 4);
                    std::memcpy(&b, &bu, 4);
                    dot += static_cast<double>(a) * b;
                    aa += static_cast<double>(a) * a;
                    bb += static_cast<double>(b) * b;
                    const double d = static_cast<double>(a) - b;
                    diff2 += d * d;
                    max_abs = std::max(max_abs, static_cast<float>(std::abs(d)));
                }
                const double cos = dot / std::sqrt(aa * bb);
                const double rel_l2 = std::sqrt(diff2 / std::max(bb, 1e-30));
                std::cerr << "  [Phase A] " << cfg.name << " M=" << vm << " w6a8_otf vs w8a8_fused: "
                          << "cos=" << cos << " relL2=" << rel_l2 << " maxAbs=" << max_abs << "\n";
            }
        }

        if (!fidelity_only) {
            for (int m : m_list) {
                cuda::DeviceTensor input = (m == m_real) ? std::move(input_real)
                                                          : make_input(real, m_real, cfg.k, m, scratch_pool, stream);
                for (Path path : {Path::Exl3, Path::Had, Path::Fused, Path::Orig, Path::W6a8Otf}) {
                    auto warm = time_path(stream, 3, 15, false, scratch.flush, [&] { run_path(ctx, p, cfg, input, m, path, false); });
                    auto cold = time_path(stream, 1, 10, true, scratch.flush, [&] { run_path(ctx, p, cfg, input, m, path, false); });
                    std::cout << cfg.name << "," << m << "," << path_name(path) << ","
                              << warm.p50_us << "," << warm.p95_us << ",warm\n";
                    std::cout << cfg.name << "," << m << "," << path_name(path) << ","
                              << cold.p50_us << "," << cold.p95_us << ",cold_l2\n";
                }
                // gemm-only cost on pre-transformed input
                {
                    cuda::exl3_w8a8_input_transform_quant_i8_bf16(
                        input.data(), p.ptrs.suh_f16, scratch.act_i8.data_as<std::int8_t>(),
                        scratch.act_scales.data_as<float>(), m, cfg.k, stream);
                    auto warm_lt = time_path(stream, 3, 15, false, scratch.flush, [&] { run_path(ctx, p, cfg, input, m, Path::GemmOnly, false); });
                    std::cout << cfg.name << "," << m << ",gemm_only," << warm_lt.p50_us << "," << warm_lt.p95_us << ",warm\n";
                    auto warm_otf = time_path(stream, 3, 15, false, scratch.flush, [&] { run_path(ctx, p, cfg, input, m, Path::W6a8OtfGemm, false); });
                    std::cout << cfg.name << "," << m << ",w6a8_otf_gemm," << warm_otf.p50_us << "," << warm_otf.p95_us << ",warm\n";
                }
            }
        }

        // fidelity dumps on real activations (M=48 prefill, M=1 decode)
        for (int m : fid_m) {
            if (m > m_real) continue;
            cuda::DeviceTensor input = make_input(real, m_real, cfg.k, m, scratch_pool, stream);
            // dump the exact input rows used
            {
                std::vector<std::uint16_t> host(static_cast<std::size_t>(m) * cfg.k);
                check(cudaMemcpyAsync(host.data(), input.data(), host.size() * 2, cudaMemcpyDeviceToHost, stream), "in d2h");
                check(cudaStreamSynchronize(stream), "in sync");
                write_bf16_file(out_dir / (cfg.name + "_input_m" + std::to_string(m) + ".bf16"), host);
            }
            for (Path path : {Path::Exl3, Path::Fused, Path::Orig, Path::W6a8Otf}) {
                run_path(ctx, p, cfg, input, m, path, true);
            }
        }
        std::size_t mem_free1 = 0;
        check(cudaMemGetInfo(&mem_free1, &mem_total), "meminfo");
        std::cerr << cfg.name << " bpw=" << p.bpw << " done, free=" << (mem_free1 / 1048576) << " MiB\n";
    }

    std::size_t mem_free_end = 0;
    check(cudaMemGetInfo(&mem_free_end, &mem_total), "meminfo");
    std::cerr << "single-gpu device " << device << ": free before=" << (mem_free0 / 1048576)
              << " MiB, free after=" << (mem_free_end / 1048576) << " MiB, total=" << (mem_total / 1048576) << " MiB\n";
    check(cudaStreamSynchronize(stream), "final sync");

    if (tp2) {
        std::cerr << "TP=2 section not enabled in this build invocation path\n";
    }
    return 0;
}

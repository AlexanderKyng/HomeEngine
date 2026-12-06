#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/gdn_wy_prefill.hpp"
#include "homeengine/qwen35_hybrid_ops.hpp"
#include "homeengine/qwen35_text_model.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace homeengine;

void cuda_ok(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

struct Metrics {
    double cos = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    int nonfinite = 0;
};

Metrics compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    Metrics m;
    double dot = 0.0, nr = 0.0, ng = 0.0, err = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            ++m.nonfinite;
            continue;
        }
        const double a = ref[i], b = got[i];
        dot += a * b;
        nr += a * a;
        ng += b * b;
        err += (a - b) * (a - b);
        m.max_abs = std::max(m.max_abs, std::abs(a - b));
    }
    m.cos = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
    m.rel_l2 = std::sqrt(err) / (std::sqrt(nr) + 1e-12);
    return m;
}

Metrics compare_bf16(const std::vector<std::uint16_t>& ref_u16,
                     const std::vector<std::uint16_t>& got_u16) {
    std::vector<float> ref(ref_u16.size()), got(got_u16.size());
    for (std::size_t i = 0; i < ref_u16.size(); ++i) {
        __nv_bfloat16 ha, hb;
        std::memcpy(&ha, &ref_u16[i], 2);
        std::memcpy(&hb, &got_u16[i], 2);
        ref[i] = __bfloat162float(ha);
        got[i] = __bfloat162float(hb);
    }
    return compare_f32(ref, got);
}

void fill_inputs(std::mt19937& rng,
                 int T, int Hk, int Hv, int D,
                 std::vector<std::uint16_t>& q_u16,
                 std::vector<std::uint16_t>& k_u16,
                 std::vector<std::uint16_t>& v_u16,
                 std::vector<float>& beta,
                 std::vector<float>& g) {
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> ubeta(0.05f, 0.95f);
    std::uniform_real_distribution<float> ug(-0.15f, -0.001f);
    auto to_bf16 = [](float x) -> std::uint16_t {
        const __nv_bfloat16 h = __float2bfloat16_rn(x);
        std::uint16_t u = 0;
        std::memcpy(&u, &h, 2);
        return u;
    };
    q_u16.resize(static_cast<std::size_t>(T) * Hk * D);
    k_u16.resize(static_cast<std::size_t>(T) * Hk * D);
    v_u16.resize(static_cast<std::size_t>(T) * Hv * D);
    beta.resize(static_cast<std::size_t>(T) * Hv);
    g.resize(static_cast<std::size_t>(T) * Hv);
    for (auto& x : q_u16) x = to_bf16(norm(rng));
    for (auto& x : k_u16) x = to_bf16(norm(rng));
    for (auto& x : v_u16) x = to_bf16(norm(rng));
    for (auto& x : beta) x = ubeta(rng);
    for (auto& x : g) x = ug(rng);
}

void check_cond(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("gdn_wy_dispatch check failed: ") + msg);
    }
}

void test_gdn_wy_dispatch_policy() {
    using namespace homeengine::runtime;
    auto make_qualified = [](int max_seq_len,
                             RopeProfile rope = RopeProfile::Native,
                             KvCacheBackend kv = KvCacheBackend::ContiguousBf16) {
        GdnWyDispatchQuery q;
        q.requested_backend = GdnPrefillBackend::Auto;
        q.legacy_enable_gdn_wy_prefill = false;
        q.enable_tp2 = true;
        q.enable_w6a8_otf = true;
        q.all_ranks_sm86 = true;
        q.enable_prefill_cuda_graph = false;
        q.kv_cache_backend = kv;
        q.prefill_attention_backend = PrefillAttentionBackend::Auto;
        q.kvarn_pv_mma_mode = KvarnPvMmaMode::Bf16Fp32Mma;
        q.rope_profile = rope;
        q.enable_concurrent_rope_profiles = false;
        q.max_seq_len = max_seq_len;
        q.max_forward_tokens = 2048;
        q.gdn_k_heads_local = 8;
        q.gdn_v_heads_local = 24;
        q.gdn_head_dim = 128;
        q.num_hidden_layers = 64;
        return q;
    };

    // 2K, 8K, 32K, 32769, 128K, 256K, 512K
    for (int len : {2048, 8192, 32768, 32769, 131072, 262144}) {
        check_cond(resolve_gdn_wy_prefill(make_qualified(len, RopeProfile::Native, KvCacheBackend::ContiguousBf16)),
                   "Native + ContiguousBf16 qualified up to 256K");
        check_cond(resolve_gdn_wy_prefill(make_qualified(len, RopeProfile::Native, KvCacheBackend::K8V2Kvarn)),
                   "Native + K8V2Kvarn qualified up to 256K");
    }
    check_cond(!resolve_gdn_wy_prefill(make_qualified(524288, RopeProfile::Native, KvCacheBackend::K8V2Kvarn)),
               "Native > 256K rejected");
    check_cond(resolve_gdn_wy_prefill(make_qualified(524288, RopeProfile::Yarn2, KvCacheBackend::K8V2Kvarn)),
               "Yarn2 + K8V2Kvarn 512K qualified");
    check_cond(!resolve_gdn_wy_prefill(make_qualified(524289, RopeProfile::Yarn2, KvCacheBackend::K8V2Kvarn)),
               "Yarn2 > 512K rejected");

    // Resume at 128K and 512K + 32769 chunking (16x2048 WY + 1x1 rec)
    int chunks_32769_wy = 0;
    int chunks_32769_rec = 0;
    for (int pos = 0; pos < 32769;) {
        const int ct = std::min(2048, 32769 - pos);
        if (homeengine::cuda::gdn_wy_v4_shape_supported(1, ct, 8, 24, 128)) ++chunks_32769_wy;
        else ++chunks_32769_rec;
        pos += ct;
    }
    check_cond(chunks_32769_wy == 16 && chunks_32769_rec == 1, "32769 chunk split");
    check_cond(homeengine::cuda::gdn_wy_v4_shape_supported(1, 2048, 8, 24, 128), "resume 128K/512K chunk=2048");
    check_cond(!homeengine::cuda::gdn_wy_v4_shape_supported(1, 1, 8, 24, 128), "decode T=1 uses recurrence");

    // CUDA Graph disabled requirement
    {
        auto q = make_qualified(32768);
        q.enable_prefill_cuda_graph = true;
        check_cond(!resolve_gdn_wy_prefill(q), "CUDA Graph disables Auto WY");
        q.requested_backend = GdnPrefillBackend::WyV4;
        check_cond(!resolve_gdn_wy_prefill(q), "CUDA Graph disables explicit WY");
    }

    // Unqualified GPU / architecture / TP / W6A8 / KV
    {
        auto q = make_qualified(32768);
        q.all_ranks_sm86 = false;
        check_cond(!resolve_gdn_wy_prefill(q), "non-SM86 rejected in Auto");
        q.requested_backend = GdnPrefillBackend::WyV4;
        check_cond(!resolve_gdn_wy_prefill(q), "non-SM86 rejected in explicit WY");
    }
    {
        auto q = make_qualified(32768);
        q.enable_tp2 = false;
        check_cond(!resolve_gdn_wy_prefill(q), "TP=1 rejected in Auto");
    }
    {
        auto q = make_qualified(32768);
        q.enable_w6a8_otf = false;
        check_cond(!resolve_gdn_wy_prefill(q), "FP16 (non-W6A8) rejected in Auto");
    }
    {
        auto q = make_qualified(32768);
        q.gdn_k_heads_local = 16;
        check_cond(!resolve_gdn_wy_prefill(q), "wrong Hk rejected");
    }
    {
        auto q = make_qualified(32768);
        q.gdn_v_heads_local = 48;
        check_cond(!resolve_gdn_wy_prefill(q), "wrong Hv rejected");
    }
    {
        auto q = make_qualified(32768);
        q.gdn_head_dim = 64;
        check_cond(!resolve_gdn_wy_prefill(q), "wrong D rejected");
    }
    {
        auto q = make_qualified(32768);
        q.num_hidden_layers = 48;
        check_cond(!resolve_gdn_wy_prefill(q), "non-27B layer count rejected in Auto");
    }
    {
        auto q = make_qualified(32768, RopeProfile::Native, KvCacheBackend::K4V2Kvarn);
        check_cond(!resolve_gdn_wy_prefill(q), "K4V2Kvarn rejected in Auto");
    }
    {
        auto q = make_qualified(32768, RopeProfile::Native, KvCacheBackend::PagedInt8);
        check_cond(!resolve_gdn_wy_prefill(q), "PagedInt8 rejected in Auto");
    }

    // Opt-out --gdn-rec-prefill
    {
        auto q = make_qualified(524288, RopeProfile::Yarn2, KvCacheBackend::K8V2Kvarn);
        q.requested_backend = GdnPrefillBackend::RecurrenceFp32;
        check_cond(!resolve_gdn_wy_prefill(q), "RecurrenceFp32 opt-out disables WY");
    }

    // Contradictory config throws
    {
        Qwen35DenseTextModelConfig cfg;
        cfg.model.checkpoint_dir = "/tmp/nonexistent";
        cfg.gdn_prefill_backend = GdnPrefillBackend::RecurrenceFp32;
        cfg.enable_gdn_wy_prefill = true;
        bool threw = false;
        try {
            Qwen35DenseTextModel m(cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check_cond(threw, "contradictory GDN prefill options throw invalid_argument");
    }
}

}  // namespace

int main() {
    try {
        test_gdn_wy_dispatch_policy();
        cuda_ok(cudaSetDevice(0), "cudaSetDevice(0)");

        // 1. Eligibility & workspace checks
        if (!cuda::gdn_wy_v4_device_supported(0)) {
            std::cerr << "SKIP: device 0 is not SM86\n";
            std::cout << "GDN_WY_PREFILL_TEST_STATUS: PASS\n";
            return 0;
        }
        if (cuda::gdn_wy_v4_shape_supported(1, 1, 8, 24, 128) ||
            cuda::gdn_wy_v4_shape_supported(1, 63, 8, 24, 128) ||
            cuda::gdn_wy_v4_shape_supported(1, 2048, 16, 24, 128) ||
            cuda::gdn_wy_v4_shape_supported(1, 2048, 8, 24, 64) ||
            !cuda::gdn_wy_v4_shape_supported(1, 64, 8, 16, 128) ||
            !cuda::gdn_wy_v4_shape_supported(1, 2048, 16, 32, 128) ||
            !cuda::gdn_wy_v4_shape_supported(1, 64, 8, 24, 128) ||
            !cuda::gdn_wy_v4_shape_supported(1, 2048, 8, 24, 128)) {
            throw std::runtime_error("shape eligibility check failed");
        }

        const std::size_t req_2k = cuda::GdnWyWorkspaceV4::required_bytes(1, 2048, 8, 24);
        if (req_2k != 65226752ull) {
            throw std::runtime_error("unexpected workspace size for T=2048");
        }

        cuda::DeviceBufferPool pool(0, {req_2k});
        auto lease = pool.acquire(req_2k);

        // Concurrent acquisition from single-buffer pool must fail cleanly (fallback trigger).
        bool concurrent_rejected = false;
        try {
            auto lease2 = pool.acquire(req_2k);
            (void)lease2;
        } catch (const std::exception&) {
            concurrent_rejected = true;
        }
        if (!concurrent_rejected) {
            throw std::runtime_error("expected concurrent pool acquisition to fail");
        }

        // Undersized/unaligned workspace binding must fail cleanly.
        cuda::GdnWyWorkspaceV4 bad_ws;
        bad_ws.bind_pointers(lease.data(), req_2k - 1, 1, 2048, 8, 24);
        if (bad_ws.base_ptr != nullptr) {
            throw std::runtime_error("expected undersized bind_pointers to reject");
        }

        // 2. Parity vs production qwen35_gdn_delta_rule across T=64, 255, 2048 + carried chunks + decode
        const int Hk = 8, Hv = 24, D = 128;
        const int max_T = 2048;
        void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
        float *d_beta = nullptr, *d_g = nullptr;
        float *d_s_ref = nullptr, *d_s_wy = nullptr;
        void *d_o_ref = nullptr, *d_o_wy = nullptr;
        const std::size_t s_elems = static_cast<std::size_t>(Hv) * D * D;
        cuda_ok(cudaMalloc(&d_q, static_cast<std::size_t>(max_T) * Hk * D * 2), "malloc q");
        cuda_ok(cudaMalloc(&d_k, static_cast<std::size_t>(max_T) * Hk * D * 2), "malloc k");
        cuda_ok(cudaMalloc(&d_v, static_cast<std::size_t>(max_T) * Hv * D * 2), "malloc v");
        cuda_ok(cudaMalloc(&d_beta, static_cast<std::size_t>(max_T) * Hv * 4), "malloc beta");
        cuda_ok(cudaMalloc(&d_g, static_cast<std::size_t>(max_T) * Hv * 4), "malloc g");
        cuda_ok(cudaMalloc(&d_s_ref, s_elems * 4), "malloc s_ref");
        cuda_ok(cudaMalloc(&d_s_wy, s_elems * 4), "malloc s_wy");
        cuda_ok(cudaMalloc(&d_o_ref, static_cast<std::size_t>(max_T) * Hv * D * 2), "malloc o_ref");
        cuda_ok(cudaMalloc(&d_o_wy, static_cast<std::size_t>(max_T) * Hv * D * 2), "malloc o_wy");

        cudaStream_t stream = nullptr;
        cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        lease.wait_for_uses_on(stream);

        std::mt19937 rng(42);
        for (int T : {64, 255, 2048}) {
            std::vector<std::uint16_t> q_u16, k_u16, v_u16;
            std::vector<float> beta, g;
            fill_inputs(rng, T, Hk, Hv, D, q_u16, k_u16, v_u16, beta, g);
            cuda_ok(cudaMemcpyAsync(d_q, q_u16.data(), q_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d q");
            cuda_ok(cudaMemcpyAsync(d_k, k_u16.data(), k_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d k");
            cuda_ok(cudaMemcpyAsync(d_v, v_u16.data(), v_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d v");
            cuda_ok(cudaMemcpyAsync(d_beta, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice, stream), "h2d beta");
            cuda_ok(cudaMemcpyAsync(d_g, g.data(), g.size() * 4, cudaMemcpyHostToDevice, stream), "h2d g");
            cuda_ok(cudaMemsetAsync(d_s_ref, 0, s_elems * 4, stream), "zero s_ref");
            cuda_ok(cudaMemsetAsync(d_s_wy, 0, s_elems * 4, stream), "zero s_wy");

            runtime::qwen35_gdn_delta_rule(
                d_q, d_k, d_v, d_beta, d_g, d_s_ref, d_o_ref, 1, T, Hk, Hv, D, false, stream);

            cuda::GdnWyWorkspaceV4 ws;
            ws.bind_pointers(lease.data(), lease.capacity(), 1, T, Hk, Hv);
            cuda::launch_gdn_wy_v4_prefill(
                d_q, d_k, d_v, d_beta, d_g, d_s_wy, d_o_wy, ws, 1, T, Hk, Hv, D, false, stream);

            std::vector<std::uint16_t> o_ref(static_cast<std::size_t>(T) * Hv * D);
            std::vector<std::uint16_t> o_wy(o_ref.size());
            std::vector<float> s_ref(s_elems), s_wy(s_elems);
            cuda_ok(cudaMemcpyAsync(o_ref.data(), d_o_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost, stream), "d2h o_ref");
            cuda_ok(cudaMemcpyAsync(o_wy.data(), d_o_wy, o_wy.size() * 2, cudaMemcpyDeviceToHost, stream), "d2h o_wy");
            cuda_ok(cudaMemcpyAsync(s_ref.data(), d_s_ref, s_elems * 4, cudaMemcpyDeviceToHost, stream), "d2h s_ref");
            cuda_ok(cudaMemcpyAsync(s_wy.data(), d_s_wy, s_elems * 4, cudaMemcpyDeviceToHost, stream), "d2h s_wy");
            cuda_ok(cudaStreamSynchronize(stream), "sync");

            const auto mo = compare_bf16(o_ref, o_wy);
            const auto ms = compare_f32(s_ref, s_wy);
            std::cout << "T=" << T << " O_cos=" << mo.cos << " O_relL2=" << mo.rel_l2
                      << " S_cos=" << ms.cos << " S_relL2=" << ms.rel_l2 << '\n';
            if (mo.nonfinite != 0 || ms.nonfinite != 0 || mo.cos < 0.99999 || ms.cos < 0.99999) {
                throw std::runtime_error("fidelity check failed for T=" + std::to_string(T));
            }
        }

        // 3. Carried-state multi-chunk (4 x 2048) + 16 recurrent decode steps
        cuda_ok(cudaMemsetAsync(d_s_ref, 0, s_elems * 4, stream), "zero s_ref");
        cuda_ok(cudaMemsetAsync(d_s_wy, 0, s_elems * 4, stream), "zero s_wy");
        for (int chunk = 0; chunk < 4; ++chunk) {
            std::vector<std::uint16_t> q_u16, k_u16, v_u16;
            std::vector<float> beta, g;
            fill_inputs(rng, 2048, Hk, Hv, D, q_u16, k_u16, v_u16, beta, g);
            cuda_ok(cudaMemcpyAsync(d_q, q_u16.data(), q_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d q");
            cuda_ok(cudaMemcpyAsync(d_k, k_u16.data(), k_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d k");
            cuda_ok(cudaMemcpyAsync(d_v, v_u16.data(), v_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d v");
            cuda_ok(cudaMemcpyAsync(d_beta, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice, stream), "h2d beta");
            cuda_ok(cudaMemcpyAsync(d_g, g.data(), g.size() * 4, cudaMemcpyHostToDevice, stream), "h2d g");
            const bool has_prev = (chunk > 0);
            runtime::qwen35_gdn_delta_rule(
                d_q, d_k, d_v, d_beta, d_g, d_s_ref, d_o_ref, 1, 2048, Hk, Hv, D, has_prev, stream);
            cuda::GdnWyWorkspaceV4 ws;
            ws.bind_pointers(lease.data(), lease.capacity(), 1, 2048, Hk, Hv);
            cuda::launch_gdn_wy_v4_prefill(
                d_q, d_k, d_v, d_beta, d_g, d_s_wy, d_o_wy, ws, 1, 2048, Hk, Hv, D, has_prev, stream);
        }
        for (int step = 0; step < 16; ++step) {
            std::vector<std::uint16_t> q_u16, k_u16, v_u16;
            std::vector<float> beta, g;
            fill_inputs(rng, 1, Hk, Hv, D, q_u16, k_u16, v_u16, beta, g);
            cuda_ok(cudaMemcpyAsync(d_q, q_u16.data(), q_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d q");
            cuda_ok(cudaMemcpyAsync(d_k, k_u16.data(), k_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d k");
            cuda_ok(cudaMemcpyAsync(d_v, v_u16.data(), v_u16.size() * 2, cudaMemcpyHostToDevice, stream), "h2d v");
            cuda_ok(cudaMemcpyAsync(d_beta, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice, stream), "h2d beta");
            cuda_ok(cudaMemcpyAsync(d_g, g.data(), g.size() * 4, cudaMemcpyHostToDevice, stream), "h2d g");
            runtime::qwen35_gdn_delta_rule(
                d_q, d_k, d_v, d_beta, d_g, d_s_ref, d_o_ref, 1, 1, Hk, Hv, D, true, stream);
            runtime::qwen35_gdn_delta_rule(
                d_q, d_k, d_v, d_beta, d_g, d_s_wy, d_o_wy, 1, 1, Hk, Hv, D, true, stream);
        }
        std::vector<std::uint16_t> o_ref(static_cast<std::size_t>(Hv) * D);
        std::vector<std::uint16_t> o_wy(o_ref.size());
        std::vector<float> s_ref(s_elems), s_wy(s_elems);
        cuda_ok(cudaMemcpyAsync(o_ref.data(), d_o_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost, stream), "d2h o_ref");
        cuda_ok(cudaMemcpyAsync(o_wy.data(), d_o_wy, o_wy.size() * 2, cudaMemcpyDeviceToHost, stream), "d2h o_wy");
        cuda_ok(cudaMemcpyAsync(s_ref.data(), d_s_ref, s_elems * 4, cudaMemcpyDeviceToHost, stream), "d2h s_ref");
        cuda_ok(cudaMemcpyAsync(s_wy.data(), d_s_wy, s_elems * 4, cudaMemcpyDeviceToHost, stream), "d2h s_wy");
        lease.record_use(stream);
        cuda_ok(cudaStreamSynchronize(stream), "sync decode");

        const auto mo_dec = compare_bf16(o_ref, o_wy);
        const auto ms_dec = compare_f32(s_ref, s_wy);
        std::cout << "MULTI_CHUNK_8K_PLUS_DECODE16 O_cos=" << mo_dec.cos << " S_cos=" << ms_dec.cos << '\n';
        if (mo_dec.nonfinite != 0 || ms_dec.nonfinite != 0 || mo_dec.cos < 0.99999 || ms_dec.cos < 0.99999) {
            throw std::runtime_error("multi-chunk + decode fidelity check failed");
        }

        // 4. Qwen4 TP=2 geometry (Hk=8, Hv=16, D=128) parity across T=64 and T=255
        for (int T_q4 : {64, 255}) {
            constexpr int Hk4 = 8;
            constexpr int Hv4 = 16;
            const std::size_t s4_elems = static_cast<std::size_t>(Hv4) * D * D;
            std::vector<std::uint16_t> q4, k4, v4;
            std::vector<float> b4, g4;
            fill_inputs(rng, T_q4, Hk4, Hv4, D, q4, k4, v4, b4, g4);
            cuda_ok(cudaMemcpyAsync(d_q, q4.data(), q4.size() * 2, cudaMemcpyHostToDevice, stream), "h2d q4");
            cuda_ok(cudaMemcpyAsync(d_k, k4.data(), k4.size() * 2, cudaMemcpyHostToDevice, stream), "h2d k4");
            cuda_ok(cudaMemcpyAsync(d_v, v4.data(), v4.size() * 2, cudaMemcpyHostToDevice, stream), "h2d v4");
            cuda_ok(cudaMemcpyAsync(d_beta, b4.data(), b4.size() * 4, cudaMemcpyHostToDevice, stream), "h2d b4");
            cuda_ok(cudaMemcpyAsync(d_g, g4.data(), g4.size() * 4, cudaMemcpyHostToDevice, stream), "h2d g4");
            cuda_ok(cudaMemsetAsync(d_s_ref, 0, s4_elems * 4, stream), "zero s4_ref");
            cuda_ok(cudaMemsetAsync(d_s_wy, 0, s4_elems * 4, stream), "zero s4_wy");

            runtime::qwen35_gdn_delta_rule(
                d_q, d_k, d_v, d_beta, d_g, d_s_ref, d_o_ref, 1, T_q4, Hk4, Hv4, D, false, stream);
            cuda::GdnWyWorkspaceV4 ws4;
            ws4.bind_pointers(lease.data(), lease.capacity(), 1, T_q4, Hk4, Hv4);
            cuda::launch_gdn_wy_v4_prefill(
                d_q, d_k, d_v, d_beta, d_g, d_s_wy, d_o_wy, ws4, 1, T_q4, Hk4, Hv4, D, false, stream);

            std::vector<std::uint16_t> o4_ref(static_cast<std::size_t>(T_q4) * Hv4 * D);
            std::vector<std::uint16_t> o4_wy(o4_ref.size());
            std::vector<float> s4_ref(s4_elems), s4_wy(s4_elems);
            cuda_ok(cudaMemcpyAsync(o4_ref.data(), d_o_ref, o4_ref.size() * 2, cudaMemcpyDeviceToHost, stream), "d2h o4_ref");
            cuda_ok(cudaMemcpyAsync(o4_wy.data(), d_o_wy, o4_wy.size() * 2, cudaMemcpyDeviceToHost, stream), "d2h o4_wy");
            cuda_ok(cudaMemcpyAsync(s4_ref.data(), d_s_ref, s4_elems * 4, cudaMemcpyDeviceToHost, stream), "d2h s4_ref");
            cuda_ok(cudaMemcpyAsync(s4_wy.data(), d_s_wy, s4_elems * 4, cudaMemcpyDeviceToHost, stream), "d2h s4_wy");
            cuda_ok(cudaStreamSynchronize(stream), "sync qwen4");

            const auto mo4 = compare_bf16(o4_ref, o4_wy);
            const auto ms4 = compare_f32(s4_ref, s4_wy);
            std::cout << "Qwen4(8,16) T=" << T_q4 << " O_cos=" << mo4.cos << " S_cos=" << ms4.cos << '\n';
            if (mo4.nonfinite != 0 || ms4.nonfinite != 0 || mo4.cos < 0.99999 || ms4.cos < 0.99999) {
                throw std::runtime_error("Qwen4 (8,16) WY fidelity check failed");
            }
        }

        cudaStreamDestroy(stream);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_beta); cudaFree(d_g);
        cudaFree(d_s_ref); cudaFree(d_s_wy);
        cudaFree(d_o_ref); cudaFree(d_o_wy);

        std::cout << "GDN_WY_PREFILL_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}

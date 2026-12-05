// CPU tests for the native Looped Qwen4 adapter: safetensors loading, loop-config
// parsing, pass-gate folding, FP32 reference math vs an independent in-test
// reimplementation, schedule planning (d=1 identity, pass clamping), and HUAM
// per-pass state ownership.

#include "homeengine/looped_qwen4.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace homeengine::looped;
namespace huam = homeengine::huam;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

// Deterministic synthetic adapter with small dims.
struct SyntheticAdapter {
    LoopedQwen4LoopConfig cfg;
    std::map<std::string, std::vector<float>> f32;
    std::map<std::string, std::vector<std::uint16_t>> bf16;  // raw bf16 payloads
    std::vector<LoopedQwen4Adapter::TensorView> views;
    std::vector<std::vector<std::byte>> blobs;
};

std::uint16_t f32_to_bf16_bits(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return static_cast<std::uint16_t>(bits >> 16);  // round-toward-zero truncation is fine for tests
}

SyntheticAdapter make_synthetic() {
    SyntheticAdapter s;
    auto& cfg = s.cfg;
    cfg.num_hidden_layers = 12;
    cfg.core_start = 4;
    cfg.core_end = 8;
    cfg.num_passes = 3;
    cfg.max_passes = 5;
    cfg.max_trained_passes = 3;
    cfg.hc_count = 2;
    cfg.hidden_size = 4;
    cfg.entry_rank = 3;
    cfg.mixer_rank = 2;
    cfg.mixer_layers = {5, 7};
    cfg.mixer_source = "core_exit";
    cfg.s_hat_mode = "rms_match";
    cfg.delta_rms_match = true;
    cfg.per_pass_conditioning = true;
    cfg.loop_cd_omega = 0.0;
    cfg.loop_cd_ref = "first";
    cfg.loop_cd_rms_match = true;
    cfg.loop_cd_rms_mode = "per_stream";

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int hc = cfg.hc_count * cfg.hidden_size;  // 8
    const int slots = cfg.max_passes - 1;
    auto add_f32 = [&](const std::string& name, std::vector<std::uint64_t> shape,
                       float scale = 0.1f) {
        std::uint64_t n = 1;
        for (auto d : shape) n *= d;
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * scale;
        s.f32[name] = std::move(v);
        s.views.push_back(LoopedQwen4Adapter::TensorView{name, homeengine::safetensors::DType::F32,
                                                         shape, nullptr});
    };
    // one-centered norm weights
    auto add_norm = [&](const std::string& name, int n) {
        std::vector<float> v(n);
        for (auto& x : v) x = 1.0f + nd(rng) * 0.01f;
        s.f32[name] = std::move(v);
        s.views.push_back(LoopedQwen4Adapter::TensorView{name, homeengine::safetensors::DType::F32,
                                                         {static_cast<std::uint64_t>(n)}, nullptr});
    };
    add_f32("workspace_entry.entry_a", {static_cast<std::uint64_t>(cfg.entry_rank), 2ull * hc});
    add_f32("workspace_entry.entry_b", {static_cast<std::uint64_t>(hc), static_cast<std::uint64_t>(cfg.entry_rank)});
    add_norm("workspace_entry.norm_a.weight", hc);
    add_norm("workspace_entry.norm_s.weight", hc);
    add_f32("workspace_entry.g_state_base", {static_cast<std::uint64_t>(hc)}, 0.3f);
    add_f32("workspace_entry.g_mix_base", {static_cast<std::uint64_t>(hc)}, 0.3f);
    add_f32("workspace_entry.g_state_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.3f);
    add_f32("workspace_entry.g_state_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.3f);
    add_f32("workspace_entry.g_mix_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.3f);
    add_f32("workspace_entry.g_mix_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.3f);
    const auto offsets = cfg.mixer_core_offsets();  // core-relative: 1, 3
    for (int slot = 0; slot < 2; ++slot) {
        const std::string pfx = "core_steps." + std::to_string(offsets[slot]) + ".mixer.";
        add_f32(pfx + "mix_a", {static_cast<std::uint64_t>(cfg.mixer_rank), static_cast<std::uint64_t>(hc)});
        add_f32(pfx + "mix_b", {static_cast<std::uint64_t>(hc), static_cast<std::uint64_t>(cfg.mixer_rank)});
        add_norm(pfx + "norm.weight", hc);
        add_f32(pfx + "gamma", {static_cast<std::uint64_t>(hc)}, 0.3f);
        add_f32(pfx + "delta_kappa", {static_cast<std::uint64_t>(hc)}, 0.3f);
        add_f32(pfx + "gamma_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.3f);
        add_f32(pfx + "gamma_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.3f);
        add_f32(pfx + "dkappa_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.3f);
        add_f32(pfx + "dkappa_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)}, 0.3f);
    }
    // A zero lora_b and a nonzero lora_b to exercise the zero-LoRA detection.
    {
        std::vector<float> zb(4, 0.0f);
        s.f32["core_steps.0.layer.mlp.gate.lora_b"] = zb;
        s.views.push_back(LoopedQwen4Adapter::TensorView{"core_steps.0.layer.mlp.gate.lora_b",
                                                         homeengine::safetensors::DType::F32, {4}, nullptr});
        std::vector<float> nz(4, 1.0f);
        s.f32["core_steps.0.layer.mlp.gate.lora_a"] = nz;
        s.views.push_back(LoopedQwen4Adapter::TensorView{"core_steps.0.layer.mlp.gate.lora_a",
                                                         homeengine::safetensors::DType::F32, {4}, nullptr});
    }
    // Bind views to blobs (reserve first: views point into the blob storage).
    s.blobs.reserve(s.views.size());
    s.blobs.reserve(s.views.size());
    for (std::size_t i = 0; i < s.views.size(); ++i) {
        std::vector<std::byte> blob(s.f32[s.views[i].name].size() * 4);
        std::memcpy(blob.data(), s.f32[s.views[i].name].data(), blob.size());
        s.blobs.push_back(std::move(blob));
        s.views[i].data = s.blobs.back().data();
    }
    return s;
}

// ---------------------------------------------------------------------------
// Independent reference math (plain loops, fp64 accumulation) — deliberately
// written separately from the adapter implementation.
// ---------------------------------------------------------------------------
void ref_grouped_rms_norm(const std::vector<float>& x, const std::vector<float>& w,
                          std::vector<float>& y, int rows, int hc, int hidden, float eps) {
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < hc; ++g) {
            double ms = 0;
            for (int i = 0; i < hidden; ++i) {
                double v = x[(r * hc + g) * hidden + i];
                ms += v * v;
            }
            float inv = 1.0f / std::sqrt(float(ms / hidden) + eps);
            for (int i = 0; i < hidden; ++i)
                y[(r * hc + g) * hidden + i] = x[(r * hc + g) * hidden + i] * inv * w[g * hidden + i];
        }
}

void ref_rms_match(const std::vector<float>& src, const std::vector<float>& ref,
                   std::vector<float>& out, int rows, int hc, int hidden, float eps) {
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < hc; ++g) {
            double ms = 0, mr = 0;
            for (int i = 0; i < hidden; ++i) {
                double s = src[(r * hc + g) * hidden + i];
                double q = ref[(r * hc + g) * hidden + i];
                ms += s * s;
                mr += q * q;
            }
            float scale = std::sqrt(float(mr / hidden) + eps) / std::sqrt(float(ms / hidden) + eps);
            for (int i = 0; i < hidden; ++i)
                out[(r * hc + g) * hidden + i] = src[(r * hc + g) * hidden + i] * scale;
        }
}

void ref_workspace_entry(const SyntheticAdapter& s, const std::vector<float>& anchor,
                         const std::vector<float>& s_prev, int rows, int p, int passes,
                         std::vector<float>& out) {
    const auto& cfg = s.cfg;
    const int hc = cfg.hc_count, hidden = cfg.hidden_size, total = hc * hidden;
    const int rank = cfg.entry_rank;
    const float eps = 1e-6f;
    auto [pi, ri] = cfg.pass_slots(p, passes);
    const auto& gs_base = s.f32.at("workspace_entry.g_state_base");
    const auto& gs_pass = s.f32.at("workspace_entry.g_state_pass");
    const auto& gs_rem = s.f32.at("workspace_entry.g_state_rem");
    const auto& gm_base = s.f32.at("workspace_entry.g_mix_base");
    const auto& gm_pass = s.f32.at("workspace_entry.g_mix_pass");
    const auto& gm_rem = s.f32.at("workspace_entry.g_mix_rem");
    std::vector<float> gs(total), gm(total);
    for (int i = 0; i < total; ++i) {
        gs[i] = std::tanh(gs_base[i] + gs_pass[pi * total + i] + gs_rem[ri * total + i]);
        gm[i] = std::tanh(gm_base[i] + gm_pass[pi * total + i] + gm_rem[ri * total + i]);
    }
    std::vector<float> ns(rows * total), na(rows * total), rms_af(rows * total);
    ref_grouped_rms_norm(s_prev, s.f32.at("workspace_entry.norm_s.weight"), ns, rows, hc, hidden, eps);
    ref_grouped_rms_norm(anchor, s.f32.at("workspace_entry.norm_a.weight"), na, rows, hc, hidden, eps);
    // rms of anchor per stream
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < hc; ++g) {
            double ms = 0;
            for (int i = 0; i < hidden; ++i) {
                double v = anchor[(r * hc + g) * hidden + i];
                ms += v * v;
            }
            float rms = std::sqrt(float(ms / hidden) + eps);
            for (int i = 0; i < hidden; ++i) rms_af[(r * hc + g) * hidden + i] = rms;
        }
    const auto& ea = s.f32.at("workspace_entry.entry_a");
    const auto& eb = s.f32.at("workspace_entry.entry_b");
    std::vector<float> delta(rows * total, 0.0f);
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < rank; ++k) {
            double acc = 0;
            for (int i = 0; i < total; ++i) acc += double(ns[r * total + i]) * ea[k * 2 * total + i];
            for (int i = 0; i < total; ++i) acc += double(na[r * total + i]) * ea[k * 2 * total + total + i];
            float mid = float(acc);
            for (int j = 0; j < total; ++j) delta[r * total + j] += mid * eb[j * rank + k];
        }
    std::vector<float> dm(rows * total);
    ref_rms_match(delta, anchor, dm, rows, hc, hidden, eps);
    out.assign(rows * total, 0.0f);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < total; ++i) {
            float s_hat = ns[r * total + i] * rms_af[r * total + i];
            out[r * total + i] = anchor[r * total + i] + gs[i] * (s_hat - anchor[r * total + i]) +
                                 gm[i] * dm[r * total + i];
        }
}

void ref_mixer(const SyntheticAdapter& s, int slot, const std::vector<float>& x,
               const std::vector<float>& m_prev, int rows, int p, int passes,
               std::vector<float>& out) {
    const auto& cfg = s.cfg;
    const int hc = cfg.hc_count, hidden = cfg.hidden_size, total = hc * hidden;
    const int rank = cfg.mixer_rank;
    const float eps = 1e-6f;
    auto [pi, ri] = cfg.pass_slots(p, passes);
    const auto offsets = cfg.mixer_core_offsets();
    const std::string pfx = "core_steps." + std::to_string(offsets[slot]) + ".mixer.";
    std::vector<float> g(total), dk(total);
    const auto& gb = s.f32.at(pfx + "gamma"), gp = s.f32.at(pfx + "gamma_pass"), gr = s.f32.at(pfx + "gamma_rem");
    const auto& db = s.f32.at(pfx + "delta_kappa"), dp = s.f32.at(pfx + "dkappa_pass"),
        dr = s.f32.at(pfx + "dkappa_rem");
    for (int i = 0; i < total; ++i) {
        g[i] = std::tanh(gb[i] + gp[pi * total + i] + gr[ri * total + i]);
        dk[i] = std::tanh(db[i] + dp[pi * total + i] + dr[ri * total + i]);
    }
    std::vector<float> u(rows * total);
    ref_grouped_rms_norm(m_prev, s.f32.at(pfx + "norm.weight"), u, rows, hc, hidden, eps);
    const auto& ma = s.f32.at(pfx + "mix_a");
    const auto& mb = s.f32.at(pfx + "mix_b");
    std::vector<float> delta(rows * total, 0.0f);
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < rank; ++k) {
            double acc = 0;
            for (int i = 0; i < total; ++i) acc += double(u[r * total + i]) * ma[k * total + i];
            float mid = float(acc);
            for (int j = 0; j < total; ++j) delta[r * total + j] += mid * mb[j * rank + k];
        }
    std::vector<float> dm(rows * total);
    ref_rms_match(delta, x, dm, rows, hc, hidden, eps);
    out.assign(rows * total, 0.0f);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < total; ++i)
            out[r * total + i] = x[r * total + i] + dk[i] * x[r * total + i] + g[i] * dm[r * total + i];
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        num += double(a[i] - b[i]) * (a[i] - b[i]);
        den += double(b[i]) * b[i];
    }
    return std::sqrt(num / (den + 1e-30));
}

// Minimal safetensors writer for the file-loading path test.
void write_safetensors(const std::string& path,
                       const std::map<std::string, std::pair<std::string, std::pair<std::vector<std::uint64_t>, std::vector<std::byte>>>>& tensors) {
    std::string header = "{";
    std::size_t offset = 0;
    bool first = true;
    for (const auto& [name, td] : tensors) {
        if (!first) header += ",";
        first = false;
        std::string shape = "[";
        for (std::size_t i = 0; i < td.second.first.size(); ++i) {
            if (i) shape += ",";
            shape += std::to_string(td.second.first[i]);
        }
        shape += "]";
        header += "\"" + name + "\":{\"dtype\":\"" + td.first +
                  "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + td.second.second.size()) + "]}";
        offset += td.second.second.size();
    }
    header += "}";
    while (header.size() % 8 != 0) header += " ";
    std::ofstream out(path, std::ios::binary);
    std::uint64_t n = header.size();
    out.write(reinterpret_cast<const char*>(&n), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& [name, td] : tensors) out.write(reinterpret_cast<const char*>(td.second.second.data()),
                                                     static_cast<std::streamsize>(td.second.second.size()));
}

void test_math() {
    auto s = make_synthetic();
    auto adapter = LoopedQwen4Adapter::from_tensors(s.cfg, s.views);
    require(adapter.num_tensors() == static_cast<int>(s.views.size()), "tensor count");
    require(adapter.zero_lora_only(), "all-zero lora_b must be detected as zero-LoRA adapter");

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int rows = 3;
    const int total = s.cfg.hc_count * s.cfg.hidden_size;
    std::vector<float> anchor(rows * total), s_prev(rows * total), x(rows * total), m_prev(rows * total);
    for (auto& v : anchor) v = nd(rng);
    for (auto& v : s_prev) v = nd(rng);
    for (auto& v : x) v = nd(rng);
    for (auto& v : m_prev) v = nd(rng);

    for (int p = 1; p <= 3; ++p) {
        const int passes = 3;
        std::vector<float> got(rows * total), want(rows * total);
        adapter.workspace_entry_f32(anchor.data(), s_prev.data(), rows, p, passes, got.data());
        ref_workspace_entry(s, anchor, s_prev, rows, p, passes, want);
        const double e = rel_l2(got, want);
        require(e < 1e-5, "workspace_entry mismatch p=" + std::to_string(p) + " rel=" + std::to_string(e) +
                               " first got=" + std::to_string(got[0]) + " want=" + std::to_string(want[0]));

        for (int slot = 0; slot < 2; ++slot) {
            std::vector<float> g2(rows * total), w2(rows * total);
            adapter.cross_pass_mixer_f32(slot, x.data(), m_prev.data(), rows, p, passes, g2.data());
            ref_mixer(s, slot, x, m_prev, rows, p, passes, w2);
            const double e2 = rel_l2(g2, w2);
            require(e2 < 1e-5, "mixer mismatch slot=" + std::to_string(slot) + " p=" + std::to_string(p) +
                                   " rel=" + std::to_string(e2));
        }
    }

    // LoopCD omega=0 is identity; omega>0 matches reference extrapolation+rms match.
    std::vector<float> cd(rows * total);
    adapter.loop_cd_hidden_f32(anchor.data(), s_prev.data(), rows, 0.0, cd.data());
    for (int i = 0; i < rows * total; ++i) require(cd[i] == anchor[i], "loopcd omega=0 identity");
    adapter.loop_cd_hidden_f32(anchor.data(), s_prev.data(), rows, 0.15, cd.data());
    {
        std::vector<float> ext(rows * total);
        for (int i = 0; i < rows * total; ++i)
            ext[i] = anchor[i] + 0.15f * (anchor[i] - s_prev[i]);
        std::vector<float> matched(rows * total);
        ref_rms_match(ext, anchor, matched, rows, s.cfg.hc_count, s.cfg.hidden_size, 1e-6f);
        const double e = rel_l2(cd, matched);
        require(e < 1e-5, "loopcd omega=0.15 mismatch rel=" + std::to_string(e));
    }
    std::cout << "math OK\n";
}

void test_schedule() {
    auto s = make_synthetic();
    auto cfg = s.cfg;
    // d=1: no adapter calls at all.
    auto s1 = LoopedQwen4Schedule::plan(cfg, 1);
    require(s1.passes == 1 && !s1.clamped && s1.entry_passes.empty() && s1.mixer_calls_per_pass.empty(),
            "T=1 must be the plain single-pass schedule");
    require(!s1.apply_loop_cd, "no loopcd at T=1");
    // T=3 default.
    auto s3 = LoopedQwen4Schedule::plan(cfg, 3);
    require(s3.passes == 3 && s3.entry_passes.size() == 2, "T=3 entry passes");
    require(s3.mixer_calls_per_pass.size() == 2, "T=3 mixer call groups");
    for (const auto& calls : s3.mixer_calls_per_pass) {
        require(calls.size() == 2, "two mixer layers");
        require(calls[0].core_offset == 1 && calls[1].core_offset == 3, "mixer offsets");
    }
    require(s3.mixer_calls_per_pass[0][0].p_idx == 0 && s3.mixer_calls_per_pass[0][0].rem_idx == 1,
            "pass 1 slots (0,1)");
    require(s3.mixer_calls_per_pass[1][0].p_idx == 1 && s3.mixer_calls_per_pass[1][0].rem_idx == 0,
            "pass 2 slots (1,0)");
    // T beyond trained range clamps to max_trained_passes and flags it.
    auto s9 = LoopedQwen4Schedule::plan(cfg, 9);
    require(s9.passes == 3 && s9.clamped, "T=9 clamps to 3");
    // pass_slots clamping to max_trained_slot = 1 for p >= 3
    auto [pi, ri] = cfg.pass_slots(4, 5);
    require(pi == 1 && ri == 0, "slot clamp to trained range");  // pi=3->1, ri=0
    std::cout << "schedule OK\n";
}

void test_registry() {
    LoopedPassStateRegistry::Config cfg;
    cfg.bytes_per_pass_state = 4096;
    cfg.max_passes = 5;
    cfg.max_sequences = 8;
    LoopedPassStateRegistry reg(cfg);
    require(reg.create_sequence(0, 3), "create seq 0");
    require(reg.sequence_count() == 1, "one sequence");
    require(reg.accounted_bytes(0) == 3 * 4096, "accounting");
    std::vector<huam::BlockHandle> handles;
    for (int p = 0; p < 3; ++p) handles.push_back(reg.pass_handle(0, p));
    // distinct handles, distinct generations/slots -> no aliasing between passes
    for (int p = 0; p < 3; ++p) {
        require(handles[p].valid(), "handle valid");
        for (int q = p + 1; q < 3; ++q)
            require(!(handles[p] == handles[q]), "pass handles must be distinct");
        auto snap = reg.manager().inspect(handles[p]);
        require(snap && snap->domain.aux_tag == static_cast<std::uint64_t>(p), "pass index in domain");
        require(snap->domain.namespace_id == LoopedPassStateRegistry::kLoopedNamespace, "namespace");
    }
    // a handle from another pass fails domain check
    huam::CompatibilityDomain wrong;
    wrong.namespace_id = LoopedPassStateRegistry::kLoopedNamespace;
    wrong.format_tag = LoopedPassStateRegistry::kPassStateFormatTag;
    wrong.aux_tag = 99;
    require(reg.manager().is_compatible(handles[0], wrong) != huam::Status::Ok, "domain mismatch rejected");
    require(!reg.create_sequence(0, 2), "duplicate sequence rejected");
    require(reg.release_sequence(0), "release");
    require(reg.accounted_bytes(0) == 0, "accounting after release");
    auto snap = reg.manager().inspect(handles[0]);
    require(!snap || snap->state == huam::BlockState::Free || snap->handle.generation != handles[0].generation,
            "stale handle after release");
    require(reg.create_sequence(1, 2), "new sequence after release");
    std::cout << "registry OK\n";
}

void test_file_loading() {
    // Write a minimal safetensors file with one f32 tensor and one zero lora_b.
    std::map<std::string, std::pair<std::string, std::pair<std::vector<std::uint64_t>, std::vector<std::byte>>>> tensors;
    {
        std::vector<float> v = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<std::byte> blob(v.size() * 4);
        std::memcpy(blob.data(), v.data(), blob.size());
        tensors["workspace_entry.g_state_base"] = {"F32", {{4}, blob}};
    }
    {
        std::vector<float> v(8, 0.0f);
        std::vector<std::byte> blob(v.size() * 4);
        std::memcpy(blob.data(), v.data(), blob.size());
        tensors["coda.0.mlp.gate.lora_b"] = {"F32", {{8}, blob}};
    }
    const std::string path = "/tmp/looped_qwen4_adapter_test.safetensors";
    write_safetensors(path, tensors);
    homeengine::safetensors::File f(path);
    require(f.contains("workspace_entry.g_state_base"), "file contains tensor");
    auto blob = f.load_cpu("workspace_entry.g_state_base");
    require(blob.size() == 16, "payload size");
    float v0;
    std::memcpy(&v0, blob.data(), 4);
    require(v0 == 1.0f, "payload value");
    std::cout << "file loading OK\n";
}

}  // namespace

int main() {
    try {
        test_math();
        test_schedule();
        test_registry();
        test_file_loading();
    } catch (const std::exception& e) {
        std::cerr << "LOOPED_QWEN4_ADAPTER_TEST_STATUS: FAIL (" << e.what() << ")\n";
        return 1;
    }
    std::cout << "LOOPED_QWEN4_ADAPTER_TEST_STATUS: PASS\n";
    return 0;
}

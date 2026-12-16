// Tests for the native LoRA contribution inside the Qwen4-35B-A3B forward.
//
// What the policy adapter needs guaranteed, and what this file therefore pins:
//
//   * the PEFT adapter maps through the qualified strict loader and its four
//     self-attn factors become one plan, with nothing silently dropped;
//   * the tensor-parallel slice each rank uploads is the slice the checkpoint's
//     weight slicing would imply, so a delta lands on the columns (q/k/v) or the
//     input dim (o) its own rank actually produced;
//   * the delta is a function of its own row alone, bit for bit, at every batch
//     width -- mono and multi-sequence must not disagree;
//   * the delta agrees with an independent FP64 oracle, and with the qualified
//     cuBLAS primitive from the adapter contract.

#include "homeengine/lora_adapter.hpp"
#include "homeengine/lora_apply.hpp"
#include "homeengine/lora_forward.hpp"
#include "homeengine/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using homeengine::lora::AttentionGeometry;
using homeengine::lora::AttentionPlan;
using homeengine::lora::AttentionProjection;
using homeengine::lora::DeviceAttentionLora;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("FAIL: " + message);
    std::cout << "ok: " << message << "\n";
}

std::string expect_throw(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    throw std::runtime_error("FAIL: expected a rejection");
}

std::uint16_t bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

float unbf16(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Deterministic, bounded, and never all-zero, so a transposed or mis-sliced read cannot
// hide behind symmetry.
float sample(int row, int col, float scale) {
    return scale * std::sin(0.13f * static_cast<float>(row) + 0.31f * static_cast<float>(col) + 0.7f);
}

// ---------- fixture: a PEFT directory shaped exactly like policy_s0001 ----------

struct Fixture {
    std::filesystem::path dir;
    int rank = 2;
    float alpha = 2.0f;
    std::vector<int> layers;
    AttentionGeometry geometry;
};

void write_safetensors(const std::filesystem::path& path,
                       const std::vector<std::pair<std::string, std::pair<std::vector<std::uint64_t>,
                                                                     std::vector<float>>>>& tensors) {
    std::string header = "{";
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        if (i > 0) header += ",";
        const auto& shape = tensors[i].second.first;
        header += "\"" + tensors[i].first + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t j = 0; j < shape.size(); ++j) {
            if (j > 0) header += ",";
            header += std::to_string(shape[j]);
        }
        const std::uint64_t bytes = tensors[i].second.second.size() * 4;
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + bytes) + "]}";
        offset += bytes;
    }
    header += "}";
    std::ofstream out(path, std::ios::binary);
    const auto length = static_cast<std::uint64_t>(header.size());
    out.write(reinterpret_cast<const char*>(&length), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& tensor : tensors)
        out.write(reinterpret_cast<const char*>(tensor.second.second.data()),
                  static_cast<std::streamsize>(tensor.second.second.size() * 4));
}

Fixture make_fixture(const std::filesystem::path& root, const AttentionGeometry& geometry,
                     const std::vector<int>& layers, int rank = 2, float alpha = 2.0f) {
    Fixture fixture;
    fixture.dir = root;
    fixture.rank = rank;
    fixture.alpha = alpha;
    fixture.layers = layers;
    fixture.geometry = geometry;
    std::filesystem::create_directories(root);

    {
        std::ofstream config(root / "adapter_config.json");
        config << "{\"peft_type\":\"LORA\",\"r\":" << rank << ",\"lora_alpha\":" << alpha
               << ",\"lora_dropout\":0.0,\"bias\":\"none\",\"fan_in_fan_out\":false,"
               << "\"target_modules\":[\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\"]}";
    }

    const int q_width = geometry.q_proj_width();
    const int kv_width = geometry.kv_proj_width();
    const int o_width = geometry.o_proj_width();
    const int hidden = geometry.hidden_size;
    std::vector<std::pair<std::string, std::pair<std::vector<std::uint64_t>, std::vector<float>>>>
        tensors;
    for (int layer : layers) {
        const std::string prefix = "base_model.model.model.language_model.layers." +
                                   std::to_string(layer) + ".self_attn.";
        struct Spec {
            const char* name;
            int n;
            int k;
        };
        const Spec specs[4] = {{"q_proj", q_width, hidden},
                               {"k_proj", kv_width, hidden},
                               {"v_proj", kv_width, hidden},
                               {"o_proj", o_width, o_width}};
        for (const Spec& spec : specs) {
            // A is [rank, k], B is [n, rank]; both in F32 like a real Tinker export.
            std::vector<float> a(static_cast<std::size_t>(rank) * spec.k);
            for (int r = 0; r < rank; ++r)
                for (int c = 0; c < spec.k; ++c)
                    a[static_cast<std::size_t>(r) * spec.k + c] =
                        sample(r, c, 0.05f) / std::sqrt(static_cast<float>(spec.k));
            std::vector<float> b(static_cast<std::size_t>(spec.n) * rank);
            for (int r = 0; r < spec.n; ++r)
                for (int c = 0; c < rank; ++c)
                    b[static_cast<std::size_t>(r) * rank + c] =
                        sample(r + 7, c, 0.35f) * (r % 2 == 0 ? 1.0f : -1.0f);
            tensors.push_back({prefix + spec.name + ".lora_A.weight",
                               {{static_cast<std::uint64_t>(rank),
                                 static_cast<std::uint64_t>(spec.k)},
                                std::move(a)}});
            tensors.push_back({prefix + spec.name + ".lora_B.weight",
                               {{static_cast<std::uint64_t>(spec.n),
                                 static_cast<std::uint64_t>(rank)},
                                std::move(b)}});
        }
    }
    write_safetensors(root / "adapter_model.safetensors", tensors);
    return fixture;
}

AttentionGeometry small_geometry(int tp_size = 1) {
    AttentionGeometry geometry;
    geometry.hidden_size = 64;
    geometry.num_attention_heads = 2;
    geometry.num_key_value_heads = 2;
    geometry.head_dim = 32;
    geometry.tp_size = tp_size;
    geometry.full_attention_layers = {3, 7};
    return geometry;
}

// ---------- FP64 oracle ----------

// y_ref = y0 + scale * (x @ A^T) @ B^T, with A [rank, k] and B_t [rank, n].
std::vector<double> oracle(const std::vector<float>& x,
                           const std::vector<float>& a,
                           const std::vector<float>& b_t,
                           const std::vector<double>& y0,
                           int m,
                           int n,
                           int k,
                           int rank,
                           double scale) {
    std::vector<double> h(static_cast<std::size_t>(m) * rank, 0.0);
    for (int row = 0; row < m; ++row)
        for (int j = 0; j < rank; ++j) {
            double acc = 0.0;
            for (int t = 0; t < k; ++t)
                acc += static_cast<double>(x[static_cast<std::size_t>(row) * k + t]) *
                       static_cast<double>(a[static_cast<std::size_t>(j) * k + t]);
            h[static_cast<std::size_t>(row) * rank + j] = acc;
        }
    std::vector<double> out = y0;
    for (int row = 0; row < m; ++row)
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int j = 0; j < rank; ++j)
                acc += h[static_cast<std::size_t>(row) * rank + j] *
                       static_cast<double>(b_t[static_cast<std::size_t>(j) * n + i]);
            out[static_cast<std::size_t>(row) * n + i] += scale * acc;
        }
    return out;
}

struct DeviceRun {
    std::vector<float> y;  // BF16 values widened
    std::vector<std::uint16_t> raw;
};

class TestContext {
public:
    TestContext() : gemm_(0, 8ull * 1024 * 1024), stream_(0) {}
    ~TestContext() {
        for (void* pointer : owned_) cudaFree(pointer);
    }
    void adopt(void* device) { owned_.push_back(device); }
    void* upload(const void* host, std::size_t bytes) {
        void* device = nullptr;
        cudaMalloc(&device, bytes);
        cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice);
        owned_.push_back(device);
        return device;
    }
    homeengine::cuda::CublasBf16Gemm& gemm() { return gemm_; }
    cudaStream_t stream() const { return stream_.get(); }

private:
    homeengine::cuda::CublasBf16Gemm gemm_;
    homeengine::cuda::CudaStream stream_;
    std::vector<void*> owned_;
};

// The test stream is non-blocking, so a readback on the legacy stream is not ordered
// after the launch: every copy below waits for the stream that ran the kernel.
void read_back(TestContext& ctx, const void* device, void* host, std::size_t bytes,
               bool device_to_host) {
    if (cudaStreamSynchronize(ctx.stream()) != cudaSuccess)
        throw std::runtime_error(std::string("stream sync: ") + cudaGetErrorString(cudaGetLastError()));
    cudaMemcpy(host, device, bytes,
               device_to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice);
}

// Runs the serving kernel on the first `m` rows of the given inputs.
std::vector<std::uint16_t> run_kernel(TestContext& ctx,
                                      const std::vector<float>& x,
                                      const std::vector<float>& a,
                                      const std::vector<float>& b_t,
                                      const std::vector<float>& y0,
                                      int m,
                                      int n,
                                      int k,
                                      int rank,
                                      float scale) {
    std::vector<std::uint16_t> x_bf(static_cast<std::size_t>(m) * k);
    for (std::size_t i = 0; i < x_bf.size(); ++i) x_bf[i] = bf16(x[i]);
    std::vector<std::uint16_t> a_bf(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a_bf.size(); ++i) a_bf[i] = bf16(a[i]);
    std::vector<std::uint16_t> bt_bf(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < bt_bf.size(); ++i) bt_bf[i] = bf16(b_t[i]);
    std::vector<std::uint16_t> y_bf(static_cast<std::size_t>(m) * n);
    for (std::size_t i = 0; i < y_bf.size(); ++i) y_bf[i] = bf16(y0[i]);

    void* x_dev = ctx.upload(x_bf.data(), x_bf.size() * 2);
    void* a_dev = ctx.upload(a_bf.data(), a_bf.size() * 2);
    void* b_dev = ctx.upload(bt_bf.data(), bt_bf.size() * 2);
    void* y_dev = ctx.upload(y_bf.data(), y_bf.size() * 2);

    homeengine::lora::launch_lora_delta(x_dev, a_dev, b_dev, y_dev, m, n, k, rank, scale, false,
                                        nullptr, ctx.stream());
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("launch_lora_delta: ") + cudaGetErrorString(error));

    std::vector<std::uint16_t> out(y_bf.size());
    read_back(ctx, y_dev, out.data(), out.size() * 2, true);
    return out;
}

// Runs the qualified cuBLAS primitive on the same inputs; it wants B as [n, rank].
std::vector<std::uint16_t> run_cublas(TestContext& ctx,
                                      const std::vector<float>& x,
                                      const std::vector<float>& a,
                                      const std::vector<float>& b_t,
                                      const std::vector<float>& y0,
                                      int m,
                                      int n,
                                      int k,
                                      int rank,
                                      float scale) {
    std::vector<std::uint16_t> x_bf(static_cast<std::size_t>(m) * k);
    for (std::size_t i = 0; i < x_bf.size(); ++i) x_bf[i] = bf16(x[i]);
    std::vector<std::uint16_t> a_bf(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a_bf.size(); ++i) a_bf[i] = bf16(a[i]);
    // Transpose back to [n, rank] for the primitive's contract.
    std::vector<std::uint16_t> b_nr(static_cast<std::size_t>(n) * rank);
    for (int j = 0; j < rank; ++j)
        for (int i = 0; i < n; ++i)
            b_nr[static_cast<std::size_t>(i) * rank + j] = bf16(b_t[static_cast<std::size_t>(j) * n + i]);
    std::vector<std::uint16_t> y_bf(static_cast<std::size_t>(m) * n);
    for (std::size_t i = 0; i < y_bf.size(); ++i) y_bf[i] = bf16(y0[i]);

    void* x_dev = ctx.upload(x_bf.data(), x_bf.size() * 2);
    void* a_dev = ctx.upload(a_bf.data(), a_bf.size() * 2);
    void* b_dev = ctx.upload(b_nr.data(), b_nr.size() * 2);
    void* y_dev = ctx.upload(y_bf.data(), y_bf.size() * 2);
    const int block_rows = 8;
    const std::vector<std::uint16_t> h_host(static_cast<std::size_t>(block_rows) * rank);
    const std::vector<std::uint16_t> delta_host(static_cast<std::size_t>(block_rows) * n);
    void* h_dev = ctx.upload(h_host.data(), h_host.size() * 2);
    void* delta_dev = ctx.upload(delta_host.data(), delta_host.size() * 2);

    homeengine::cuda::LoraApplyScratch scratch;
    scratch.h_bf16 = h_dev;
    scratch.delta_bf16 = delta_dev;
    scratch.block_rows = block_rows;
    homeengine::cuda::lora_apply(x_dev, a_dev, b_dev, y_dev, m, n, k, rank, scale, false,
                                 ctx.gemm(), scratch, ctx.stream());
    std::vector<std::uint16_t> out(y_bf.size());
    read_back(ctx, y_dev, out.data(), out.size() * 2, true);
    return out;
}

struct Error {
    double max_abs = 0.0;
    double max_rel = 0.0;
};

Error compare(const std::vector<std::uint16_t>& got, const std::vector<double>& want) {
    Error error;
    double want_max = 0.0;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double value = static_cast<double>(unbf16(got[i]));
        const double diff = std::abs(value - want[i]);
        if (diff > error.max_abs) { error.max_abs = diff; worst = i; }
        const double scale = std::max(std::abs(want[i]), 1e-3);
        error.max_rel = std::max(error.max_rel, diff / scale);
        want_max = std::max(want_max, std::abs(want[i]));
    }
    std::printf("     worst[%zu]: got=%.9g want=%.9g |want|max=%.6g\n", worst,
                static_cast<double>(unbf16(got[worst])), want[worst], want_max);
    return error;
}

// ---------- tests ----------

void test_plan_from_qualified_loader(const std::filesystem::path& root) {
    const AttentionGeometry geometry = small_geometry(2);
    const Fixture fixture = make_fixture(root / "fixture_plan", geometry, {3, 7}, 2, 2.0f);

    homeengine::lora::TargetSpec targets;
    targets.gdn = false;
    targets.shared_expert = false;
    targets.router = false;
    const auto adapter = homeengine::lora::load_adapter(fixture.dir, targets);
    require(adapter.config.rank == 2, "real PEFT directory loads at its declared rank");
    require(adapter.projections.size() == 8, "eight factors map (2 layers x 4 projections)");

    const AttentionPlan plan = AttentionPlan::build(adapter, geometry);
    require(plan.rank() == 2 && plan.scale() == 1.0f, "alpha/r scaling is applied once");
    require(plan.layers().size() == 2, "plan keeps one entry per served layer");
    require(plan.find(3) != nullptr && plan.find(7) != nullptr, "plan keys on absolute layer id");
    require(plan.find(4) == nullptr, "a layer the adapter does not touch carries no factor");

    // q is column-parallel on n and keeps every column of A; o is row-parallel on k and keeps
    // every row of B. The two slices must therefore differ in exactly one axis.
    const auto* layer = plan.find(3);
    const auto& q = layer->projections[static_cast<int>(AttentionProjection::Q)];
    const auto& o = layer->projections[static_cast<int>(AttentionProjection::O)];
    require(q.present && o.present, "q and o factors are both present");
    require(q.k == geometry.hidden_size && q.n == geometry.q_proj_width(),
            "q factor keeps the checkpoint's full width");
    require(o.k == geometry.o_proj_width() && o.n == geometry.hidden_size,
            "o factor keeps the checkpoint's full width");
}

void test_plan_rejects_unserved_factor(const std::filesystem::path& root) {
    AttentionGeometry geometry = small_geometry(2);
    const Fixture fixture = make_fixture(root / "fixture_reject", geometry, {3}, 2, 2.0f);
    homeengine::lora::TargetSpec targets;
    targets.gdn = false;
    targets.shared_expert = false;
    targets.router = false;
    const auto adapter = homeengine::lora::load_adapter(fixture.dir, targets);

    // A full-attention layer the checkpoint geometry does not list has no projection to
    // receive the delta; accepting the factor would serve a policy the adapter does not
    // describe.
    AttentionGeometry narrowed = geometry;
    narrowed.full_attention_layers = {7};
    const std::string message =
        expect_throw([&] { (void)AttentionPlan::build(adapter, narrowed); });
    require(message.find("not a full-attention layer") != std::string::npos,
            "plan rejects a layer that never runs sparse GQA");

    AttentionGeometry mismatched = geometry;
    mismatched.head_dim = 16;
    const std::string shape =
        expect_throw([&] { (void)AttentionPlan::build(adapter, mismatched); });
    require(shape.find("checkpoint geometry implies") != std::string::npos,
            "plan rejects a factor whose width disagrees with the checkpoint");
}

void test_kernel_matches_fp64_oracle(TestContext& ctx) {
    const int m = 5, k = 64, n = 128, rank = 2;
    std::vector<float> x(static_cast<std::size_t>(m) * k);
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < k; ++c) x[static_cast<std::size_t>(r) * k + c] = sample(r, c, 0.75f);
    std::vector<float> a(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = sample(static_cast<int>(i), 3, 0.09f);
    std::vector<float> b_t(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < b_t.size(); ++i) b_t[i] = sample(static_cast<int>(i), 11, 0.55f);
    std::vector<float> y0(static_cast<std::size_t>(m) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 5, 2.0f);

    // Quantise the operands first, so the oracle sees the bytes the kernel sees.
    std::vector<float> xq(x.size()), aq(a.size()), btq(b_t.size()), yq(y0.size());
    for (std::size_t i = 0; i < x.size(); ++i) xq[i] = unbf16(bf16(x[i]));
    for (std::size_t i = 0; i < a.size(); ++i) aq[i] = unbf16(bf16(a[i]));
    for (std::size_t i = 0; i < b_t.size(); ++i) btq[i] = unbf16(bf16(b_t[i]));
    for (std::size_t i = 0; i < y0.size(); ++i) yq[i] = unbf16(bf16(y0[i]));
    std::vector<double> y64(yq.begin(), yq.end());

    const auto got = run_kernel(ctx, x, a, b_t, y0, m, n, k, rank, 1.0f);
    const auto want = oracle(xq, aq, btq, y64, m, n, k, rank, 1.0);
    const Error error = compare(got, want);
    std::printf("     oracle: max_abs=%.6g max_rel=%.6g\n", error.max_abs, error.max_rel);
    // One BF16 rounding of the final sum is all the kernel adds on top of the FP64 product.
    require(error.max_abs < 2e-2 && error.max_rel < 2e-2, "delta matches the FP64 oracle");
}

void test_width_invariance(TestContext& ctx) {
    const int k = 64, n = 256, rank = 3;
    const int max_rows = 8;
    std::vector<float> x(static_cast<std::size_t>(max_rows) * k);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = sample(static_cast<int>(i / k), static_cast<int>(i % k), 0.7f);
    std::vector<float> a(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = sample(static_cast<int>(i), 2, 0.08f);
    std::vector<float> b_t(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < b_t.size(); ++i) b_t[i] = sample(static_cast<int>(i), 4, 0.4f);
    std::vector<float> y0(static_cast<std::size_t>(max_rows) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 9, 1.5f);

    const auto mono = run_kernel(ctx, x, a, b_t, y0, 1, n, k, rank, 1.0f);
    require(mono.size() == static_cast<std::size_t>(n), "one-row launch covers one row");
    for (int m = 2; m <= max_rows; ++m) {
        const auto wide = run_kernel(ctx, x, a, b_t, y0, m, n, k, rank, 1.0f);
        const bool identical = std::equal(mono.begin(), mono.end(), wide.begin());
        require(identical, "row 0 is bit-identical at batch width " + std::to_string(m));
    }
}

void test_ragged_rows_are_independent(TestContext& ctx) {
    // A multi-sequence batch carries rows of different lengths; a row's delta must not
    // depend on which other rows share the step, nor on where it sits in the batch.
    const int k = 64, n = 128, rank = 2;
    const int rows = 6;
    std::vector<float> x(static_cast<std::size_t>(rows) * k);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = sample(static_cast<int>(i / k), static_cast<int>(i % k), 0.6f);
    std::vector<float> a(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = sample(static_cast<int>(i), 6, 0.07f);
    std::vector<float> b_t(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < b_t.size(); ++i) b_t[i] = sample(static_cast<int>(i), 8, 0.3f);
    std::vector<float> y0(static_cast<std::size_t>(rows) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 13, 1.2f);

    const auto full = run_kernel(ctx, x, a, b_t, y0, rows, n, k, rank, 1.0f);
    // Re-run row 3 alone by presenting it as a one-row batch.
    std::vector<float> x_single(x.begin() + 3 * k, x.begin() + 4 * k);
    std::vector<float> y_single(y0.begin() + 3 * n, y0.begin() + 4 * n);
    const auto alone = run_kernel(ctx, x_single, a, b_t, y_single, 1, n, k, rank, 1.0f);
    const bool identical = std::equal(alone.begin(), alone.end(), full.begin() + 3 * n);
    require(identical, "row 3 in a six-row step equals row 3 run alone");
}

void test_f32_epilogue(TestContext& ctx) {
    const int m = 3, k = 64, n = 96, rank = 2;
    std::vector<float> x(static_cast<std::size_t>(m) * k);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = sample(static_cast<int>(i / k), static_cast<int>(i % k), 0.5f);
    std::vector<float> a(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = sample(static_cast<int>(i), 1, 0.06f);
    std::vector<float> b_t(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < b_t.size(); ++i) b_t[i] = sample(static_cast<int>(i), 7, 0.25f);
    std::vector<float> y0(static_cast<std::size_t>(m) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 3, 0.9f);

    std::vector<std::uint16_t> x_bf(x.size()), a_bf(a.size()), bt_bf(b_t.size());
    for (std::size_t i = 0; i < x.size(); ++i) x_bf[i] = bf16(x[i]);
    for (std::size_t i = 0; i < a.size(); ++i) a_bf[i] = bf16(a[i]);
    for (std::size_t i = 0; i < b_t.size(); ++i) bt_bf[i] = bf16(b_t[i]);
    std::vector<float> y_f32 = y0;

    void* x_dev = ctx.upload(x_bf.data(), x_bf.size() * 2);
    void* a_dev = ctx.upload(a_bf.data(), a_bf.size() * 2);
    void* b_dev = ctx.upload(bt_bf.data(), bt_bf.size() * 2);
    void* y_dev = ctx.upload(y_f32.data(), y_f32.size() * 4);
    homeengine::lora::launch_lora_delta(x_dev, a_dev, b_dev, y_dev, m, n, k, rank, 1.0f, true,
                                        nullptr, ctx.stream());
    std::vector<float> got(y_f32.size());
    read_back(ctx, y_dev, got.data(), got.size() * 4, true);
    require(cudaGetLastError() == cudaSuccess, "FP32 epilogue launches");

    // The FP32 epilogue keeps the delta at full precision, so it must be no further from a
    // widened BF16 run than the BF16 rounding itself.
    const auto bf_out = run_kernel(ctx, x, a, b_t, y0, m, n, k, rank, 1.0f);
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i)
        worst = std::max(worst, std::abs(got[i] - static_cast<double>(unbf16(bf_out[i]))));
    std::printf("     f32 vs bf16 epilogue: max_abs=%.6g\n", worst);
    require(worst < 5e-2, "FP32 epilogue agrees with the BF16 one");
}

// The qualified cuBLAS primitive is the adapter contract this kernel implements. Both must
// land on the same answer; only the serving kernel promises the same answer at every width.
void test_qualified_primitive_cross_check(TestContext& ctx) {
    const int k = 64, n = 512, rank = 4, rows = 4;
    std::vector<float> x(static_cast<std::size_t>(rows) * k);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = sample(static_cast<int>(i / k), static_cast<int>(i % k), 0.8f);
    std::vector<float> a(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = sample(static_cast<int>(i), 12, 0.1f);
    std::vector<float> b_t(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < b_t.size(); ++i) b_t[i] = sample(static_cast<int>(i), 15, 0.5f);
    std::vector<float> y0(static_cast<std::size_t>(rows) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 2, 1.0f);

    const auto ours = run_kernel(ctx, x, a, b_t, y0, rows, n, k, rank, 1.0f);
    const auto theirs = run_cublas(ctx, x, a, b_t, y0, rows, n, k, rank, 1.0f);
    double worst = 0.0;
    for (std::size_t i = 0; i < ours.size(); ++i)
        worst = std::max(worst, std::abs(static_cast<double>(unbf16(ours[i])) -
                                         static_cast<double>(unbf16(theirs[i]))));
    std::printf("     serving kernel vs qualified primitive: max_abs=%.6g\n", worst);
    require(worst < 5e-2, "serving kernel agrees with the qualified cuBLAS primitive");

    // And the property the serving path claims: the primitive is not required to hold it.
    const auto theirs_mono = run_cublas(ctx, x, a, b_t, y0, 1, n, k, rank, 1.0f);
    const bool primitive_invariant =
        std::equal(theirs_mono.begin(), theirs_mono.end(), theirs.begin());
    std::printf("     qualified primitive width-invariant on row 0: %s\n",
                primitive_invariant ? "yes" : "no");
    const auto ours_mono = run_kernel(ctx, x, a, b_t, y0, 1, n, k, rank, 1.0f);
    require(std::equal(ours_mono.begin(), ours_mono.end(), ours.begin()),
            "serving kernel is width-invariant on row 0");
}

// The tensor-parallel split has to reproduce the full-width delta. q/k/v keep A whole and
// split B on n, so each rank owns disjoint output columns and the pieces concatenate
// exactly. o splits A on k and needs the ranks' partial deltas summed, which rounds once
// per rank -- the same arithmetic the TP2 backbone already does for that projection.
void test_tensor_parallel_split(TestContext& ctx) {
    const int k = 64, n = 256, rank = 2, tp = 2, m = 2;
    std::vector<float> x(static_cast<std::size_t>(m) * k);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = sample(static_cast<int>(i / k), static_cast<int>(i % k), 0.65f);
    std::vector<float> a(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = sample(static_cast<int>(i), 21, 0.09f);
    std::vector<float> b_t(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < b_t.size(); ++i) b_t[i] = sample(static_cast<int>(i), 23, 0.45f);
    std::vector<float> y0(static_cast<std::size_t>(m) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 17, 1.1f);

    // Column-parallel (q/k/v): B row split on n.
    const auto full = run_kernel(ctx, x, a, b_t, y0, m, n, k, rank, 1.0f);
    std::vector<std::uint16_t> joined(full.size());
    for (int t = 0; t < tp; ++t) {
        const int local = n / tp;
        std::vector<float> b_slice(static_cast<std::size_t>(rank) * local);
        for (int j = 0; j < rank; ++j)
            for (int i = 0; i < local; ++i)
                b_slice[static_cast<std::size_t>(j) * local + i] =
                    b_t[static_cast<std::size_t>(j) * n + t * local + i];
        std::vector<float> y_slice(static_cast<std::size_t>(m) * local);
        for (int row = 0; row < m; ++row)
            for (int i = 0; i < local; ++i)
                y_slice[static_cast<std::size_t>(row) * local + i] =
                    y0[static_cast<std::size_t>(row) * n + t * local + i];
        const auto part = run_kernel(ctx, x, a, b_slice, y_slice, m, local, k, rank, 1.0f);
        for (int row = 0; row < m; ++row)
            for (int i = 0; i < local; ++i)
                joined[static_cast<std::size_t>(row) * n + t * local + i] =
                    part[static_cast<std::size_t>(row) * local + i];
    }
    require(std::equal(joined.begin(), joined.end(), full.begin()),
            "column-parallel rank slices concatenate to the full-width delta");

    // Row-parallel (o): A column split on k, partial deltas summed.
    const int local_k = k / tp;
    const auto base = run_kernel(ctx, x, a, b_t, y0, m, n, k, rank, 0.0f);
    std::vector<double> summed(base.size());
    for (int t = 0; t < tp; ++t) {
        std::vector<float> a_slice(static_cast<std::size_t>(rank) * local_k);
        for (int j = 0; j < rank; ++j)
            for (int i = 0; i < local_k; ++i)
                a_slice[static_cast<std::size_t>(j) * local_k + i] =
                    a[static_cast<std::size_t>(j) * k + t * local_k + i];
        std::vector<float> x_slice(static_cast<std::size_t>(m) * local_k);
        for (int row = 0; row < m; ++row)
            for (int i = 0; i < local_k; ++i)
                x_slice[static_cast<std::size_t>(row) * local_k + i] =
                    x[static_cast<std::size_t>(row) * k + t * local_k + i];
        // Each rank adds only its own partial delta onto the untouched projection output,
        // which is the accumulation order the TP2 o_proj path already takes.
        const auto part = run_kernel(ctx, x_slice, a_slice, b_t, y0, m, n, local_k, rank, 1.0f);
        for (std::size_t i = 0; i < summed.size(); ++i)
            summed[i] += static_cast<double>(unbf16(part[i])) -
                         static_cast<double>(unbf16(base[i]));
    }
    for (std::size_t i = 0; i < summed.size(); ++i)
        summed[i] += static_cast<double>(unbf16(base[i]));
    double worst = 0.0;
    for (std::size_t i = 0; i < full.size(); ++i)
        worst = std::max(worst, std::abs(summed[i] - static_cast<double>(unbf16(full[i]))));
    std::printf("     row-parallel rank sum vs full delta: max_abs=%.6g\n", worst);
    require(worst < 6e-2, "row-parallel rank partials sum to the full-width delta");
}

// The shapes the shipping adapter actually produces: q_proj at rank 32 over a 2048-wide
// hidden state, tensor-parallel sliced to 4096 output columns. The oracle is O(m * rank *
// (n + k)), so the real width costs nothing here, and this is where the width-invariance
// claim has to hold or not.
void test_real_geometry(TestContext& ctx) {
    const int k = 2048, n = 4096, rank = 32, max_rows = 4;
    std::vector<float> x(static_cast<std::size_t>(max_rows) * k);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = sample(static_cast<int>(i / k), static_cast<int>(i % k), 0.7f);
    std::vector<float> a(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] = sample(static_cast<int>(i % 97), static_cast<int>(i / 97), 0.02f);
    std::vector<float> b_t(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < b_t.size(); ++i)
        b_t[i] = sample(static_cast<int>(i % 131), static_cast<int>(i / 131), 0.35f);
    std::vector<float> y0(static_cast<std::size_t>(max_rows) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 19, 1.4f);

    std::vector<float> xq(x.size()), aq(a.size()), btq(b_t.size()), yq(y0.size());
    for (std::size_t i = 0; i < x.size(); ++i) xq[i] = unbf16(bf16(x[i]));
    for (std::size_t i = 0; i < a.size(); ++i) aq[i] = unbf16(bf16(a[i]));
    for (std::size_t i = 0; i < b_t.size(); ++i) btq[i] = unbf16(bf16(b_t[i]));
    for (std::size_t i = 0; i < y0.size(); ++i) yq[i] = unbf16(bf16(y0[i]));

    const auto got = run_kernel(ctx, x, a, b_t, y0, max_rows, n, k, rank, 1.0f);
    std::vector<double> y64(yq.begin(), yq.end());
    const auto want = oracle(xq, aq, btq, y64, max_rows, n, k, rank, 1.0);
    const Error error = compare(got, want);
    std::printf("     q_proj shape: oracle max_abs=%.6g max_rel=%.6g\n", error.max_abs,
                error.max_rel);
    require(error.max_abs < 2e-2, "q_proj-shaped delta matches the FP64 oracle");

    const auto mono = run_kernel(ctx, x, a, b_t, y0, 1, n, k, rank, 1.0f);
    for (int m = 2; m <= max_rows; ++m) {
        const auto wide = run_kernel(ctx, x, a, b_t, y0, m, n, k, rank, 1.0f);
        require(std::equal(mono.begin(), mono.end(), wide.begin()),
                "q_proj row 0 is bit-identical at batch width " + std::to_string(m));
    }

    // Same measurement for the qualified cuBLAS primitive, at the width the forward
    // actually launches. Whatever it reports here is what the adapter contract promises.
    const auto primitive_mono = run_cublas(ctx, x, a, b_t, y0, 1, n, k, rank, 1.0f);
    std::string report;
    for (int m = 2; m <= max_rows; ++m) {
        const auto wide = run_cublas(ctx, x, a, b_t, y0, m, n, k, rank, 1.0f);
        if (!std::equal(primitive_mono.begin(), primitive_mono.end(), wide.begin()))
            report += " width " + std::to_string(m) + " differs;";
    }
    std::printf("     qualified primitive at q_proj width: row 0 %s across widths 1..%d\n",
                report.empty() ? "identical" : "DIFFERS", max_rows);
    if (!report.empty()) std::printf("     differing:%s\n", report.c_str());
}

// The split reduction and the in-block reduction must agree byte for byte: the split is what
// the serving path uses, and it has to give a row the same bytes as the plain form.
void test_split_matches_unsplit(TestContext& ctx) {
    const int m = 3, k = 2048, n = 512, rank = 32;
    std::vector<float> x(static_cast<std::size_t>(m) * k);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = sample(static_cast<int>(i / k), static_cast<int>(i % k), 0.6f);
    std::vector<float> a(static_cast<std::size_t>(rank) * k);
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] = sample(static_cast<int>(i % 89), static_cast<int>(i / 89), 0.03f);
    std::vector<float> b_t(static_cast<std::size_t>(rank) * n);
    for (std::size_t i = 0; i < b_t.size(); ++i) b_t[i] = sample(static_cast<int>(i), 29, 0.4f);
    std::vector<float> y0(static_cast<std::size_t>(m) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 31, 1.0f);

    auto quantise = [](std::vector<std::uint16_t>& out, const std::vector<float>& in) {
        out.resize(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) out[i] = bf16(in[i]);
    };
    std::vector<std::uint16_t> xq, aq, btq, yq;
    quantise(xq, x);
    quantise(aq, a);
    quantise(btq, b_t);
    quantise(yq, y0);

    auto run = [&](bool split) {
        void* x_dev = ctx.upload(xq.data(), xq.size() * 2);
        void* a_dev = ctx.upload(aq.data(), aq.size() * 2);
        void* b_dev = ctx.upload(btq.data(), btq.size() * 2);
        void* y_dev = ctx.upload(yq.data(), yq.size() * 2);
        float* scratch = nullptr;
        if (split) {
            cudaMalloc(&scratch, 64ull * 16ull * rank * sizeof(float));
            ctx.adopt(scratch);
        }
        homeengine::lora::launch_lora_delta(x_dev, a_dev, b_dev, y_dev, m, n, k, rank, 1.0f, false,
                                            scratch, ctx.stream());
        std::vector<std::uint16_t> out(yq.size());
        read_back(ctx, y_dev, out.data(), out.size() * 2, true);
        return out;
    };

    const auto plain = run(false);
    const auto split = run(true);
    require(std::equal(plain.begin(), plain.end(), split.begin()),
            "split and in-block rank reductions give identical bytes");

    // And the split form keeps the row-invariance property.
    const auto one = run(true);
    std::vector<std::uint16_t> single_row(static_cast<std::size_t>(n));
    std::copy(one.begin(), one.begin() + n, single_row.begin());
    void* x_dev = ctx.upload(xq.data(), static_cast<std::size_t>(k) * 2);
    void* a_dev = ctx.upload(aq.data(), aq.size() * 2);
    void* b_dev = ctx.upload(btq.data(), btq.size() * 2);
    void* y_dev = ctx.upload(yq.data(), static_cast<std::size_t>(n) * 2);
    float* scratch = nullptr;
    cudaMalloc(&scratch, 64ull * 16ull * rank * sizeof(float));
    ctx.adopt(scratch);
    homeengine::lora::launch_lora_delta(x_dev, a_dev, b_dev, y_dev, 1, n, k, rank, 1.0f, false,
                                        scratch, ctx.stream());
    std::vector<std::uint16_t> mono(n);
    read_back(ctx, y_dev, mono.data(), mono.size() * 2, true);
    require(std::equal(mono.begin(), mono.end(), single_row.begin()),
            "split path keeps row 0 identical at width 1 and width 3");
}

// A swap rewrites one device descriptor and nothing else, so the three properties it relies on
// are worth pinning: the same descriptor must reproduce the by-value launch exactly, a rewrite
// must change the result and a rewrite back must restore it, an empty descriptor must leave the
// projection untouched, and the rank must travel with the descriptor rather than the launch.
void test_slot_descriptor(TestContext& ctx) {
    const int m = 3, k = 2048, n = 512, rank = 32, rank2 = 16;
    std::vector<float> x(static_cast<std::size_t>(m) * k);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = sample(static_cast<int>(i / k), static_cast<int>(i % k), 0.6f);
    auto factors = [](int r, int k_width, int n_width, int offset) {
        std::pair<std::vector<float>, std::vector<float>> out;
        out.first.resize(static_cast<std::size_t>(r) * k_width);
        for (std::size_t i = 0; i < out.first.size(); ++i)
            out.first[i] = sample(static_cast<int>(i % 89) + offset, static_cast<int>(i / 89), 0.03f);
        out.second.resize(static_cast<std::size_t>(r) * n_width);
        for (std::size_t i = 0; i < out.second.size(); ++i)
            out.second[i] = sample(static_cast<int>(i) + offset, 29, 0.4f);
        return out;
    };
    const auto first = factors(rank, k, n, 0);
    const auto second = factors(rank2, k, n, 7);
    std::vector<float> y0(static_cast<std::size_t>(m) * n);
    for (std::size_t i = 0; i < y0.size(); ++i) y0[i] = sample(static_cast<int>(i), 31, 1.0f);

    auto to_bf16 = [](const std::vector<float>& in) {
        std::vector<std::uint16_t> out(in.size());
        for (std::size_t i = 0; i < in.size(); ++i) out[i] = bf16(in[i]);
        return out;
    };
    const auto xq = to_bf16(x);
    const auto aq = to_bf16(first.first);
    const auto btq = to_bf16(first.second);
    const auto a2q = to_bf16(second.first);
    const auto bt2q = to_bf16(second.second);
    const auto yq = to_bf16(y0);

    void* x_dev = ctx.upload(xq.data(), xq.size() * 2);
    void* a_dev = ctx.upload(aq.data(), aq.size() * 2);
    void* b_dev = ctx.upload(btq.data(), btq.size() * 2);
    void* a2_dev = ctx.upload(a2q.data(), a2q.size() * 2);
    void* b2_dev = ctx.upload(bt2q.data(), bt2q.size() * 2);
    homeengine::lora::ProjectionSlot initial;
    initial.a = a_dev;
    initial.b_t = b_dev;
    initial.rank = rank;
    initial.scale = 1.0f;
    void* slot_dev = ctx.upload(&initial, sizeof(initial));

    float* scratch = nullptr;
    cudaMalloc(&scratch, homeengine::lora::policy_scratch_floats() * sizeof(float));
    ctx.adopt(scratch);

    // The descriptor is read on the device, so writing it is an ordinary host-to-device copy:
    // that is the whole mechanism a swap uses.
    auto write_slot = [&](const homeengine::lora::ProjectionSlot& slot) {
        read_back(ctx, &slot, slot_dev, sizeof(slot), false);
    };
    auto run_slot = [&]() {
        void* y_dev = ctx.upload(yq.data(), yq.size() * 2);
        homeengine::lora::launch_lora_delta_slot(x_dev, static_cast<const homeengine::lora::ProjectionSlot*>(slot_dev),
                                                y_dev, m, n, k, false, scratch, ctx.stream());
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("launch_lora_delta_slot: ") +
                                     cudaGetErrorString(error));
        std::vector<std::uint16_t> out(yq.size());
        read_back(ctx, y_dev, out.data(), out.size() * 2, true);
        return out;
    };

    const auto from_slot = run_slot();

    void* y_dev = ctx.upload(yq.data(), yq.size() * 2);
    homeengine::lora::launch_lora_delta(x_dev, a_dev, b_dev, y_dev, m, n, k, rank, 1.0f, false,
                                        scratch, ctx.stream());
    std::vector<std::uint16_t> from_values(yq.size());
    read_back(ctx, y_dev, from_values.data(), from_values.size() * 2, true);
    require(std::equal(from_slot.begin(), from_slot.end(), from_values.begin()),
            "the descriptor launch reproduces the by-value launch byte for byte");

    homeengine::lora::ProjectionSlot swapped;
    swapped.a = a2_dev;
    swapped.b_t = b2_dev;
    swapped.rank = rank2;
    swapped.scale = 1.0f;
    write_slot(swapped);
    const auto from_swap = run_slot();
    require(!std::equal(from_slot.begin(), from_slot.end(), from_swap.begin()),
            "a rewritten descriptor changes the delta, at a different rank and through the same launch");

    write_slot(initial);
    const auto restored = run_slot();
    require(std::equal(from_slot.begin(), from_slot.end(), restored.begin()),
            "rewriting the descriptor back restores the original bytes");

    write_slot(homeengine::lora::ProjectionSlot{});
    const auto empty = run_slot();
    require(std::equal(yq.begin(), yq.end(), empty.begin()),
            "an empty descriptor leaves the projection untouched, which is how base is served");
}

// The shipping adapter must load and plan against the real checkpoint geometry. Skipped when
// the Harness Adapt export is not on this machine.
void test_real_policy_adapter(const std::filesystem::path& adapter_dir) {
    if (!std::filesystem::exists(adapter_dir / "adapter_config.json")) {
        std::cout << "skip: policy_s0001 is not at " << adapter_dir.string() << "\n";
        return;
    }
    homeengine::lora::TargetSpec targets;
    targets.gdn = false;
    targets.shared_expert = false;
    targets.router = false;
    const auto adapter = homeengine::lora::load_adapter(adapter_dir, targets);
    require(adapter.config.rank == 32 && adapter.config.scaling == 1.0f,
            "policy_s0001 is r=32, alpha=32, scaling 1");

    AttentionGeometry geometry;
    geometry.hidden_size = 2048;
    geometry.num_attention_heads = 16;
    geometry.num_key_value_heads = 2;
    geometry.head_dim = 256;
    geometry.tp_size = 2;
    for (int layer = 3; layer < 40; layer += 4) geometry.full_attention_layers.push_back(layer);

    const AttentionPlan plan = AttentionPlan::build(adapter, geometry);
    require(plan.layers().size() == 10, "policy_s0001 covers the ten full-attention layers");
    const auto q_bytes = plan.device_bytes(0);
    std::printf("     policy_s0001 factor bytes per TP rank: 0=%zu 1=%zu\n", plan.device_bytes(0),
                plan.device_bytes(1));
    require(q_bytes > 0 && plan.device_bytes(0) == plan.device_bytes(1),
            "both TP ranks hold the same number of factor bytes");
}

}  // namespace

int main() {
    const std::filesystem::path scratch =
        std::filesystem::temp_directory_path() / "homeengine_lora_forward_test";
    std::filesystem::remove_all(scratch);

    int devices = 0;
    cudaGetDeviceCount(&devices);
    if (devices == 0) {
        std::cout << "skip: no CUDA device\n";
        return 0;
    }
    cudaFree(nullptr);

    try {
        TestContext ctx;
        test_plan_from_qualified_loader(scratch);
        test_plan_rejects_unserved_factor(scratch);
        test_kernel_matches_fp64_oracle(ctx);
        test_width_invariance(ctx);
        test_ragged_rows_are_independent(ctx);
        test_f32_epilogue(ctx);
        test_qualified_primitive_cross_check(ctx);
        test_tensor_parallel_split(ctx);
        test_real_geometry(ctx);
        test_split_matches_unsplit(ctx);
        test_slot_descriptor(ctx);
        const char* adapter_env = std::getenv("HOMEENGINE_POLICY_ADAPTER");
        test_real_policy_adapter(adapter_env != nullptr
                                     ? std::filesystem::path(adapter_env)
                                     : std::filesystem::path(
                                           "/mnt/Core/Projects/Home-World/Post-Training/0-HarnessRL/"
                                           "training/tinker/actors_termgrade/step_0001"));
        std::filesystem::remove_all(scratch);
        std::cout << "LORA_FORWARD_TEST: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\nLORA_FORWARD_TEST: FAIL\n";
        return 1;
    }
}

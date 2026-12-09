#include "homeengine/qsa_k8v8.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}
template <class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) {
        check(cudaMalloc(&p, n * sizeof(T)));
    }
    ~Device() {
        cudaFree(p);
    }
    void upload(const std::vector<T>& v) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download(size_t n) {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
float sign(int d, int band) {
    std::uint64_t z = static_cast<std::uint64_t>(d + 1) * 0x9E3779B97F4A7C15ull;
    z ^= static_cast<std::uint64_t>(band + 1) * 0xBF58476D1CE4E5B9ull;
    z += 11ull * 0x94D049BB133111EBull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (z & 1) ? -1.f : 1.f;
}
void reference(const __nv_bfloat16* in, const __nv_bfloat16* norm, const __nv_bfloat16* c,
               const __nv_bfloat16* s, bool value, float* out) {
    float x[256];
    double sum = 0;
    for (int d = 0; d < 256; d++) {
        x[d] = __bfloat162float(in[d]);
        sum += double(x[d]) * x[d];
    }
    if (!value) {
        double inv = 1.0 / std::sqrt(sum / 256 + 1e-6);
        for (int d = 0; d < 256; d++) {
            x[d] = float(x[d] * inv * (1.0 + __bfloat162float(norm[d])));
        }
        for (int d = 0; d < 32; d++) {
            float a = x[d], b = x[d + 32], co = __bfloat162float(c[d]), si = __bfloat162float(s[d]);
            x[d] = a * co - b * si;
            x[d + 32] = b * co + a * si;
        }
    }
    for (int d = 0; d < 256; d++) {
        double accum = 0;
        int base = value ? 0 : (d / 64) * 64, width = value ? 256 : 64;
        for (int j = 0; j < width; j++) {
            int parity = __builtin_parity(static_cast<unsigned>(j & (d - base)));
            accum += (parity ? -1 : 1) * double(x[base + j]) * (value ? 1.0 : sign(base + j, base / 64));
        }
        out[d] = float(accum / (value ? 16.0 : 8.0));
    }
}
void test(int seq, int batch, int past, bool graph, bool zeros) {
    constexpr int qh = 2, kh = 1, cap = 45, rope = 47;
    const int rows = seq * batch;
    std::mt19937 gen(917 + seq);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    auto rand_bf = [&]() { return __float2bfloat16(zeros ? 0.f : dist(gen)); };
    std::vector<__nv_bfloat16> q(rows * qh * 512), k(rows * kh * 256), v(k.size()), qn(256), kn(256),
        c(batch * rope * 32), s(c.size());
    for (auto& x : q) {
        x = rand_bf();
    }
    for (auto& x : k) {
        x = rand_bf();
    }
    for (auto& x : v) {
        x = rand_bf();
    }
    for (auto& x : qn) {
        x = __float2bfloat16(dist(gen) * .05f);
    }
    for (auto& x : kn) {
        x = __float2bfloat16(dist(gen) * .05f);
    }
    for (size_t i = 0; i < c.size(); i++) {
        float a = dist(gen);
        c[i] = __float2bfloat16(std::cos(a));
        s[i] = __float2bfloat16(std::sin(a));
    }
    Device<__nv_bfloat16> dq(q.size()), dk(k.size()), dv(v.size()), dqn(256), dkn(256), dc(c.size()),
        ds(s.size()), dg(rows * qh * 256);
    Device<std::int8_t> doq(rows * qh * 256), dok(batch * cap * kh * 256), dov(batch * cap * kh * 256);
    Device<__half> dqs(rows * qh * 4), dks(batch * cap * kh * 4), dvs(batch * cap * kh);
    Device<int> dp(1);
    dq.upload(q);
    dk.upload(k);
    dv.upload(v);
    dqn.upload(qn);
    dkn.upload(kn);
    dc.upload(c);
    ds.upload(s);
    check(cudaMemset(dok.p, 0x55, batch * cap * kh * 256));
    check(cudaMemset(dov.p, 0x55, batch * cap * kh * 256));
    check(cudaMemcpy(dp.p, &past, sizeof(int), cudaMemcpyHostToDevice));
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto launch = [&]() {
        homeengine::runtime::launch_qsa_k8v8_prepare(dq.p, dk.p, dv.p, dqn.p, dkn.p, dc.p, ds.p, doq.p, dqs.p,
                                                     dg.p, dok.p, dks.p, dov.p, dvs.p, batch, seq, past, rope,
                                                     cap, qh, kh, 64, 1e-6f, stream, graph ? dp.p : nullptr);
    };
    if (graph) {
        cudaGraph_t g;
        cudaGraphExec_t e;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch();
        check(cudaStreamEndCapture(stream, &g));
        check(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
        int first_past = 0;
        check(cudaMemcpyAsync(dp.p, &first_past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(e, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaMemsetAsync(dok.p, 0x55, batch * cap * kh * 256, stream));
        check(cudaMemsetAsync(dov.p, 0x55, batch * cap * kh * 256, stream));
        check(cudaMemcpyAsync(dp.p, &past, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(e, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaGraphExecDestroy(e));
        check(cudaGraphDestroy(g));
    } else {
        launch();
        check(cudaStreamSynchronize(stream));
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    auto oq = doq.download(rows * qh * 256), ok = dok.download(batch * cap * kh * 256),
         ov = dov.download(batch * cap * kh * 256);
    auto sq = dqs.download(rows * qh * 4), sk = dks.download(batch * cap * kh * 4),
         sv = dvs.download(batch * cap * kh);
    auto gate = dg.download(rows * qh * 256);
    auto validate = [&](const float* ref, const std::int8_t* codes, const __half* scales, bool grouped,
                        const char* label) {
        for (int group = 0; group < (grouped ? 4 : 1); ++group) {
            float maximum = 0;
            for (int d = group * (grouped ? 64 : 256); d < (group + 1) * (grouped ? 64 : 256); ++d) {
                maximum = std::max(maximum, std::abs(ref[d]));
            }
            float expected = __half2float(__float2half_rn(std::max(maximum / 127.f, 0x1p-24f)));
            float actual = __half2float(scales[group]);
            if (std::abs(actual - expected) > std::max(2e-6f * expected, 0x1p-24f)) {
                std::fprintf(stderr, "%s scale mismatch group=%d actual=%g expected=%g\n", label, group,
                             actual, expected);
                std::exit(1);
            }
        }
        for (int d = 0; d < 256; d++) {
            float scale = __half2float(scales[grouped ? d / 64 : 0]);
            float error = std::abs(float(codes[d]) * scale - ref[d]);
            if (!(scale > 0.f) || error > scale * 0.56f + 2e-6f) {
                std::fprintf(stderr, "%s seq=%d dim=%d error=%g scale=%g ref=%g code=%d\n", label, seq, d,
                             error, scale, ref[d], int(codes[d]));
                std::exit(1);
            }
        }
    };
    for (int b = 0; b < batch; b++) {
        for (int t = 0; t < seq; t++) {
            int row = b * seq + t;
            auto cp = &c[(b * rope + past + t) * 32];
            auto sp = &s[(b * rope + past + t) * 32];
            float ref[256];
            for (int h = 0; h < qh; h++) {
                size_t a = (row * qh + h) * 512, out = (row * qh + h) * 256;
                reference(q.data() + a, qn.data(), cp, sp, false, ref);
                validate(ref, oq.data() + out, sq.data() + (row * qh + h) * 4, true, "Q");
                for (int d = 0; d < 256; d++) {
                    if (__bfloat16_as_ushort(gate[out + d]) != __bfloat16_as_ushort(q[a + 256 + d])) {
                        std::fprintf(stderr, "gate mismatch\n");
                        std::exit(1);
                    }
                }
            }
            size_t in = row * 256, out = (b * cap + past + t) * 256, scale = b * cap + past + t;
            reference(k.data() + in, kn.data(), cp, sp, false, ref);
            validate(ref, ok.data() + out, sk.data() + scale * 4, true, "K");
            reference(v.data() + in, nullptr, nullptr, nullptr, true, ref);
            validate(ref, ov.data() + out, sv.data() + scale, false, "V");
        }
    }
    for (int b = 0; b < batch; b++) {
        for (int pos = 0; pos < cap; pos++) {
            if (pos < past || pos >= past + seq) {
                for (int d = 0; d < 256; d++) {
                    if (ok[(b * cap + pos) * 256 + d] != 0x55 || ov[(b * cap + pos) * 256 + d] != 0x55) {
                        std::fprintf(stderr, "cache outside write interval\n");
                        std::exit(1);
                    }
                }
            }
        }
    }
    check(cudaStreamDestroy(stream));
}
} // namespace
int main() {
    test(1, 1, 0, false, false);
    test(3, 2, 7, false, false);
    test(33, 1, 5, true, false);
    test(1, 1, 3, false, true);
    std::puts("K8V8 prepare CPU/GPU parity PASS");
}

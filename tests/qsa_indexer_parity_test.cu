#include "homeengine/qsa_attention.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>
#define CK(x)                                                                  \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != cudaSuccess) {                                                    \
      fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(e));            \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
template <class T> T *alloc(size_t n) {
  T *p;
  CK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
__global__ void init(__nv_bfloat16 *p, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned x = (unsigned)i * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    p[i] = __float2bfloat16((int)(x % 2001) - 1000.0f);
  }
}
int main() {
  using namespace homeengine::runtime;
  constexpr int NB = 131072, S = 2051, MAX = 524288;
  auto q = alloc<__nv_bfloat16>(1024);
  auto k = alloc<__nv_bfloat16>((size_t)NB * 128);
  auto a = alloc<unsigned>(NB);
  auto b = alloc<unsigned>(2 * NB);
  auto ia = alloc<int>(S);
  auto ib = alloc<int>(2 * S);
  auto ca = alloc<int>(1);
  auto cb = alloc<int>(2);
  auto past = alloc<int>(1);
  auto candidates = alloc<int>(((NB + 2047) / 2048) * 512);
  init<<<4, 256>>>(q, 1024);
  init<<<(NB * 128 + 255) / 256, 256>>>(k, (size_t)NB * 128);
  cudaStream_t stream;
  CK(cudaStreamCreate(&stream));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  launch_qsa_score_select_blocks(q, k, nullptr, nullptr, a, ia, ca, 1, 1, 0,
                                 MAX, NB, S, 4, 128, 4, 512, stream, past,
                                 candidates);
  CK(cudaStreamEndCapture(stream, &graph));
  CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  int failures = 0;
  for (int mode = 0; mode < 2; ++mode) {
    if (mode == 1)
      CK(cudaMemset(q, 0, 1024 * sizeof(__nv_bfloat16)));
    for (int ctx : {1, 2048, 2049, 8191, 8192, 8193, 16384, 16387, 16388, 32768,
                    65535, 65536, 524287, 524288}) {
      int p = ctx - 1;
      CK(cudaMemcpy(past, &p, sizeof(int), cudaMemcpyHostToDevice));
      auto candidate = [&] {
        unsetenv("HOMEENGINE_QSA_PREFILL_TC");
        launch_qsa_score_select_blocks(q, k, nullptr, nullptr, a, ia, ca, 1, 1,
                                       p, MAX, NB, S, 4, 128, 4, 512, stream,
                                       past, candidates);
      };
      auto ref = [&] {
        setenv("HOMEENGINE_QSA_PREFILL_TC", "0", 1);
        launch_qsa_score_select_blocks(q, k, nullptr, nullptr, b, ib, cb, 1, 2,
                                       p, MAX, NB, S, 4, 128, 4, 512, stream,
                                       nullptr);
        unsetenv("HOMEENGINE_QSA_PREFILL_TC");
      };
      ref();
      candidate();
      CK(cudaGraphLaunch(exec, stream));
      CK(cudaDeviceSynchronize());
      int na, nb;
      CK(cudaMemcpy(&na, ca, sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(&nb, cb, sizeof(int), cudaMemcpyDeviceToHost));
      std::vector<int> xa(na), xb(nb);
      CK(cudaMemcpy(xa.data(), ia, na * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(xb.data(), ib, nb * sizeof(int), cudaMemcpyDeviceToHost));
      int score_diff = 0;
      if (ctx / 4 > 512) {
        std::vector<unsigned> sa(ctx / 4), sb(ctx / 4);
        CK(cudaMemcpy(sa.data(), a, sa.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sb.data(), b, sb.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < sa.size(); ++i)
          score_diff += sa[i] != sb[i];
      }
      bool ok = na == nb && xa == xb && !score_diff;
      failures += !ok;
      printf("mode=%d ctx=%d count=%d indices=%s score_diffs=%d graph=yes\n",
             mode, ctx, na, ok ? "PASS" : "FAIL", score_diff);
    }
  }
  // Compare the opt-in streaming prefill with the scalar reference and verify
  // that non-tiled query lengths retain the exact fallback.
  constexpr int ROWS = 2048, BLOCKS = 16384, CONTEXT = 65536;
  auto pq = alloc<__nv_bfloat16>((size_t)ROWS * 512);
  auto pr = alloc<unsigned>((size_t)ROWS * BLOCKS);
  auto pt = alloc<unsigned>((size_t)ROWS * 4096);
  auto pi = alloc<int>((size_t)ROWS * S);
  auto pj = alloc<int>((size_t)ROWS * S);
  auto pc = alloc<int>(ROWS);
  auto pd = alloc<int>(ROWS);
  init<<<(ROWS * 512 + 255) / 256, 256>>>(pq, (size_t)ROWS * 512);
  for (int rows : {17, ROWS}) {
    for (int ctx : {2048, 8192, CONTEXT - 1, CONTEXT}) {
      int p = ctx - rows;
      setenv("HOMEENGINE_QSA_PREFILL_TC", "0", 1);
      launch_qsa_score_select_blocks(pq, k, nullptr, nullptr, pr, pi, pc, 1, rows,
                                     p, CONTEXT, BLOCKS, S, 4, 128, 4, 512,
                                     stream, nullptr, nullptr);
      unsetenv("HOMEENGINE_QSA_PREFILL_TC");
      launch_qsa_score_select_blocks(pq, k, nullptr, nullptr, pt, pj, pd, 1, rows,
                                     p, CONTEXT, BLOCKS, S, 4, 128, 4, 512,
                                     stream, nullptr, nullptr);
      CK(cudaStreamSynchronize(stream));
      std::vector<int> r((size_t)rows * S), t((size_t)rows * S), cr(rows), ct(rows);
      CK(cudaMemcpy(r.data(), pi, r.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(t.data(), pj, t.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(cr.data(), pc, rows * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(ct.data(), pd, rows * sizeof(int), cudaMemcpyDeviceToHost));
      long missed = 0;
      for (int row = 0; row < rows; ++row) {
        if (cr[row] != ct[row]) { ++failures; continue; }
        if (rows != ROWS || cr[row] < 2048) {
          if (!std::equal(r.begin() + (size_t)row * S, r.begin() + (size_t)row * S + cr[row],
                          t.begin() + (size_t)row * S)) ++failures;
          continue;
        }
        int i = 0, j = 0, same = 0;
        while (i < 512 && j < 512) {
          int x = r[(size_t)row * S + i * 4], y = t[(size_t)row * S + j * 4];
          if (x == y) { ++same; ++i; ++j; } else if (x < y) ++i; else ++j;
        }
        missed += 512 - same;
        for (int tail = 2048; tail < cr[row]; ++tail)
          if (r[(size_t)row * S + tail] != t[(size_t)row * S + tail]) ++failures;
      }
      if (rows == ROWS && missed > (long)rows * 512 / 1000) ++failures;
      printf("prefill rows=%d ctx=%d missed=%ld fallback=%s\n", rows, ctx, missed,
             rows == ROWS ? "no" : "yes");
    }
  }
  unsetenv("HOMEENGINE_QSA_PREFILL_TC");
  CK(cudaFree(pq)); CK(cudaFree(pr)); CK(cudaFree(pt)); CK(cudaFree(pi));
  CK(cudaFree(pj)); CK(cudaFree(pc)); CK(cudaFree(pd));
  CK(cudaGraphExecDestroy(exec));
  CK(cudaGraphDestroy(graph));
  return failures ? 1 : 0;
}

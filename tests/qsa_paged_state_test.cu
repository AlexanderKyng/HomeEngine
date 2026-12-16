// A page-mapped QSA state must be indistinguishable from an eagerly allocated one: the same
// declared shape, the same row stride, the same byte at `row * row_bytes + token * stride + i`.
// What changes is when the bytes are paid for. These cases pin the addressing, the extent a whole
// row of it may be walked to, and the reuse a retired row hands back, because a paged state that
// is wrong here is wrong silently: it reads another session's cache or faults.
//
// A row's declared size is an address, not a promise. Everything that touches a whole row has to
// stop at the mapped extent, and the extent that matters is the *smallest* over the families that
// share the state, not the one family a test happens to look at.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "homeengine/qsa_attention.hpp"
#include "homeengine/state_row_exchange.hpp"
#include "homeengine/tensor.hpp"
#include "homeengine/virtual_device_memory.hpp"

namespace {

using homeengine::cuda::DevicePagePool;
using homeengine::runtime::QsaAttentionConfig;
using homeengine::runtime::QsaLayerState;
using homeengine::safetensors::DType;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "  FAIL: %s\n", what.c_str());
    ++failures;
}

// Qwen4 TP=2 attention geometry, which is the only shape native K8V8 accepts.
QsaAttentionConfig qwen4_geometry() {
    QsaAttentionConfig cfg;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 256;
    cfg.partial_rotary_factor = 0.25;
    cfg.indexer_head_dim = 128;
    cfg.indexer_block_size = 4;
    cfg.indexer_topk_blocks = 512;
    return cfg;
}

unsigned char pattern(std::size_t row, std::size_t token, std::size_t byte) {
    return static_cast<unsigned char>((row * 97u + token * 31u + byte * 13u + 0x5au) & 0xffu);
}

std::size_t row_bytes_of(const homeengine::cuda::DeviceTensor& t) {
    const auto& shape = t.shape();
    if (!t || shape.empty() || shape[0] <= 0) return 0;
    return t.byte_size() / static_cast<std::size_t>(shape[0]);
}

}  // namespace

int main() {
    // The flag is read once per process, so the arm has to be chosen before anything allocates.
    setenv("HOMEENGINE_QSA_PAGED_STATE", "1", 1);

    int device = 0;
    cudaSetDevice(device);
    cudaFree(nullptr);
    const std::size_t granularity = homeengine::cuda::device_page_granularity(device);

    const int batch = 2;
    // 128K tokens: every family that indexes the token axis lands on a whole number of driver
    // pages, except the two tiny ones, which stay eager on purpose.
    const int max_seq = 128 * 1024;
    const auto cfg = qwen4_geometry();

    // Eagerly allocated families of this geometry at this capacity need a few MiB each.
    // Two states of this geometry leave six families on the eager path, and two of them are alive
    // at once.
    homeengine::cuda::DeviceBufferPool pool(device, std::vector<std::size_t>(12, 4u << 20));

    const std::size_t free_before = [&] {
        std::size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        return f;
    }();

    QsaLayerState state;
    state.allocate(pool, batch, max_seq, cfg);

    expect(state.paged.enabled(), "the state did not take any page-mapped family");
    // k8, v8, indexer_k_cache and block_keys index the token axis at a page-aligned row. The two
    // scale tensors and the mask are smaller than one page a row and stay where they were.
    expect(state.paged.tensor_count() == 4, "wrong number of page-mapped families");
    expect(state.paged.rows() == batch, "wrong row count on the arena");
    expect(row_bytes_of(state.k8_cache) % granularity == 0,
           "k8 cache row is not a whole number of pages");
    expect(row_bytes_of(state.k8_cache) == 32u << 20, "k8 cache row size changed");
    expect(row_bytes_of(state.valid_mask) < granularity,
           "the mask is page-sized, so the eager arm was not exercised");

    // Nothing is mapped until a row asks for tokens, and a reservation of this state costs no
    // device memory at all.
    expect(state.mapped_bytes() == 0, "a fresh state mapped pages");
    const std::size_t free_after_allocate = [&] {
        std::size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        return f;
    }();
    // The reserve is 2 rows x 32 MiB for k8 and v8, 32 MiB for the indexer, 8 MiB for the pooled
    // keys, plus the M-RoPE tables: well over a gigabyte of address space.
    const std::size_t reserved = state.paged.reserved_bytes() + state.rope->paged.reserved_bytes();
    std::printf("declared row: %zu B, address space reserved: %zu B (%.2f GiB), eager pool %zu B\n",
                state.declared_row_bytes(), reserved,
                static_cast<double>(reserved) / (1024.0 * 1024.0 * 1024.0),
                pool.reserved_bytes());
    expect(reserved > 200u << 20,
           "the reservation is smaller than the declared footprint of two rows");
    expect(free_before - free_after_allocate < 40u << 20,
           "reserving the declared footprint consumed device memory");

    // 4096 tokens of row 0 is 1 MiB of k8 and of the indexer, and 256 KiB of pooled keys, so one
    // page each.
    const int step_tokens = 4096;
    const int pages = state.grow_row(0, step_tokens);
    expect(pages == 4, "growing 4096 tokens did not map one page per page-mapped family");
    // The extent is what a page buys, not what was asked for: one 2 MiB page of k8 at 256 B a
    // token reaches 8192 tokens, and that is how far a whole-row walk may go.
    expect(state.paged.row_mapped_tokens(0) == 8192,
           "the reached extent is not what one page buys the narrowest family");
    expect(state.row_mapped_bytes(state.k8_cache, 0) == granularity,
           "a 1 MiB request mapped more than one page");
    expect(state.row_mapped_bytes(state.k8_cache, 1) == 0, "growing row 0 mapped row 1");
    expect(state.row_mapped_bytes(state.valid_mask, 0) == row_bytes_of(state.valid_mask),
           "the eager mask is not mapped end to end");

    // Growth zeroes what it maps, because a recycled page still holds the previous sequence.
    {
        std::vector<std::uint8_t> zeros(step_tokens * 256, 0xff);
        auto* base = static_cast<const std::uint8_t*>(state.k8_cache.data());
        cudaMemcpy(zeros.data(), base, zeros.size(), cudaMemcpyDeviceToHost);
        std::size_t non_zero = 0;
        for (const auto value : zeros) non_zero += value != 0 ? 1 : 0;
        expect(non_zero == 0, "a freshly mapped cache page was not zeroed");
    }

    // The addressing contract: byte `row * row_bytes + token * stride + i` is the byte a kernel
    // computes, on a page-mapped state exactly as on an eager one. Row 1 is grown first so the
    // neighbour it must not disturb is addressable.
    state.grow_row(1, step_tokens);
    {
        const std::size_t k_row = row_bytes_of(state.k8_cache);
        std::vector<std::uint8_t> written(step_tokens * 256);
        for (std::size_t token = 0; token < static_cast<std::size_t>(step_tokens); ++token) {
            for (std::size_t byte = 0; byte < 256; ++byte) {
                written[token * 256 + byte] = pattern(0, token, byte);
            }
        }
        cudaMemcpy(state.k8_cache.data(), written.data(), written.size(), cudaMemcpyHostToDevice);
        std::vector<std::uint8_t> back(written.size(), 0);
        cudaMemcpy(back.data(), state.k8_cache.data(), back.size(), cudaMemcpyDeviceToHost);
        expect(std::memcmp(written.data(), back.data(), written.size()) == 0,
               "a row did not survive a round trip through the mapped pages");
        // The last mapped byte of row 0 must not have landed in row 1.
        std::vector<std::uint8_t> neighbour(256, 0xff);
        cudaMemcpy(neighbour.data(), static_cast<const char*>(state.k8_cache.data()) + k_row, 256,
                   cudaMemcpyDeviceToHost);
        std::size_t non_zero = 0;
        for (const auto value : neighbour) non_zero += value != 0 ? 1 : 0;
        expect(non_zero == 0, "writing row 0 reached row 1");
    }

    // A step that does not cross a page boundary must not remap one.
    const auto pool_stats = [&] { return DevicePagePool::for_device(device).stats(); };
    const auto created_before = pool_stats().chunks_created;
    expect(state.grow_row(0, step_tokens + 1) == 0, "a one-token step remapped a page");
    expect(pool_stats().chunks_created == created_before, "a one-token step allocated memory");

    // 9000 tokens is 2.25 MiB of k8 and of the indexer, so one more page each. The pooled keys
    // cover four tokens an entry and are already inside the page they have.
    const int grown = state.grow_row(0, 9000);
    // k8, v8 and the indexer each cross into a second page; the pooled keys, at 64 B a token,
    // still fit in the one they have.
    expect(grown == 3, "growing to 9000 tokens did not map exactly the families that grew");
    expect(state.row_mapped_bytes(state.k8_cache, 0) == 2 * granularity,
           "the k8 extent did not follow to two pages");
    expect(state.paged.row_mapped_tokens(0) == 16384,
           "two pages of k8 at 256 B a token should reach 16384 tokens");

    // An exchange is a permutation, so both rows are materialised over the longer of the two
    // before it starts. This is what a parked sequence relies on: the row it moves to has to be
    // able to hold everything it brings.
    {
        state.grow_row(1, 512);
        const std::size_t span = std::max(state.row_mapped_bytes(state.k8_cache, 0),
                                          state.row_mapped_bytes(state.k8_cache, 1));
        state.grow_row_bytes(0, span, nullptr);
        state.grow_row_bytes(1, span, nullptr);
        expect(state.row_mapped_bytes(state.k8_cache, 1) == 2 * granularity,
               "growing row 1 to the exchange span did not materialise it");

        // Tag both rows over the span that is about to move, exchange, and check the tags swapped.
        auto* base = static_cast<std::uint8_t*>(state.k8_cache.data());
        const std::size_t k_row = row_bytes_of(state.k8_cache);
        std::vector<std::uint8_t> tag_a(span, 0x11);
        std::vector<std::uint8_t> tag_b(span, 0x22);
        cudaMemcpy(base, tag_a.data(), span, cudaMemcpyHostToDevice);
        cudaMemcpy(base + k_row, tag_b.data(), span, cudaMemcpyHostToDevice);
        homeengine::runtime::exchange_state_rows(state.k8_cache.data(), k_row, 0, 1, nullptr,
                                                 "test exchange", span);
        cudaDeviceSynchronize();
        std::vector<std::uint8_t> after_a(span, 0);
        std::vector<std::uint8_t> after_b(span, 0);
        cudaMemcpy(after_a.data(), base, span, cudaMemcpyDeviceToHost);
        cudaMemcpy(after_b.data(), base + k_row, span, cudaMemcpyDeviceToHost);
        expect(after_a == tag_b, "row 0 did not receive row 1's bytes");
        expect(after_b == tag_a, "row 1 did not receive row 0's bytes");
        // Beyond the exchanged span each row keeps what it had, which is why the span and not the
        // declared row size is what a swap may touch.
        std::vector<std::uint8_t> tail(256, 0);
        cudaMemcpy(tail.data(), base + 2 * granularity, 256, cudaMemcpyDeviceToHost);
        std::size_t touched = 0;
        for (const auto value : tail) touched += value != 0 ? 1 : 0;
        expect(touched == 0, "the exchange wrote past the span it was given");
    }

    // Reuse. A retired row hands its pages back to the device pool, and the next row to grow takes
    // them instead of asking the driver for device memory. This is the whole point of a pool over
    // a free.
    {
        const auto before = pool_stats();
        state.release_row(0);
        expect(state.row_mapped_bytes(state.k8_cache, 0) == 0, "release_row left row 0 mapped");
        expect(pool_stats().chunks_created == before.chunks_created,
               "releasing a row released device memory");
        const int reuse_pages = state.grow_row(0, 1000);
        expect(reuse_pages > 0, "growing a released row mapped nothing");
        const auto after = pool_stats();
        expect(after.chunks_created == before.chunks_created,
               "growing into a released row asked the driver for new memory");
        expect(after.chunks_reused > before.chunks_reused, "reuse was not counted");
        std::printf("pool after reuse: created %llu, reused %llu, live %zu chunks (%zu B)\n",
                    static_cast<unsigned long long>(after.chunks_created),
                    static_cast<unsigned long long>(after.chunks_reused), after.live_chunks,
                    after.live_bytes);
    }

    // The M-RoPE tables page like a cache family, and a row is only readable where its own cursor
    // has been.
    expect(state.rope->paged.enabled(), "the M-RoPE tables were not page-mapped");
    expect(state.rope->row_mapped_bytes(0) == 0, "the M-RoPE table was mapped before use");
    (void)state.rope->grow_row(0, 4096);
    expect(state.rope->row_mapped_bytes(0) == granularity,
           "one page of the M-RoPE table should cover 32768 positions at 64 B each");
    expect(state.rope->row_mapped_bytes(1) == 0, "growing one row's table mapped the other");

    // Two states of the same geometry reserve independent address space and never alias.
    {
        QsaLayerState second;
        second.allocate(pool, 1, max_seq, cfg);
        expect(second.k8_cache.data() != state.k8_cache.data(), "two states alias one address");
        second.grow_row(0, 4096);
        std::vector<std::uint8_t> zeros(256, 0xff);
        cudaMemcpy(zeros.data(), second.k8_cache.data(), 256, cudaMemcpyDeviceToHost);
        std::size_t non_zero = 0;
        for (const auto value : zeros) non_zero += value != 0 ? 1 : 0;
        expect(non_zero == 0, "a second state's cache started dirty");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        std::printf("QSA_PAGED_STATE_TEST_STATUS: FAIL\n");
        return 1;
    }
    std::printf("QSA_PAGED_STATE_TEST_STATUS: PASS\n");
    return 0;
}

// A row handed over instead of copied has to land on exactly the bytes the copy would have put
// there, family by family, or admission silently seats a sequence on another one's cache.
//
// The two arms are built from the same configuration and filled with the same pattern, so the
// comparison is the copy path's own output against the move's, byte for byte. What has to differ
// is who owns the pages and what the device was asked for: a move creates no chunk, changes no
// address, and leaves the source row with nothing.
//
// The pooled indexer keys are in the case on purpose. Whether they are page-mapped is a property
// of the declared window -- a whole page a row at 32768 tokens, a quarter of one at 8192 -- so a
// move that only knows about the families that were paged at one geometry drops them at another,
// and the selector then scores blocks it never read.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "homeengine/qwen38_flash_next_layer.hpp"
#include "homeengine/qsa_attention.hpp"
#include "homeengine/tensor.hpp"
#include "homeengine/virtual_device_memory.hpp"

namespace {

using homeengine::cuda::DevicePagePool;
using homeengine::runtime::LayerKind;
using homeengine::runtime::LayerStateEntry;
using homeengine::runtime::QsaAttentionConfig;
using homeengine::runtime::QsaLayerState;
using homeengine::safetensors::DType;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "  FAIL: %s\n", what.c_str());
    ++failures;
}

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
    return static_cast<unsigned char>((row * 91u + token * 37u + byte * 7u + 0x3cu) & 0xffu);
}

std::size_t row_bytes_of(const homeengine::cuda::DeviceTensor& t) {
    const auto& shape = t.shape();
    if (!t || shape.empty() || shape[0] <= 0) return 0;
    return t.byte_size() / static_cast<std::size_t>(shape[0]);
}

// Writes the same bytes into one row of a state, over exactly the extent that row has mapped. An
// unmapped address faults rather than reading as zero, so every walk stops at the mapping.
void fill_row(QsaLayerState& state, int row, std::size_t tokens) {
    homeengine::cuda::DeviceTensor* families[] = {
        &state.k8_cache, &state.v8_cache, &state.indexer_k_cache, &state.block_keys,
        &state.k8_scales, &state.v8_scales, &state.valid_mask, &state.d_past_len,
    };
    for (auto* tensor : families) {
        if (!*tensor) continue;
        const std::size_t row_bytes = row_bytes_of(*tensor);
        const std::size_t extent = state.row_mapped_bytes(*tensor, row);
        if (extent == 0) continue;
        const std::size_t span = std::min(extent, row_bytes);
        std::vector<unsigned char> host(span);
        for (std::size_t i = 0; i < span; ++i) {
            host[i] = pattern(static_cast<std::size_t>(row), tokens, i);
        }
        cudaMemcpy(static_cast<char*>(tensor->data()) + static_cast<std::size_t>(row) * row_bytes,
                   host.data(), span, cudaMemcpyHostToDevice);
    }
}

std::vector<unsigned char> read_row(const QsaLayerState& state, const homeengine::cuda::DeviceTensor& t,
                                    int row) {
    const std::size_t row_bytes = row_bytes_of(t);
    const std::size_t extent = state.row_mapped_bytes(t, row);
    std::vector<unsigned char> host(extent, 0);
    if (extent == 0) return host;
    cudaMemcpy(host.data(),
               static_cast<const char*>(t.data()) + static_cast<std::size_t>(row) * row_bytes,
               std::min(extent, row_bytes), cudaMemcpyDeviceToHost);
    return host;
}

}  // namespace

int main() {
    setenv("HOMEENGINE_QSA_PAGED_STATE", "1", 1);
    // The move is what is under test, so the switch is asked for explicitly rather than assumed.
    setenv("HOMEENGINE_QSA_STATE_MOVE", "1", 1);

    int device = 0;
    cudaSetDevice(device);
    cudaFree(nullptr);
    const std::size_t granularity = homeengine::cuda::device_page_granularity(device);

    const int max_seq = 16 * 1024;
    const auto cfg = qwen4_geometry();
    // Four states at this window lease a handful of buffers each: the validity mask, the two scale
    // tensors, the per-row cursor and the two M-RoPE tables.
    homeengine::cuda::DeviceBufferPool pool(device, std::vector<std::size_t>(48, 4u << 20));

    LayerStateEntry batch;
    batch.kind = LayerKind::FullAttention;
    batch.qsa.allocate(pool, 2, max_seq, cfg);
    LayerStateEntry lane;
    lane.kind = LayerKind::FullAttention;
    lane.qsa.allocate(pool, 1, max_seq, cfg);
    LayerStateEntry copied;
    copied.kind = LayerKind::FullAttention;
    copied.qsa.allocate(pool, 2, max_seq, cfg);
    LayerStateEntry lane_copy;
    lane_copy.kind = LayerKind::FullAttention;
    lane_copy.qsa.allocate(pool, 1, max_seq, cfg);

    expect(batch.qsa.paged.enabled() && lane.qsa.paged.enabled(),
           "the 16K window did not qualify any family, so the case tests the copy path twice");
    expect(batch.qsa.paged.matches(lane.qsa.paged),
           "a 2-row batch and the single-row lane do not describe the same families");
    // The pooled indexer keys are the family a wrong list drops at this window: a quarter of a
    // driver page a row, so they stay eager while the token-indexed caches are paged.
    expect(!lane.qsa.paged.owns(lane.qsa.block_keys),
           "the pooled keys are page-mapped at this window, so the case no longer covers an eager "
           "cache family");

    const std::size_t tokens = 4096;
    lane.qsa.grow_row(0, static_cast<int>(tokens));
    lane_copy.qsa.grow_row(0, static_cast<int>(tokens));
    fill_row(lane.qsa, 0, tokens);
    fill_row(lane_copy.qsa, 0, tokens);
    lane.qsa.current_seq_len = static_cast<int>(tokens);
    lane_copy.qsa.current_seq_len = static_cast<int>(tokens);

    const void* lane_address = lane.qsa.k8_cache.data();
    const void* batch_address = batch.qsa.k8_cache.data();
    const auto before = DevicePagePool::for_device(device).stats();
    const std::size_t lane_mapped_before = lane.qsa.paged.row_mapped_bytes(lane.qsa.k8_cache, 0);

    const bool moved = homeengine::runtime::move_layer_state_row(batch, 1, lane, 0, nullptr);
    expect(moved, "a page-aligned window was refused a move");
    // The move must not have asked the device for anything: no chunk created, no chunk served from
    // the idle list, and the footprint of the reservation unchanged. The copy that follows creates
    // its own pages, which is the difference this whole change is about.
    const auto after = DevicePagePool::for_device(device).stats();
    expect(after.chunks_created == before.chunks_created,
           "the move created a chunk, which means it copied rather than moved");
    expect(after.pages_mapped == before.pages_mapped,
           "the move counted a page mapping, which means it copied rather than moved");
    // The copy path, on its own pair of states, is the oracle for the bytes.
    homeengine::runtime::copy_layer_state_row(copied, 1, lane_copy, 0, nullptr);
    cudaDeviceSynchronize();
    expect(batch.qsa.k8_cache.data() == batch_address && lane.qsa.k8_cache.data() == lane_address,
           "the move changed a reservation's address, which a captured graph would still hold");
    expect(lane.qsa.paged.row_mapped_bytes(lane.qsa.k8_cache, 0) == 0,
           "the source row still claims the pages it handed over");
    expect(batch.qsa.paged.row_mapped_bytes(batch.qsa.k8_cache, 1) == lane_mapped_before,
           "the destination row did not receive the source's extent");
    expect(after.mapped_bytes == before.mapped_bytes,
           "the move changed the device footprint");
    expect(batch.qsa.row_seq_len[1] == static_cast<int>(tokens),
           "the destination row did not inherit the source's length");
    std::printf("moved %zu bytes of k8 row; pool mapped %zu -> %zu\n", lane_mapped_before,
                before.mapped_bytes, after.mapped_bytes);

    // Byte for byte against the copy, family by family -- including the families that are copied
    // on both paths, because a move that got its own eager list wrong would pass otherwise.
    struct Family {
        const homeengine::cuda::DeviceTensor* moved_state;
        const homeengine::cuda::DeviceTensor* copied_state;
        const char* name;
        int row;
    };
    const Family families[] = {
        {&batch.qsa.k8_cache, &copied.qsa.k8_cache, "k8_cache", 1},
        {&batch.qsa.v8_cache, &copied.qsa.v8_cache, "v8_cache", 1},
        {&batch.qsa.indexer_k_cache, &copied.qsa.indexer_k_cache, "indexer_k_cache", 1},
        {&batch.qsa.block_keys, &copied.qsa.block_keys, "block_keys", 1},
        {&batch.qsa.k8_scales, &copied.qsa.k8_scales, "k8_scales", 1},
        {&batch.qsa.v8_scales, &copied.qsa.v8_scales, "v8_scales", 1},
        {&batch.qsa.valid_mask, &copied.qsa.valid_mask, "valid_mask", 1},
        {&batch.qsa.d_past_len, &copied.qsa.d_past_len, "d_past_len", 1},
    };
    for (const auto& family : families) {
        if (!*family.moved_state || !*family.copied_state) continue;
        const auto moved_bytes = read_row(batch.qsa, *family.moved_state, family.row);
        const auto copied_bytes = read_row(copied.qsa, *family.copied_state, family.row);
        expect(!moved_bytes.empty(), std::string(family.name) + ": the moved row is empty");
        expect(moved_bytes.size() == copied_bytes.size(),
               std::string(family.name) + ": the two paths left different extents");
        const std::size_t span = std::min(moved_bytes.size(), copied_bytes.size());
        expect(std::memcmp(moved_bytes.data(), copied_bytes.data(), span) == 0,
               std::string(family.name) + ": the move did not land the bytes the copy does");
    }

    // The reverse move is what a failed admission runs.
    const bool back = homeengine::runtime::move_layer_state_row(lane, 0, batch, 1, nullptr);
    expect(back, "the reverse move was refused");
    expect(lane.qsa.paged.row_mapped_bytes(lane.qsa.k8_cache, 0) == lane_mapped_before,
           "the reverse move did not restore the source extent");
    expect(batch.qsa.paged.row_mapped_bytes(batch.qsa.k8_cache, 1) == 0,
           "the reverse move left the destination mapped");

    // A row move cannot be recorded into a graph.
    {
        cudaStream_t stream = nullptr;
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        cudaMemsetAsync(lane.qsa.k8_cache.data(), 0, 4096, stream);
        bool refused = false;
        try {
            homeengine::runtime::move_layer_state_row(batch, 0, lane, 0, stream);
        } catch (const std::logic_error&) {
            refused = true;
        }
        expect(refused, "a row move was accepted while a stream was capturing");
        cudaGraph_t graph = nullptr;
        cudaStreamEndCapture(stream, &graph);
        if (graph != nullptr) cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        cudaGetLastError();
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        std::printf("QSA_STATE_ROW_MOVE_TEST_STATUS: FAIL\n");
        return 1;
    }
    std::printf("QSA_STATE_ROW_MOVE_TEST_STATUS: PASS\n");
    return 0;
}

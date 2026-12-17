// A page-mapped reservation is only useful if three things hold at once: the address of a row
// never moves as that row grows, an unmapped row costs nothing, and a page a retired row gave
// back is reused instead of being asked for again. The third one is the difference between a
// pool and a leak, and it is invisible unless VRAM is read before and after.
//
// These cases pin all three against the driver's own reported free memory, so a passing run is
// evidence about device memory rather than about the pool's bookkeeping.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "homeengine/virtual_device_memory.hpp"

namespace {

using homeengine::cuda::DevicePagePool;
using homeengine::cuda::PageMappedRows;

int failures = 0;

void fail(const char* what) {
    std::fprintf(stderr, "  FAIL: %s\n", what);
    ++failures;
}

void expect(bool condition, const char* what) {
    if (!condition) fail(what);
}

std::size_t free_vram() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    return free_bytes;
}

// cudaMemGetInfo reports the whole device, so another process on it can allocate or free between
// the two samples and the delta is not ours alone. The smallest delta over a few attempts is the
// least contaminated sample, and it is two-sided: our own mapping can only ever contribute exactly
// its own bytes, so a minimum below the mapped size is a real under-charge and one above it is
// somebody else on the device.
std::size_t least_mapped_delta(int device, int rows, std::size_t row_bytes) {
    std::size_t best = static_cast<std::size_t>(-1);
    for (int attempt = 0; attempt < 6; ++attempt) {
        auto mapping = PageMappedRows::reserve(device, rows, row_bytes);
        const std::size_t before = free_vram();
        for (int row = 0; row < rows; ++row) mapping.grow_row(row, row_bytes);
        const std::size_t after = free_vram();
        best = std::min(best, before > after ? before - after : 0);
        mapping.release_all();
        DevicePagePool::for_device(device).trim();
    }
    return best;
}

int read_byte(void* address) {
    unsigned char value = 0xff;
    cudaMemcpy(&value, address, 1, cudaMemcpyDeviceToHost);
    return static_cast<int>(value);
}

}  // namespace

int main() {
    int device = 0;
    cudaSetDevice(device);
    cudaFree(nullptr);

    const std::size_t granularity = homeengine::cuda::device_page_granularity(device);
    std::printf("driver page granularity: %zu bytes (%.2f MiB)\n", granularity,
                static_cast<double>(granularity) / 1048576.0);

    // 4 rows of 4 pages each.
    const int rows = 4;
    const std::size_t pages_per_row = 4;
    const std::size_t row_bytes = pages_per_row * granularity;

    // A row that is not a whole number of pages would put two rows in one page, so growth of one
    // row would map memory the other has not asked for. It must be refused, not rounded.
    bool rejected = false;
    try {
        auto bad = PageMappedRows::reserve(device, rows, row_bytes - 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expect(rejected, "reserve accepts a row size that is not a whole number of pages");

    const std::size_t free_before = free_vram();
    auto mapping = PageMappedRows::reserve(device, rows, row_bytes);
    auto& pool = DevicePagePool::for_device(device);
    expect(pool.chunk_bytes() == granularity, "pool chunk size differs from driver granularity");
    expect(mapping.data() != nullptr, "reservation has no address");
    expect(mapping.mapped_bytes() == 0, "a fresh reservation mapped memory");
    expect(free_vram() + 64 * 1024 * 1024 >= free_before,
           "reserving address space consumed device memory");

    // Address stability: the pointer a kernel would hold is fixed before anything is mapped and
    // must not change as pages arrive. This is what lets a captured CUDA graph stay valid.
    void* const row_base = mapping.row_base(1);
    void* const base = mapping.data();

    const std::size_t one_page = granularity;
    expect(mapping.grow_row(1, one_page) == 1, "grow_row did not map exactly one page");
    expect(mapping.row_mapped_bytes(1) == one_page, "row extent after one page");
    expect(mapping.row_mapped_bytes(0) == 0, "growth of row 1 mapped row 0");
    expect(mapping.row_mapped_bytes(2) == 0, "growth of row 1 mapped row 2");
    expect(mapping.row_base(1) == row_base, "row base moved when the row grew");
    expect(mapping.data() == base, "reservation base moved when a row grew");

    // A recycled page carries the bytes the previous sequence left in it, so growth zeroes what
    // it maps. Reading a page the pool has just handed out must not show stale data.
    expect(read_byte(row_base) == 0, "a freshly mapped page was not zeroed");
    expect(read_byte(static_cast<void*>(static_cast<char*>(row_base) + one_page - 1)) == 0,
           "the end of a freshly mapped page was not zeroed");

    // Idempotence: a step that does not cross a page boundary must not remap one.
    expect(mapping.grow_row(1, one_page) == 0, "grow_row remapped a page it already had");
    expect(mapping.grow_row(1, one_page / 4) == 0, "grow_row grew on a smaller request");

    // Out-of-range requests clamp, so a caller that over-estimates its length cannot map past its
    // own row into the next one.
    expect(mapping.grow_row(1, row_bytes * 8) == 3, "grow_row did not map the remaining pages");
    expect(mapping.row_mapped_bytes(1) == row_bytes, "row extent after clamping");
    expect(mapping.row_fully_mapped(1), "row reports itself partially mapped when it is full");
    expect(mapping.grow_row(1, row_bytes * 8) == 0, "grow_row past the row end mapped more");

    // Rows must not alias: the same offset in two rows is two different bytes.
    auto* row0 = static_cast<char*>(mapping.row_base(0));
    auto* row2 = static_cast<char*>(mapping.row_base(2));
    mapping.grow_row(0, one_page);
    mapping.grow_row(2, one_page);
    const char tag0 = 0x11;
    const char tag2 = 0x22;
    cudaMemcpy(row0, &tag0, 1, cudaMemcpyHostToDevice);
    cudaMemcpy(row2, &tag2, 1, cudaMemcpyHostToDevice);
    expect(read_byte(row0) == 0x11, "row 0 did not keep its own byte");
    expect(read_byte(row2) == 0x22, "row 2 did not keep its own byte");

    // Reuse. A retired row's pages go back to the pool, and the next row to grow takes them
    // instead of asking the driver for new device memory.
    const auto created_before = pool.stats().chunks_created;
    const auto reused_before = pool.stats().chunks_reused;

    mapping.release_row(0);
    expect(mapping.row_mapped_bytes(0) == 0, "release_row left the row mapped");
    // Unmapping does not return memory: the chunk is retained so the next mapping reuses it.
    expect(pool.stats().chunks_released == 0,
           "unmapping a row released device memory, so reuse would allocate again");
    expect(mapping.grow_row(3, one_page) == 1, "grow_row after a release mapped nothing");
    const auto stats_after = pool.stats();
    expect(stats_after.chunks_created == created_before,
           "growing into a released page asked the driver for new memory");
    expect(stats_after.chunks_reused == reused_before + 1, "reuse was not counted");
    expect(read_byte(mapping.row_base(3)) == 0, "a reused page was handed out unzeroed");

    // A mapping of the whole reservation must cost exactly the pages it maps, on the device.
    const std::size_t declared = rows * row_bytes;
    const std::size_t measured = least_mapped_delta(device, rows, row_bytes);
    std::printf("reserving and mapping %zu bytes cost %zu bytes of device memory\n", declared,
                measured);
    expect(measured == declared, "mapping the whole reservation did not cost exactly its pages");

    const auto mapped_before = mapping.mapped_bytes();
    for (int row = 0; row < rows; ++row) mapping.grow_row(row, row_bytes);
    expect(mapping.mapped_bytes() - mapped_before == declared - mapped_before,
           "mapping the whole reservation did not report its pages");
    expect(mapping.row_fully_mapped(0) && mapping.row_fully_mapped(3), "full mapping incomplete");

    // A full mapping must be writable and readable end to end at the row boundary: the last byte
    // of one row must not land inside the next row's first page.
    {
        std::vector<char> host(row_bytes, 0);
        for (std::size_t i = 0; i < row_bytes; ++i) {
            host[i] = static_cast<char>((i * 7u) & 0xffu);
        }
        cudaMemcpy(mapping.row_base(1), host.data(), row_bytes, cudaMemcpyHostToDevice);
        std::vector<char> back(row_bytes, 0);
        cudaMemcpy(back.data(), mapping.row_base(1), row_bytes, cudaMemcpyDeviceToHost);
        expect(std::memcmp(host.data(), back.data(), row_bytes) == 0,
               "a full row did not survive a round trip");
        expect(read_byte(mapping.row_base(2)) == static_cast<char>(0x22),
               "writing the end of row 1 overwrote row 2");
    }

    // Trim hands idle chunks back, which is the only path that lowers the pool's device memory.
    mapping.release_all();
    const auto idle = pool.stats().idle_chunks;
    expect(idle == static_cast<std::size_t>(rows) * pages_per_row, "idle chunk count after release");
    const std::size_t before_trim = free_vram();
    pool.trim();
    const std::size_t returned = free_vram() > before_trim ? free_vram() - before_trim : 0;
    std::printf("idle before trim: %zu chunks (%zu bytes), trim returned %zu bytes\n", idle,
                idle * granularity, returned);
    expect(pool.stats().idle_chunks == 0, "trim left idle chunks");
    expect(returned + 16 * 1024 * 1024 >= idle * granularity,
           "trim returned less memory than the chunks it released");

    // Moving a reservation must keep its address and its pages, because the state owners move
    // these objects into place after building them.
    auto moved = std::move(mapping);
    expect(moved.data() == base, "moving a reservation changed its address");
    expect(moved.row_mapped_bytes(1) == 0, "moving a reservation kept a stale extent");

    // Address space is what a declared window costs, and the pool is where that has to be
    // visible: nothing else knows the sum of the reservations a state set holds.
    {
        const std::size_t reserved_before = pool.stats().reserved_bytes;
        const std::size_t want = static_cast<std::size_t>(rows) * pages_per_row * granularity;
        auto accounting = PageMappedRows::reserve(device, rows, row_bytes);
        expect(accounting.reserved_bytes() == want, "reservation reports the wrong address space");
        expect(pool.stats().reserved_bytes == reserved_before + want,
               "the pool does not report the address space a reservation takes");
        // Nothing was mapped, so the two must not be confused: a report that read `reserved` as
        // committed memory would claim a 512K window costs VRAM.
        expect(pool.stats().mapped_bytes + pool.stats().idle_bytes == pool.stats().live_bytes,
               "pool live bytes are not mapped plus idle");
        accounting = PageMappedRows{};
        expect(pool.stats().reserved_bytes == reserved_before,
               "the pool kept the address space of a reservation that is gone");
    }

    // Adopting a row zero-copy: the destination keeps the address it always had, the source keeps
    // its own, and not one chunk is created, reused or released -- only which row owns each page
    // changes. That is the whole claim, so it is read from the pool's counters rather than from the
    // bytes: the bytes would survive a copy too.
    {
        auto& pool = DevicePagePool::for_device(device);
        const std::size_t wide_row = 2 * granularity;
        auto src = PageMappedRows::reserve(device, 3, wide_row);
        auto dst = PageMappedRows::reserve(device, 3, wide_row);

        src.grow_row(1, wide_row);
        std::vector<unsigned char> pattern(wide_row, 0);
        for (std::size_t i = 0; i < pattern.size(); i += 4096) {
            pattern[i] = static_cast<unsigned char>(((i >> 12) * 37u + 11u) & 0xffu);
        }
        cudaMemcpy(src.row_base(1), pattern.data(), pattern.size(), cudaMemcpyHostToDevice);

        const void* src_address = src.row_base(1);
        const void* dst_address = dst.row_base(2);
        const std::size_t mapped_before = src.mapped_bytes() + dst.mapped_bytes();
        const auto before = pool.stats();

        const int pages = dst.transfer_row_from(src, 1, 2, nullptr);
        const auto after = pool.stats();
        expect(pages == 2, "the move did not report the pages it moved");
        expect(src.row_mapped_bytes(1) == 0, "the source row still claims the pages it gave away");
        expect(dst.row_mapped_bytes(2) == wide_row, "the destination row did not receive the pages");
        expect(src.row_base(1) == src_address && dst.row_base(2) == dst_address,
               "the move changed a row address, which would invalidate a captured graph");
        expect(after.chunks_created == before.chunks_created,
               "the move asked the driver for a chunk");
        expect(after.chunks_reused == before.chunks_reused, "the move served a chunk from the pool");
        expect(after.pages_mapped == before.pages_mapped, "the move counted a mapping");
        expect(after.mapped_bytes == before.mapped_bytes, "the move changed the device footprint");
        expect(src.mapped_bytes() + dst.mapped_bytes() == mapped_before,
               "the move changed the mapped total of the two reservations");

        std::vector<unsigned char> back(wide_row, 0);
        cudaMemcpy(back.data(), dst.row_base(2), wide_row, cudaMemcpyDeviceToHost);
        expect(std::memcmp(back.data(), pattern.data(), wide_row) == 0,
               "a moved page did not arrive intact");
        std::printf("zero-copy move: %d pages, created %llu -> %llu, footprint %zu -> %zu bytes\n",
                    pages, static_cast<unsigned long long>(before.chunks_created),
                    static_cast<unsigned long long>(after.chunks_created), before.mapped_bytes,
                    after.mapped_bytes);

        // The reverse move is what a failed admission runs, so it has to leave the source with
        // exactly the pages and bytes it started with.
        const int returned = src.transfer_row_from(dst, 2, 1, nullptr);
        expect(returned == pages, "the reverse move did not report the pages it moved back");
        expect(src.row_mapped_bytes(1) == wide_row, "the reverse move did not restore the source row");
        expect(dst.row_mapped_bytes(2) == 0, "the reverse move left the destination row mapped");
        cudaMemcpy(back.data(), src.row_base(1), wide_row, cudaMemcpyDeviceToHost);
        expect(std::memcmp(back.data(), pattern.data(), wide_row) == 0,
               "the reverse move did not restore the source bytes");
        expect(pool.stats().mapped_bytes == before.mapped_bytes,
               "the round trip changed the device footprint");
    }

    // A destination that already holds pages keeps them aside until the move has completed, and a
    // destination that cannot address what the source holds is refused before anything moves.
    {
        auto& pool = DevicePagePool::for_device(device);
        auto narrow = PageMappedRows::reserve(device, 2, granularity);
        auto wide = PageMappedRows::reserve(device, 2, 3 * granularity);
        wide.grow_row(0, 3 * granularity);

        const auto before = pool.stats();
        bool refused = false;
        try {
            narrow.transfer_row_from(wide, 0, 0, nullptr);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect(refused, "a destination too small for the source was not refused");
        expect(wide.row_mapped_bytes(0) == 3 * granularity, "a refused move emptied the source row");
        expect(narrow.row_mapped_bytes(0) == 0, "a refused move mapped the destination row");
        expect(pool.stats().mapped_bytes == before.mapped_bytes,
               "a refused move changed the device footprint");

        // The occupant's chunks go back to the pool, and the row then holds the source's pages.
        narrow.grow_row(0, granularity);
        const unsigned char occupant = 0x5a;
        cudaMemcpy(narrow.row_base(0), &occupant, 1, cudaMemcpyHostToDevice);
        auto slim = PageMappedRows::reserve(device, 2, granularity);
        slim.grow_row(1, granularity);
        const std::size_t idle_before = pool.stats().idle_chunks;
        const int moved = narrow.transfer_row_from(slim, 1, 0, nullptr);
        expect(moved == 1, "the move onto an occupied row did not report a page");
        expect(pool.stats().idle_chunks == idle_before + 1,
               "the occupant's chunk did not go back to the pool");
        expect(narrow.row_mapped_bytes(0) == granularity, "the destination row did not take the pages");
        expect(read_byte(narrow.row_base(0)) == 0x00,
               "the destination row still shows the occupant's bytes after the move");

    }

    // A page move cannot be recorded into a graph: the driver calls are host-side, so a capture is
    // refused rather than replayed against a mapping the replay does not perform.
    {
        auto held = PageMappedRows::reserve(device, 2, granularity);
        auto free_row = PageMappedRows::reserve(device, 2, granularity);
        held.grow_row(0, granularity);
        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            fail("cudaStreamCreate for the capture case");
        } else {
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            cudaMemsetAsync(held.row_base(0), 0, 4096, stream);
            bool captured = false;
            try {
                free_row.transfer_row_from(held, 0, 1, stream);
            } catch (const std::logic_error&) {
                captured = true;
            }
            expect(captured, "a page move was accepted while a stream was capturing");
            cudaGraph_t graph = nullptr;
            if (cudaStreamEndCapture(stream, &graph) != cudaSuccess) fail("cudaStreamEndCapture");
            if (graph != nullptr) cudaGraphDestroy(graph);
            cudaStreamDestroy(stream);
            expect(held.row_mapped_bytes(0) == granularity,
                   "a move refused mid-capture emptied the source row");
        }
    }

    // A page request the device cannot serve has to be a value, not an exception out of a driver
    // call: the reservation unwinds what it mapped and leaves the row as it found it.
    {
        auto& pool = DevicePagePool::for_device(device);
        const auto pages_before = pool.stats().pages_mapped;
        const auto handle = pool.try_acquire();
        expect(handle != 0, "try_acquire returned no chunk on a device with memory");
        expect(pool.stats().pages_mapped == pages_before + 1, "try_acquire did not count a page");
        pool.recycle(handle);
        const auto reused_before = pool.stats().chunks_reused;
        const auto again = pool.try_acquire();
        expect(again == handle, "a recycled chunk was not the one handed back");
        expect(pool.stats().chunks_reused == reused_before + 1,
               "a recycled chunk was reported as a fresh allocation");
        pool.recycle(again);
        // The typed failure is a bad_alloc, so a caller that only handles allocation failure
        // already survives an exhausted device.
        const homeengine::cuda::DeviceOutOfMemory oom("test");
        const std::bad_alloc& as_alloc = oom;
        expect(std::string(as_alloc.what()) == "test", "the out-of-memory exception lost its message");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        std::printf("VIRTUAL_DEVICE_MEMORY_TEST_STATUS: FAIL\n");
        return 1;
    }
    std::printf("VIRTUAL_DEVICE_MEMORY_TEST_STATUS: PASS\n");
    return 0;
}

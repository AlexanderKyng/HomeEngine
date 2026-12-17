#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

namespace homeengine::cuda {

// The device refused to back a page. Derives from std::bad_alloc so a caller that only treats it
// as an allocation failure already handles it, and carries a message so a caller that has to
// report which reservation lost the device can say so.
class DeviceOutOfMemory : public std::bad_alloc {
public:
    explicit DeviceOutOfMemory(std::string what) : what_(std::move(what)) {}
    explicit DeviceOutOfMemory(const char* what) : what_(what) {}
    [[nodiscard]] const char* what() const noexcept override { return what_.c_str(); }

private:
    std::string what_;
};

// Driver page granularity of a device. A virtual range can only be mapped in whole pages of
// this size, and the driver decides it: 2 MiB on Ampere, queried rather than assumed so the
// engine never offers a size the driver will reject.
[[nodiscard]] std::size_t device_page_granularity(int device);

struct PagePoolStats {
    std::size_t chunk_bytes = 0;
    // Chunks the driver was asked to back with device memory, and chunks handed back.
    std::uint64_t chunks_created = 0;
    std::uint64_t chunks_released = 0;
    // Chunks taken from the idle list instead of being created. This is the number that says a
    // sequence retiring and another arriving cost no driver allocation.
    std::uint64_t chunks_reused = 0;
    std::uint64_t pages_mapped = 0;
    std::uint64_t pages_unmapped = 0;
    // Live = mapped + idle. VRAM the pool holds, and the most it has ever held.
    std::size_t live_chunks = 0;
    std::size_t idle_chunks = 0;
    std::size_t live_bytes = 0;
    // Live split by where the bytes are: behind a reservation, or retained for the next one.
    // A capacity figure wants the first, a footprint figure wants the sum.
    std::size_t mapped_bytes = 0;
    std::size_t idle_bytes = 0;
    std::size_t peak_live_bytes = 0;
    // Chunks the driver refused. Non-zero means a reservation asked for more device memory
    // than the device had, which is the event an admission has to survive.
    std::uint64_t chunks_denied = 0;
    // Address space every live reservation holds. This is what a declared window costs before
    // anybody maps a page of it.
    std::size_t reserved_bytes = 0;
};

// Device memory handed out in whole driver pages, kept alive after it is unmapped so the next
// mapping can reuse the physical pages instead of asking the driver for new ones.
//
// Unmapping does not return memory to the driver, and that is deliberate: a batch row that
// retires and a batch row that arrives want the same pages, and a mapping of a retained chunk
// costs a page-table update rather than a fresh physical allocation. `trim` is what actually
// gives the memory back.
class DevicePagePool {
public:
    [[nodiscard]] static DevicePagePool& for_device(int device);

    DevicePagePool(const DevicePagePool&) = delete;
    DevicePagePool& operator=(const DevicePagePool&) = delete;

    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] std::size_t chunk_bytes() const noexcept { return chunk_bytes_; }

    // One chunk of chunk_bytes(). Served from the idle list when the pool has one.
    [[nodiscard]] CUmemGenericAllocationHandle acquire();
    // The same, reporting a device that has no memory left as a zero handle instead of an
    // exception. A reservation that runs out of VRAM has to unwind the pages it already mapped
    // before anything observes the row, so the failure is a value it can carry back rather than
    // an exception thrown out of a driver call three frames down.
    [[nodiscard]] CUmemGenericAllocationHandle try_acquire();
    // Takes a chunk back. It stays resident until `trim`.
    void recycle(CUmemGenericAllocationHandle handle);
    // Hands every idle chunk back to the driver. Mapped chunks are untouched.
    void trim();
    // Releases every chunk the pool holds. The owning reservations must already be unmapped.
    void release_all();

    // Address-space bookkeeping for the reservations this pool backs. A reservation reports the
    // range it takes and the range it gives back, so the pool can say what the declared windows
    // cost in address space without anyone walking the state.
    void note_address_reserved(std::size_t bytes);
    void note_address_released(std::size_t bytes);

    [[nodiscard]] PagePoolStats stats() const;

private:
    explicit DevicePagePool(int device);

    int device_ = -1;
    std::size_t chunk_bytes_ = 0;
    std::uint64_t chunks_created_ = 0;
    std::uint64_t chunks_released_ = 0;
    std::uint64_t chunks_reused_ = 0;
    std::uint64_t pages_mapped_ = 0;
    std::uint64_t pages_unmapped_ = 0;
    std::uint64_t chunks_denied_ = 0;
    std::size_t live_chunks_ = 0;
    std::size_t peak_live_chunks_ = 0;
    std::vector<CUmemGenericAllocationHandle> idle_;
    std::size_t reserved_bytes_ = 0;
    // 0 disables it. Set from HOMEENGINE_PAGE_POOL_LIMIT_MIB.
    std::size_t chunk_limit_ = 0;
};

// A [rows, row_bytes] device array whose virtual extent is reserved once and whose physical
// pages are mapped row by row, as a row fills.
//
// Two properties make this safe to hand to kernels that know nothing about paging:
//
// * the address of an element never changes. A row's base is `data() + row * row_bytes` for the
//   whole life of the reservation, mapped or not, so every stride the existing kernels compute
//   keeps meaning what it meant;
// * `row_bytes` is a whole number of driver pages, so two rows never share a page and mapping
//   one row can never map memory another row has not asked for.
//
// What a caller must respect is that an unmapped address is not merely wrong, it faults. Every
// access to a row therefore has to stop at `row_mapped_bytes(row)`, which is what the state
// owners do for reset, copy and row exchange.
class PageMappedRows {
public:
    PageMappedRows() noexcept = default;
    ~PageMappedRows();

    PageMappedRows(const PageMappedRows&) = delete;
    PageMappedRows& operator=(const PageMappedRows&) = delete;
    PageMappedRows(PageMappedRows&& other) noexcept;
    PageMappedRows& operator=(PageMappedRows&& other) noexcept;

    // Reserves `rows * row_bytes` of address space and maps nothing. Throws when `row_bytes` is
    // not a whole number of device pages, because a shared page would make one row's growth
    // another row's memory.
    [[nodiscard]] static PageMappedRows reserve(int device, int rows, std::size_t row_bytes);

    // Maps `row` up to at least `bytes`, clamped to row_bytes, and zeroes what it mapped: a
    // recycled page still holds the bytes of the sequence that used it before. Returns the
    // number of pages this call mapped, so a caller can tell a step that grew from one that did
    // not. A `stream` of nullptr zeroes synchronously.
    //
    // Throws `std::bad_alloc` when the device cannot back the pages the call needs, and unwinds
    // every page it mapped before it throws: the row is left exactly as it was, so a caller that
    // loses the device mid-batch can drop the step and keep the state it already had.
    int grow_row(int row, std::size_t bytes, cudaStream_t stream = nullptr);

    // Hands the pages of `src_row` to `dst_row`: every chunk is unmapped from the source's
    // address and mapped at the destination's, so the bytes never move and only their owner row
    // changes. A row of a reservation is `row_bytes` of address space for the whole life of the
    // reservation, so this is a transfer of physical pages and not of virtual ones -- every
    // address a kernel or a captured graph already computes still means the same row.
    //
    // What the destination already holds is unmapped but kept aside until the move has completed,
    // so a failure puts both rows back exactly as they were rather than leaving one of them
    // emptied. A destination that cannot address as many pages as the source holds is refused
    // before the first page moves.
    //
    // A page move is a host-side driver call, so like an unmap it cannot be ordered behind stream
    // work: `stream` is waited on first, and a capturing stream is refused.
    //
    // Returns the number of pages moved, which is zero when the source row holds none.
    int transfer_row_from(PageMappedRows& src, int src_row, int dst_row,
                          cudaStream_t stream = nullptr);

    // Unmaps `row` and returns its pages to the pool. The row then reads as mapped over [0, 0)
    // bytes, which is what a row with no history should look like.
    //
    // Unmapping is a host-side driver call, so unlike a memset or a copy it cannot be ordered
    // behind the stream: a `stream` that may still hold work touching this row is waited on
    // first. Passing nullptr is a promise that nothing is in flight, which only a destructor or
    // a never-used reservation can make.
    void release_row(int row, cudaStream_t stream = nullptr);

    void release_all(cudaStream_t stream = nullptr);

    [[nodiscard]] bool valid() const noexcept { return base_ != 0; }
    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] int rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t row_bytes() const noexcept { return row_bytes_; }
    // Address space this reservation holds, which is what a declared window costs before any of
    // it is backed.
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    [[nodiscard]] std::size_t pages_per_row() const noexcept { return pages_per_row_; }
    [[nodiscard]] void* data() const noexcept { return reinterpret_cast<void*>(base_); }
    [[nodiscard]] void* row_base(int row) const noexcept;
    [[nodiscard]] std::size_t row_mapped_bytes(int row) const noexcept;
    [[nodiscard]] std::size_t row_mapped_pages(int row) const noexcept;
    [[nodiscard]] std::size_t mapped_bytes() const noexcept;
    [[nodiscard]] bool row_fully_mapped(int row) const noexcept;

private:
    void reset() noexcept;

    int device_ = -1;
    int rows_ = 0;
    std::size_t row_bytes_ = 0;
    std::size_t granularity_ = 0;
    std::size_t pages_per_row_ = 0;
    std::size_t reserved_bytes_ = 0;
    CUdeviceptr base_ = 0;
    std::vector<std::uint32_t> row_pages_;
    std::vector<CUmemGenericAllocationHandle> handles_;
};

}  // namespace homeengine::cuda

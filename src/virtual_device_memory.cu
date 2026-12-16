#include "homeengine/virtual_device_memory.hpp"

#include "homeengine/tensor.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

namespace homeengine::cuda {
namespace {

void driver_check(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* name = "unknown";
    cuGetErrorString(status, &name);
    throw std::runtime_error(std::string(operation) + ": " + name);
}

// The runtime owns the context; a driver call on a device with no current context would bind to
// whichever context happens to be current. One trivial runtime allocation forces the primary
// context into existence on this thread before the first driver call.
void ensure_primary_context(int device) {
    DeviceGuard guard(device);
    cuda_check(cudaFree(nullptr), "virtual memory: create primary context");
}

CUmemAllocationProp allocation_prop(int device) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    return prop;
}

void set_access(CUdeviceptr base, std::size_t bytes, int device) {
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    driver_check(cuMemSetAccess(base, bytes, &access, 1), "cuMemSetAccess");
}

}  // namespace

std::size_t device_page_granularity(int device) {
    static std::mutex mutex;
    static std::vector<std::pair<int, std::size_t>> cache;
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto& entry : cache) {
        if (entry.first == device) return entry.second;
    }
    ensure_primary_context(device);
    driver_check(cuInit(0), "cuInit");
    auto prop = allocation_prop(device);
    std::size_t granularity = 0;
    driver_check(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity");
    if (granularity == 0) {
        throw std::runtime_error("cuMemGetAllocationGranularity returned zero");
    }
    cache.emplace_back(device, granularity);
    return granularity;
}

// ---------------------------------------------------------------------------------------------
// DevicePagePool
// ---------------------------------------------------------------------------------------------

DevicePagePool& DevicePagePool::for_device(int device) {
    // One pool per device for the life of the process: the pool is what lets a chunk freed by
    // one state set serve the next, so it must outlive the reservation that held it.
    static std::mutex mutex;
    static std::vector<std::unique_ptr<DevicePagePool>> pools;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto& pool : pools) {
        if (pool->device() == device) return *pool;
    }
    pools.push_back(std::unique_ptr<DevicePagePool>(new DevicePagePool(device)));
    return *pools.back();
}

DevicePagePool::DevicePagePool(int device)
    : device_(device), chunk_bytes_(device_page_granularity(device)) {
    if (const char* limit = std::getenv("HOMEENGINE_PAGE_POOL_LIMIT_MIB"); limit && *limit) {
        const long mib = std::atol(limit);
        chunk_limit_ = mib > 0 ? static_cast<std::size_t>(mib) * 1024 * 1024 : 0;
    }
}

CUmemGenericAllocationHandle DevicePagePool::try_acquire() {
    DeviceGuard guard(device_);
    if (!idle_.empty()) {
        const auto handle = idle_.back();
        idle_.pop_back();
        ++chunks_reused_;
        ++pages_mapped_;
        return handle;
    }
    // A qualification control: a ceiling on how much the paged state may take from the driver,
    // so the path a full device takes can be exercised on a card that is not full. It bounds
    // allocation, not occupation: a chunk a retired row gave back is still handed out, exactly
    // as a real device would hand it out. Nothing in production sets it.
    if (chunk_limit_ != 0 && live_chunks_ * chunk_bytes_ >= chunk_limit_) {
        ++chunks_denied_;
        return 0;
    }
    auto prop = allocation_prop(device_);
    CUmemGenericAllocationHandle handle = 0;
    if (cuMemCreate(&handle, chunk_bytes_, &prop, 0) != CUDA_SUCCESS) {
        // Out of device memory. Not an error a driver call can report usefully: the caller asked
        // for a page it cannot have, and retrying the same request will fail the same way.
        ++chunks_denied_;
        return 0;
    }
    ++chunks_created_;
    ++live_chunks_;
    peak_live_chunks_ = std::max(peak_live_chunks_, live_chunks_);
    ++pages_mapped_;
    return handle;
}

CUmemGenericAllocationHandle DevicePagePool::acquire() {
    const auto handle = try_acquire();
    if (handle == 0) {
        throw DeviceOutOfMemory("DevicePagePool: the device has no memory left for a page");
    }
    return handle;
}

void DevicePagePool::recycle(CUmemGenericAllocationHandle handle) {
    if (handle == 0) return;
    ++pages_unmapped_;
    idle_.push_back(handle);
}

void DevicePagePool::trim() {
    DeviceGuard guard(device_);
    for (const auto handle : idle_) {
        driver_check(cuMemRelease(handle), "cuMemRelease");
        ++chunks_released_;
        --live_chunks_;
    }
    idle_.clear();
}

void DevicePagePool::release_all() {
    trim();
    live_chunks_ = 0;
}

void DevicePagePool::note_address_reserved(std::size_t bytes) { reserved_bytes_ += bytes; }

void DevicePagePool::note_address_released(std::size_t bytes) {
    reserved_bytes_ = bytes >= reserved_bytes_ ? 0 : reserved_bytes_ - bytes;
}

PagePoolStats DevicePagePool::stats() const {
    PagePoolStats out;
    out.chunk_bytes = chunk_bytes_;
    out.chunks_created = chunks_created_;
    out.chunks_released = chunks_released_;
    out.chunks_reused = chunks_reused_;
    out.pages_mapped = pages_mapped_;
    out.pages_unmapped = pages_unmapped_;
    out.live_chunks = live_chunks_;
    out.idle_chunks = idle_.size();
    out.live_bytes = live_chunks_ * chunk_bytes_;
    out.idle_bytes = idle_.size() * chunk_bytes_;
    out.mapped_bytes = out.live_bytes - out.idle_bytes;
    out.chunks_denied = chunks_denied_;
    out.peak_live_bytes = peak_live_chunks_ * chunk_bytes_;
    out.reserved_bytes = reserved_bytes_;
    return out;
}

// ---------------------------------------------------------------------------------------------
// PageMappedRows
// ---------------------------------------------------------------------------------------------

PageMappedRows::~PageMappedRows() { reset(); }

PageMappedRows::PageMappedRows(PageMappedRows&& other) noexcept { *this = std::move(other); }

PageMappedRows& PageMappedRows::operator=(PageMappedRows&& other) noexcept {
    if (this == &other) return *this;
    reset();
    device_ = other.device_;
    rows_ = other.rows_;
    row_bytes_ = other.row_bytes_;
    granularity_ = other.granularity_;
    pages_per_row_ = other.pages_per_row_;
    reserved_bytes_ = other.reserved_bytes_;
    base_ = other.base_;
    row_pages_ = std::move(other.row_pages_);
    handles_ = std::move(other.handles_);
    other.device_ = -1;
    other.rows_ = 0;
    other.row_bytes_ = 0;
    other.granularity_ = 0;
    other.pages_per_row_ = 0;
    other.reserved_bytes_ = 0;
    other.base_ = 0;
    other.row_pages_.clear();
    other.handles_.clear();
    return *this;
}

PageMappedRows PageMappedRows::reserve(int device, int rows, std::size_t row_bytes) {
    if (rows <= 0 || row_bytes == 0) {
        throw std::invalid_argument("PageMappedRows::reserve requires rows > 0 and row_bytes > 0");
    }
    const std::size_t granularity = device_page_granularity(device);
    if (row_bytes % granularity != 0) {
        throw std::invalid_argument("PageMappedRows::reserve requires row_bytes to be a whole " +
                                    std::to_string(granularity) + "-byte driver page, got " +
                                    std::to_string(row_bytes));
    }
    PageMappedRows out;
    out.device_ = device;
    out.rows_ = rows;
    out.row_bytes_ = row_bytes;
    out.granularity_ = granularity;
    out.pages_per_row_ = row_bytes / granularity;
    out.reserved_bytes_ = row_bytes * static_cast<std::size_t>(rows);

    DeviceGuard guard(device);
    driver_check(cuInit(0), "cuInit");
    driver_check(cuMemAddressReserve(&out.base_, out.reserved_bytes_, granularity, 0, 0),
                 "cuMemAddressReserve");
    // The range is the pool's to report: it is the one place that can say what a set of declared
    // windows costs in address space without anything walking the state that owns them.
    DevicePagePool::for_device(device).note_address_reserved(out.reserved_bytes_);
    out.row_pages_.assign(static_cast<std::size_t>(rows), 0);
    out.handles_.assign(static_cast<std::size_t>(rows) * out.pages_per_row_, 0);
    return out;
}

int PageMappedRows::grow_row(int row, std::size_t bytes, cudaStream_t stream) {
    if (row < 0 || row >= rows_) {
        throw std::out_of_range("PageMappedRows::grow_row: row out of range");
    }
    if (bytes == 0) return 0;
    const std::size_t granularity = granularity_;
    const std::size_t wanted =
        std::min<std::size_t>((bytes + granularity - 1) / granularity, pages_per_row_);
    const auto row_index = static_cast<std::size_t>(row);
    const std::size_t have = row_pages_[row_index];
    if (wanted <= have) return 0;

    DeviceGuard guard(device_);
    auto& pool = DevicePagePool::for_device(device_);
    const std::size_t handle_base = row_index * pages_per_row_;
    // Everything this call maps is undoable until it returns: a row whose mapping stops half way
    // claims an extent it cannot back, and the next kernel to walk it faults on a page that is
    // not there. A device that runs out mid-row therefore gets its pages back, not a partial row.
    auto unwind = [&](std::size_t mapped_here) {
        for (std::size_t undo = 0; undo < mapped_here; ++undo) {
            const CUdeviceptr address =
                base_ + row_index * row_bytes_ + (have + undo) * granularity;
            (void)cuMemUnmap(address, granularity);
            pool.recycle(handles_[handle_base + have + undo]);
            handles_[handle_base + have + undo] = 0;
        }
    };
    for (std::size_t page = have; page < wanted; ++page) {
        const CUdeviceptr address = base_ + row_index * row_bytes_ + page * granularity;
        const auto handle = pool.try_acquire();
        if (handle == 0) {
            unwind(page - have);
            throw DeviceOutOfMemory("PageMappedRows::grow_row: the device has no memory left");
        }
        if (cuMemMap(address, granularity, 0, handle, 0) != CUDA_SUCCESS) {
            pool.recycle(handle);
            unwind(page - have);
            throw std::runtime_error("PageMappedRows::grow_row: cuMemMap failed");
        }
        handles_[handle_base + page] = handle;
    }
    // One access window for the whole run: a page the driver will not let a kernel touch is not
    // a mapped page, and setting it per page triples the driver calls for no benefit.
    const CUdeviceptr run_base = base_ + row_index * row_bytes_ + have * granularity;
    set_access(run_base, (wanted - have) * granularity, device_);
    row_pages_[row_index] = static_cast<std::uint32_t>(wanted);

    // A recycled chunk holds the bytes the previous sequence left in it. Zeroing here is what
    // makes a page indistinguishable from a freshly created one, which is what keeps a masked
    // or uninitialised read neutral instead of showing another session's cache.
    const std::size_t zero_bytes = (wanted - have) * granularity;
    if (stream != nullptr) {
        cuda_check(cudaMemsetAsync(reinterpret_cast<void*>(run_base), 0, zero_bytes, stream),
                   "zero mapped page run");
    } else {
        cuda_check(cudaMemset(reinterpret_cast<void*>(run_base), 0, zero_bytes),
                   "zero mapped page run");
    }
    return static_cast<int>(wanted - have);
}

void PageMappedRows::release_row(int row, cudaStream_t stream) {
    if (base_ == 0) return;
    if (row < 0 || row >= rows_) {
        throw std::out_of_range("PageMappedRows::release_row: row out of range");
    }
    const auto row_index = static_cast<std::size_t>(row);
    const std::size_t mapped = row_pages_[row_index];
    if (mapped == 0) return;
    const std::size_t granularity = granularity_;

    // Whatever the caller queued against this row -- the copy that retired it, the memset that
    // cleared it -- is still addressed to these pages, and an unmap is not stream-ordered.
    if (stream != nullptr) {
        DeviceGuard guard(device_);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cuda_check(cudaStreamIsCapturing(stream, &capture), "release_row capture status");
        if (capture != cudaStreamCaptureStatusNone) {
            throw std::logic_error("cannot release mapped rows from a capturing stream");
        }
        cuda_check(cudaStreamSynchronize(stream), "release_row drain");
    }

    DeviceGuard guard(device_);
    auto& pool = DevicePagePool::for_device(device_);
    for (std::size_t page = 0; page < mapped; ++page) {
        const CUdeviceptr address = base_ + row_index * row_bytes_ + page * granularity;
        driver_check(cuMemUnmap(address, granularity), "cuMemUnmap");
        pool.recycle(handles_[row_index * pages_per_row_ + page]);
        handles_[row_index * pages_per_row_ + page] = 0;
    }
    row_pages_[row_index] = 0;
}

void PageMappedRows::release_all(cudaStream_t stream) {
    if (base_ == 0) return;
    for (int row = 0; row < rows_; ++row) {
        release_row(row, stream);
    }
}

void* PageMappedRows::row_base(int row) const noexcept {
    if (base_ == 0 || row < 0 || row >= rows_) return nullptr;
    return reinterpret_cast<void*>(base_ + static_cast<std::size_t>(row) * row_bytes_);
}

std::size_t PageMappedRows::row_mapped_bytes(int row) const noexcept {
    if (base_ == 0 || row < 0 || row >= rows_) return 0;
    return static_cast<std::size_t>(row_pages_[static_cast<std::size_t>(row)]) * granularity_;
}

std::size_t PageMappedRows::mapped_bytes() const noexcept {
    std::size_t total_pages = 0;
    for (const auto pages : row_pages_) {
        total_pages += pages;
    }
    return total_pages * granularity_;
}

bool PageMappedRows::row_fully_mapped(int row) const noexcept {
    if (base_ == 0 || row < 0 || row >= rows_) return false;
    return row_pages_[static_cast<std::size_t>(row)] == pages_per_row_;
}

void PageMappedRows::reset() noexcept {
    if (base_ == 0) return;
    release_all();
    // cuMemAddressFree is the one call here that is safe to attempt unconditionally: the range
    // carries no mapping left to detach.
    if (cuMemAddressFree(base_, reserved_bytes_) != CUDA_SUCCESS) {
        // A destructor cannot report this, and nothing downstream can act on it: the address
        // space is gone with the process either way.
    }
    // The pool already exists: `reserve` is what creates it, and only a reservation that
    // succeeded reaches here.
    DevicePagePool::for_device(device_).note_address_released(reserved_bytes_);
    base_ = 0;
    device_ = -1;
    rows_ = 0;
    row_bytes_ = 0;
    granularity_ = 0;
    pages_per_row_ = 0;
    reserved_bytes_ = 0;
    row_pages_.clear();
    handles_.clear();
}

}  // namespace homeengine::cuda

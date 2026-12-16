#include "homeengine/tensor.hpp"

#include <cuda_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace homeengine::cuda {

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

DeviceGuard::DeviceGuard(int device) {
    cuda_check(cudaGetDevice(&previous_), "cudaGetDevice");
    if (previous_ != device) {
        cuda_check(cudaSetDevice(device), "cudaSetDevice");
        changed_ = true;
    }
}

DeviceGuard::~DeviceGuard() {
    if (changed_) {
        cudaSetDevice(previous_);
    }
}

CudaStream::CudaStream(int device) : device_(device) {
    DeviceGuard guard(device_);
    cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
}

CudaStream::~CudaStream() {
    if (stream_ != nullptr) {
        DeviceGuard guard(device_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

CudaStream::CudaStream(CudaStream&& other) noexcept
    : device_(other.device_), stream_(other.stream_) {
    other.stream_ = nullptr;
}

CudaStream& CudaStream::operator=(CudaStream&& other) noexcept {
    if (this == &other) return *this;
    if (stream_ != nullptr) {
        DeviceGuard guard(device_);
        cudaStreamDestroy(stream_);
    }
    device_ = other.device_;
    stream_ = other.stream_;
    other.stream_ = nullptr;
    return *this;
}

void CudaStream::synchronize() const {
    if (stream_ == nullptr) return;
    DeviceGuard guard(device_);
    cuda_check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
}

CudaEvent::CudaEvent(int device) : device_(device) {
    DeviceGuard guard(device_);
    cuda_check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming), "cudaEventCreateWithFlags");
}

CudaEvent::~CudaEvent() {
    if (event_ != nullptr) {
        DeviceGuard guard(device_);
        cudaEventDestroy(event_);
        event_ = nullptr;
    }
}

CudaEvent::CudaEvent(CudaEvent&& other) noexcept
    : device_(other.device_), event_(other.event_) {
    other.event_ = nullptr;
}

CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept {
    if (this == &other) return *this;
    if (event_ != nullptr) {
        DeviceGuard guard(device_);
        cudaEventDestroy(event_);
    }
    device_ = other.device_;
    event_ = other.event_;
    other.event_ = nullptr;
    return *this;
}

void CudaEvent::record(cudaStream_t stream) const {
    DeviceGuard guard(device_);
    cuda_check(cudaEventRecord(event_, stream), "cudaEventRecord");
}

void CudaEvent::wait_on(cudaStream_t stream) const {
    DeviceGuard guard(device_);
    cuda_check(cudaStreamWaitEvent(stream, event_, 0), "cudaStreamWaitEvent");
}

void CudaEvent::synchronize() const {
    DeviceGuard guard(device_);
    cuda_check(cudaEventSynchronize(event_), "cudaEventSynchronize");
}

PinnedHostBuffer::PinnedHostBuffer(std::size_t bytes) {
    reserve(bytes);
}

PinnedHostBuffer::~PinnedHostBuffer() {
    reset();
}

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(other.data_), capacity_(other.capacity_) {
    other.data_ = nullptr;
    other.capacity_ = 0;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this == &other) return *this;
    reset();
    data_ = other.data_;
    capacity_ = other.capacity_;
    other.data_ = nullptr;
    other.capacity_ = 0;
    return *this;
}

void PinnedHostBuffer::reset() noexcept {
    if (data_ != nullptr) {
        cudaFreeHost(data_);
        data_ = nullptr;
        capacity_ = 0;
    }
}

void PinnedHostBuffer::reserve(std::size_t bytes) {
    if (bytes <= capacity_) return;
    reset();
    if (bytes == 0) return;
    cuda_check(cudaHostAlloc(&data_, bytes, cudaHostAllocDefault), "cudaHostAlloc");
    capacity_ = bytes;
}

std::size_t checked_tensor_bytes(safetensors::DType dtype,
                                 const std::vector<std::int64_t>& shape) {
    std::size_t elements = 1;
    for (std::int64_t dim : shape) {
        if (dim < 0) {
            throw std::invalid_argument("tensor shape dimension must be non-negative");
        }
        const auto udim = static_cast<std::size_t>(dim);
        if (udim != 0 && elements > std::numeric_limits<std::size_t>::max() / udim) {
            throw std::overflow_error("tensor element count overflows size_t");
        }
        elements *= udim;
    }
    const std::size_t elem_size = safetensors::dtype_size(dtype);
    if (elements != 0 && elem_size > std::numeric_limits<std::size_t>::max() / elements) {
        throw std::overflow_error("tensor byte size overflows size_t");
    }
    return elements * elem_size;
}

std::size_t TensorView::numel() const noexcept {
    std::size_t n = 1;
    for (std::int64_t d : shape) {
        n *= static_cast<std::size_t>(d);
    }
    return n;
}

DeviceTensor::DeviceTensor(BufferLease lease,
                           safetensors::DType dtype,
                           std::vector<std::int64_t> shape,
                           std::size_t byte_offset)
    : lease_(std::move(lease)),
      dtype_(dtype),
      shape_(std::move(shape)),
      byte_offset_(byte_offset),
      byte_size_(checked_tensor_bytes(dtype_, shape_)) {
    if (!lease_) {
        throw std::invalid_argument("DeviceTensor requires a valid BufferLease");
    }
    if (byte_offset_ > lease_.capacity() || byte_size_ > lease_.capacity() - byte_offset_) {
        throw std::invalid_argument("DeviceTensor byte range exceeds BufferLease capacity");
    }
}

DeviceTensor DeviceTensor::allocate(DeviceBufferPool& pool,
                                    safetensors::DType dtype,
                                    std::initializer_list<std::int64_t> shape) {
    return allocate(pool, dtype, std::vector<std::int64_t>(shape));
}

DeviceTensor DeviceTensor::allocate(DeviceBufferPool& pool,
                                    safetensors::DType dtype,
                                    std::vector<std::int64_t> shape) {
    const std::size_t bytes = checked_tensor_bytes(dtype, shape);
    auto lease = pool.acquire(bytes);
    return DeviceTensor(std::move(lease), dtype, std::move(shape), 0);
}

DeviceTensor DeviceTensor::borrow(void* address,
                                  int device,
                                  safetensors::DType dtype,
                                  std::vector<std::int64_t> shape) {
    if (address == nullptr) {
        throw std::invalid_argument("DeviceTensor::borrow requires a non-null address");
    }
    DeviceTensor out;
    out.borrowed_ = address;
    out.borrowed_device_ = device;
    out.dtype_ = dtype;
    out.shape_ = std::move(shape);
    out.byte_size_ = checked_tensor_bytes(dtype, out.shape_);
    return out;
}

void* DeviceTensor::data() noexcept {
    if (borrowed_) return borrowed_;
    return lease_ ? static_cast<std::byte*>(lease_.data()) + byte_offset_ : nullptr;
}

const void* DeviceTensor::data() const noexcept {
    if (borrowed_) return borrowed_;
    return lease_ ? static_cast<const std::byte*>(lease_.data()) + byte_offset_ : nullptr;
}

std::size_t DeviceTensor::numel() const noexcept {
    std::size_t n = 1;
    for (std::int64_t d : shape_) {
        n *= static_cast<std::size_t>(d);
    }
    return n;
}

TensorView DeviceTensor::view() const noexcept {
    return TensorView{
        borrowed_ ? borrowed_
                  : (lease_ ? static_cast<std::byte*>(const_cast<void*>(lease_.data())) + byte_offset_
                            : nullptr),
        borrowed_ ? borrowed_device_ : lease_.device(),
        dtype_,
        shape_,
        byte_size_,
    };
}

TensorView DeviceTensor::slice(std::size_t offset_bytes,
                                 safetensors::DType dtype,
                                 std::vector<std::int64_t> shape) const {
    const std::size_t req_bytes = checked_tensor_bytes(dtype, shape);
    if (offset_bytes > byte_size_ || req_bytes > byte_size_ - offset_bytes) {
        throw std::out_of_range("DeviceTensor::slice exceeds tensor byte_size");
    }
    return TensorView{
        static_cast<std::byte*>(const_cast<void*>(lease_.data())) + byte_offset_ + offset_bytes,
        lease_.device(),
        dtype,
        std::move(shape),
        req_bytes,
    };
}

void DeviceTensor::copy_from_host(const void* src, std::size_t bytes, cudaStream_t stream) {
    if (bytes > byte_size_) {
        throw std::invalid_argument("DeviceTensor::copy_from_host exceeds tensor size");
    }
    if (bytes == 0) return;
    DeviceGuard guard(lease_.device());
    lease_.wait_for_uses_on(stream);
    cuda_check(cudaMemcpyAsync(data(), src, bytes, cudaMemcpyHostToDevice, stream),
               "DeviceTensor::copy_from_host");
    lease_.record_use(stream);
}

void DeviceTensor::copy_to_host(void* dst, std::size_t bytes, cudaStream_t stream) const {
    if (bytes > byte_size_) {
        throw std::invalid_argument("DeviceTensor::copy_to_host exceeds tensor size");
    }
    if (bytes == 0) return;
    DeviceGuard guard(lease_.device());
    const_cast<BufferLease&>(lease_).wait_for_uses_on(stream);
    cuda_check(cudaMemcpyAsync(dst, data(), bytes, cudaMemcpyDeviceToHost, stream),
               "DeviceTensor::copy_to_host");
    const_cast<BufferLease&>(lease_).record_use(stream);
}

void DeviceTensor::zero_async(cudaStream_t stream) {
    if (byte_size_ == 0) return;
    DeviceGuard guard(lease_.device());
    lease_.wait_for_uses_on(stream);
    cuda_check(cudaMemsetAsync(data(), 0, byte_size_, stream), "DeviceTensor::zero_async");
    lease_.record_use(stream);
}

}  // namespace homeengine::cuda

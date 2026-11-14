# CUDA buffer pool

`homeengine::cuda::DeviceBufferPool` is a fixed-capacity pool bound to one CUDA
device ordinal. Construct one pool per GPU and pass the capacities to allocate
up front:

```cpp
homeengine::cuda::DeviceBufferPool gpu0(0, {8ULL << 20, 64ULL << 20});
homeengine::cuda::DeviceBufferPool gpu1(1, {8ULL << 20, 64ULL << 20});

auto buffer = gpu0.acquire(6ULL << 20);  // Reuses the 8 MiB block.
void* pointer = buffer.data();
```

`acquire()` selects the smallest free block that meets the requested capacity.
It never calls a CUDA allocation API; it throws if no preallocated block is
available. A `BufferLease` is move-only and reports its owner device and full
capacity. Keep the lease alive until all CUDA work using its pointer has
completed, including work submitted to other streams. Destroying the pool
releases its allocations when its last outstanding lease is also destroyed.
The caller remains responsible for setting the correct current device before
launching work that uses the pointer.

## Allocation API microbenchmark

Run the host-side microbenchmark on both cards with:

```bash
homeengine bench-memory
```

Measured on two NVIDIA GeForce RTX 3090 GPUs with CUDA Toolkit 13.4.92. Each
sample uses `std::chrono::steady_clock` to time the host API calls for a 1 MiB
buffer; no GPU work is enqueued. The direct path measures repeated
`cudaMalloc` + `cudaFree` pairs after 10 warmups. The pool path measures
`acquire` + lease destruction after one eager preallocation. Results are medians
of 101 samples, and break-even estimates amortize the measured pool
preallocation latency over the median per-reuse time saved.

| GPU | `cudaMalloc` + `cudaFree` | Pool acquire + release | Eager preallocation | Estimated break-even |
| --- | ---: | ---: | ---: | ---: |
| RTX 3090 0 | 0.99 us | 0.03 us | 0.06 ms | 58 reuses |
| RTX 3090 1 | 1.09 us | 0.04 us | 0.05 ms | 52 reuses |

These are warmed host API measurements for this hardware/runtime and one
allocation size. They do not measure inference throughput, device execution,
or the cost under concurrent GPU work.

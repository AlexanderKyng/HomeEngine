#include "homeengine/huam/backends/kvarn_storage.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace homeengine::huam::backends {
namespace {

__global__ void store_page_slot(std::int32_t *entry, std::int32_t value) {
  *entry = value;
}

class CudaDeviceGuard {
public:
  explicit CudaDeviceGuard(int target_device) noexcept {
    status_ = cudaGetDevice(&previous_device_);
    if (status_ != cudaSuccess) {
      return;
    }
    if (previous_device_ != target_device) {
      status_ = cudaSetDevice(target_device);
      if (status_ == cudaSuccess) {
        changed_ = true;
      }
    }
  }

  ~CudaDeviceGuard() {
    if (changed_) {
      (void)cudaSetDevice(previous_device_);
    }
  }

  CudaDeviceGuard(const CudaDeviceGuard &) = delete;
  CudaDeviceGuard &operator=(const CudaDeviceGuard &) = delete;

  [[nodiscard]] cudaError_t status() const noexcept { return status_; }

private:
  int previous_device_ = 0;
  bool changed_ = false;
  cudaError_t status_ = cudaSuccess;
};

void check_cuda_throw(cudaError_t status, const char *op) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(op) + ": " +
                             cudaGetErrorString(status));
  }
}

std::size_t checked_product(std::initializer_list<std::size_t> factors,
                            const char *what) {
  std::size_t result = 1;
  for (const std::size_t factor : factors) {
    if (factor != 0 &&
        result > std::numeric_limits<std::size_t>::max() / factor) {
      throw std::overflow_error(what);
    }
    result *= factor;
  }
  return result;
}

void validate_order_permutation(const std::vector<std::uint32_t> &order,
                                std::uint32_t capacity,
                                const char *field_name) {
  if (order.empty()) {
    return;
  }
  if (order.size() != capacity) {
    throw std::invalid_argument(std::string(field_name) +
                                " length must match capacity");
  }
  std::vector<std::uint8_t> seen(capacity, 0);
  for (const std::uint32_t id : order) {
    if (id >= capacity || seen[id] != 0) {
      throw std::invalid_argument(std::string(field_name) +
                                  " must be a bijection of [0, capacity)");
    }
    seen[id] = 1;
  }
}

KvarnLayoutGeometry compute_geometry(const KvarnShardConfig &cfg) {
  KvarnLayoutGeometry geom{};
  geom.page_size = cfg.page_size;
  geom.head_dim = cfg.head_dim;
  geom.num_kv_heads = cfg.num_kv_heads;
  geom.k_bits = cfg.k_bits;
  geom.v_bits = cfg.v_bits;
  geom.has_tail_k_pool =
      (cfg.bf16_slot_capacity > 0) && cfg.allocate_tail_k_pool;
  geom.page_capacity = cfg.page_capacity;
  geom.bf16_slot_capacity = cfg.bf16_slot_capacity;

  // K4 reference keeps identical 128 * 256 byte stride in d_k_data to match
  // KvarnPagedKvCache.
  geom.k_data_tile_bytes =
      checked_product({static_cast<std::size_t>(cfg.page_size),
                       static_cast<std::size_t>(cfg.head_dim)},
                      "KVarN k_data_tile_bytes overflow");
  geom.k_data_logical_tile_bytes =
      (cfg.k_bits == 4) ? (geom.k_data_tile_bytes / 2) : geom.k_data_tile_bytes;
  geom.k_meta_tile_bytes = sizeof(runtime::KvarnKTileMeta);
  geom.v_data_tile_bytes =
      checked_product({static_cast<std::size_t>(cfg.page_size),
                       static_cast<std::size_t>(kKvarnV2BytesPerToken)},
                      "KVarN v_data_tile_bytes overflow");
  geom.v_meta_tile_bytes = sizeof(runtime::KvarnV2TileMeta);
  geom.bf16_tile_bytes = checked_product(
      {static_cast<std::size_t>(cfg.page_size),
       static_cast<std::size_t>(cfg.head_dim), sizeof(std::uint16_t)},
      "KVarN bf16_tile_bytes overflow");

  const auto heads = static_cast<std::size_t>(cfg.num_kv_heads);
  geom.k_data_page_bytes = checked_product({heads, geom.k_data_tile_bytes},
                                           "KVarN k_data_page_bytes");
  geom.k_meta_page_bytes = checked_product({heads, geom.k_meta_tile_bytes},
                                           "KVarN k_meta_page_bytes");
  geom.v_data_page_bytes = checked_product({heads, geom.v_data_tile_bytes},
                                           "KVarN v_data_page_bytes");
  geom.v_meta_page_bytes = checked_product({heads, geom.v_meta_tile_bytes},
                                           "KVarN v_meta_page_bytes");
  geom.total_page_bytes = geom.k_data_page_bytes + geom.k_meta_page_bytes +
                          geom.v_data_page_bytes + geom.v_meta_page_bytes;

  geom.tail_v_slot_bytes =
      checked_product({heads, geom.bf16_tile_bytes}, "KVarN tail_v_slot_bytes");
  geom.tail_k_slot_bytes = geom.has_tail_k_pool ? geom.tail_v_slot_bytes : 0;
  geom.total_bf16_slot_bytes = geom.tail_v_slot_bytes + geom.tail_k_slot_bytes;

  const auto pages = static_cast<std::size_t>(cfg.page_capacity);
  const auto bf16_slots = static_cast<std::size_t>(cfg.bf16_slot_capacity);
  geom.total_k_data_bytes = checked_product({pages, geom.k_data_page_bytes},
                                            "KVarN total_k_data_bytes");
  geom.total_k_meta_bytes = checked_product({pages, geom.k_meta_page_bytes},
                                            "KVarN total_k_meta_bytes");
  geom.total_v_data_bytes = checked_product({pages, geom.v_data_page_bytes},
                                            "KVarN total_v_data_bytes");
  geom.total_v_meta_bytes = checked_product({pages, geom.v_meta_page_bytes},
                                            "KVarN total_v_meta_bytes");
  geom.total_tail_v_pool_bytes = checked_product(
      {bf16_slots, geom.tail_v_slot_bytes}, "KVarN total_tail_v_pool_bytes");
  geom.total_tail_k_pool_bytes = checked_product(
      {bf16_slots, geom.tail_k_slot_bytes}, "KVarN total_tail_k_pool_bytes");
  geom.total_page_to_pool_slot_bytes = checked_product(
      {pages, sizeof(std::int32_t)}, "KVarN total_page_to_pool_slot_bytes");

  geom.total_vram_bytes = geom.total_k_data_bytes + geom.total_k_meta_bytes +
                          geom.total_v_data_bytes + geom.total_v_meta_bytes +
                          geom.total_tail_v_pool_bytes +
                          geom.total_tail_k_pool_bytes +
                          geom.total_page_to_pool_slot_bytes;
  return geom;
}

class FailClosedMissingFence final : public ExecutionFence {
public:
  explicit FailClosedMissingFence(DeviceLocation loc) noexcept : loc_(loc) {}

  [[nodiscard]] FencePollResult poll() noexcept override {
    return FencePollResult{FencePollStatus::Error, -1, loc_};
  }

  [[nodiscard]] DeviceLocation location() const noexcept override {
    return loc_;
  }

private:
  DeviceLocation loc_;
};

// Owns real CUDA device allocations and host mirror state for a single
// (layer_index, device_id) shard.
struct KvarnLayerArena {
  KvarnLayerArena(std::uint32_t idx, KvarnShardConfig cfg)
      : shard_index(idx), config(std::move(cfg)),
        geometry(compute_geometry(config)),
        page_allocated(config.page_capacity, 0),
        page_states(config.page_capacity, KvarnPagePhysicalState::Free),
        bound_bf16_slot(config.page_capacity, -1),
        device_slot_map_dirty(config.page_capacity, 0),
        bf16_allocated(config.bf16_slot_capacity, 0),
        bf16_bound_page(config.bf16_slot_capacity, -1) {
    free_pages.reserve(config.page_capacity);
    if (config.page_allocation_order.empty()) {
      for (std::uint32_t p = config.page_capacity; p > 0; --p) {
        free_pages.push_back(p - 1);
      }
    } else {
      for (auto it = config.page_allocation_order.rbegin();
           it != config.page_allocation_order.rend(); ++it) {
        free_pages.push_back(*it);
      }
    }

    if (config.bf16_slot_capacity > 0) {
      free_bf16_slots.reserve(config.bf16_slot_capacity);
      if (config.bf16_slot_allocation_order.empty()) {
        for (std::uint32_t s = config.bf16_slot_capacity; s > 0; --s) {
          free_bf16_slots.push_back(s - 1);
        }
      } else {
        for (auto it = config.bf16_slot_allocation_order.rbegin();
             it != config.bf16_slot_allocation_order.rend(); ++it) {
          free_bf16_slots.push_back(*it);
        }
      }
    }

    CudaDeviceGuard guard(config.device_id);
    check_cuda_throw(guard.status(), "CudaDeviceGuard(KvarnLayerArena)");
    try {
      check_cuda_throw(cudaMalloc(reinterpret_cast<void **>(&d_k_data),
                                  geometry.total_k_data_bytes),
                       "cudaMalloc(Kvarn d_k_data)");
      check_cuda_throw(cudaMalloc(reinterpret_cast<void **>(&d_k_meta),
                                  geometry.total_k_meta_bytes),
                       "cudaMalloc(Kvarn d_k_meta)");
      check_cuda_throw(cudaMalloc(reinterpret_cast<void **>(&d_v_data),
                                  geometry.total_v_data_bytes),
                       "cudaMalloc(Kvarn d_v_data)");
      check_cuda_throw(cudaMalloc(reinterpret_cast<void **>(&d_v_meta),
                                  geometry.total_v_meta_bytes),
                       "cudaMalloc(Kvarn d_v_meta)");
      check_cuda_throw(
          cudaMalloc(reinterpret_cast<void **>(&d_page_to_pool_slot),
                     geometry.total_page_to_pool_slot_bytes),
          "cudaMalloc(Kvarn d_page_to_pool_slot)");
      check_cuda_throw(cudaMemset(d_page_to_pool_slot, 0xff,
                                  geometry.total_page_to_pool_slot_bytes),
                       "cudaMemset(Kvarn d_page_to_pool_slot)");

      if (geometry.total_tail_v_pool_bytes > 0) {
        check_cuda_throw(cudaMalloc(reinterpret_cast<void **>(&d_tail_v_pool),
                                    geometry.total_tail_v_pool_bytes),
                         "cudaMalloc(Kvarn d_tail_v_pool)");
      }
      if (geometry.total_tail_k_pool_bytes > 0) {
        check_cuda_throw(cudaMalloc(reinterpret_cast<void **>(&d_tail_k_pool),
                                    geometry.total_tail_k_pool_bytes),
                         "cudaMalloc(Kvarn d_tail_k_pool)");
      }

      check_cuda_throw(
          cudaHostAlloc(reinterpret_cast<void **>(&h_page_to_pool_slot),
                        geometry.total_page_to_pool_slot_bytes,
                        cudaHostAllocDefault),
          "cudaHostAlloc(Kvarn h_page_to_pool_slot)");
      std::fill(h_page_to_pool_slot, h_page_to_pool_slot + config.page_capacity,
                -1);

    } catch (...) {
      free_buffers();
      throw;
    }
  }

  ~KvarnLayerArena() noexcept { free_buffers(); }

  KvarnLayerArena(const KvarnLayerArena &) = delete;
  KvarnLayerArena &operator=(const KvarnLayerArena &) = delete;

  void free_buffers() noexcept {
    CudaDeviceGuard guard(config.device_id);
    if (guard.status() == cudaSuccess) {
      if (d_k_data != nullptr)
        (void)cudaFree(d_k_data);
      if (d_k_meta != nullptr)
        (void)cudaFree(d_k_meta);
      if (d_v_data != nullptr)
        (void)cudaFree(d_v_data);
      if (d_v_meta != nullptr)
        (void)cudaFree(d_v_meta);
      if (d_tail_v_pool != nullptr)
        (void)cudaFree(d_tail_v_pool);
      if (d_tail_k_pool != nullptr)
        (void)cudaFree(d_tail_k_pool);
      if (d_page_to_pool_slot != nullptr)
        (void)cudaFree(d_page_to_pool_slot);
    }
    if (h_page_to_pool_slot != nullptr)
      (void)cudaFreeHost(h_page_to_pool_slot);

    d_k_data = nullptr;
    d_k_meta = nullptr;
    d_v_data = nullptr;
    d_v_meta = nullptr;
    d_tail_v_pool = nullptr;
    d_tail_k_pool = nullptr;
    d_page_to_pool_slot = nullptr;
    h_page_to_pool_slot = nullptr;
  }

  [[nodiscard]] Status
  write_slot_map_async_locked(std::uint32_t phys_page, std::int32_t slot_val,
                              cudaStream_t stream) noexcept {
    if (phys_page >= config.page_capacity || d_page_to_pool_slot == nullptr ||
        h_page_to_pool_slot == nullptr) {
      return Status::InvalidArgument;
    }
    CudaDeviceGuard guard(config.device_id);
    if (guard.status() != cudaSuccess) {
      return Status::PoolBackendError;
    }
    store_page_slot<<<1, 1, 0, stream>>>(d_page_to_pool_slot + phys_page,
                                         slot_val);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
      return Status::PoolBackendError;
    }
    h_page_to_pool_slot[phys_page] = slot_val;
    device_slot_map_dirty[phys_page] = 0;
    return Status::Ok;
  }

  std::uint32_t shard_index = 0;
  KvarnShardConfig config;
  KvarnLayoutGeometry geometry;

  std::int8_t *d_k_data = nullptr;
  runtime::KvarnKTileMeta *d_k_meta = nullptr;
  std::uint8_t *d_v_data = nullptr;
  runtime::KvarnV2TileMeta *d_v_meta = nullptr;
  std::uint16_t *d_tail_v_pool = nullptr;
  std::uint16_t *d_tail_k_pool = nullptr;
  std::int32_t *d_page_to_pool_slot = nullptr;

  std::int32_t *h_page_to_pool_slot = nullptr;

  mutable std::mutex mutex;
  std::vector<std::uint32_t> free_pages;
  std::vector<std::uint8_t> page_allocated;
  std::vector<KvarnPagePhysicalState> page_states;
  std::vector<std::int32_t> bound_bf16_slot;
  std::vector<std::uint8_t> device_slot_map_dirty;

  std::vector<std::uint32_t> free_bf16_slots;
  std::vector<std::uint8_t> bf16_allocated;
  std::vector<std::int32_t> bf16_bound_page;
};

class KvarnPageResourcePool final : public IResourcePool {
public:
  explicit KvarnPageResourcePool(std::shared_ptr<KvarnLayerArena> arena)
      : arena_(std::move(arena)),
        descriptor_{kInvalidPoolId,
                    {MemoryTier::GpuDevice, arena_->config.device_id},
                    arena_->geometry.total_page_bytes,
                    arena_->config.page_capacity,
                    ResourceGranularity::tokens(arena_->config.page_size),
                    kKvarnPagePoolBackendTag} {}

  [[nodiscard]] const PoolDescriptor &descriptor() const noexcept override {
    return descriptor_;
  }

  [[nodiscard]] PoolStatus
  reserve(ReservedPhysicalSlot &out_slot) noexcept override {
    std::lock_guard lock(arena_->mutex);
    if (arena_->free_pages.empty()) {
      return PoolStatus::Exhausted;
    }
    const std::uint32_t page_id = arena_->free_pages.back();
    arena_->free_pages.pop_back();
    arena_->page_allocated[page_id] = 1;
    arena_->page_states[page_id] = KvarnPagePhysicalState::AllocatedUnbound;
    arena_->bound_bf16_slot[page_id] = -1;

    out_slot.physical_id = page_id;
    out_slot.byte_size = arena_->geometry.total_page_bytes;
    // A page spans four independent allocations; resolve its component
    // addresses through KvarnStorageAdapter instead of publishing a false
    // contiguous span.
    out_slot.address = 0;
    out_slot.backend_error_code = 0;
    return PoolStatus::Ok;
  }

  // Host-only O(1) release: never touches CUDA inside
  // HuamBlockManager::reclaim_ready_blocks().
  [[nodiscard]] PoolStatus
  release(PhysicalSlotId physical_id) noexcept override {
    if (physical_id == kInvalidPhysicalSlotId ||
        physical_id >= arena_->config.page_capacity) {
      return PoolStatus::InvalidSlot;
    }
    const auto page_id = static_cast<std::uint32_t>(physical_id);
    std::lock_guard lock(arena_->mutex);
    if (arena_->page_allocated[page_id] == 0) {
      return PoolStatus::InvalidSlot;
    }
    if (arena_->h_page_to_pool_slot != nullptr &&
        arena_->h_page_to_pool_slot[page_id] != -1) {
      arena_->device_slot_map_dirty[page_id] = 1;
      arena_->h_page_to_pool_slot[page_id] = -1;
    }
    const std::int32_t prev_slot = arena_->bound_bf16_slot[page_id];
    if (prev_slot >= 0 &&
        static_cast<std::uint32_t>(prev_slot) <
            arena_->config.bf16_slot_capacity &&
        arena_->bf16_bound_page[static_cast<std::size_t>(prev_slot)] ==
            static_cast<std::int32_t>(page_id)) {
      arena_->bf16_bound_page[static_cast<std::size_t>(prev_slot)] = -1;
    }
    arena_->bound_bf16_slot[page_id] = -1;
    arena_->page_states[page_id] = KvarnPagePhysicalState::Free;
    arena_->page_allocated[page_id] = 0;
    arena_->free_pages.push_back(page_id);
    return PoolStatus::Ok;
  }

  [[nodiscard]] std::uint32_t available_slots() const noexcept override {
    std::lock_guard lock(arena_->mutex);
    return static_cast<std::uint32_t>(arena_->free_pages.size());
  }

  [[nodiscard]] std::uint32_t total_slots() const noexcept override {
    return arena_->config.page_capacity;
  }

private:
  std::shared_ptr<KvarnLayerArena> arena_;
  PoolDescriptor descriptor_;
};

class KvarnBf16SlotResourcePool final : public IResourcePool {
public:
  explicit KvarnBf16SlotResourcePool(std::shared_ptr<KvarnLayerArena> arena)
      : arena_(std::move(arena)),
        descriptor_{kInvalidPoolId,
                    {MemoryTier::GpuDevice, arena_->config.device_id},
                    arena_->geometry.total_bf16_slot_bytes,
                    arena_->config.bf16_slot_capacity,
                    ResourceGranularity::tokens(arena_->config.page_size),
                    kKvarnBf16PoolBackendTag} {}

  [[nodiscard]] const PoolDescriptor &descriptor() const noexcept override {
    return descriptor_;
  }

  [[nodiscard]] PoolStatus
  reserve(ReservedPhysicalSlot &out_slot) noexcept override {
    std::lock_guard lock(arena_->mutex);
    if (arena_->free_bf16_slots.empty()) {
      return PoolStatus::Exhausted;
    }
    const std::uint32_t slot_id = arena_->free_bf16_slots.back();
    arena_->free_bf16_slots.pop_back();
    arena_->bf16_allocated[slot_id] = 1;
    arena_->bf16_bound_page[slot_id] = -1;

    out_slot.physical_id = slot_id;
    out_slot.byte_size = arena_->geometry.total_bf16_slot_bytes;
    out_slot.address = reinterpret_cast<std::uintptr_t>(
        arena_->d_tail_v_pool +
        static_cast<std::size_t>(slot_id) *
            (static_cast<std::size_t>(arena_->config.num_kv_heads) *
             kKvarnPageTokens * kKvarnHeadDim));
    out_slot.backend_error_code = 0;
    return PoolStatus::Ok;
  }

  [[nodiscard]] PoolStatus
  release(PhysicalSlotId physical_id) noexcept override {
    if (physical_id == kInvalidPhysicalSlotId ||
        physical_id >= arena_->config.bf16_slot_capacity) {
      return PoolStatus::InvalidSlot;
    }
    const auto slot_id = static_cast<std::uint32_t>(physical_id);
    std::lock_guard lock(arena_->mutex);
    if (arena_->bf16_allocated[slot_id] == 0) {
      return PoolStatus::InvalidSlot;
    }
    arena_->bf16_bound_page[slot_id] = -1;
    arena_->bf16_allocated[slot_id] = 0;
    arena_->free_bf16_slots.push_back(slot_id);
    return PoolStatus::Ok;
  }

  [[nodiscard]] std::uint32_t available_slots() const noexcept override {
    std::lock_guard lock(arena_->mutex);
    return static_cast<std::uint32_t>(arena_->free_bf16_slots.size());
  }

  [[nodiscard]] std::uint32_t total_slots() const noexcept override {
    return arena_->config.bf16_slot_capacity;
  }

private:
  std::shared_ptr<KvarnLayerArena> arena_;
  PoolDescriptor descriptor_;
};

[[nodiscard]] Status
copy_block_resources(const HuamBlockManager &manager, BlockHandle handle,
                     std::vector<PhysicalResource> &out_resources) {
  std::array<PhysicalResource, 64> stack_buf{};
  std::size_t count = 0;
  Status st = manager.copy_resources(handle, stack_buf, count);
  if (st == Status::Ok) {
    out_resources.assign(stack_buf.begin(),
                         stack_buf.begin() +
                             static_cast<std::ptrdiff_t>(count));
    return Status::Ok;
  }
  if (st == Status::InvalidArgument && count > stack_buf.size()) {
    out_resources.resize(count);
    st = manager.copy_resources(handle, out_resources, count);
    if (st == Status::Ok) {
      out_resources.resize(count);
    }
    return st;
  }
  return st;
}

[[nodiscard]] std::optional<PhysicalResource>
find_matching_resource(std::span<const PhysicalResource> resources,
                       PoolId expected_pool_id, KvarnResourceRole role,
                       std::uint32_t shard_index) noexcept {
  const auto role_tag = static_cast<std::uint32_t>(role);
  for (const PhysicalResource &res : resources) {
    if (res.pool_id == expected_pool_id && res.role_tag == role_tag &&
        res.subresource_index == shard_index) {
      return res;
    }
  }
  return std::nullopt;
}

} // namespace

const char *
kvarn_page_physical_state_name(KvarnPagePhysicalState state) noexcept {
  switch (state) {
  case KvarnPagePhysicalState::Free:
    return "Free";
  case KvarnPagePhysicalState::AllocatedUnbound:
    return "AllocatedUnbound";
  case KvarnPagePhysicalState::Bf16Resident:
    return "Bf16Resident";
  case KvarnPagePhysicalState::FlushingToV2:
    return "FlushingToV2";
  case KvarnPagePhysicalState::QuantizedV2:
    return "QuantizedV2";
  }
  return "Unknown";
}

KvarnStorageConfig KvarnStorageConfig::make_uniform(
    std::span<const std::uint32_t> layer_indices,
    std::span<const int> device_ids, std::uint32_t num_kv_heads,
    std::uint32_t page_capacity, std::uint32_t bf16_slot_capacity,
    std::uint32_t k_bits, bool protect_k_sink_tail, bool allocate_tail_k_pool) {
  KvarnStorageConfig cfg;
  cfg.shards.reserve(layer_indices.size() * device_ids.size());
  for (const std::uint32_t layer : layer_indices) {
    for (const int dev : device_ids) {
      KvarnShardConfig shard{};
      shard.layer_index = layer;
      shard.device_id = dev;
      shard.num_kv_heads = num_kv_heads;
      shard.page_capacity = page_capacity;
      shard.bf16_slot_capacity = bf16_slot_capacity;
      shard.k_bits = k_bits;
      shard.protect_k_sink_tail = protect_k_sink_tail;
      shard.allocate_tail_k_pool = allocate_tail_k_pool;
      cfg.shards.push_back(std::move(shard));
    }
  }
  return cfg;
}

KvarnScopedBlockUse::~KvarnScopedBlockUse() {
  if (held_) {
    (void)release();
  }
}

KvarnScopedBlockUse::KvarnScopedBlockUse(KvarnScopedBlockUse &&other) noexcept
    : manager_(other.manager_), handle_(other.handle_), held_(other.held_),
      work_submitted_(other.work_submitted_),
      missing_fence_fault_(other.missing_fence_fault_),
      fences_(std::move(other.fences_)) {
  other.manager_ = nullptr;
  other.handle_ = {};
  other.held_ = false;
  other.work_submitted_ = false;
  other.missing_fence_fault_ = false;
}

KvarnScopedBlockUse &
KvarnScopedBlockUse::operator=(KvarnScopedBlockUse &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  if (held_) {
    (void)release();
  }
  manager_ = other.manager_;
  handle_ = other.handle_;
  held_ = other.held_;
  work_submitted_ = other.work_submitted_;
  missing_fence_fault_ = other.missing_fence_fault_;
  fences_ = std::move(other.fences_);

  other.manager_ = nullptr;
  other.handle_ = {};
  other.held_ = false;
  other.work_submitted_ = false;
  other.missing_fence_fault_ = false;
  return *this;
}

Status KvarnScopedBlockUse::acquire_shared(HuamBlockManager &manager,
                                           BlockHandle handle) {
  if (held_) {
    return Status::IllegalTransition;
  }
  const Status st = manager.retain(handle);
  if (st != Status::Ok) {
    return st;
  }
  manager_ = &manager;
  handle_ = handle;
  held_ = true;
  work_submitted_ = false;
  missing_fence_fault_ = false;
  fences_.clear();
  return Status::Ok;
}

void KvarnScopedBlockUse::mark_work_submitted() noexcept {
  if (held_) {
    work_submitted_ = true;
  }
}

void KvarnScopedBlockUse::add_fence(std::shared_ptr<ExecutionFence> fence) {
  if (!held_) {
    return;
  }
  work_submitted_ = true;
  if (!fence) {
    missing_fence_fault_ = true;
    return;
  }
  fences_.push_back(std::move(fence));
}

void KvarnScopedBlockUse::record_stream(CudaFencePool &fence_pool,
                                        int device_id, cudaStream_t stream,
                                        CudaEventQueryFn query_fn) {
  if (!held_) {
    return;
  }
  work_submitted_ = true;
  fences_.push_back(fence_pool.record(device_id, stream, query_fn));
}

Status KvarnScopedBlockUse::release() {
  if (!held_ || manager_ == nullptr) {
    return Status::Ok;
  }
  std::shared_ptr<ExecutionFence> final_fence;
  if (missing_fence_fault_ || (work_submitted_ && fences_.empty())) {
    final_fence = std::make_shared<FailClosedMissingFence>(
        DeviceLocation{MemoryTier::GpuDevice, 0});
  } else if (fences_.size() == 1) {
    final_fence = std::move(fences_.front());
  } else if (fences_.size() > 1) {
    const DeviceLocation loc = fences_.front()->location();
    final_fence =
        std::make_shared<AggregateExecutionFence>(std::move(fences_), loc);
  }

  HuamBlockManager *mgr = manager_;
  const BlockHandle h = handle_;
  manager_ = nullptr;
  handle_ = {};
  held_ = false;
  work_submitted_ = false;
  missing_fence_fault_ = false;
  fences_.clear();
  return mgr->release(h, std::move(final_fence));
}

struct KvarnStorageAdapter::Impl {
  struct ShardSlot {
    std::shared_ptr<KvarnLayerArena> arena;
    std::shared_ptr<KvarnPageResourcePool> page_pool;
    std::shared_ptr<KvarnBf16SlotResourcePool> bf16_pool;
    PoolId page_pool_id = kInvalidPoolId;
    PoolId bf16_pool_id = kInvalidPoolId;
  };

  explicit Impl(KvarnStorageConfig cfg) {
    if (cfg.shards.empty()) {
      throw std::invalid_argument(
          "KvarnStorageAdapter requires at least one shard");
    }
    int device_count = 0;
    check_cuda_throw(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");

    std::unordered_set<std::uint64_t> seen_layer_device;
    shards.reserve(cfg.shards.size());
    for (std::uint32_t i = 0; i < cfg.shards.size(); ++i) {
      const KvarnShardConfig &sc = cfg.shards[i];
      if (sc.device_id < 0 || sc.device_id >= device_count) {
        throw std::invalid_argument("KvarnShardConfig device_id out of range");
      }
      if (sc.num_kv_heads == 0 || sc.page_capacity == 0 ||
          sc.page_size != kKvarnPageTokens || sc.head_dim != kKvarnHeadDim ||
          (sc.k_bits != 8 && sc.k_bits != 4) || sc.v_bits != kKvarnV2Bits) {
        throw std::invalid_argument(
            "KvarnShardConfig parameters are invalid or unsupported by KVarN");
      }
      if (sc.bf16_slot_capacity > 0 &&
          (sc.k_bits == 4 || sc.protect_k_sink_tail) &&
          !sc.allocate_tail_k_pool) {
        throw std::invalid_argument(
            "KvarnShardConfig requires allocate_tail_k_pool=true when "
            "k_bits==4 or protect_k_sink_tail==true");
      }
      validate_order_permutation(sc.page_allocation_order, sc.page_capacity,
                                 "page_allocation_order");
      validate_order_permutation(sc.bf16_slot_allocation_order,
                                 sc.bf16_slot_capacity,
                                 "bf16_slot_allocation_order");

      const std::uint64_t key =
          (static_cast<std::uint64_t>(sc.layer_index) << 32) |
          static_cast<std::uint32_t>(sc.device_id);
      if (!seen_layer_device.insert(key).second) {
        throw std::invalid_argument(
            "Duplicate (layer_index, device_id) shard in KvarnStorageConfig");
      }

      auto arena = std::make_shared<KvarnLayerArena>(i, sc);
      ShardSlot slot{};
      slot.page_pool = std::make_shared<KvarnPageResourcePool>(arena);
      if (sc.bf16_slot_capacity > 0) {
        slot.bf16_pool = std::make_shared<KvarnBf16SlotResourcePool>(arena);
      }
      slot.arena = std::move(arena);
      shards.push_back(std::move(slot));
    }
    view_resource_scratch.resize(shards.size() * 2);

    // Compute deterministic format & topology tags across shards while keeping
    // HUAM core opaque.
    format_signature = 0x4B56524E30303031ULL;
    topology_signature =
        0x544F504F00000000ULL ^ static_cast<std::uint64_t>(shards.size());
    for (const auto &s : shards) {
      const auto &c = s.arena->config;
      format_signature ^= (static_cast<std::uint64_t>(c.k_bits) << 8) |
                          (static_cast<std::uint64_t>(c.v_bits) << 16) |
                          (static_cast<std::uint64_t>(c.page_size) << 24) |
                          (static_cast<std::uint64_t>(c.head_dim) << 36) |
                          (c.protect_k_sink_tail ? (1ULL << 48) : 0ULL);
      format_signature = (format_signature << 7) | (format_signature >> 57);

      topology_signature ^= (static_cast<std::uint64_t>(c.layer_index) << 32) ^
                            (static_cast<std::uint64_t>(c.device_id) << 16) ^
                            static_cast<std::uint64_t>(c.num_kv_heads);
      topology_signature =
          (topology_signature << 11) | (topology_signature >> 53);
    }
  }

  const ShardSlot &shard_at(std::uint32_t shard_index) const {
    if (shard_index >= shards.size()) {
      throw std::out_of_range("KvarnStorageAdapter shard_index out of range");
    }
    return shards[shard_index];
  }

  std::vector<ShardSlot> shards;
  mutable std::mutex view_resource_mutex;
  mutable std::vector<PhysicalResource> view_resource_scratch;
  HuamBlockManager *registered_manager = nullptr;
  bool registered = false;
  std::uint64_t format_signature = 0;
  std::uint64_t topology_signature = 0;
};

KvarnStorageAdapter::KvarnStorageAdapter(KvarnStorageConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

KvarnStorageAdapter::~KvarnStorageAdapter() = default;
KvarnStorageAdapter::KvarnStorageAdapter(KvarnStorageAdapter &&) noexcept =
    default;
KvarnStorageAdapter &
KvarnStorageAdapter::operator=(KvarnStorageAdapter &&) noexcept = default;

Status KvarnStorageAdapter::register_with(HuamBlockManager &manager) {
  if (impl_->registered) {
    return impl_->registered_manager == &manager ? Status::Ok
                                                 : Status::IllegalTransition;
  }
  if (impl_->registered_manager != nullptr &&
      impl_->registered_manager != &manager) {
    return Status::IllegalTransition;
  }
  impl_->registered_manager = &manager;
  for (auto &shard : impl_->shards) {
    if (shard.page_pool_id == kInvalidPoolId) {
      PoolId pid = kInvalidPoolId;
      const Status st = manager.register_pool(shard.page_pool, pid);
      if (st != Status::Ok) {
        return st;
      }
      shard.page_pool_id = pid;
    }
    if (shard.bf16_pool && shard.bf16_pool_id == kInvalidPoolId) {
      PoolId bpid = kInvalidPoolId;
      const Status bst = manager.register_pool(shard.bf16_pool, bpid);
      if (bst != Status::Ok) {
        return bst;
      }
      shard.bf16_pool_id = bpid;
    }
  }
  impl_->registered = true;
  return Status::Ok;
}

bool KvarnStorageAdapter::is_registered() const noexcept {
  return impl_ && impl_->registered;
}

std::uint32_t KvarnStorageAdapter::shard_count() const noexcept {
  return impl_ ? static_cast<std::uint32_t>(impl_->shards.size()) : 0;
}

std::optional<std::uint32_t>
KvarnStorageAdapter::find_shard(std::uint32_t layer_index,
                                int device_id) const noexcept {
  if (!impl_) {
    return std::nullopt;
  }
  for (std::uint32_t i = 0; i < impl_->shards.size(); ++i) {
    const auto &cfg = impl_->shards[i].arena->config;
    if (cfg.layer_index == layer_index && cfg.device_id == device_id) {
      return i;
    }
  }
  return std::nullopt;
}

const KvarnShardConfig &
KvarnStorageAdapter::shard_config(std::uint32_t shard_index) const {
  return impl_->shard_at(shard_index).arena->config;
}

KvarnLayoutGeometry
KvarnStorageAdapter::shard_geometry(std::uint32_t shard_index) const {
  return impl_->shard_at(shard_index).arena->geometry;
}

PoolId
KvarnStorageAdapter::page_pool_id(std::uint32_t shard_index) const noexcept {
  if (!impl_ || shard_index >= impl_->shards.size()) {
    return kInvalidPoolId;
  }
  return impl_->shards[shard_index].page_pool_id;
}

PoolId
KvarnStorageAdapter::bf16_pool_id(std::uint32_t shard_index) const noexcept {
  if (!impl_ || shard_index >= impl_->shards.size()) {
    return kInvalidPoolId;
  }
  return impl_->shards[shard_index].bf16_pool_id;
}

std::uint32_t
KvarnStorageAdapter::available_pages(std::uint32_t shard_index) const noexcept {
  if (!impl_ || shard_index >= impl_->shards.size()) {
    return 0;
  }
  return impl_->shards[shard_index].page_pool->available_slots();
}

std::uint32_t KvarnStorageAdapter::available_bf16_slots(
    std::uint32_t shard_index) const noexcept {
  if (!impl_ || shard_index >= impl_->shards.size() ||
      !impl_->shards[shard_index].bf16_pool) {
    return 0;
  }
  return impl_->shards[shard_index].bf16_pool->available_slots();
}

CompatibilityDomain KvarnStorageAdapter::make_compatibility_domain(
    std::uint64_t namespace_id, std::uint64_t rope_profile_tag) const noexcept {
  return CompatibilityDomain{
      namespace_id,
      impl_->format_signature,
      impl_->topology_signature,
      rope_profile_tag,
  };
}

KvarnBlockAllocation KvarnStorageAdapter::allocate_block(
    HuamBlockManager &manager, const CompatibilityDomain &domain,
    KvarnBf16AllocationMode bf16_mode,
    std::span<const std::uint32_t> shard_subset) {
  KvarnBlockAllocation out{};
  if (!impl_->registered || impl_->registered_manager != &manager) {
    out.status = Status::InvalidArgument;
    return out;
  }

  std::vector<std::uint32_t> targets;
  if (shard_subset.empty()) {
    targets.resize(impl_->shards.size());
    for (std::uint32_t i = 0; i < impl_->shards.size(); ++i) {
      targets[i] = i;
    }
  } else {
    targets.reserve(shard_subset.size());
    std::vector<std::uint8_t> seen(impl_->shards.size(), 0);
    for (const std::uint32_t s : shard_subset) {
      if (s >= impl_->shards.size() || seen[s] != 0) {
        out.status = Status::InvalidArgument;
        out.failed_shard_index = s;
        return out;
      }
      seen[s] = 1;
      targets.push_back(s);
    }
  }

  if (bf16_mode != KvarnBf16AllocationMode::None) {
    for (const std::uint32_t s : targets) {
      if (impl_->shards[s].bf16_pool_id == kInvalidPoolId) {
        out.status = Status::InvalidArgument;
        out.failed_shard_index = s;
        return out;
      }
    }
  }

  std::vector<ResourceRequest> reqs;
  reqs.reserve(targets.size() *
               (bf16_mode == KvarnBf16AllocationMode::Bundled ? 2ULL : 1ULL));
  for (const std::uint32_t s : targets) {
    reqs.push_back({impl_->shards[s].page_pool_id,
                    static_cast<std::uint32_t>(KvarnResourceRole::KvPage), s});
    if (bf16_mode == KvarnBf16AllocationMode::Bundled) {
      reqs.push_back({impl_->shards[s].bf16_pool_id,
                      static_cast<std::uint32_t>(KvarnResourceRole::Bf16Slot),
                      s});
    }
  }

  const AllocateResult kv_res = manager.allocate(
      {domain, ResourceGranularity::tokens(kKvarnPageTokens), reqs});
  if (kv_res.status != Status::Ok) {
    out.status = kv_res.status;
    out.failed_pool_id = kv_res.failed_pool_id;
    out.backend_error_code = kv_res.backend_error_code;
    for (const std::uint32_t s : targets) {
      if (impl_->shards[s].page_pool_id == kv_res.failed_pool_id ||
          impl_->shards[s].bf16_pool_id == kv_res.failed_pool_id) {
        out.failed_shard_index = s;
        break;
      }
    }
    return out;
  }

  out.kv_block = kv_res.handle;
  out.logical_id = kv_res.logical_id;

  if (bf16_mode == KvarnBf16AllocationMode::DetachablePerShard) {
    out.detached_bf16_leases.reserve(targets.size());
    for (const std::uint32_t s : targets) {
      const ResourceRequest bf16_req[] = {
          {impl_->shards[s].bf16_pool_id,
           static_cast<std::uint32_t>(KvarnResourceRole::Bf16Slot), s}};
      const AllocateResult bf16_res = manager.allocate(
          {domain, ResourceGranularity::tokens(kKvarnPageTokens), bf16_req});
      if (bf16_res.status != Status::Ok) {
        for (auto it = out.detached_bf16_leases.rbegin();
             it != out.detached_bf16_leases.rend(); ++it) {
          (void)manager.release(*it);
        }
        (void)manager.release(out.kv_block);
        out.detached_bf16_leases.clear();
        out.kv_block = {};
        out.logical_id = kInvalidLogicalBlockId;
        out.status = bf16_res.status;
        out.failed_pool_id = bf16_res.failed_pool_id;
        out.failed_shard_index = s;
        out.backend_error_code = bf16_res.backend_error_code;
        return out;
      }
      out.detached_bf16_leases.push_back(bf16_res.handle);
    }
  }

  out.status = Status::Ok;
  return out;
}

Status KvarnStorageAdapter::release_block_allocation(
    HuamBlockManager &manager, KvarnBlockAllocation &alloc,
    const std::shared_ptr<ExecutionFence> &fence) {
  Status first_error = Status::Ok;
  for (BlockHandle &lease : alloc.detached_bf16_leases) {
    if (lease.valid()) {
      const auto snap = manager.inspect(lease);
      if (snap.has_value() && snap->state != BlockState::PendingRecycle) {
        const Status st = manager.release(lease, fence);
        if (st != Status::Ok && first_error == Status::Ok) {
          first_error = st;
        }
      }
      lease = {};
    }
  }
  alloc.detached_bf16_leases.clear();

  if (alloc.kv_block.valid()) {
    const Status st = manager.release(alloc.kv_block, fence);
    if (st != Status::Ok && first_error == Status::Ok) {
      first_error = st;
    }
    alloc.kv_block = {};
  }
  alloc.logical_id = kInvalidLogicalBlockId;
  return first_error;
}

AllocateResult
KvarnStorageAdapter::acquire_bf16_slot(HuamBlockManager &manager,
                                       std::uint32_t shard_index,
                                       const CompatibilityDomain &domain) {
  AllocateResult res{};
  if (!impl_->registered || impl_->registered_manager != &manager ||
      shard_index >= impl_->shards.size() ||
      impl_->shards[shard_index].bf16_pool_id == kInvalidPoolId) {
    res.status = Status::InvalidArgument;
    return res;
  }
  const ResourceRequest req[] = {
      {impl_->shards[shard_index].bf16_pool_id,
       static_cast<std::uint32_t>(KvarnResourceRole::Bf16Slot), shard_index}};
  return manager.allocate(
      {domain, ResourceGranularity::tokens(kKvarnPageTokens), req});
}

Status KvarnStorageAdapter::bind_bf16_slot_to_page(
    KvarnScopedBlockUse &kv_use, std::uint32_t shard_index,
    KvarnScopedBlockUse &bf16_use, CudaFencePool &fence_pool,
    cudaStream_t stream, KvarnPagePhysicalState target_state) {
  if (!impl_->registered || impl_->registered_manager == nullptr ||
      shard_index >= impl_->shards.size() ||
      !kv_use.holds(*impl_->registered_manager, kv_use.handle()) ||
      !bf16_use.holds(*impl_->registered_manager, bf16_use.handle())) {
    return Status::InvalidArgument;
  }
  if (target_state != KvarnPagePhysicalState::Bf16Resident &&
      target_state != KvarnPagePhysicalState::AllocatedUnbound) {
    return Status::InvalidArgument;
  }
  const BlockHandle kv_block = kv_use.handle();
  const BlockHandle bf16_slot_or_bundled_handle = bf16_use.handle();
  const HuamBlockManager &manager = *impl_->registered_manager;
  const auto kv_snap = manager.inspect(kv_block);
  const auto bf16_snap = manager.inspect(bf16_slot_or_bundled_handle);
  if (!kv_snap.has_value() || !bf16_snap.has_value()) {
    return Status::StaleHandle;
  }
  if (kv_snap->state == BlockState::PendingRecycle ||
      bf16_snap->state == BlockState::PendingRecycle) {
    return Status::IllegalTransition;
  }

  const auto &shard = impl_->shards[shard_index];
  if (shard.bf16_pool_id == kInvalidPoolId) {
    return Status::InvalidArgument;
  }

  std::vector<PhysicalResource> kv_resources;
  const Status kv_st = copy_block_resources(manager, kv_block, kv_resources);
  if (kv_st != Status::Ok) {
    return kv_st;
  }
  const auto page_res = find_matching_resource(
      kv_resources, shard.page_pool_id, KvarnResourceRole::KvPage, shard_index);
  if (!page_res.has_value()) {
    return Status::InvalidArgument;
  }

  std::optional<PhysicalResource> slot_res;
  if (bf16_slot_or_bundled_handle == kv_block) {
    slot_res = find_matching_resource(kv_resources, shard.bf16_pool_id,
                                      KvarnResourceRole::Bf16Slot, shard_index);
  } else {
    std::vector<PhysicalResource> slot_resources;
    const Status slot_st = copy_block_resources(
        manager, bf16_slot_or_bundled_handle, slot_resources);
    if (slot_st != Status::Ok) {
      return slot_st;
    }
    slot_res = find_matching_resource(slot_resources, shard.bf16_pool_id,
                                      KvarnResourceRole::Bf16Slot, shard_index);
  }
  if (!slot_res.has_value()) {
    return Status::InvalidArgument;
  }

  const auto phys_page = static_cast<std::uint32_t>(page_res->physical_id);
  const auto bf16_slot = static_cast<std::uint32_t>(slot_res->physical_id);
  auto &arena = *shard.arena;
  if (phys_page >= arena.config.page_capacity ||
      bf16_slot >= arena.config.bf16_slot_capacity) {
    return Status::InvalidArgument;
  }

  std::lock_guard lock(arena.mutex);
  if (arena.page_allocated[phys_page] == 0 ||
      arena.bf16_allocated[bf16_slot] == 0) {
    return Status::IllegalTransition;
  }
  if (arena.page_states[phys_page] == KvarnPagePhysicalState::FlushingToV2) {
    return Status::IllegalTransition;
  }
  const std::int32_t bound_to = arena.bf16_bound_page[bf16_slot];
  if (bound_to >= 0 && bound_to != static_cast<std::int32_t>(phys_page)) {
    return Status::IllegalTransition;
  }

  const Status dma_st = arena.write_slot_map_async_locked(
      phys_page, static_cast<std::int32_t>(bf16_slot), stream);
  if (dma_st != Status::Ok) {
    return dma_st;
  }
  kv_use.record_stream(fence_pool, arena.config.device_id, stream);
  if (&bf16_use != &kv_use) {
    bf16_use.record_stream(fence_pool, arena.config.device_id, stream);
  }

  const std::int32_t old_slot = arena.bound_bf16_slot[phys_page];
  if (old_slot >= 0 && static_cast<std::uint32_t>(old_slot) != bf16_slot &&
      static_cast<std::uint32_t>(old_slot) < arena.config.bf16_slot_capacity) {
    arena.bf16_bound_page[static_cast<std::size_t>(old_slot)] = -1;
  }
  arena.bound_bf16_slot[phys_page] = static_cast<std::int32_t>(bf16_slot);
  arena.bf16_bound_page[bf16_slot] = static_cast<std::int32_t>(phys_page);
  arena.page_states[phys_page] = target_state;
  return Status::Ok;
}

Status KvarnStorageAdapter::clear_page_slot_mapping_async(
    KvarnScopedBlockUse &kv_use, std::uint32_t shard_index,
    CudaFencePool &fence_pool, cudaStream_t stream) {
  if (!impl_->registered || impl_->registered_manager == nullptr ||
      shard_index >= impl_->shards.size() ||
      !kv_use.holds(*impl_->registered_manager, kv_use.handle())) {
    return Status::InvalidArgument;
  }
  const HuamBlockManager &manager = *impl_->registered_manager;
  const BlockHandle kv_block = kv_use.handle();
  const auto kv_snap = manager.inspect(kv_block);
  if (!kv_snap.has_value()) {
    return Status::StaleHandle;
  }
  if (kv_snap->state == BlockState::PendingRecycle) {
    return Status::IllegalTransition;
  }

  const auto &shard = impl_->shards[shard_index];
  std::vector<PhysicalResource> resources;
  const Status st = copy_block_resources(manager, kv_block, resources);
  if (st != Status::Ok) {
    return st;
  }
  const auto page_res = find_matching_resource(
      resources, shard.page_pool_id, KvarnResourceRole::KvPage, shard_index);
  if (!page_res.has_value()) {
    return Status::InvalidArgument;
  }
  const auto phys_page = static_cast<std::uint32_t>(page_res->physical_id);
  auto &arena = *shard.arena;
  if (phys_page >= arena.config.page_capacity) {
    return Status::InvalidArgument;
  }

  std::lock_guard lock(arena.mutex);
  if (arena.page_allocated[phys_page] == 0) {
    return Status::IllegalTransition;
  }
  const Status dma_st =
      arena.write_slot_map_async_locked(phys_page, -1, stream);
  if (dma_st != Status::Ok) {
    return dma_st;
  }
  kv_use.record_stream(fence_pool, arena.config.device_id, stream);
  const std::int32_t prev_slot = arena.bound_bf16_slot[phys_page];
  if (prev_slot >= 0 &&
      static_cast<std::uint32_t>(prev_slot) < arena.config.bf16_slot_capacity) {
    arena.bf16_bound_page[static_cast<std::size_t>(prev_slot)] = -1;
  }
  arena.bound_bf16_slot[phys_page] = -1;
  return Status::Ok;
}

Status KvarnStorageAdapter::prepare_page_for_v2_access(
    KvarnScopedBlockUse &kv_use, std::uint32_t shard_index,
    CudaFencePool &fence_pool, cudaStream_t stream) {
  if (!impl_->registered || impl_->registered_manager == nullptr ||
      shard_index >= impl_->shards.size() ||
      !kv_use.holds(*impl_->registered_manager, kv_use.handle())) {
    return Status::InvalidArgument;
  }
  const HuamBlockManager &manager = *impl_->registered_manager;
  const BlockHandle kv_block = kv_use.handle();
  const auto kv_snap = manager.inspect(kv_block);
  if (!kv_snap.has_value()) {
    return Status::StaleHandle;
  }
  if (kv_snap->state == BlockState::PendingRecycle) {
    return Status::IllegalTransition;
  }
  const auto &shard = impl_->shards[shard_index];
  std::vector<PhysicalResource> resources;
  const Status st = copy_block_resources(manager, kv_block, resources);
  if (st != Status::Ok) {
    return st;
  }
  const auto page_res = find_matching_resource(
      resources, shard.page_pool_id, KvarnResourceRole::KvPage, shard_index);
  if (!page_res.has_value()) {
    return Status::InvalidArgument;
  }
  const auto phys_page = static_cast<std::uint32_t>(page_res->physical_id);
  auto &arena = *shard.arena;

  std::lock_guard lock(arena.mutex);
  if (arena.page_allocated[phys_page] == 0) {
    return Status::IllegalTransition;
  }
  const auto page_state = arena.page_states[phys_page];
  if (page_state != KvarnPagePhysicalState::AllocatedUnbound &&
      page_state != KvarnPagePhysicalState::QuantizedV2) {
    return Status::IllegalTransition;
  }
  if (arena.device_slot_map_dirty[phys_page] != 0 ||
      arena.h_page_to_pool_slot[phys_page] != -1) {
    const Status map_status =
        arena.write_slot_map_async_locked(phys_page, -1, stream);
    if (map_status == Status::Ok) {
      kv_use.record_stream(fence_pool, arena.config.device_id, stream);
    }
    return map_status;
  }
  return Status::Ok;
}

Status KvarnStorageAdapter::begin_layer_v2_flush(KvarnScopedBlockUse &kv_use,
                                                 std::uint32_t shard_index) {
  if (!impl_->registered || impl_->registered_manager == nullptr ||
      shard_index >= impl_->shards.size() ||
      !kv_use.holds(*impl_->registered_manager, kv_use.handle())) {
    return Status::InvalidArgument;
  }
  const HuamBlockManager &manager = *impl_->registered_manager;
  const BlockHandle kv_block = kv_use.handle();
  const auto kv_snap = manager.inspect(kv_block);
  if (!kv_snap.has_value()) {
    return Status::StaleHandle;
  }
  if (kv_snap->state == BlockState::PendingRecycle) {
    return Status::IllegalTransition;
  }
  const auto &shard = impl_->shards[shard_index];
  std::vector<PhysicalResource> resources;
  const Status st = copy_block_resources(manager, kv_block, resources);
  if (st != Status::Ok) {
    return st;
  }
  const auto page_res = find_matching_resource(
      resources, shard.page_pool_id, KvarnResourceRole::KvPage, shard_index);
  if (!page_res.has_value()) {
    return Status::InvalidArgument;
  }
  const auto phys_page = static_cast<std::uint32_t>(page_res->physical_id);
  auto &arena = *shard.arena;

  std::lock_guard lock(arena.mutex);
  if (arena.page_allocated[phys_page] == 0 ||
      arena.page_states[phys_page] != KvarnPagePhysicalState::Bf16Resident) {
    return Status::IllegalTransition;
  }
  arena.page_states[phys_page] = KvarnPagePhysicalState::FlushingToV2;
  return Status::Ok;
}

Status KvarnStorageAdapter::complete_layer_v2_flush_and_release_bf16(
    HuamBlockManager &manager, KvarnBlockAllocation &allocation,
    KvarnScopedBlockUse &kv_use, std::uint32_t shard_index,
    KvarnScopedBlockUse &bf16_use, std::shared_ptr<ExecutionFence> flush_fence,
    bool device_slot_map_already_cleared) {
  if (!impl_->registered || impl_->registered_manager != &manager ||
      shard_index >= impl_->shards.size() || !flush_fence ||
      !kv_use.holds(manager, allocation.kv_block) ||
      !bf16_use.holds(manager, bf16_use.handle())) {
    return Status::InvalidArgument;
  }
  const BlockHandle kv_block = allocation.kv_block;
  const BlockHandle detached_bf16_lease = bf16_use.handle();
  if (detached_bf16_lease == kv_block) {
    return Status::IllegalTransition;
  }
  if (std::find(allocation.detached_bf16_leases.begin(),
                allocation.detached_bf16_leases.end(),
                detached_bf16_lease) == allocation.detached_bf16_leases.end()) {
    return Status::InvalidArgument;
  }

  const auto kv_snap = manager.inspect(kv_block);
  const auto bf16_snap = manager.inspect(detached_bf16_lease);
  if (!kv_snap.has_value() || !bf16_snap.has_value()) {
    return Status::StaleHandle;
  }
  if (kv_snap->state == BlockState::PendingRecycle ||
      bf16_snap->state == BlockState::PendingRecycle) {
    return Status::IllegalTransition;
  }

  const auto &shard = impl_->shards[shard_index];
  if (shard.bf16_pool_id == kInvalidPoolId) {
    return Status::InvalidArgument;
  }

  std::vector<PhysicalResource> kv_resources;
  const Status kv_st = copy_block_resources(manager, kv_block, kv_resources);
  if (kv_st != Status::Ok) {
    return kv_st;
  }
  const auto page_res = find_matching_resource(
      kv_resources, shard.page_pool_id, KvarnResourceRole::KvPage, shard_index);
  if (!page_res.has_value()) {
    return Status::InvalidArgument;
  }

  std::vector<PhysicalResource> slot_resources;
  const Status slot_st =
      copy_block_resources(manager, detached_bf16_lease, slot_resources);
  if (slot_st != Status::Ok) {
    return slot_st;
  }
  const auto slot_res =
      find_matching_resource(slot_resources, shard.bf16_pool_id,
                             KvarnResourceRole::Bf16Slot, shard_index);
  if (!slot_res.has_value() || slot_resources.size() != 1) {
    return Status::InvalidArgument;
  }

  const auto phys_page = static_cast<std::uint32_t>(page_res->physical_id);
  const auto bf16_slot = static_cast<std::uint32_t>(slot_res->physical_id);
  auto &arena = *shard.arena;

  {
    std::lock_guard lock(arena.mutex);
    if (arena.page_allocated[phys_page] == 0 ||
        arena.bf16_allocated[bf16_slot] == 0) {
      return Status::IllegalTransition;
    }
    if (arena.page_states[phys_page] != KvarnPagePhysicalState::Bf16Resident &&
        arena.page_states[phys_page] != KvarnPagePhysicalState::FlushingToV2) {
      return Status::IllegalTransition;
    }
    if (arena.bound_bf16_slot[phys_page] !=
        static_cast<std::int32_t>(bf16_slot)) {
      return Status::IllegalTransition;
    }
  }

  // Retain both resources behind the flush fence even when the caller must
  // retry this transition after the asynchronous kernel has completed.
  kv_use.add_fence(flush_fence);
  bf16_use.add_fence(flush_fence);

  const FencePollResult flush_status = flush_fence->poll();
  if (flush_status.status == FencePollStatus::Pending) {
    return Status::IllegalTransition;
  }
  if (flush_status.status == FencePollStatus::Error) {
    return Status::FenceError;
  }

  {
    std::lock_guard lock(arena.mutex);
    arena.page_states[phys_page] = KvarnPagePhysicalState::QuantizedV2;
    arena.bound_bf16_slot[phys_page] = -1;
    arena.h_page_to_pool_slot[phys_page] = -1;
    arena.device_slot_map_dirty[phys_page] =
        device_slot_map_already_cleared ? 0 : 1;
    arena.bf16_bound_page[bf16_slot] = -1;
  }

  const Status release_status =
      manager.release(detached_bf16_lease, flush_fence);
  if (release_status == Status::Ok) {
    for (BlockHandle &lease : allocation.detached_bf16_leases) {
      if (lease == detached_bf16_lease) {
        lease = {};
        break;
      }
    }
  }
  return release_status;
}

Status KvarnStorageAdapter::resolve_page(const KvarnScopedBlockUse &use,
                                         std::uint32_t shard_index,
                                         KvarnPageView &out_view) const {
  if (!impl_->registered || impl_->registered_manager == nullptr ||
      shard_index >= impl_->shards.size() ||
      !use.holds(*impl_->registered_manager, use.handle())) {
    return Status::InvalidArgument;
  }
  const HuamBlockManager &manager = *impl_->registered_manager;
  const BlockHandle kv_block = use.handle();
  const auto &shard = impl_->shards[shard_index];
  std::vector<PhysicalResource> resources;
  const Status st = copy_block_resources(manager, kv_block, resources);
  if (st != Status::Ok) {
    return st;
  }
  const auto page_res = find_matching_resource(
      resources, shard.page_pool_id, KvarnResourceRole::KvPage, shard_index);
  if (!page_res.has_value()) {
    return Status::InvalidArgument;
  }
  const auto &arena = *shard.arena;
  const auto page_id = static_cast<std::uint32_t>(page_res->physical_id);
  if (page_id >= arena.config.page_capacity) {
    return Status::InvalidArgument;
  }

  const auto &geom = arena.geometry;
  const auto heads = static_cast<std::size_t>(arena.config.num_kv_heads);
  const auto tile_offset = static_cast<std::size_t>(page_id) * heads;

  out_view.shard_index = shard_index;
  out_view.layer_index = arena.config.layer_index;
  out_view.device_id = arena.config.device_id;
  out_view.physical_page_id = page_id;
  out_view.num_kv_heads = arena.config.num_kv_heads;
  {
    std::lock_guard lock(arena.mutex);
    out_view.physical_state = arena.page_states[page_id];
    out_view.bound_bf16_slot = arena.bound_bf16_slot[page_id];
  }
  out_view.k_data = arena.d_k_data +
                    static_cast<std::size_t>(page_id) * geom.k_data_page_bytes;
  out_view.k_data_bytes = geom.k_data_page_bytes;
  out_view.k_meta = arena.d_k_meta + tile_offset;
  out_view.k_meta_bytes = geom.k_meta_page_bytes;
  out_view.v_data = arena.d_v_data +
                    static_cast<std::size_t>(page_id) * geom.v_data_page_bytes;
  out_view.v_data_bytes = geom.v_data_page_bytes;
  out_view.v_meta = arena.d_v_meta + tile_offset;
  out_view.v_meta_bytes = geom.v_meta_page_bytes;
  out_view.d_page_to_pool_slot_entry = arena.d_page_to_pool_slot + page_id;
  return Status::Ok;
}

Status KvarnStorageAdapter::resolve_storage_view(
    const KvarnScopedBlockUse &use, std::uint32_t shard_index,
    std::span<const std::uint32_t> addressed_page_ids,
    const std::int32_t *device_page_table, int pages_per_sequence,
    int max_sequences, int max_seq_len, int sink_tokens,
    runtime::KvarnStorageView &out_view) const {
  if (!impl_->registered || impl_->registered_manager == nullptr ||
      shard_index >= impl_->shards.size() || device_page_table == nullptr ||
      addressed_page_ids.empty() ||
      pages_per_sequence <= 0 || max_sequences <= 0 || max_seq_len <= 0 || sink_tokens < 0 ||
      static_cast<std::int64_t>(pages_per_sequence) * kKvarnPageTokens < max_seq_len ||
      sink_tokens % static_cast<int>(kKvarnPageTokens) != 0 ||
      !use.holds(*impl_->registered_manager, use.handle())) {
    return Status::InvalidArgument;
  }
  return resolve_storage_view_for_block(*impl_->registered_manager, use.handle(),
      shard_index, addressed_page_ids, device_page_table, pages_per_sequence,
      max_sequences, max_seq_len, sink_tokens, out_view);
}

Status KvarnStorageAdapter::resolve_mutable_storage_view(
    const KvarnBlockAllocation &allocation, HuamBlockManager &manager,
    std::uint32_t shard_index,
    std::span<const std::uint32_t> addressed_page_ids,
    const std::int32_t *device_page_table, int pages_per_sequence,
    int max_sequences, int max_seq_len, int sink_tokens,
    runtime::KvarnStorageView &out_view) const {
  if (!impl_->registered || impl_->registered_manager != &manager ||
      allocation.status != Status::Ok || shard_index >= impl_->shards.size() ||
      device_page_table == nullptr || addressed_page_ids.empty() ||
      pages_per_sequence <= 0 || max_sequences <= 0 || max_seq_len <= 0 ||
      static_cast<std::int64_t>(pages_per_sequence) * kKvarnPageTokens < max_seq_len ||
      sink_tokens < 0 ||
      sink_tokens % static_cast<int>(kKvarnPageTokens) != 0 ||
      manager.validate_mutable(allocation.kv_block) != Status::Ok) {
    return Status::InvalidArgument;
  }
  return resolve_storage_view_for_block(manager, allocation.kv_block,
      shard_index, addressed_page_ids, device_page_table, pages_per_sequence,
      max_sequences, max_seq_len, sink_tokens, out_view);
}

Status KvarnStorageAdapter::resolve_storage_view_for_block(
    const HuamBlockManager &manager, BlockHandle block,
    std::uint32_t shard_index,
    std::span<const std::uint32_t> addressed_page_ids,
    const std::int32_t *device_page_table, int pages_per_sequence,
    int max_sequences, int max_seq_len, int sink_tokens,
    runtime::KvarnStorageView &out_view) const {

  const auto &shard = impl_->shards[shard_index];
  const auto &arena = *shard.arena;
  const auto &geom = arena.geometry;
  std::lock_guard resource_lock(impl_->view_resource_mutex);
  std::size_t resource_count = 0;
  const Status st = manager.copy_resources(block, impl_->view_resource_scratch,
                                           resource_count);
  if (st != Status::Ok ||
      !find_matching_resource(
          std::span<const PhysicalResource>(impl_->view_resource_scratch.data(),
                                            resource_count),
          shard.page_pool_id,
                              KvarnResourceRole::KvPage, shard_index)) {
    return st == Status::Ok ? Status::InvalidArgument : st;
  }
  const std::span<const PhysicalResource> resources(
      impl_->view_resource_scratch.data(), resource_count);
  for (const std::uint32_t page_id : addressed_page_ids) {
    const bool retained = std::any_of(resources.begin(), resources.end(),
        [&](const PhysicalResource &resource) {
          return resource.pool_id == shard.page_pool_id &&
              resource.role_tag == static_cast<std::uint32_t>(KvarnResourceRole::KvPage) &&
              resource.subresource_index == shard_index &&
              resource.physical_id == page_id;
        });
    if (page_id >= arena.config.page_capacity || !retained) {
      return Status::InvalidArgument;
    }
  }

  out_view = {};
  out_view.device_id = arena.config.device_id;
  out_view.page_size = static_cast<int>(arena.config.page_size);
  out_view.head_dim = static_cast<int>(arena.config.head_dim);
  out_view.num_kv_heads = static_cast<int>(arena.config.num_kv_heads);
  out_view.max_sequences = max_sequences;
  out_view.k_bits = static_cast<int>(arena.config.k_bits);
  out_view.v_bits = static_cast<int>(arena.config.v_bits);
  out_view.max_seq_len = max_seq_len;
  out_view.max_physical_pages = static_cast<int>(arena.config.page_capacity);
  out_view.pages_per_sequence = pages_per_sequence;
  out_view.bf16_slot_capacity = static_cast<int>(arena.config.bf16_slot_capacity);
  out_view.sink_tokens = sink_tokens;
  out_view.sink_pages = sink_tokens / static_cast<int>(kKvarnPageTokens);
  out_view.protect_k_sink_tail = arena.config.protect_k_sink_tail;
  out_view.k_data = arena.d_k_data;
  out_view.k_meta = arena.d_k_meta;
  out_view.v_data = arena.d_v_data;
  out_view.v_meta = arena.d_v_meta;
  out_view.tail_k_pool_bf16 = arena.d_tail_k_pool;
  out_view.tail_v_pool_bf16 = arena.d_tail_v_pool;
  out_view.page_to_pool_slot = arena.d_page_to_pool_slot;
  out_view.page_table = device_page_table;
  out_view.k_data_page_stride_bytes = geom.k_data_page_bytes;
  out_view.k_meta_page_stride_bytes = geom.k_meta_page_bytes;
  out_view.v_data_page_stride_bytes = geom.v_data_page_bytes;
  out_view.v_meta_page_stride_bytes = geom.v_meta_page_bytes;
  out_view.tail_k_slot_stride_bytes = geom.tail_k_slot_bytes;
  out_view.tail_v_slot_stride_bytes = geom.tail_v_slot_bytes;
  return Status::Ok;
}

Status KvarnStorageAdapter::resolve_all_pages(
    const KvarnScopedBlockUse &use,
    std::vector<KvarnPageView> &out_views) const {
  out_views.clear();
  if (!impl_->registered || impl_->registered_manager == nullptr ||
      !use.holds(*impl_->registered_manager, use.handle())) {
    return Status::InvalidArgument;
  }
  const HuamBlockManager &manager = *impl_->registered_manager;
  const BlockHandle kv_block = use.handle();
  std::vector<PhysicalResource> resources;
  const Status st = copy_block_resources(manager, kv_block, resources);
  if (st != Status::Ok) {
    return st;
  }
  out_views.reserve(resources.size());
  for (const PhysicalResource &res : resources) {
    if (res.role_tag != static_cast<std::uint32_t>(KvarnResourceRole::KvPage)) {
      continue;
    }
    if (res.subresource_index >= impl_->shards.size()) {
      return Status::InvalidArgument;
    }
    const auto &shard = impl_->shards[res.subresource_index];
    if (res.pool_id != shard.page_pool_id) {
      return Status::InvalidArgument;
    }
    const auto &arena = *shard.arena;
    const auto page_id = static_cast<std::uint32_t>(res.physical_id);
    if (page_id >= arena.config.page_capacity) {
      return Status::InvalidArgument;
    }
    const auto &geom = arena.geometry;
    const auto heads = static_cast<std::size_t>(arena.config.num_kv_heads);
    const auto tile_offset = static_cast<std::size_t>(page_id) * heads;

    KvarnPageView view{};
    view.shard_index = res.subresource_index;
    view.layer_index = arena.config.layer_index;
    view.device_id = arena.config.device_id;
    view.physical_page_id = page_id;
    view.num_kv_heads = arena.config.num_kv_heads;
    {
      std::lock_guard lock(arena.mutex);
      view.physical_state = arena.page_states[page_id];
      view.bound_bf16_slot = arena.bound_bf16_slot[page_id];
    }
    view.k_data = arena.d_k_data +
                  static_cast<std::size_t>(page_id) * geom.k_data_page_bytes;
    view.k_data_bytes = geom.k_data_page_bytes;
    view.k_meta = arena.d_k_meta + tile_offset;
    view.k_meta_bytes = geom.k_meta_page_bytes;
    view.v_data = arena.d_v_data +
                  static_cast<std::size_t>(page_id) * geom.v_data_page_bytes;
    view.v_data_bytes = geom.v_data_page_bytes;
    view.v_meta = arena.d_v_meta + tile_offset;
    view.v_meta_bytes = geom.v_meta_page_bytes;
    view.d_page_to_pool_slot_entry = arena.d_page_to_pool_slot + page_id;
    out_views.push_back(view);
  }
  return Status::Ok;
}

Status
KvarnStorageAdapter::resolve_bf16_slot(const KvarnScopedBlockUse &use,
                                       std::uint32_t shard_index,
                                       KvarnBf16SlotView &out_view) const {
  if (!impl_->registered || impl_->registered_manager == nullptr ||
      shard_index >= impl_->shards.size() ||
      !use.holds(*impl_->registered_manager, use.handle())) {
    return Status::InvalidArgument;
  }
  const HuamBlockManager &manager = *impl_->registered_manager;
  const BlockHandle slot_or_bundled_block = use.handle();
  const auto &shard = impl_->shards[shard_index];
  if (shard.bf16_pool_id == kInvalidPoolId) {
    return Status::InvalidArgument;
  }
  std::vector<PhysicalResource> resources;
  const Status st =
      copy_block_resources(manager, slot_or_bundled_block, resources);
  if (st != Status::Ok) {
    return st;
  }
  const auto slot_res = find_matching_resource(
      resources, shard.bf16_pool_id, KvarnResourceRole::Bf16Slot, shard_index);
  if (!slot_res.has_value()) {
    return Status::InvalidArgument;
  }
  const auto &arena = *shard.arena;
  const auto slot_id = static_cast<std::uint32_t>(slot_res->physical_id);
  if (slot_id >= arena.config.bf16_slot_capacity) {
    return Status::InvalidArgument;
  }
  const std::size_t elems_per_slot =
      static_cast<std::size_t>(arena.config.num_kv_heads) * kKvarnPageTokens *
      kKvarnHeadDim;

  out_view.shard_index = shard_index;
  out_view.layer_index = arena.config.layer_index;
  out_view.device_id = arena.config.device_id;
  out_view.bf16_slot_id = slot_id;
  out_view.num_kv_heads = arena.config.num_kv_heads;
  out_view.tail_v_bf16 =
      arena.d_tail_v_pool + static_cast<std::size_t>(slot_id) * elems_per_slot;
  out_view.tail_v_bytes = arena.geometry.tail_v_slot_bytes;
  out_view.tail_k_bf16 =
      arena.d_tail_k_pool != nullptr
          ? (arena.d_tail_k_pool +
             static_cast<std::size_t>(slot_id) * elems_per_slot)
          : nullptr;
  out_view.tail_k_bytes = arena.geometry.tail_k_slot_bytes;
  return Status::Ok;
}

KvarnPagePhysicalState
KvarnStorageAdapter::page_physical_state(std::uint32_t shard_index,
                                         std::uint32_t physical_page_id) const {
  const auto &arena = *impl_->shard_at(shard_index).arena;
  if (physical_page_id >= arena.config.page_capacity) {
    throw std::out_of_range("physical_page_id out of range");
  }
  std::lock_guard lock(arena.mutex);
  return arena.page_states[physical_page_id];
}

std::int32_t KvarnStorageAdapter::host_page_to_pool_slot(
    std::uint32_t shard_index, std::uint32_t physical_page_id) const {
  const auto &arena = *impl_->shard_at(shard_index).arena;
  if (physical_page_id >= arena.config.page_capacity) {
    throw std::out_of_range("physical_page_id out of range");
  }
  std::lock_guard lock(arena.mutex);
  return arena.h_page_to_pool_slot[physical_page_id];
}

KvarnStorageFootprint KvarnStorageAdapter::memory_footprint() const {
  KvarnStorageFootprint fp{};
  std::unordered_map<int, std::size_t> device_to_idx;
  fp.host_metadata_bytes = sizeof(KvarnStorageAdapter) + sizeof(Impl) +
                           impl_->shards.capacity() * sizeof(Impl::ShardSlot);

  for (const auto &shard : impl_->shards) {
    const auto &arena = *shard.arena;
    const auto &geom = arena.geometry;
    auto [it, inserted] =
        device_to_idx.emplace(arena.config.device_id, fp.per_device.size());
    if (inserted) {
      KvarnDeviceFootprint dev_fp{};
      dev_fp.device_id = arena.config.device_id;
      fp.per_device.push_back(dev_fp);
    }
    KvarnDeviceFootprint &dev_fp = fp.per_device[it->second];
    ++dev_fp.shard_count;
    dev_fp.k_data_bytes += geom.total_k_data_bytes;
    dev_fp.k_meta_bytes += geom.total_k_meta_bytes;
    dev_fp.v_data_bytes += geom.total_v_data_bytes;
    dev_fp.v_meta_bytes += geom.total_v_meta_bytes;
    dev_fp.tail_v_pool_bytes += geom.total_tail_v_pool_bytes;
    dev_fp.tail_k_pool_bytes += geom.total_tail_k_pool_bytes;
    dev_fp.page_to_pool_slot_bytes += geom.total_page_to_pool_slot_bytes;
    dev_fp.total_vram_bytes += geom.total_vram_bytes;
    fp.total_vram_bytes += geom.total_vram_bytes;

    fp.pinned_host_bytes += geom.total_page_to_pool_slot_bytes;

    std::lock_guard lock(arena.mutex);
    fp.host_metadata_bytes +=
        sizeof(KvarnLayerArena) + sizeof(KvarnPageResourcePool) +
        (shard.bf16_pool ? sizeof(KvarnBf16SlotResourcePool) : 0ULL) +
        arena.free_pages.capacity() * sizeof(std::uint32_t) +
        arena.page_allocated.capacity() * sizeof(std::uint8_t) +
        arena.page_states.capacity() * sizeof(KvarnPagePhysicalState) +
        arena.bound_bf16_slot.capacity() * sizeof(std::int32_t) +
        arena.device_slot_map_dirty.capacity() * sizeof(std::uint8_t) +
        arena.free_bf16_slots.capacity() * sizeof(std::uint32_t) +
        arena.bf16_allocated.capacity() * sizeof(std::uint8_t) +
        arena.bf16_bound_page.capacity() * sizeof(std::int32_t) +
        arena.config.page_allocation_order.capacity() * sizeof(std::uint32_t) +
        arena.config.bf16_slot_allocation_order.capacity() *
            sizeof(std::uint32_t);
  }
  return fp;
}

} // namespace homeengine::huam::backends

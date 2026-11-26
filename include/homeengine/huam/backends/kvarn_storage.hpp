#pragma once

#include "homeengine/huam/block_manager.hpp"
#include "homeengine/huam/cuda_fence.hpp"
#include "homeengine/kvarn_kv_cache.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace homeengine::huam::backends {

inline constexpr std::uint32_t kKvarnPageTokens = 128;
inline constexpr std::uint32_t kKvarnHeadDim = 256;
inline constexpr std::uint32_t kKvarnV2Bits = 2;
inline constexpr std::uint32_t kKvarnV2BytesPerToken = kKvarnHeadDim / 4;

inline constexpr std::uint64_t kKvarnPagePoolBackendTag =
    0x4B5641524E504147ULL; // "KVARNPAG"
inline constexpr std::uint64_t kKvarnBf16PoolBackendTag =
    0x4B5641524E424631ULL; // "KVARNBF1"

// Bind directly to the production KVarN metadata POD definitions so the adapter
// cannot diverge from homeengine/kvarn_kv_cache.hpp.
static_assert(
    sizeof(runtime::KvarnKTileMeta) == 1024 &&
        alignof(runtime::KvarnKTileMeta) == 16,
    "KVarN K tile metadata layout must remain 1024 bytes / 16-byte aligned");
static_assert(
    sizeof(runtime::KvarnV2TileMeta) == 1024 &&
        alignof(runtime::KvarnV2TileMeta) == 16,
    "KVarN V2 tile metadata layout must remain 1024 bytes / 16-byte aligned");
static_assert(
    sizeof(runtime::KvarnKTileMeta{}.k8.k8_tok_scale) / sizeof(float) ==
        kKvarnPageTokens,
    "K8 per-token scale count must match 128-token KVarN page granularity");
static_assert(sizeof(runtime::KvarnV2TileMeta{}.s_col_e4m3) == kKvarnHeadDim,
              "V2 column scale count must match head_dim=256");
static_assert(sizeof(runtime::KvarnV2TileMeta{}.s_row_e4m3) == kKvarnPageTokens,
              "V2 row scale count must match 128-token KVarN page granularity");

enum class KvarnResourceRole : std::uint32_t {
  KvPage = 1,
  Bf16Slot = 2,
};

// Format-specific physical state per (layer, device) shard page.
// Deliberately dissociated from HUAM's generic BlockState (MutableExclusive vs
// SealedImmutable).
enum class KvarnPagePhysicalState : std::uint8_t {
  Free = 0,
  AllocatedUnbound = 1,
  Bf16Resident = 2,
  FlushingToV2 = 3,
  QuantizedV2 = 4,
};

[[nodiscard]] const char *
kvarn_page_physical_state_name(KvarnPagePhysicalState state) noexcept;

enum class KvarnBf16AllocationMode : std::uint8_t {
  None = 0,
  Bundled = 1,
  DetachablePerShard = 2,
};

struct KvarnShardConfig {
  std::uint32_t layer_index = 0;
  int device_id = 0;
  std::uint32_t num_kv_heads = 2;
  std::uint32_t page_capacity = 0;
  std::uint32_t bf16_slot_capacity = 0;
  std::uint32_t page_size = kKvarnPageTokens;
  std::uint32_t head_dim = kKvarnHeadDim;
  std::uint32_t k_bits = 8;
  std::uint32_t v_bits = kKvarnV2Bits;
  bool protect_k_sink_tail = false;
  bool allocate_tail_k_pool = false;
  std::vector<std::uint32_t> page_allocation_order{};
  std::vector<std::uint32_t> bf16_slot_allocation_order{};
};

struct KvarnStorageConfig {
  std::vector<KvarnShardConfig> shards;

  [[nodiscard]] static KvarnStorageConfig
  make_uniform(std::span<const std::uint32_t> layer_indices,
               std::span<const int> device_ids, std::uint32_t num_kv_heads,
               std::uint32_t page_capacity, std::uint32_t bf16_slot_capacity,
               std::uint32_t k_bits = 8, bool protect_k_sink_tail = false,
               bool allocate_tail_k_pool = false);
};

struct KvarnLayoutGeometry {
  std::uint32_t page_size = kKvarnPageTokens;
  std::uint32_t head_dim = kKvarnHeadDim;
  std::uint32_t num_kv_heads = 0;
  std::uint32_t k_bits = 8;
  std::uint32_t v_bits = kKvarnV2Bits;
  bool has_tail_k_pool = false;
  std::uint32_t page_capacity = 0;
  std::uint32_t bf16_slot_capacity = 0;

  // Per (page, kv_head) tile geometry
  std::size_t k_data_tile_bytes = 0;
  std::size_t k_data_logical_tile_bytes = 0;
  std::size_t k_meta_tile_bytes = 0;
  std::size_t v_data_tile_bytes = 0;
  std::size_t v_meta_tile_bytes = 0;
  std::size_t bf16_tile_bytes = 0;

  // Per physical page / BF16 slot (across num_kv_heads)
  std::size_t k_data_page_bytes = 0;
  std::size_t k_meta_page_bytes = 0;
  std::size_t v_data_page_bytes = 0;
  std::size_t v_meta_page_bytes = 0;
  std::size_t total_page_bytes = 0;
  std::size_t tail_v_slot_bytes = 0;
  std::size_t tail_k_slot_bytes = 0;
  std::size_t total_bf16_slot_bytes = 0;

  // Whole-arena allocations
  std::size_t total_k_data_bytes = 0;
  std::size_t total_k_meta_bytes = 0;
  std::size_t total_v_data_bytes = 0;
  std::size_t total_v_meta_bytes = 0;
  std::size_t total_tail_v_pool_bytes = 0;
  std::size_t total_tail_k_pool_bytes = 0;
  std::size_t total_page_to_pool_slot_bytes = 0;
  std::size_t total_vram_bytes = 0;
};

struct KvarnPageView {
  // Device pointers are valid only while a matching KvarnScopedBlockUse is
  // held, and every stream that uses them must be recorded before that scope is
  // released.
  std::uint32_t shard_index = 0;
  std::uint32_t layer_index = 0;
  int device_id = 0;
  std::uint32_t physical_page_id = 0;
  std::uint32_t num_kv_heads = 0;
  KvarnPagePhysicalState physical_state = KvarnPagePhysicalState::Free;
  std::int32_t bound_bf16_slot = -1;

  std::int8_t *k_data = nullptr;
  std::size_t k_data_bytes = 0;
  runtime::KvarnKTileMeta *k_meta = nullptr;
  std::size_t k_meta_bytes = 0;
  std::uint8_t *v_data = nullptr;
  std::size_t v_data_bytes = 0;
  runtime::KvarnV2TileMeta *v_meta = nullptr;
  std::size_t v_meta_bytes = 0;
  std::int32_t *d_page_to_pool_slot_entry = nullptr;
};

struct KvarnBf16SlotView {
  std::uint32_t shard_index = 0;
  std::uint32_t layer_index = 0;
  int device_id = 0;
  std::uint32_t bf16_slot_id = 0;
  std::uint32_t num_kv_heads = 0;

  std::uint16_t *tail_v_bf16 = nullptr;
  std::size_t tail_v_bytes = 0;
  std::uint16_t *tail_k_bf16 = nullptr;
  std::size_t tail_k_bytes = 0;
};

struct KvarnDeviceFootprint {
  int device_id = 0;
  std::size_t shard_count = 0;
  std::size_t k_data_bytes = 0;
  std::size_t k_meta_bytes = 0;
  std::size_t v_data_bytes = 0;
  std::size_t v_meta_bytes = 0;
  std::size_t tail_v_pool_bytes = 0;
  std::size_t tail_k_pool_bytes = 0;
  std::size_t page_to_pool_slot_bytes = 0;
  std::size_t total_vram_bytes = 0;
};

struct KvarnStorageFootprint {
  std::vector<KvarnDeviceFootprint> per_device;
  std::size_t total_vram_bytes = 0;
  // Adapter-owned payload estimates; allocator and shared_ptr control-block
  // overhead is excluded.
  std::size_t host_metadata_bytes = 0;
  std::size_t pinned_host_bytes = 0;
};

struct KvarnBlockAllocation {
  KvarnBlockAllocation() = default;
  KvarnBlockAllocation(const KvarnBlockAllocation &) = delete;
  KvarnBlockAllocation &operator=(const KvarnBlockAllocation &) = delete;

  KvarnBlockAllocation(KvarnBlockAllocation &&other) noexcept
      : status(other.status), kv_block(std::exchange(other.kv_block, {})),
        logical_id(std::exchange(other.logical_id, kInvalidLogicalBlockId)),
        detached_bf16_leases(std::move(other.detached_bf16_leases)),
        failed_pool_id(other.failed_pool_id),
        failed_shard_index(other.failed_shard_index),
        backend_error_code(other.backend_error_code) {}

  KvarnBlockAllocation &operator=(KvarnBlockAllocation &&) = delete;

  Status status = Status::Ok;
  BlockHandle kv_block{};
  LogicalBlockId logical_id = kInvalidLogicalBlockId;
  // In DetachablePerShard mode, entries match the requested target shards in
  // order (or shard_index [0..shard_count-1] when shard_subset is empty).
  std::vector<BlockHandle> detached_bf16_leases;
  PoolId failed_pool_id = kInvalidPoolId;
  std::uint32_t failed_shard_index = 0;
  std::int32_t backend_error_code = 0;
};

// Move-only RAII scope enforcing the HUAM async-use protocol for
// SealedImmutable blocks:
//   1. acquire_shared() retains the block BEFORE any GPU pointer resolution or
//   launch.
//   2. CUDA work is submitted on stream(s), and record_stream() / add_fence()
//   records fences.
//   3. release() atomically attaches all recorded fences and decrements the
//   refcount.
//   4. If destroyed after mark_work_submitted() without any fence, attaches a
//   fail-closed
//      faulted fence so the block is quarantined rather than prematurely
//      recycled.
class KvarnScopedBlockUse {
public:
  KvarnScopedBlockUse() noexcept = default;
  ~KvarnScopedBlockUse();

  KvarnScopedBlockUse(const KvarnScopedBlockUse &) = delete;
  KvarnScopedBlockUse &operator=(const KvarnScopedBlockUse &) = delete;
  KvarnScopedBlockUse(KvarnScopedBlockUse &&other) noexcept;
  KvarnScopedBlockUse &operator=(KvarnScopedBlockUse &&other) noexcept;

  [[nodiscard]] Status acquire_shared(HuamBlockManager &manager,
                                      BlockHandle handle);
  void mark_work_submitted() noexcept;
  void add_fence(std::shared_ptr<ExecutionFence> fence);
  void record_stream(CudaFencePool &fence_pool, int device_id,
                     cudaStream_t stream, CudaEventQueryFn query_fn = nullptr);
  Status release();

  [[nodiscard]] bool is_holding() const noexcept { return held_; }
  [[nodiscard]] BlockHandle handle() const noexcept { return handle_; }
  [[nodiscard]] bool holds(const HuamBlockManager &manager,
                           BlockHandle handle) const noexcept {
    return held_ && manager_ == &manager && handle_ == handle;
  }

private:
  HuamBlockManager *manager_ = nullptr;
  BlockHandle handle_{};
  bool held_ = false;
  bool work_submitted_ = false;
  bool missing_fence_fault_ = false;
  std::vector<std::shared_ptr<ExecutionFence>> fences_;
};

// Physical storage adapter connecting HuamBlockManager to real K8V2/K4V2-KVarN
// CUDA allocations across an arbitrary set of (layer_index, device_id) shards.
// After registration, keep the manager alive while calling the adapter.
class KvarnStorageAdapter {
public:
  explicit KvarnStorageAdapter(KvarnStorageConfig config);
  ~KvarnStorageAdapter();

  KvarnStorageAdapter(const KvarnStorageAdapter &) = delete;
  KvarnStorageAdapter &operator=(const KvarnStorageAdapter &) = delete;
  KvarnStorageAdapter(KvarnStorageAdapter &&) noexcept;
  KvarnStorageAdapter &operator=(KvarnStorageAdapter &&) noexcept;

  [[nodiscard]] Status register_with(HuamBlockManager &manager);
  [[nodiscard]] bool is_registered() const noexcept;

  [[nodiscard]] std::uint32_t shard_count() const noexcept;
  [[nodiscard]] std::optional<std::uint32_t>
  find_shard(std::uint32_t layer_index, int device_id) const noexcept;
  [[nodiscard]] const KvarnShardConfig &
  shard_config(std::uint32_t shard_index) const;
  [[nodiscard]] KvarnLayoutGeometry
  shard_geometry(std::uint32_t shard_index) const;
  [[nodiscard]] PoolId page_pool_id(std::uint32_t shard_index) const noexcept;
  [[nodiscard]] PoolId bf16_pool_id(std::uint32_t shard_index) const noexcept;

  [[nodiscard]] std::uint32_t
  available_pages(std::uint32_t shard_index) const noexcept;
  [[nodiscard]] std::uint32_t
  available_bf16_slots(std::uint32_t shard_index) const noexcept;

  [[nodiscard]] CompatibilityDomain
  make_compatibility_domain(std::uint64_t namespace_id,
                            std::uint64_t rope_profile_tag = 0) const noexcept;

  [[nodiscard]] KvarnBlockAllocation allocate_block(
      HuamBlockManager &manager, const CompatibilityDomain &domain,
      KvarnBf16AllocationMode bf16_mode = KvarnBf16AllocationMode::None,
      std::span<const std::uint32_t> shard_subset = {});

  [[nodiscard]] Status release_block_allocation(
      HuamBlockManager &manager, KvarnBlockAllocation &alloc,
      const std::shared_ptr<ExecutionFence> &fence = nullptr);

  [[nodiscard]] AllocateResult
  acquire_bf16_slot(HuamBlockManager &manager, std::uint32_t shard_index,
                    const CompatibilityDomain &domain);

  [[nodiscard]] Status
  bind_bf16_slot_to_page(KvarnScopedBlockUse &kv_use, std::uint32_t shard_index,
                         KvarnScopedBlockUse &bf16_use,
                         CudaFencePool &fence_pool, cudaStream_t stream,
                         KvarnPagePhysicalState target_state =
                             KvarnPagePhysicalState::Bf16Resident);

  [[nodiscard]] Status
  clear_page_slot_mapping_async(KvarnScopedBlockUse &kv_use,
                                std::uint32_t shard_index,
                                CudaFencePool &fence_pool, cudaStream_t stream);

  [[nodiscard]] Status prepare_page_for_v2_access(KvarnScopedBlockUse &kv_use,
                                                  std::uint32_t shard_index,
                                                  CudaFencePool &fence_pool,
                                                  cudaStream_t stream);

  [[nodiscard]] Status begin_layer_v2_flush(KvarnScopedBlockUse &kv_use,
                                            std::uint32_t shard_index);

  [[nodiscard]] Status complete_layer_v2_flush_and_release_bf16(
      HuamBlockManager &manager, KvarnBlockAllocation &allocation,
      KvarnScopedBlockUse &kv_use, std::uint32_t shard_index,
      KvarnScopedBlockUse &bf16_use,
      std::shared_ptr<ExecutionFence> flush_fence,
      bool device_slot_map_already_cleared = true);

  [[nodiscard]] Status resolve_page(const KvarnScopedBlockUse &use,
                                    std::uint32_t shard_index,
                                    KvarnPageView &out_view) const;

  // Resolves arena-wide KVarN pointers while `use` retains every page the
  // caller will address through page_table. The caller owns that logical page
  // table and must keep it valid alongside the retained use.
  [[nodiscard]] Status resolve_storage_view(
      const KvarnScopedBlockUse &use, std::uint32_t shard_index,
      std::span<const std::uint32_t> addressed_page_ids,
      const std::int32_t *device_page_table, int pages_per_sequence,
      int max_sequences, int max_seq_len, int sink_tokens,
      runtime::KvarnStorageView &out_view) const;

  [[nodiscard]] Status resolve_mutable_storage_view(
      const KvarnBlockAllocation &allocation, HuamBlockManager &manager,
      std::uint32_t shard_index,
      std::span<const std::uint32_t> addressed_page_ids,
      const std::int32_t *device_page_table, int pages_per_sequence,
      int max_sequences, int max_seq_len, int sink_tokens,
      runtime::KvarnStorageView &out_view) const;

  [[nodiscard]] Status
  resolve_all_pages(const KvarnScopedBlockUse &use,
                    std::vector<KvarnPageView> &out_views) const;

  [[nodiscard]] Status resolve_bf16_slot(const KvarnScopedBlockUse &use,
                                         std::uint32_t shard_index,
                                         KvarnBf16SlotView &out_view) const;

  [[nodiscard]] KvarnPagePhysicalState
  page_physical_state(std::uint32_t shard_index,
                      std::uint32_t physical_page_id) const;
  [[nodiscard]] std::int32_t
  host_page_to_pool_slot(std::uint32_t shard_index,
                         std::uint32_t physical_page_id) const;

  [[nodiscard]] KvarnStorageFootprint memory_footprint() const;

private:
  [[nodiscard]] Status resolve_storage_view_for_block(
      const HuamBlockManager &manager, BlockHandle block,
      std::uint32_t shard_index,
      std::span<const std::uint32_t> addressed_page_ids,
      const std::int32_t *device_page_table, int pages_per_sequence,
      int max_sequences, int max_seq_len, int sink_tokens,
      runtime::KvarnStorageView &out_view) const;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace homeengine::huam::backends

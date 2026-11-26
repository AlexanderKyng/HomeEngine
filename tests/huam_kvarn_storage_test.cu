#include "homeengine/huam/backends/kvarn_storage.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace huam = homeengine::huam;
namespace kvarn = homeengine::huam::backends;

namespace {

class TestFailedFence final : public huam::ExecutionFence {
public:
  huam::FencePollResult poll() noexcept override {
    return {
        huam::FencePollStatus::Error, -77, {huam::MemoryTier::GpuDevice, 0}};
  }

  huam::DeviceLocation location() const noexcept override {
    return {huam::MemoryTier::GpuDevice, 0};
  }
};

void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

__global__ void fill_bytes(std::uint8_t *ptr, std::size_t size,
                           std::uint8_t value) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) {
    ptr[i] = static_cast<std::uint8_t>(value + (i % 251));
  }
}

__global__ void delayed_touch(std::uint8_t *ptr, std::size_t size,
                              unsigned long long cycles) {
  const unsigned long long start = clock64();
  while (clock64() - start < cycles) {
  }
  if (threadIdx.x == 0 && blockIdx.x == 0 && size != 0) {
    ptr[0] ^= 0x5a;
  }
}

__global__ void write_i32(std::int32_t *ptr, std::int32_t value) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *ptr = value;
  }
}

std::vector<std::uint8_t> read_bytes(const void *device_ptr, std::size_t size,
                                     int device_id) {
  check(cudaSetDevice(device_id), "cudaSetDevice(read_bytes)");
  std::vector<std::uint8_t> out(size);
  check(cudaMemcpy(out.data(), device_ptr, size, cudaMemcpyDeviceToHost),
        "cudaMemcpy(D2H)");
  return out;
}

void check_pattern(const void *ptr, std::size_t size, std::uint8_t value,
                   int device_id) {
  const auto bytes = read_bytes(ptr, size, device_id);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    if (bytes[i] != static_cast<std::uint8_t>(value + (i % 251))) {
      std::fprintf(
          stderr,
          "pattern mismatch: device=%d ptr=%p size=%zu offset=%zu got=%u "
          "expected=%u tag=%u\n",
          device_id, ptr, size, i, bytes[i],
          static_cast<unsigned>(static_cast<std::uint8_t>(value + (i % 251))),
          value);
      throw std::runtime_error("physical payload pattern mismatch");
    }
  }
}

bool overlaps(const void *a, std::size_t a_size, const void *b,
              std::size_t b_size) {
  const auto a_begin = reinterpret_cast<std::uintptr_t>(a);
  const auto b_begin = reinterpret_cast<std::uintptr_t>(b);
  return a_begin < b_begin + b_size && b_begin < a_begin + a_size;
}

void check_page_geometry(const kvarn::KvarnLayoutGeometry &geometry) {
  require(geometry.page_size == kvarn::kKvarnPageTokens,
          "KVarN page granularity changed");
  require(geometry.head_dim == kvarn::kKvarnHeadDim,
          "KVarN head dimension changed");
  require(geometry.k_data_tile_bytes == 128U * 256U,
          "K data tile byte count mismatch");
  require(geometry.k_meta_tile_bytes ==
              sizeof(homeengine::runtime::KvarnKTileMeta),
          "K metadata stride mismatch");
  require(geometry.v_data_tile_bytes == 128U * 64U,
          "V2 data tile byte count mismatch");
  require(geometry.v_meta_tile_bytes ==
              sizeof(homeengine::runtime::KvarnV2TileMeta),
          "V2 metadata stride mismatch");
  require(geometry.k_data_tile_bytes % 16 == 0 &&
              geometry.k_meta_tile_bytes % 16 == 0 &&
              geometry.v_data_tile_bytes % 16 == 0 &&
              geometry.v_meta_tile_bytes % 16 == 0,
          "KVarN component stride is not 16-byte aligned");
  require(geometry.k_data_page_bytes == geometry.num_kv_heads * 128U * 256U,
          "K data page stride mismatch");
  require(geometry.k_meta_page_bytes ==
              geometry.num_kv_heads *
                  sizeof(homeengine::runtime::KvarnKTileMeta),
          "K metadata page stride mismatch");
  require(geometry.v_data_page_bytes == geometry.num_kv_heads * 128U * 64U,
          "V2 data page stride mismatch");
  require(geometry.v_meta_page_bytes ==
              geometry.num_kv_heads *
                  sizeof(homeengine::runtime::KvarnV2TileMeta),
          "V2 metadata page stride mismatch");
  require(geometry.total_page_bytes ==
              geometry.k_data_page_bytes + geometry.k_meta_page_bytes +
                  geometry.v_data_page_bytes + geometry.v_meta_page_bytes,
          "composite page byte count mismatch");
  require(geometry.total_k_data_bytes ==
              geometry.page_capacity * geometry.k_data_page_bytes,
          "K allocation byte count mismatch");
  require(geometry.total_k_meta_bytes ==
              geometry.page_capacity * geometry.k_meta_page_bytes,
          "K metadata allocation byte count mismatch");
  require(geometry.total_v_data_bytes ==
              geometry.page_capacity * geometry.v_data_page_bytes,
          "V allocation byte count mismatch");
  require(geometry.total_v_meta_bytes ==
              geometry.page_capacity * geometry.v_meta_page_bytes,
          "V metadata allocation byte count mismatch");
}

std::vector<huam::PhysicalResource>
resources_for(huam::HuamBlockManager &manager, huam::BlockHandle handle) {
  std::array<huam::PhysicalResource, 64> small{};
  std::size_t count = 0;
  const auto status = manager.copy_resources(handle, small, count);
  require(status == huam::Status::Ok, "copy_resources failed");
  return {small.begin(), small.begin() + static_cast<std::ptrdiff_t>(count)};
}

void verify_layout_and_reuse(int device_count) {
  const int device_ids[] = {0};
  const std::uint32_t layers[] = {2, 9};
  auto config =
      kvarn::KvarnStorageConfig::make_uniform(layers, device_ids, 1, 3, 2);
  config.shards[0].page_allocation_order = {2, 0, 1};
  config.shards[0].bf16_slot_allocation_order = {1, 0};
  kvarn::KvarnStorageAdapter adapter(std::move(config));
  huam::HuamBlockManager manager;
  require(adapter.register_with(manager) == huam::Status::Ok,
          "register adapter failed");
  const auto domain = adapter.make_compatibility_domain(41, 17);

  for (std::uint32_t shard = 0; shard < adapter.shard_count(); ++shard) {
    check_page_geometry(adapter.shard_geometry(shard));
    const auto geometry = adapter.shard_geometry(shard);
    require(geometry.total_tail_v_pool_bytes ==
                static_cast<std::size_t>(geometry.bf16_slot_capacity) *
                    geometry.tail_v_slot_bytes,
            "BF16 V pool allocation byte count mismatch");
    require(!geometry.has_tail_k_pool && geometry.total_tail_k_pool_bytes == 0,
            "optional K tail pool was unexpectedly allocated");
  }

  std::vector<kvarn::KvarnBlockAllocation> allocations;
  for (int i = 0; i < 3; ++i) {
    allocations.push_back(adapter.allocate_block(manager, domain));
    require(allocations.back().status == huam::Status::Ok,
            "page reservation failed");
  }
  const auto first_resources =
      resources_for(manager, allocations.front().kv_block);
  std::vector<std::uint32_t> ids;
  for (const auto &resource : first_resources) {
    require(resource.address == 0,
            "composite physical page published a false contiguous address");
    ids.push_back(static_cast<std::uint32_t>(resource.physical_id));
  }
  require(ids.size() == 2 && ids[0] == 2 && ids[1] == 0,
          "per-layer physical ids were not independently mapped");

  std::vector<kvarn::KvarnPageView> views;
  struct PatternRecord {
    std::uint32_t shard;
    std::uint32_t page;
    std::uint8_t tag;
  };
  std::vector<PatternRecord> patterns;
  for (std::size_t block_idx = 0; block_idx < allocations.size(); ++block_idx) {
    require(manager.seal(allocations[block_idx].kv_block) == huam::Status::Ok,
            "seal failed");
    kvarn::KvarnScopedBlockUse use;
    require(use.acquire_shared(manager, allocations[block_idx].kv_block) ==
                huam::Status::Ok,
            "page use retain failed");
    require(adapter.resolve_all_pages(use, views) == huam::Status::Ok,
            "resolve_all_pages failed");
    require(views.size() == 2,
            "multi-layer block did not resolve both page resources");
    for (const auto &view : views) {
      require(view.k_data != nullptr && view.k_meta != nullptr &&
                  view.v_data != nullptr && view.v_meta != nullptr &&
                  view.d_page_to_pool_slot_entry != nullptr,
              "scoped page view is missing a KVarN allocation");
      require(reinterpret_cast<std::uintptr_t>(view.k_meta) %
                          alignof(homeengine::runtime::KvarnKTileMeta) ==
                      0 &&
                  reinterpret_cast<std::uintptr_t>(view.v_meta) %
                          alignof(homeengine::runtime::KvarnV2TileMeta) ==
                      0,
              "metadata pointer alignment mismatch");
    }
    for (std::size_t i = 0; i < views.size(); ++i) {
      for (std::size_t j = i + 1; j < views.size(); ++j) {
        require(!overlaps(views[i].k_data, views[i].k_data_bytes,
                          views[j].k_data, views[j].k_data_bytes),
                "distinct physical K pages overlap");
        require(!overlaps(views[i].k_meta, views[i].k_meta_bytes,
                          views[j].k_meta, views[j].k_meta_bytes),
                "distinct physical K metadata pages overlap");
        require(!overlaps(views[i].v_data, views[i].v_data_bytes,
                          views[j].v_data, views[j].v_data_bytes),
                "distinct physical V pages overlap");
        require(!overlaps(views[i].v_meta, views[i].v_meta_bytes,
                          views[j].v_meta, views[j].v_meta_bytes),
                "distinct physical V metadata pages overlap");
      }
    }
    for (const auto &view : views) {
      const std::uint8_t tag = static_cast<std::uint8_t>(19 + block_idx * 17 +
                                                         view.shard_index * 31);
      patterns.push_back({view.shard_index, view.physical_page_id, tag});
      check(cudaSetDevice(view.device_id), "cudaSetDevice(fill)");
      const auto geometry = adapter.shard_geometry(view.shard_index);
      fill_bytes<<<(view.k_data_bytes + 255) / 256, 256>>>(
          reinterpret_cast<std::uint8_t *>(view.k_data), view.k_data_bytes,
          tag);
      fill_bytes<<<(view.k_meta_bytes + 255) / 256, 256>>>(
          reinterpret_cast<std::uint8_t *>(view.k_meta), view.k_meta_bytes,
          tag + 1);
      fill_bytes<<<(view.v_data_bytes + 255) / 256, 256>>>(
          view.v_data, view.v_data_bytes, tag + 2);
      fill_bytes<<<(view.v_meta_bytes + 255) / 256, 256>>>(
          reinterpret_cast<std::uint8_t *>(view.v_meta), view.v_meta_bytes,
          tag + 3);
      check(cudaGetLastError(), "KVarN physical pattern kernel");
      check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(pattern)");
      check_pattern(view.k_data, view.k_data_bytes, tag, view.device_id);
      check_pattern(view.k_meta, view.k_meta_bytes, tag + 1, view.device_id);
      check_pattern(view.v_data, view.v_data_bytes, tag + 2, view.device_id);
      check_pattern(view.v_meta, view.v_meta_bytes, tag + 3, view.device_id);
      require(view.k_data_bytes == geometry.k_data_page_bytes &&
                  view.k_meta_bytes == geometry.k_meta_page_bytes &&
                  view.v_data_bytes == geometry.v_data_page_bytes &&
                  view.v_meta_bytes == geometry.v_meta_page_bytes,
              "resolved page view size mismatch");
    }
    require(use.release() == huam::Status::Ok, "page use release failed");
  }

  // Releasing fragmented pages and allocating again must retain each
  // component's data.
  for (auto &allocation : allocations) {
    require(adapter.release_block_allocation(manager, allocation) ==
                huam::Status::Ok,
            "page block release failed");
  }
  auto reused = adapter.allocate_block(manager, domain);
  require(reused.status == huam::Status::Ok, "page reuse reservation failed");
  kvarn::KvarnScopedBlockUse use;
  require(manager.seal(reused.kv_block) == huam::Status::Ok,
          "reuse seal failed");
  require(use.acquire_shared(manager, reused.kv_block) == huam::Status::Ok,
          "reuse retain failed");
  require(adapter.resolve_all_pages(use, views) == huam::Status::Ok,
          "resolve reused pages failed");
  require(views.size() == 2, "reused block page count mismatch");
  for (const auto &view : views) {
    const auto it = std::find_if(patterns.begin(), patterns.end(),
                                 [&](const PatternRecord &pattern) {
                                   return pattern.shard == view.shard_index &&
                                          pattern.page == view.physical_page_id;
                                 });
    require(it != patterns.end(),
            "reused page not found in prior allocation set");
    check_pattern(view.k_data, view.k_data_bytes, it->tag, view.device_id);
    check_pattern(view.k_meta, view.k_meta_bytes, it->tag + 1, view.device_id);
    check_pattern(view.v_data, view.v_data_bytes, it->tag + 2, view.device_id);
    check_pattern(view.v_meta, view.v_meta_bytes, it->tag + 3, view.device_id);
  }
  require(use.release() == huam::Status::Ok, "reuse scope release failed");
  require(adapter.release_block_allocation(manager, reused) == huam::Status::Ok,
          "reused block release failed");

  (void)device_count;
  std::printf(
      "LAYOUT_PROFILE: one GPU, layers=2, heads=1, pages=3, bf16_slots=2\n");
}

void verify_transactional_rollback(int device_count) {
  const std::uint32_t layers[] = {1, 5, 8};
  const int devices[] = {0};
  kvarn::KvarnStorageAdapter adapter(
      kvarn::KvarnStorageConfig::make_uniform(layers, devices, 2, 1, 1));
  huam::HuamBlockManager manager;
  require(adapter.register_with(manager) == huam::Status::Ok,
          "rollback register failed");
  const auto domain = adapter.make_compatibility_domain(42);

  const std::uint32_t middle_shard[] = {1};
  auto blocker = adapter.allocate_block(
      manager, domain, kvarn::KvarnBf16AllocationMode::None, middle_shard);
  require(blocker.status == huam::Status::Ok,
          "middle-shard blocker allocation failed");
  const auto before0 = adapter.available_pages(0);
  auto failed = adapter.allocate_block(manager, domain);
  require(failed.status == huam::Status::PoolExhausted,
          "middle-pool exhaustion was not reported");
  require(failed.failed_shard_index == 1,
          "failure did not identify exhausted middle shard");
  require(adapter.available_pages(0) == before0,
          "intermediate failure did not roll back earlier pages");
  require(manager.stats().rolled_back_resources > 0,
          "intermediate failure did not record a rollback");

  auto bf16_blocker = adapter.acquire_bf16_slot(manager, 0, domain);
  require(bf16_blocker.status == huam::Status::Ok,
          "BF16 slot blocker allocation failed");
  auto slot_exhausted = adapter.allocate_block(
      manager, domain, kvarn::KvarnBf16AllocationMode::Bundled);
  require(slot_exhausted.status == huam::Status::PoolExhausted,
          "BF16 exhaustion was not reported transactionally");
  require(adapter.available_pages(0) == before0,
          "BF16 exhaustion leaked a page reservation");
  require(manager.stats().rolled_back_resources >= 2,
          "BF16 exhaustion did not roll back its page");

  require(manager.release(bf16_blocker.handle) == huam::Status::Ok,
          "BF16 blocker release failed");
  require(adapter.release_block_allocation(manager, blocker) ==
              huam::Status::Ok,
          "middle blocker release failed");

  if (device_count > 1) {
    const int dual_devices[] = {0, 1};
    const std::uint32_t one_layer[] = {4};
    kvarn::KvarnStorageAdapter dual(kvarn::KvarnStorageConfig::make_uniform(
        one_layer, dual_devices, 2, 1, 0));
    huam::HuamBlockManager dual_manager;
    require(dual.register_with(dual_manager) == huam::Status::Ok,
            "dual rollback register failed");
    const auto dual_domain = dual.make_compatibility_domain(43);
    const std::uint32_t gpu1_shard[] = {1};
    auto gpu1_blocker =
        dual.allocate_block(dual_manager, dual_domain,
                            kvarn::KvarnBf16AllocationMode::None, gpu1_shard);
    require(gpu1_blocker.status == huam::Status::Ok,
            "GPU1 blocker allocation failed");
    auto cross_gpu_failure = dual.allocate_block(dual_manager, dual_domain);
    require(cross_gpu_failure.status == huam::Status::PoolExhausted &&
                cross_gpu_failure.failed_shard_index == 1,
            "second-GPU exhaustion was not identified");
    require(dual.available_pages(0) == 1,
            "second-GPU failure did not roll back GPU0 reservation");
    require(dual_manager.stats().rolled_back_resources == 1,
            "second-GPU failure did not record the first-GPU rollback");
    require(dual_manager.release(gpu1_blocker.kv_block) == huam::Status::Ok,
            "GPU1 blocker release failed");
    require(dual.available_pages(0) == 1 && dual.available_pages(1) == 1,
            "second-GPU rollback profile leaked a page");
    std::printf("ROLLBACK_PROFILE: second GPU exhaustion rolled back first-GPU "
                "allocation\n");
  }
}

void verify_dual_gpu_layout(int device_count) {
  if (device_count < 2) {
    return;
  }
  const std::uint32_t layers[] = {6};
  const int devices[] = {0, 1};
  auto config =
      kvarn::KvarnStorageConfig::make_uniform(layers, devices, 2, 2, 1);
  config.shards[0].num_kv_heads = 2;
  config.shards[0].page_capacity = 2;
  config.shards[0].bf16_slot_capacity = 1;
  config.shards[0].page_allocation_order = {1, 0};
  config.shards[1].num_kv_heads = 4;
  config.shards[1].page_capacity = 3;
  config.shards[1].bf16_slot_capacity = 2;
  config.shards[1].page_allocation_order = {2, 0, 1};

  kvarn::KvarnStorageAdapter adapter(std::move(config));
  huam::HuamBlockManager manager;
  require(adapter.register_with(manager) == huam::Status::Ok,
          "dual layout register failed");
  const auto domain = adapter.make_compatibility_domain(45, 9);
  auto allocation = adapter.allocate_block(manager, domain);
  require(allocation.status == huam::Status::Ok,
          "dual-GPU page allocation failed");
  require(manager.seal(allocation.kv_block) == huam::Status::Ok,
          "dual-GPU block seal failed");

  kvarn::KvarnScopedBlockUse use;
  require(use.acquire_shared(manager, allocation.kv_block) == huam::Status::Ok,
          "dual-GPU shared use acquire failed");
  std::vector<kvarn::KvarnPageView> views;
  require(adapter.resolve_all_pages(use, views) == huam::Status::Ok &&
              views.size() == 2,
          "dual-GPU page resolution failed");
  require(views[0].device_id != views[1].device_id &&
              views[0].physical_page_id != views[1].physical_page_id,
          "dual-GPU test did not exercise heterogeneous physical IDs");

  std::array<cudaStream_t, 2> streams{};
  for (std::size_t i = 0; i < views.size(); ++i) {
    const auto &view = views[i];
    check_page_geometry(adapter.shard_geometry(view.shard_index));
    const std::uint8_t tag =
        static_cast<std::uint8_t>(93 + view.shard_index * 47);
    check(cudaSetDevice(view.device_id), "cudaSetDevice(dual layout)");
    check(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking),
          "cudaStreamCreate(dual)");
    fill_bytes<<<(view.k_data_bytes + 255) / 256, 256, 0, streams[i]>>>(
        reinterpret_cast<std::uint8_t *>(view.k_data), view.k_data_bytes, tag);
    fill_bytes<<<(view.k_meta_bytes + 255) / 256, 256, 0, streams[i]>>>(
        reinterpret_cast<std::uint8_t *>(view.k_meta), view.k_meta_bytes,
        tag + 1);
    fill_bytes<<<(view.v_data_bytes + 255) / 256, 256, 0, streams[i]>>>(
        view.v_data, view.v_data_bytes, tag + 2);
    fill_bytes<<<(view.v_meta_bytes + 255) / 256, 256, 0, streams[i]>>>(
        reinterpret_cast<std::uint8_t *>(view.v_meta), view.v_meta_bytes,
        tag + 3);
    check(cudaGetLastError(), "dual-GPU KVarN kernels");
    check(cudaStreamSynchronize(streams[i]),
          "cudaStreamSynchronize(dual pattern)");
    check_pattern(view.k_data, view.k_data_bytes, tag, view.device_id);
    check_pattern(view.k_meta, view.k_meta_bytes, tag + 1, view.device_id);
    check_pattern(view.v_data, view.v_data_bytes, tag + 2, view.device_id);
    check_pattern(view.v_meta, view.v_meta_bytes, tag + 3, view.device_id);
    delayed_touch<<<1, 1, 0, streams[i]>>>(
        reinterpret_cast<std::uint8_t *>(view.k_data), view.k_data_bytes,
        25000000ULL);
    check(cudaGetLastError(), "dual-GPU delayed consumer");
  }

  const auto footprint = adapter.memory_footprint();
  require(footprint.per_device.size() == 2,
          "dual-GPU VRAM footprint did not separate devices");
  for (std::uint32_t shard = 0; shard < adapter.shard_count(); ++shard) {
    const auto &geometry = adapter.shard_geometry(shard);
    require(geometry.bf16_slot_capacity > 0,
            "dual-GPU BF16 V allocation missing");
    require(geometry.total_tail_v_pool_bytes ==
                geometry.bf16_slot_capacity * geometry.tail_v_slot_bytes,
            "dual-GPU BF16 V size mismatch");
  }

  huam::CudaFencePool fences;
  const auto handle = allocation.kv_block;
  huam::Status owner_release_status = huam::Status::PoolBackendError;
  std::thread owner_releaser([&] {
    owner_release_status =
        adapter.release_block_allocation(manager, allocation);
  });
  owner_releaser.join();
  require(
      owner_release_status == huam::Status::Ok,
      "dual-GPU owner release failed during the submission-to-fence window");
  require(adapter.available_pages(0) == 1 && adapter.available_pages(1) == 2,
          "dual-GPU resources recycled before the scoped reference was fenced");
  use.record_stream(fences, views[0].device_id, streams[0]);
  use.record_stream(fences, views[1].device_id, streams[1]);
  require(use.release() == huam::Status::Ok,
          "dual-GPU fenced scope release failed");
  require(manager.inspect(handle).has_value(),
          "dual-GPU block recycled before stream completion");
  for (std::size_t i = 0; i < streams.size(); ++i) {
    check(cudaSetDevice(views[i].device_id), "cudaSetDevice(dual sync)");
    check(cudaStreamSynchronize(streams[i]), "cudaStreamSynchronize(dual use)");
    check(cudaStreamDestroy(streams[i]), "cudaStreamDestroy(dual)");
  }
  const auto result = manager.reclaim_ready_blocks();
  require(result.reclaimed_blocks == 1 && adapter.available_pages(0) == 2 &&
              adapter.available_pages(1) == 3,
          "dual-GPU resources were not recycled after both stream fences");

  std::printf("DUAL_PROFILE: layer=6, devices=2, local_heads=2/4, pages=2/3, "
              "bf16_slots=1/2\n");
  std::puts("ASYNC_PROFILE: submission-to-fence window protected on both GPUs");
  for (const auto &device : footprint.per_device) {
    std::printf("GPU_FOOTPRINT: device=%d vram_bytes=%zu\n", device.device_id,
                device.total_vram_bytes);
  }
  std::printf("HOST_FOOTPRINT: metadata_bytes=%zu pinned_bytes=%zu\n",
              footprint.host_metadata_bytes, footprint.pinned_host_bytes);
  std::printf("HUAM_FOOTPRINT: estimated_bytes=%zu\n",
              manager.metadata_footprint().estimated_total_bytes);
}

void verify_fragmentation_stress() {
  const std::uint32_t layers[] = {3, 7};
  const int devices[] = {0};
  kvarn::KvarnStorageAdapter adapter(
      kvarn::KvarnStorageConfig::make_uniform(layers, devices, 2, 3, 2));
  huam::HuamBlockManager manager;
  require(adapter.register_with(manager) == huam::Status::Ok,
          "fragmentation register failed");
  const auto domain = adapter.make_compatibility_domain(48);
  std::vector<kvarn::KvarnBlockAllocation> held;
  held.reserve(3);
  for (int i = 0; i < 3; ++i) {
    held.push_back(adapter.allocate_block(manager, domain));
    require(held.back().status == huam::Status::Ok,
            "fragmentation initial allocation failed");
  }
  require(adapter.release_block_allocation(manager, held[0]) ==
                  huam::Status::Ok &&
              adapter.release_block_allocation(manager, held[2]) ==
                  huam::Status::Ok,
          "fragmentation hole release failed");
  auto replacement0 = adapter.allocate_block(manager, domain);
  auto replacement1 = adapter.allocate_block(manager, domain);
  require(replacement0.status == huam::Status::Ok &&
              replacement1.status == huam::Status::Ok,
          "fragmentation hole reuse failed");

  std::array<huam::BlockHandle, 3> live{held[1].kv_block, replacement0.kv_block,
                                        replacement1.kv_block};
  for (std::uint32_t shard = 0; shard < adapter.shard_count(); ++shard) {
    std::vector<huam::PhysicalSlotId> ids;
    for (const auto handle : live) {
      for (const auto &resource : resources_for(manager, handle)) {
        if (resource.subresource_index == shard &&
            resource.role_tag ==
                static_cast<std::uint32_t>(kvarn::KvarnResourceRole::KvPage)) {
          ids.push_back(resource.physical_id);
        }
      }
    }
    std::sort(ids.begin(), ids.end());
    require(ids.size() == 3 &&
                std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
            "fragmented live blocks share a physical page ID");
  }
  require(adapter.release_block_allocation(manager, held[1]) ==
                  huam::Status::Ok &&
              adapter.release_block_allocation(manager, replacement0) ==
                  huam::Status::Ok &&
              adapter.release_block_allocation(manager, replacement1) ==
                  huam::Status::Ok,
          "fragmentation live block release failed");

  for (int i = 0; i < 256; ++i) {
    auto allocation = adapter.allocate_block(manager, domain);
    require(allocation.status == huam::Status::Ok,
            "reuse stress allocation failed");
    require(adapter.release_block_allocation(manager, allocation) ==
                huam::Status::Ok,
            "reuse stress release failed");
  }
  require(adapter.available_pages(0) == 3 && adapter.available_pages(1) == 3,
          "fragmentation stress leaked physical pages");
  std::puts(
      "FRAGMENTATION_PROFILE: three-way holes and 256-generation reuse passed");
}

void verify_fail_closed_recycle() {
  const std::uint32_t layers[] = {0};
  const int devices[] = {0};
  kvarn::KvarnStorageAdapter adapter(
      kvarn::KvarnStorageConfig::make_uniform(layers, devices, 2, 1, 0));
  huam::HuamBlockManager manager;
  require(adapter.register_with(manager) == huam::Status::Ok,
          "fail-closed register failed");
  auto allocation =
      adapter.allocate_block(manager, adapter.make_compatibility_domain(49));
  require(allocation.status == huam::Status::Ok,
          "fail-closed allocation failed");
  require(manager.seal(allocation.kv_block) == huam::Status::Ok,
          "fail-closed seal failed");
  kvarn::KvarnScopedBlockUse use;
  require(use.acquire_shared(manager, allocation.kv_block) == huam::Status::Ok,
          "fail-closed scope acquire failed");
  use.add_fence(std::make_shared<TestFailedFence>());
  require(adapter.release_block_allocation(manager, allocation) ==
              huam::Status::Ok,
          "fail-closed owner release failed");
  require(use.release() == huam::Status::FenceError,
          "fence error did not propagate from HUAM");
  require(adapter.available_pages(0) == 0 &&
              manager.stats().quarantined_blocks == 1,
          "resource was recycled after a fence error");
  std::puts("FAIL_CLOSED_PROFILE: errored page fence quarantined the physical "
            "allocation");
}

void measure_reservation_cost() {
  const std::uint32_t layers[] = {0};
  const int devices[] = {0};
  kvarn::KvarnStorageAdapter adapter(
      kvarn::KvarnStorageConfig::make_uniform(layers, devices, 2, 1, 0));
  huam::HuamBlockManager manager;
  require(adapter.register_with(manager) == huam::Status::Ok,
          "cost profile register failed");
  const auto domain = adapter.make_compatibility_domain(46);
  std::vector<std::uint64_t> allocate_ns;
  std::vector<std::uint64_t> release_ns;
  allocate_ns.reserve(1000);
  release_ns.reserve(1000);
  for (int i = 0; i < 1100; ++i) {
    const auto begin_alloc = std::chrono::steady_clock::now();
    auto allocation = adapter.allocate_block(manager, domain);
    const auto end_alloc = std::chrono::steady_clock::now();
    require(allocation.status == huam::Status::Ok,
            "cost profile allocation failed");
    const auto begin_release = std::chrono::steady_clock::now();
    require(adapter.release_block_allocation(manager, allocation) ==
                huam::Status::Ok,
            "cost profile release failed");
    const auto end_release = std::chrono::steady_clock::now();
    if (i >= 100) {
      allocate_ns.push_back(
          std::chrono::duration_cast<std::chrono::nanoseconds>(end_alloc -
                                                               begin_alloc)
              .count());
      release_ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               end_release - begin_release)
                               .count());
    }
  }
  const auto median = [](std::vector<std::uint64_t> &values) {
    std::nth_element(values.begin(), values.begin() + values.size() / 2,
                     values.end());
    return values[values.size() / 2];
  };
  const auto footprint = adapter.memory_footprint();
  std::printf(
      "CPU_COST: samples=1000 allocate_median_ns=%llu release_median_ns=%llu\n",
      static_cast<unsigned long long>(median(allocate_ns)),
      static_cast<unsigned long long>(median(release_ns)));
  std::printf(
      "SINGLE_FOOTPRINT: vram_bytes=%zu metadata_bytes=%zu pinned_bytes=%zu\n",
      footprint.total_vram_bytes, footprint.host_metadata_bytes,
      footprint.pinned_host_bytes);
}

void verify_bf16_slots_and_fences() {
  const int devices[] = {0};
  const std::uint32_t layers[] = {3};
  kvarn::KvarnStorageAdapter adapter(kvarn::KvarnStorageConfig::make_uniform(
      layers, devices, 2, 2, 2, 8, false, false));
  huam::HuamBlockManager manager;
  require(adapter.register_with(manager) == huam::Status::Ok,
          "BF16 register failed");
  const auto domain = adapter.make_compatibility_domain(44);
  auto allocation = adapter.allocate_block(
      manager, domain, kvarn::KvarnBf16AllocationMode::DetachablePerShard);
  require(allocation.status == huam::Status::Ok &&
              allocation.detached_bf16_leases.size() == 1,
          "detachable BF16 allocation failed");
  require(manager.seal(allocation.kv_block) == huam::Status::Ok,
          "BF16 page seal failed");
  require(manager.seal(allocation.detached_bf16_leases[0]) == huam::Status::Ok,
          "BF16 slot seal failed");

  kvarn::KvarnScopedBlockUse page_use;
  kvarn::KvarnScopedBlockUse slot_use;
  require(page_use.acquire_shared(manager, allocation.kv_block) ==
              huam::Status::Ok,
          "BF16 page retain failed");
  require(slot_use.acquire_shared(
              manager, allocation.detached_bf16_leases[0]) == huam::Status::Ok,
          "BF16 slot retain failed");
  kvarn::KvarnBf16SlotView slot_view{};
  require(adapter.resolve_bf16_slot(slot_use, 0, slot_view) == huam::Status::Ok,
          "BF16 slot resolve failed");
  const auto geometry = adapter.shard_geometry(0);
  require(slot_view.tail_v_bytes == geometry.tail_v_slot_bytes &&
              slot_view.tail_k_bf16 == nullptr && slot_view.tail_k_bytes == 0,
          "K8V2 BF16 slot layout mismatch");
  check(cudaSetDevice(slot_view.device_id), "cudaSetDevice(BF16 fill)");
  fill_bytes<<<(slot_view.tail_v_bytes + 255) / 256, 256>>>(
      reinterpret_cast<std::uint8_t *>(slot_view.tail_v_bf16),
      slot_view.tail_v_bytes, 71);
  check(cudaGetLastError(), "BF16 slot pattern kernel");
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(BF16)");
  check_pattern(slot_view.tail_v_bf16, slot_view.tail_v_bytes, 71,
                slot_view.device_id);

  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        "cudaStreamCreate");
  huam::CudaFencePool fences;
  require(adapter.bind_bf16_slot_to_page(page_use, 0, slot_use, fences,
                                         stream) == huam::Status::Ok,
          "bind BF16 slot to page failed");
  require(adapter.prepare_page_for_v2_access(page_use, 0, fences, stream) ==
              huam::Status::IllegalTransition,
          "V2 access accepted a BF16-resident page");
  require(adapter.begin_layer_v2_flush(page_use, 0) == huam::Status::Ok,
          "begin layer flush failed");
  require(adapter.prepare_page_for_v2_access(page_use, 0, fences, stream) ==
              huam::Status::IllegalTransition,
          "V2 access accepted a page while flush was in flight");
  kvarn::KvarnPageView page_view{};
  require(adapter.resolve_page(page_use, 0, page_view) == huam::Status::Ok,
          "scoped page resolution failed");
  const auto page_id = page_view.physical_page_id;
  check(cudaSetDevice(page_view.device_id), "cudaSetDevice(flush map)");
  write_i32<<<1, 1, 0, stream>>>(page_view.d_page_to_pool_slot_entry, -1);
  check(cudaGetLastError(), "simulated KVarN flush map update");
  delayed_touch<<<1, 1, 0, stream>>>(
      reinterpret_cast<std::uint8_t *>(page_view.k_data),
      page_view.k_data_bytes, 50000000ULL);
  check(cudaGetLastError(), "simulated asynchronous KVarN flush");
  auto pending_flush_fence = fences.record(0, stream);
  require(adapter.complete_layer_v2_flush_and_release_bf16(
              manager, allocation, page_use, 0, slot_use, pending_flush_fence,
              true) == huam::Status::IllegalTransition,
          "pending KVarN flush was reported as QuantizedV2");
  require(adapter.page_physical_state(0, static_cast<std::uint32_t>(page_id)) ==
              kvarn::KvarnPagePhysicalState::FlushingToV2,
          "pending KVarN flush changed the per-layer physical state");
  check(cudaStreamSynchronize(stream),
        "cudaStreamSynchronize(map and flush work)");
  std::int32_t map_value = 0;
  check(cudaMemcpy(&map_value, page_view.d_page_to_pool_slot_entry,
                   sizeof(map_value), cudaMemcpyDeviceToHost),
        "read page-to-slot mapping");
  require(map_value == -1, "async slot map clear did not reach device");
  auto flush_fence = fences.record(0, stream);
  require(adapter.complete_layer_v2_flush_and_release_bf16(
              manager, allocation, page_use, 0, slot_use, flush_fence, true) ==
              huam::Status::Ok,
          "complete layer flush failed");
  require(adapter.page_physical_state(0, static_cast<std::uint32_t>(page_id)) ==
              kvarn::KvarnPagePhysicalState::QuantizedV2,
          "physical page state did not transition to V2");
  require(adapter.clear_page_slot_mapping_async(page_use, 0, fences, stream) ==
              huam::Status::Ok,
          "clear page slot mapping failed");
  check(cudaStreamSynchronize(stream), "wait for page-slot clear");

  const huam::BlockHandle fenced_handle = allocation.kv_block;
  require(adapter.resolve_page(page_use, 0, page_view) == huam::Status::Ok,
          "resolve page before delayed work failed");
  delayed_touch<<<1, 1, 0, stream>>>(
      reinterpret_cast<std::uint8_t *>(page_view.k_data),
      page_view.k_data_bytes, 50000000ULL);
  check(cudaGetLastError(), "delayed page consumer");
  huam::Status owner_release_status = huam::Status::PoolBackendError;
  std::thread owner_releaser([&] {
    owner_release_status =
        adapter.release_block_allocation(manager, allocation);
  });
  owner_releaser.join();
  require(owner_release_status == huam::Status::Ok,
          "release with active page scope failed");
  require(adapter.available_pages(0) == 1,
          "page recycled while retained use was active");
  const auto held = manager.inspect(fenced_handle);
  require(held.has_value() && held->ref_count == 1,
          "scope failed to protect the final reference");
  page_use.record_stream(fences, 0, stream);
  require(page_use.release() == huam::Status::Ok,
          "release fenced page scope failed");
  require(adapter.available_pages(0) == 1,
          "page recycled before CUDA fence completion");
  check(cudaStreamSynchronize(stream), "wait for protected page work");
  const auto reclaimed = manager.reclaim_ready_blocks();
  require(reclaimed.reclaimed_blocks == 1 && adapter.available_pages(0) == 2,
          "page was not recycled after all fences completed");
  require(manager.inspect(fenced_handle) == std::nullopt,
          "recycled block handle stayed valid");
  require(slot_use.release() == huam::Status::Ok, "release BF16 scope failed");
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");
}

void verify_layer_local_state_and_tail_k() {
  const std::uint32_t layers[] = {2, 10};
  const int devices[] = {0};
  auto config = kvarn::KvarnStorageConfig::make_uniform(layers, devices, 1, 1,
                                                        2, 8, true, true);
  kvarn::KvarnStorageAdapter adapter(std::move(config));
  huam::HuamBlockManager manager;
  require(adapter.register_with(manager) == huam::Status::Ok,
          "layer-local register failed");
  const auto domain = adapter.make_compatibility_domain(47);
  auto allocation = adapter.allocate_block(
      manager, domain, kvarn::KvarnBf16AllocationMode::Bundled);
  require(allocation.status == huam::Status::Ok,
          "layer-local bundled allocation failed");
  require(manager.seal(allocation.kv_block) == huam::Status::Ok,
          "layer-local seal failed");
  kvarn::KvarnScopedBlockUse use;
  require(use.acquire_shared(manager, allocation.kv_block) == huam::Status::Ok,
          "layer-local retain failed");

  kvarn::KvarnPageView layer0{};
  kvarn::KvarnPageView layer1{};
  require(adapter.resolve_page(use, 0, layer0) == huam::Status::Ok &&
              adapter.resolve_page(use, 1, layer1) == huam::Status::Ok,
          "layer-local page resolution failed");
  require(layer0.d_page_to_pool_slot_entry != layer1.d_page_to_pool_slot_entry,
          "page-to-slot mappings were unified across layers");
  kvarn::KvarnBf16SlotView slot0{};
  kvarn::KvarnBf16SlotView slot1{};
  require(adapter.resolve_bf16_slot(use, 0, slot0) == huam::Status::Ok &&
              adapter.resolve_bf16_slot(use, 1, slot1) == huam::Status::Ok,
          "layer-local BF16 slot resolution failed");
  auto extra_slot = adapter.acquire_bf16_slot(manager, 0, domain);
  require(extra_slot.status == huam::Status::Ok,
          "second BF16 slot reservation failed");
  require(manager.seal(extra_slot.handle) == huam::Status::Ok,
          "second BF16 slot seal failed");
  kvarn::KvarnScopedBlockUse extra_slot_use;
  require(extra_slot_use.acquire_shared(manager, extra_slot.handle) ==
              huam::Status::Ok,
          "second BF16 slot retain failed");
  kvarn::KvarnBf16SlotView slot_extra{};
  require(adapter.resolve_bf16_slot(extra_slot_use, 0, slot_extra) ==
              huam::Status::Ok,
          "second BF16 slot resolution failed");
  const auto exhausted_slot = adapter.acquire_bf16_slot(manager, 0, domain);
  require(exhausted_slot.status == huam::Status::PoolExhausted,
          "BF16 slot exhaustion was not enforced");
  require(slot0.tail_k_bf16 != nullptr && slot1.tail_k_bf16 != nullptr &&
              slot0.tail_k_bytes ==
                  adapter.shard_geometry(0).tail_k_slot_bytes &&
              slot1.tail_k_bytes == adapter.shard_geometry(1).tail_k_slot_bytes,
          "required K BF16 tail allocation missing or mis-sized");
  require(slot_extra.bf16_slot_id != slot0.bf16_slot_id &&
              !overlaps(slot_extra.tail_v_bf16, slot_extra.tail_v_bytes,
                        slot0.tail_v_bf16, slot0.tail_v_bytes) &&
              !overlaps(slot_extra.tail_k_bf16, slot_extra.tail_k_bytes,
                        slot0.tail_k_bf16, slot0.tail_k_bytes),
          "distinct BF16 slots overlap or share a physical slot ID");

  for (const auto &slot : {slot0, slot_extra}) {
    check(cudaSetDevice(slot.device_id), "cudaSetDevice(tail K pattern)");
    fill_bytes<<<(slot.tail_v_bytes + 255) / 256, 256>>>(
        reinterpret_cast<std::uint8_t *>(slot.tail_v_bf16), slot.tail_v_bytes,
        static_cast<std::uint8_t>(121 + slot.bf16_slot_id));
    fill_bytes<<<(slot.tail_k_bytes + 255) / 256, 256>>>(
        reinterpret_cast<std::uint8_t *>(slot.tail_k_bf16), slot.tail_k_bytes,
        static_cast<std::uint8_t>(141 + slot.bf16_slot_id));
    check(cudaGetLastError(), "tail K/V pattern kernels");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(tail K/V)");
    check_pattern(slot.tail_v_bf16, slot.tail_v_bytes,
                  static_cast<std::uint8_t>(121 + slot.bf16_slot_id),
                  slot.device_id);
    check_pattern(slot.tail_k_bf16, slot.tail_k_bytes,
                  static_cast<std::uint8_t>(141 + slot.bf16_slot_id),
                  slot.device_id);
  }

  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        "cudaStreamCreate(layer-local)");
  huam::CudaFencePool fences;
  require(adapter.bind_bf16_slot_to_page(use, 0, use, fences, stream) ==
              huam::Status::Ok,
          "layer-local BF16 bind failed");
  check(cudaStreamSynchronize(stream),
        "cudaStreamSynchronize(layer-local map)");
  std::int32_t map_value = -1;
  check(cudaMemcpy(&map_value, layer0.d_page_to_pool_slot_entry,
                   sizeof(map_value), cudaMemcpyDeviceToHost),
        "read bound page slot");
  require(map_value == static_cast<std::int32_t>(slot0.bf16_slot_id),
          "BF16 page map was not written");
  require(adapter.page_physical_state(0, layer0.physical_page_id) ==
                  kvarn::KvarnPagePhysicalState::Bf16Resident &&
              adapter.page_physical_state(1, layer1.physical_page_id) ==
                  kvarn::KvarnPagePhysicalState::AllocatedUnbound,
          "BF16/V2 physical state leaked between layers");

  require(adapter.release_block_allocation(manager, allocation) ==
              huam::Status::Ok,
          "layer-local release failed");
  require(use.release() == huam::Status::Ok,
          "layer-local scope release failed");
  require(manager.release(extra_slot.handle) == huam::Status::Ok,
          "second BF16 slot owner release failed");
  require(extra_slot_use.release() == huam::Status::Ok,
          "second BF16 slot scope release failed");
  check(cudaStreamSynchronize(stream),
        "cudaStreamSynchronize(layer-local fences)");
  (void)manager.reclaim_ready_blocks();
  require(adapter.available_pages(0) == 1 && adapter.available_pages(1) == 1,
          "layer-local pages were not recycled");
  require(adapter.available_bf16_slots(0) == 2 &&
              adapter.available_bf16_slots(1) == 2,
          "layer-local BF16 slots were not recycled");

  auto reused = adapter.allocate_block(manager, domain,
                                       kvarn::KvarnBf16AllocationMode::Bundled);
  require(reused.status == huam::Status::Ok,
          "dirty-map reuse allocation failed");
  require(manager.seal(reused.kv_block) == huam::Status::Ok,
          "dirty-map reuse seal failed");
  kvarn::KvarnScopedBlockUse reused_use;
  require(reused_use.acquire_shared(manager, reused.kv_block) ==
              huam::Status::Ok,
          "dirty-map reuse retain failed");
  kvarn::KvarnPageView reused_page{};
  require(adapter.resolve_page(reused_use, 0, reused_page) == huam::Status::Ok,
          "dirty-map reused page resolve failed");
  require(adapter.prepare_page_for_v2_access(reused_use, 0, fences, stream) ==
              huam::Status::Ok,
          "prepare reused page for V2 failed");
  check(cudaStreamSynchronize(stream),
        "cudaStreamSynchronize(V2 page prepare)");
  check(cudaMemcpy(&map_value, reused_page.d_page_to_pool_slot_entry,
                   sizeof(map_value), cudaMemcpyDeviceToHost),
        "read prepared page slot");
  require(map_value == -1, "reused page retained a stale BF16 slot mapping");
  require(adapter.release_block_allocation(manager, reused) == huam::Status::Ok,
          "dirty-map reused block release failed");
  require(reused_use.release() == huam::Status::Ok,
          "dirty-map reuse scope release failed");
  check(cudaStreamSynchronize(stream),
        "cudaStreamSynchronize(dirty-map fence)");
  (void)manager.reclaim_ready_blocks();
  check(cudaStreamDestroy(stream), "cudaStreamDestroy(layer-local)");
  std::puts("LAYER_STATE_PROFILE: local BF16/V2 state and K tail pool "
            "validated independently per layer");
}

void verify_configuration_guards() {
  const std::uint32_t layers[] = {0};
  const int devices[] = {0};
  auto bad = kvarn::KvarnStorageConfig::make_uniform(layers, devices, 2, 1, 0);
  bad.shards[0].head_dim = 128;
  bool rejected = false;
  try {
    kvarn::KvarnStorageAdapter invalid(std::move(bad));
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "unsupported KVarN head dimension was accepted");
}

} // namespace

int main() {
  try {
    int device_count = 0;
    check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count > 0, "huam_kvarn_storage_test requires a CUDA device");

    verify_configuration_guards();
    verify_layout_and_reuse(device_count);
    verify_transactional_rollback(device_count);
    verify_dual_gpu_layout(device_count);
    verify_bf16_slots_and_fences();
    verify_layer_local_state_and_tail_k();
    verify_fragmentation_stress();
    verify_fail_closed_recycle();
    measure_reservation_cost();

    std::puts("HUAM_KVARN_STORAGE_TEST_STATUS: PASS");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "HUAM_KVARN_STORAGE_TEST_STATUS: FAIL: %s\n",
                 error.what());
    return 1;
  }
}

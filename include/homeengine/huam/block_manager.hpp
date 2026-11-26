#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace homeengine::huam {

using PoolId = std::uint32_t;
using PhysicalSlotId = std::uint64_t;
using LogicalBlockId = std::uint64_t;

inline constexpr PoolId kInvalidPoolId = 0;
inline constexpr PhysicalSlotId kInvalidPhysicalSlotId = ~std::uint64_t{0};
inline constexpr LogicalBlockId kInvalidLogicalBlockId = 0;

// Storage tier of a physical resource. Non-GPU tiers are modeled in the
// ownership contract so future host/NVMe backends plug in without core changes.
enum class MemoryTier : std::uint8_t {
    GpuDevice = 0,
    CpuHost = 1,
    CpuPinned = 2,
    NvmeStorage = 3,
    Custom = 255,
};

struct DeviceLocation {
    MemoryTier tier = MemoryTier::GpuDevice;
    std::int32_t device_id = 0;

    [[nodiscard]] constexpr bool operator==(const DeviceLocation&) const noexcept = default;
};

// Unit system describing what a logical block or physical resource represents.
enum class GranularityKind : std::uint8_t {
    OpaqueState = 0,
    Tokens = 1,
    Bytes = 2,
    Custom = 255,
};

struct ResourceGranularity {
    GranularityKind kind = GranularityKind::OpaqueState;
    std::uint32_t units = 0;

    [[nodiscard]] static constexpr ResourceGranularity tokens(std::uint32_t count) noexcept {
        return ResourceGranularity{GranularityKind::Tokens, count};
    }

    [[nodiscard]] static constexpr ResourceGranularity non_tokenized() noexcept {
        return ResourceGranularity{GranularityKind::OpaqueState, 0};
    }

    [[nodiscard]] static constexpr ResourceGranularity bytes(std::uint32_t byte_count) noexcept {
        return ResourceGranularity{GranularityKind::Bytes, byte_count};
    }

    [[nodiscard]] constexpr bool operator==(const ResourceGranularity&) const noexcept = default;
};

// Opaque compatibility domain tag owned by callers/backends; HUAM core compares
// domains for equality without interpreting model or format internals.
struct CompatibilityDomain {
    std::uint64_t namespace_id = 0;
    std::uint64_t format_tag = 0;
    std::uint64_t topology_tag = 0;
    std::uint64_t aux_tag = 0;

    [[nodiscard]] constexpr bool operator==(const CompatibilityDomain&) const noexcept = default;
};

// Generational handle to a logical block; stale handles are rejected after recycle.
struct BlockHandle {
    std::uint32_t slot_index = 0;
    std::uint32_t generation = 0;

    [[nodiscard]] constexpr bool valid() const noexcept { return generation != 0; }
    [[nodiscard]] constexpr bool operator==(const BlockHandle&) const noexcept = default;
};

// Ownership and lifecycle states of a logical block, independent of physical formats.
enum class BlockState : std::uint8_t {
    Free = 0,
    MutableExclusive = 1,
    SealedImmutable = 2,
    PendingRecycle = 3,
};

enum class Status : std::uint8_t {
    Ok = 0,
    InvalidArgument = 1,
    InvalidPool = 2,
    StaleHandle = 3,
    DoubleRelease = 4,
    IllegalTransition = 5,
    BlockImmutable = 6,
    SharedBlockImmutable = 7,
    PoolExhausted = 8,
    PoolBackendError = 9,
    LogicalCapacityExhausted = 10,
    RefCountOverflow = 11,
    FenceError = 12,
    DomainMismatch = 13,
};

[[nodiscard]] const char* status_name(Status status) noexcept;
[[nodiscard]] const char* block_state_name(BlockState state) noexcept;

struct PoolDescriptor {
    PoolId pool_id = kInvalidPoolId;
    DeviceLocation location{};
    std::size_t slot_byte_size = 0;
    std::uint32_t capacity = 0;
    ResourceGranularity granularity{};
    std::uint64_t backend_tag = 0;
};

struct ReservedPhysicalSlot {
    PhysicalSlotId physical_id = kInvalidPhysicalSlotId;
    std::size_t byte_size = 0;
    std::uintptr_t address = 0;
    std::int32_t backend_error_code = 0;
};

struct PhysicalResource {
    PoolId pool_id = kInvalidPoolId;
    std::uint32_t role_tag = 0;
    std::uint32_t subresource_index = 0;
    DeviceLocation location{};
    ResourceGranularity granularity{};
    PhysicalSlotId physical_id = kInvalidPhysicalSlotId;
    std::size_t byte_size = 0;
    std::uintptr_t address = 0;
};

enum class PoolStatus : std::uint8_t {
    Ok = 0,
    Exhausted = 1,
    InvalidSlot = 2,
    BackendError = 3,
};

// Backend-agnostic pool contract for reserving and freeing physical slots.
class IResourcePool {
public:
    virtual ~IResourcePool() = default;

    [[nodiscard]] virtual const PoolDescriptor& descriptor() const noexcept = 0;
    [[nodiscard]] virtual PoolStatus reserve(ReservedPhysicalSlot& out_slot) noexcept = 0;
    [[nodiscard]] virtual PoolStatus release(PhysicalSlotId physical_id) noexcept = 0;
    [[nodiscard]] virtual std::uint32_t available_slots() const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t total_slots() const noexcept = 0;
};

// Thread-safe O(1) freelist slot pool supporting arbitrary physical ID mappings.
class SlotResourcePool final : public IResourcePool {
public:
    explicit SlotResourcePool(PoolDescriptor descriptor,
                              std::uintptr_t base_address = 0,
                              std::size_t slot_stride_bytes = 0,
                              PhysicalSlotId physical_id_offset = 0);

    SlotResourcePool(PoolDescriptor descriptor,
                     std::vector<PhysicalSlotId> explicit_physical_ids,
                     std::uintptr_t base_address = 0,
                     std::size_t slot_stride_bytes = 0);

    [[nodiscard]] const PoolDescriptor& descriptor() const noexcept override;
    [[nodiscard]] PoolStatus reserve(ReservedPhysicalSlot& out_slot) noexcept override;
    [[nodiscard]] PoolStatus release(PhysicalSlotId physical_id) noexcept override;
    [[nodiscard]] std::uint32_t available_slots() const noexcept override;
    [[nodiscard]] std::uint32_t total_slots() const noexcept override;

private:
    PoolDescriptor descriptor_;
    std::uintptr_t base_address_ = 0;
    std::size_t slot_stride_bytes_ = 0;
    PhysicalSlotId physical_id_offset_ = 0;
    bool use_explicit_ids_ = false;
    std::vector<PhysicalSlotId> explicit_ids_;
    mutable std::mutex mutex_;
    std::vector<std::uint32_t> free_indices_;
    std::vector<std::uint8_t> allocated_;
};

enum class FencePollStatus : std::uint8_t {
    Pending = 0,
    Complete = 1,
    Error = 2,
};

struct FencePollResult {
    FencePollStatus status = FencePollStatus::Complete;
    std::int32_t backend_error_code = 0;
    DeviceLocation location{};
};

// Non-blocking execution fence representing in-flight work on a device/stream.
class ExecutionFence {
public:
    virtual ~ExecutionFence() = default;

    [[nodiscard]] virtual FencePollResult poll() noexcept = 0;
    [[nodiscard]] virtual DeviceLocation location() const noexcept = 0;
};

// Aggregates an arbitrary number of fences across devices and streams.
// Reports Complete only when all sub-fences complete, and fails closed on Error.
class AggregateExecutionFence final : public ExecutionFence {
public:
    explicit AggregateExecutionFence(std::vector<std::shared_ptr<ExecutionFence>> fences,
                                     DeviceLocation aggregate_location = {});

    [[nodiscard]] FencePollResult poll() noexcept override;
    [[nodiscard]] DeviceLocation location() const noexcept override;
    [[nodiscard]] std::size_t pending_count() const noexcept;

private:
    DeviceLocation location_;
    mutable std::mutex mutex_;
    std::vector<std::shared_ptr<ExecutionFence>> pending_;
    bool faulted_ = false;
    std::int32_t error_code_ = 0;
    DeviceLocation fault_location_{};
};

struct HuamBlockManagerConfig {
    std::size_t initial_slot_capacity = 0;
    std::size_t max_logical_blocks = 0;  // 0 means unbounded logical block table growth
    bool auto_reclaim_on_exhaustion = true;
    std::size_t active_fence_prune_threshold = 16;
};

struct ResourceRequest {
    PoolId pool_id = kInvalidPoolId;
    std::uint32_t role_tag = 0;
    std::uint32_t subresource_index = 0;
    std::optional<ResourceGranularity> granularity_override{};
};

struct AllocateRequest {
    CompatibilityDomain domain{};
    ResourceGranularity block_granularity{};
    std::span<const ResourceRequest> resources{};
};

struct AllocateResult {
    Status status = Status::Ok;
    BlockHandle handle{};
    LogicalBlockId logical_id = kInvalidLogicalBlockId;
    PoolId failed_pool_id = kInvalidPoolId;
    std::int32_t backend_error_code = 0;
};

struct ReclaimResult {
    std::size_t reclaimed_blocks = 0;
    std::size_t still_pending = 0;
    std::size_t newly_quarantined = 0;
    std::size_t total_quarantined = 0;
};

struct BlockSnapshot {
    BlockHandle handle{};
    LogicalBlockId logical_id = kInvalidLogicalBlockId;
    BlockState state = BlockState::Free;
    std::uint32_t ref_count = 0;
    CompatibilityDomain domain{};
    ResourceGranularity block_granularity{};
    std::size_t resource_count = 0;
    std::size_t attached_fence_count = 0;
    bool fence_faulted = false;
    std::int32_t last_fence_error = 0;
};

struct ManagerStats {
    std::uint64_t total_allocations = 0;
    std::uint64_t failed_allocations = 0;
    std::uint64_t rolled_back_allocations = 0;
    std::uint64_t rolled_back_resources = 0;
    std::uint64_t sealed_blocks = 0;
    std::uint64_t retains = 0;
    std::uint64_t releases = 0;
    std::uint64_t recycled_blocks = 0;
    std::uint64_t fence_errors = 0;
    std::uint64_t quarantined_blocks = 0;
    std::size_t active_blocks = 0;
    std::size_t pending_recycle_blocks = 0;
    std::size_t free_logical_slots = 0;
    std::size_t registered_pools = 0;
};

struct MetadataFootprint {
    std::size_t block_record_bytes = 0;
    std::size_t physical_resource_bytes = 0;
    std::size_t fence_handle_bytes = 0;
    std::size_t logical_slot_capacity = 0;
    std::size_t live_logical_blocks = 0;
    std::size_t total_physical_resource_entries = 0;
    std::size_t total_attached_fences = 0;
    std::size_t registered_pools = 0;
    std::size_t estimated_total_bytes = 0;
};

// Generic, backbone-independent block ownership and lifecycle manager.
// Dissociates logical block identity, physical resource placement, compatibility
// domain, reference count, generation, ownership state, and execution fences.
class HuamBlockManager {
public:
    explicit HuamBlockManager(HuamBlockManagerConfig config = {});
    ~HuamBlockManager();

    HuamBlockManager(const HuamBlockManager&) = delete;
    HuamBlockManager& operator=(const HuamBlockManager&) = delete;
    HuamBlockManager(HuamBlockManager&&) = delete;
    HuamBlockManager& operator=(HuamBlockManager&&) = delete;

    [[nodiscard]] Status register_pool(std::shared_ptr<IResourcePool> pool, PoolId& out_pool_id);

    [[nodiscard]] AllocateResult allocate(const AllocateRequest& request);
    [[nodiscard]] Status seal(BlockHandle handle);
    [[nodiscard]] Status retain(BlockHandle handle);
    [[nodiscard]] Status validate_mutable(BlockHandle handle) const;

    [[nodiscard]] Status attach_fence(BlockHandle handle, std::shared_ptr<ExecutionFence> fence);
    [[nodiscard]] Status attach_fences(BlockHandle handle,
                                       std::span<const std::shared_ptr<ExecutionFence>> fences);

    [[nodiscard]] Status release(BlockHandle handle,
                                 std::shared_ptr<ExecutionFence> fence = nullptr);

    [[nodiscard]] ReclaimResult reclaim_ready_blocks();

    [[nodiscard]] std::optional<BlockSnapshot> inspect(BlockHandle handle) const;
    [[nodiscard]] Status copy_resources(BlockHandle handle,
                                        std::span<PhysicalResource> out,
                                        std::size_t& out_count) const;
    [[nodiscard]] Status is_compatible(BlockHandle handle,
                                       const CompatibilityDomain& expected) const;

    [[nodiscard]] ManagerStats stats() const;
    [[nodiscard]] MetadataFootprint metadata_footprint() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::huam

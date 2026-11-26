#include "homeengine/huam/block_manager.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace homeengine::huam {
namespace {

struct BlockSlotRecord {
    std::uint32_t generation = 1;
    BlockState state = BlockState::Free;
    std::uint32_t ref_count = 0;
    LogicalBlockId logical_id = kInvalidLogicalBlockId;
    CompatibilityDomain domain{};
    ResourceGranularity block_granularity{};
    bool fence_faulted = false;
    std::int32_t last_fence_error = 0;
    std::vector<PhysicalResource> resources;
    std::vector<std::shared_ptr<ExecutionFence>> fences;
};

struct RegisteredPool {
    PoolId id = kInvalidPoolId;
    std::shared_ptr<IResourcePool> pool;
};

[[nodiscard]] std::uint32_t next_generation(std::uint32_t current) noexcept {
    const std::uint32_t candidate = current + 1;
    return candidate == 0 ? 1 : candidate;
}

}  // namespace

const char* status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok:
            return "Ok";
        case Status::InvalidArgument:
            return "InvalidArgument";
        case Status::InvalidPool:
            return "InvalidPool";
        case Status::StaleHandle:
            return "StaleHandle";
        case Status::DoubleRelease:
            return "DoubleRelease";
        case Status::IllegalTransition:
            return "IllegalTransition";
        case Status::BlockImmutable:
            return "BlockImmutable";
        case Status::SharedBlockImmutable:
            return "SharedBlockImmutable";
        case Status::PoolExhausted:
            return "PoolExhausted";
        case Status::PoolBackendError:
            return "PoolBackendError";
        case Status::LogicalCapacityExhausted:
            return "LogicalCapacityExhausted";
        case Status::RefCountOverflow:
            return "RefCountOverflow";
        case Status::FenceError:
            return "FenceError";
        case Status::DomainMismatch:
            return "DomainMismatch";
    }
    return "Unknown";
}

const char* block_state_name(BlockState state) noexcept {
    switch (state) {
        case BlockState::Free:
            return "Free";
        case BlockState::MutableExclusive:
            return "MutableExclusive";
        case BlockState::SealedImmutable:
            return "SealedImmutable";
        case BlockState::PendingRecycle:
            return "PendingRecycle";
    }
    return "Unknown";
}

SlotResourcePool::SlotResourcePool(PoolDescriptor descriptor,
                                   std::uintptr_t base_address,
                                   std::size_t slot_stride_bytes,
                                   PhysicalSlotId physical_id_offset)
    : descriptor_(descriptor),
      base_address_(base_address),
      slot_stride_bytes_(slot_stride_bytes == 0 ? descriptor.slot_byte_size : slot_stride_bytes),
      physical_id_offset_(physical_id_offset),
      allocated_(descriptor.capacity, 0) {
    if (descriptor_.capacity == 0) {
        throw std::invalid_argument("SlotResourcePool requires capacity > 0");
    }
    if (descriptor_.slot_byte_size == 0) {
        throw std::invalid_argument("SlotResourcePool requires slot_byte_size > 0");
    }
    if (physical_id_offset_ > kInvalidPhysicalSlotId - descriptor_.capacity) {
        throw std::invalid_argument("SlotResourcePool physical ID range overflows");
    }
    free_indices_.reserve(descriptor_.capacity);
    for (std::uint32_t i = descriptor_.capacity; i > 0; --i) {
        free_indices_.push_back(i - 1);
    }
}

SlotResourcePool::SlotResourcePool(PoolDescriptor descriptor,
                                   std::vector<PhysicalSlotId> explicit_physical_ids,
                                   std::uintptr_t base_address,
                                   std::size_t slot_stride_bytes)
    : descriptor_(descriptor),
      base_address_(base_address),
      slot_stride_bytes_(slot_stride_bytes == 0 ? descriptor.slot_byte_size : slot_stride_bytes),
      use_explicit_ids_(true),
      explicit_ids_(std::move(explicit_physical_ids)),
      allocated_(descriptor.capacity, 0) {
    if (descriptor_.capacity == 0) {
        throw std::invalid_argument("SlotResourcePool requires capacity > 0");
    }
    if (descriptor_.slot_byte_size == 0) {
        throw std::invalid_argument("SlotResourcePool requires slot_byte_size > 0");
    }
    if (explicit_ids_.size() != descriptor_.capacity) {
        throw std::invalid_argument("explicit_physical_ids size must match pool capacity");
    }
    std::vector<PhysicalSlotId> sorted = explicit_ids_;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        if (sorted[i] == kInvalidPhysicalSlotId) {
            throw std::invalid_argument("explicit_physical_ids cannot contain kInvalidPhysicalSlotId");
        }
        if (i > 0 && sorted[i] == sorted[i - 1]) {
            throw std::invalid_argument("explicit_physical_ids must be unique");
        }
    }
    free_indices_.reserve(descriptor_.capacity);
    for (std::uint32_t i = descriptor_.capacity; i > 0; --i) {
        free_indices_.push_back(i - 1);
    }
}

const PoolDescriptor& SlotResourcePool::descriptor() const noexcept { return descriptor_; }

PoolStatus SlotResourcePool::reserve(ReservedPhysicalSlot& out_slot) noexcept {
    std::lock_guard lock(mutex_);
    if (free_indices_.empty()) {
        return PoolStatus::Exhausted;
    }
    const std::uint32_t idx = free_indices_.back();
    free_indices_.pop_back();
    allocated_[idx] = 1;

    out_slot.physical_id =
        use_explicit_ids_ ? explicit_ids_[idx] : (physical_id_offset_ + static_cast<PhysicalSlotId>(idx));
    out_slot.byte_size = descriptor_.slot_byte_size;
    out_slot.address = base_address_ == 0
                           ? 0
                           : (base_address_ + static_cast<std::uintptr_t>(idx) * slot_stride_bytes_);
    out_slot.backend_error_code = 0;
    return PoolStatus::Ok;
}

PoolStatus SlotResourcePool::release(PhysicalSlotId physical_id) noexcept {
    if (physical_id == kInvalidPhysicalSlotId) {
        return PoolStatus::InvalidSlot;
    }
    std::lock_guard lock(mutex_);
    std::uint32_t idx = descriptor_.capacity;
    if (!use_explicit_ids_) {
        if (physical_id < physical_id_offset_) {
            return PoolStatus::InvalidSlot;
        }
        const PhysicalSlotId rel = physical_id - physical_id_offset_;
        if (rel >= descriptor_.capacity) {
            return PoolStatus::InvalidSlot;
        }
        idx = static_cast<std::uint32_t>(rel);
    } else {
        for (std::uint32_t i = 0; i < explicit_ids_.size(); ++i) {
            if (explicit_ids_[i] == physical_id) {
                idx = i;
                break;
            }
        }
        if (idx >= descriptor_.capacity) {
            return PoolStatus::InvalidSlot;
        }
    }

    if (allocated_[idx] == 0) {
        return PoolStatus::InvalidSlot;
    }
    allocated_[idx] = 0;
    free_indices_.push_back(idx);
    return PoolStatus::Ok;
}

std::uint32_t SlotResourcePool::available_slots() const noexcept {
    std::lock_guard lock(mutex_);
    return static_cast<std::uint32_t>(free_indices_.size());
}

std::uint32_t SlotResourcePool::total_slots() const noexcept { return descriptor_.capacity; }

AggregateExecutionFence::AggregateExecutionFence(std::vector<std::shared_ptr<ExecutionFence>> fences,
                                                 DeviceLocation aggregate_location)
    : location_(aggregate_location), fault_location_(aggregate_location) {
    pending_.reserve(fences.size());
    for (auto& fence : fences) {
        if (!fence) {
            faulted_ = true;
            error_code_ = -1;
            pending_.clear();
            break;
        }
        pending_.push_back(std::move(fence));
    }
}

FencePollResult AggregateExecutionFence::poll() noexcept {
    std::vector<std::shared_ptr<ExecutionFence>> retired;
    FencePollResult result{FencePollStatus::Complete, 0, location_};
    {
        std::lock_guard lock(mutex_);
        if (faulted_) {
            return FencePollResult{FencePollStatus::Error, error_code_, fault_location_};
        }
        std::size_t write_idx = 0;
        for (std::size_t i = 0; i < pending_.size(); ++i) {
            const FencePollResult sub = pending_[i]->poll();
            if (sub.status == FencePollStatus::Error) {
                faulted_ = true;
                error_code_ = sub.backend_error_code;
                fault_location_ = sub.location;
                result = sub;
                return result;
            }
            if (sub.status == FencePollStatus::Pending) {
                if (write_idx != i) {
                    pending_[write_idx] = std::move(pending_[i]);
                }
                ++write_idx;
            } else {
                retired.push_back(std::move(pending_[i]));
            }
        }
        pending_.resize(write_idx);
        if (!pending_.empty()) {
            result = FencePollResult{FencePollStatus::Pending, 0, location_};
        }
    }
    return result;
}

DeviceLocation AggregateExecutionFence::location() const noexcept { return location_; }

std::size_t AggregateExecutionFence::pending_count() const noexcept {
    std::lock_guard lock(mutex_);
    return pending_.size();
}

struct HuamBlockManager::Impl {
    explicit Impl(HuamBlockManagerConfig cfg) : config(cfg) {
        if (config.initial_slot_capacity > 0) {
            const std::size_t reserve_count =
                config.max_logical_blocks > 0
                    ? std::min(config.initial_slot_capacity, config.max_logical_blocks)
                    : config.initial_slot_capacity;
            slots.reserve(reserve_count);
            free_slots.reserve(reserve_count);
        }
    }

    HuamBlockManagerConfig config;
    mutable std::mutex mutex;

    std::unordered_map<PoolId, RegisteredPool> pools;
    PoolId next_auto_pool_id = 1;
    LogicalBlockId next_logical_id = 1;

    std::vector<BlockSlotRecord> slots;
    std::vector<std::uint32_t> free_slots;
    std::vector<std::uint32_t> pending_recycle_slots;
    std::vector<std::uint32_t> quarantined_slots;

    ManagerStats stats{};

    [[nodiscard]] BlockSlotRecord* resolve_slot_locked(BlockHandle handle, Status& out_status) noexcept {
        if (!handle.valid() || handle.slot_index >= slots.size()) {
            out_status = Status::StaleHandle;
            return nullptr;
        }
        BlockSlotRecord& slot = slots[handle.slot_index];
        if (slot.generation != handle.generation || slot.state == BlockState::Free) {
            out_status = Status::StaleHandle;
            return nullptr;
        }
        out_status = Status::Ok;
        return &slot;
    }

    [[nodiscard]] const BlockSlotRecord* resolve_slot_locked(BlockHandle handle,
                                                             Status& out_status) const noexcept {
        if (!handle.valid() || handle.slot_index >= slots.size()) {
            out_status = Status::StaleHandle;
            return nullptr;
        }
        const BlockSlotRecord& slot = slots[handle.slot_index];
        if (slot.generation != handle.generation || slot.state == BlockState::Free) {
            out_status = Status::StaleHandle;
            return nullptr;
        }
        out_status = Status::Ok;
        return &slot;
    }

    void rollback_reservations_locked(const std::vector<PhysicalResource>& reserved) noexcept {
        for (auto it = reserved.rbegin(); it != reserved.rend(); ++it) {
            const auto pool_it = pools.find(it->pool_id);
            if (pool_it != pools.end() && pool_it->second.pool) {
                (void)pool_it->second.pool->release(it->physical_id);
            }
            ++stats.rolled_back_resources;
        }
    }

    void release_slot_resources_locked(std::uint32_t slot_index,
                                       std::vector<std::shared_ptr<ExecutionFence>>& retired_fences) noexcept {
        BlockSlotRecord& slot = slots[slot_index];
        for (auto it = slot.resources.rbegin(); it != slot.resources.rend(); ++it) {
            const auto pool_it = pools.find(it->pool_id);
            if (pool_it != pools.end() && pool_it->second.pool) {
                (void)pool_it->second.pool->release(it->physical_id);
            }
        }
        slot.resources.clear();
        for (auto& fence : slot.fences) {
            if (fence) {
                retired_fences.push_back(std::move(fence));
            }
        }
        slot.fences.clear();
        slot.logical_id = kInvalidLogicalBlockId;
        slot.domain = {};
        slot.block_granularity = {};
        slot.ref_count = 0;
        slot.fence_faulted = false;
        slot.last_fence_error = 0;
        slot.generation = next_generation(slot.generation);
        slot.state = BlockState::Free;
        free_slots.push_back(slot_index);
        ++stats.recycled_blocks;
    }

    // Polls fences on slot; returns true if no fences remain pending and no error occurred.
    [[nodiscard]] bool poll_slot_fences_locked(
        BlockSlotRecord& slot,
        std::vector<std::shared_ptr<ExecutionFence>>& retired_fences) noexcept {
        if (slot.fence_faulted) {
            return false;
        }
        std::size_t write_idx = 0;
        for (std::size_t i = 0; i < slot.fences.size(); ++i) {
            const FencePollResult poll_res = slot.fences[i]->poll();
            if (poll_res.status == FencePollStatus::Error) {
                slot.fence_faulted = true;
                slot.last_fence_error = poll_res.backend_error_code;
                ++stats.fence_errors;
                return false;
            }
            if (poll_res.status == FencePollStatus::Pending) {
                if (write_idx != i) {
                    slot.fences[write_idx] = std::move(slot.fences[i]);
                }
                ++write_idx;
            } else {
                retired_fences.push_back(std::move(slot.fences[i]));
            }
        }
        slot.fences.resize(write_idx);
        return slot.fences.empty();
    }

    [[nodiscard]] ReclaimResult reclaim_ready_blocks_locked(
        std::vector<std::shared_ptr<ExecutionFence>>& retired_fences) noexcept {
        ReclaimResult out{};
        std::size_t write_idx = 0;
        for (std::size_t i = 0; i < pending_recycle_slots.size(); ++i) {
            const std::uint32_t slot_index = pending_recycle_slots[i];
            BlockSlotRecord& slot = slots[slot_index];
            if (slot.state != BlockState::PendingRecycle) {
                continue;
            }
            const bool ready = poll_slot_fences_locked(slot, retired_fences);
            if (slot.fence_faulted) {
                quarantined_slots.push_back(slot_index);
                ++stats.quarantined_blocks;
                ++out.newly_quarantined;
                continue;
            }
            if (ready) {
                release_slot_resources_locked(slot_index, retired_fences);
                ++out.reclaimed_blocks;
            } else {
                pending_recycle_slots[write_idx++] = slot_index;
                ++out.still_pending;
            }
        }
        pending_recycle_slots.resize(write_idx);
        out.total_quarantined = quarantined_slots.size();
        return out;
    }

    [[nodiscard]] std::uint32_t acquire_logical_slot_locked(
        std::vector<std::shared_ptr<ExecutionFence>>& retired_fences) {
        if (!free_slots.empty()) {
            const std::uint32_t idx = free_slots.back();
            free_slots.pop_back();
            return idx;
        }
        if (config.max_logical_blocks > 0 && slots.size() >= config.max_logical_blocks) {
            (void)reclaim_ready_blocks_locked(retired_fences);
            if (!free_slots.empty()) {
                const std::uint32_t idx = free_slots.back();
                free_slots.pop_back();
                return idx;
            }
            return std::numeric_limits<std::uint32_t>::max();
        }
        if (slots.size() >= std::numeric_limits<std::uint32_t>::max()) {
            return std::numeric_limits<std::uint32_t>::max();
        }
        const auto idx = static_cast<std::uint32_t>(slots.size());
        slots.emplace_back();
        return idx;
    }
};

HuamBlockManager::HuamBlockManager(HuamBlockManagerConfig config)
    : impl_(std::make_unique<Impl>(config)) {}

HuamBlockManager::~HuamBlockManager() = default;

Status HuamBlockManager::register_pool(std::shared_ptr<IResourcePool> pool, PoolId& out_pool_id) {
    out_pool_id = kInvalidPoolId;
    if (!pool) {
        return Status::InvalidArgument;
    }
    const PoolDescriptor& desc = pool->descriptor();
    if (desc.capacity == 0 || desc.slot_byte_size == 0) {
        return Status::InvalidArgument;
    }

    std::lock_guard lock(impl_->mutex);
    PoolId assigned_id = desc.pool_id;
    if (assigned_id == kInvalidPoolId) {
        while (impl_->next_auto_pool_id == kInvalidPoolId ||
               impl_->pools.find(impl_->next_auto_pool_id) != impl_->pools.end()) {
            ++impl_->next_auto_pool_id;
        }
        assigned_id = impl_->next_auto_pool_id++;
    } else if (impl_->pools.find(assigned_id) != impl_->pools.end()) {
        return Status::InvalidArgument;
    }

    impl_->pools.emplace(assigned_id, RegisteredPool{assigned_id, std::move(pool)});
    impl_->stats.registered_pools = impl_->pools.size();
    out_pool_id = assigned_id;
    return Status::Ok;
}

AllocateResult HuamBlockManager::allocate(const AllocateRequest& request) {
    AllocateResult result{};
    if (request.resources.empty()) {
        result.status = Status::InvalidArgument;
        return result;
    }

    std::vector<std::shared_ptr<ExecutionFence>> retired_fences;
    {
        std::lock_guard lock(impl_->mutex);

        // Validate pool handles before reserving any physical slot.
        for (const ResourceRequest& req : request.resources) {
            const auto pool_it = impl_->pools.find(req.pool_id);
            if (pool_it == impl_->pools.end() || !pool_it->second.pool) {
                ++impl_->stats.failed_allocations;
                result.status = Status::InvalidPool;
                result.failed_pool_id = req.pool_id;
                return result;
            }
        }

        const std::uint32_t slot_index = impl_->acquire_logical_slot_locked(retired_fences);
        if (slot_index == std::numeric_limits<std::uint32_t>::max()) {
            ++impl_->stats.failed_allocations;
            result.status = Status::LogicalCapacityExhausted;
            return result;
        }

        std::vector<PhysicalResource> reserved;
        reserved.reserve(request.resources.size());

        bool attempted_reclaim = false;
        Status failure_status = Status::Ok;
        PoolId failed_pool = kInvalidPoolId;
        std::int32_t failed_backend_code = 0;

        while (true) {
            failure_status = Status::Ok;
            failed_pool = kInvalidPoolId;
            failed_backend_code = 0;
            bool saw_exhausted = false;

            for (const ResourceRequest& req : request.resources) {
                const auto pool_it = impl_->pools.find(req.pool_id);
                IResourcePool& pool = *pool_it->second.pool;
                const PoolDescriptor& desc = pool.descriptor();

                ReservedPhysicalSlot phys{};
                const PoolStatus pool_status = pool.reserve(phys);
                if (pool_status == PoolStatus::Ok) {
                    PhysicalResource res{};
                    res.pool_id = req.pool_id;
                    res.role_tag = req.role_tag;
                    res.subresource_index = req.subresource_index;
                    res.location = desc.location;
                    res.granularity = req.granularity_override.value_or(desc.granularity);
                    res.physical_id = phys.physical_id;
                    res.byte_size = phys.byte_size;
                    res.address = phys.address;
                    reserved.push_back(res);
                    continue;
                }

                failed_pool = req.pool_id;
                failed_backend_code = phys.backend_error_code;
                if (pool_status == PoolStatus::Exhausted) {
                    failure_status = Status::PoolExhausted;
                    saw_exhausted = true;
                } else {
                    failure_status = Status::PoolBackendError;
                }
                break;
            }

            if (failure_status == Status::Ok) {
                break;
            }

            // Roll back partial physical reservations before retrying or failing.
            const bool has_partial = !reserved.empty();
            impl_->rollback_reservations_locked(reserved);
            reserved.clear();
            if (has_partial) {
                ++impl_->stats.rolled_back_allocations;
            }

            if (saw_exhausted && impl_->config.auto_reclaim_on_exhaustion && !attempted_reclaim) {
                attempted_reclaim = true;
                const ReclaimResult reclaimed = impl_->reclaim_ready_blocks_locked(retired_fences);
                if (reclaimed.reclaimed_blocks > 0) {
                    continue;
                }
            }
            break;
        }

        if (failure_status != Status::Ok) {
            impl_->free_slots.push_back(slot_index);
            ++impl_->stats.failed_allocations;
            result.status = failure_status;
            result.failed_pool_id = failed_pool;
            result.backend_error_code = failed_backend_code;
            return result;
        }

        BlockSlotRecord& slot = impl_->slots[slot_index];
        slot.state = BlockState::MutableExclusive;
        slot.ref_count = 1;
        slot.logical_id = impl_->next_logical_id++;
        slot.domain = request.domain;
        slot.block_granularity = request.block_granularity;
        slot.fence_faulted = false;
        slot.last_fence_error = 0;
        slot.resources = std::move(reserved);
        slot.fences.clear();

        ++impl_->stats.total_allocations;

        result.status = Status::Ok;
        result.handle = BlockHandle{slot_index, slot.generation};
        result.logical_id = slot.logical_id;
        return result;
    }
}

Status HuamBlockManager::seal(BlockHandle handle) {
    std::lock_guard lock(impl_->mutex);
    Status status = Status::Ok;
    BlockSlotRecord* slot = impl_->resolve_slot_locked(handle, status);
    if (slot == nullptr) {
        return status;
    }
    if (slot->state != BlockState::MutableExclusive) {
        return Status::IllegalTransition;
    }
    slot->state = BlockState::SealedImmutable;
    ++impl_->stats.sealed_blocks;
    return Status::Ok;
}

Status HuamBlockManager::retain(BlockHandle handle) {
    std::lock_guard lock(impl_->mutex);
    Status status = Status::Ok;
    BlockSlotRecord* slot = impl_->resolve_slot_locked(handle, status);
    if (slot == nullptr) {
        return status;
    }
    if (slot->state != BlockState::SealedImmutable) {
        return Status::IllegalTransition;
    }
    if (slot->ref_count == std::numeric_limits<std::uint32_t>::max()) {
        return Status::RefCountOverflow;
    }
    ++slot->ref_count;
    ++impl_->stats.retains;
    return Status::Ok;
}

Status HuamBlockManager::validate_mutable(BlockHandle handle) const {
    std::lock_guard lock(impl_->mutex);
    Status status = Status::Ok;
    const BlockSlotRecord* slot = impl_->resolve_slot_locked(handle, status);
    if (slot == nullptr) {
        return status;
    }
    if (slot->state == BlockState::MutableExclusive) {
        return slot->ref_count == 1 ? Status::Ok : Status::SharedBlockImmutable;
    }
    if (slot->state == BlockState::SealedImmutable) {
        return slot->ref_count > 1 ? Status::SharedBlockImmutable : Status::BlockImmutable;
    }
    return Status::IllegalTransition;
}

Status HuamBlockManager::attach_fence(BlockHandle handle, std::shared_ptr<ExecutionFence> fence) {
    if (!fence) {
        return Status::InvalidArgument;
    }
    const std::shared_ptr<ExecutionFence> arr[1] = {std::move(fence)};
    return attach_fences(handle, arr);
}

Status HuamBlockManager::attach_fences(BlockHandle handle,
                                       std::span<const std::shared_ptr<ExecutionFence>> fences) {
    for (const auto& f : fences) {
        if (!f) {
            return Status::InvalidArgument;
        }
    }
    std::vector<std::shared_ptr<ExecutionFence>> retired_fences;
    {
        std::lock_guard lock(impl_->mutex);
        Status status = Status::Ok;
        BlockSlotRecord* slot = impl_->resolve_slot_locked(handle, status);
        if (slot == nullptr) {
            return status;
        }
        if (slot->state != BlockState::MutableExclusive &&
            slot->state != BlockState::SealedImmutable) {
            return Status::IllegalTransition;
        }
        if (slot->fence_faulted) {
            return Status::FenceError;
        }
        if (slot->fences.size() >= impl_->config.active_fence_prune_threshold) {
            (void)impl_->poll_slot_fences_locked(*slot, retired_fences);
            if (slot->fence_faulted) {
                return Status::FenceError;
            }
        }
        for (const auto& f : fences) {
            slot->fences.push_back(f);
        }
        return Status::Ok;
    }
}

Status HuamBlockManager::release(BlockHandle handle, std::shared_ptr<ExecutionFence> fence) {
    std::vector<std::shared_ptr<ExecutionFence>> retired_fences;
    {
        std::lock_guard lock(impl_->mutex);
        Status status = Status::Ok;
        BlockSlotRecord* slot = impl_->resolve_slot_locked(handle, status);
        if (slot == nullptr) {
            return status;
        }
        if (slot->state == BlockState::PendingRecycle) {
            return Status::DoubleRelease;
        }
        if (slot->ref_count == 0) {
            return Status::DoubleRelease;
        }
        if (fence != nullptr) {
            if (slot->fences.size() >= impl_->config.active_fence_prune_threshold) {
                (void)impl_->poll_slot_fences_locked(*slot, retired_fences);
            }
            slot->fences.push_back(std::move(fence));
        }

        --slot->ref_count;
        ++impl_->stats.releases;

        if (slot->ref_count > 0) {
            return slot->fence_faulted ? Status::FenceError : Status::Ok;
        }

        slot->state = BlockState::PendingRecycle;
        const bool ready = impl_->poll_slot_fences_locked(*slot, retired_fences);
        if (slot->fence_faulted) {
            impl_->quarantined_slots.push_back(handle.slot_index);
            ++impl_->stats.quarantined_blocks;
            return Status::FenceError;
        }
        if (ready) {
            impl_->release_slot_resources_locked(handle.slot_index, retired_fences);
        } else {
            impl_->pending_recycle_slots.push_back(handle.slot_index);
        }
        return Status::Ok;
    }
}

ReclaimResult HuamBlockManager::reclaim_ready_blocks() {
    std::vector<std::shared_ptr<ExecutionFence>> retired_fences;
    {
        std::lock_guard lock(impl_->mutex);
        return impl_->reclaim_ready_blocks_locked(retired_fences);
    }
}

std::optional<BlockSnapshot> HuamBlockManager::inspect(BlockHandle handle) const {
    std::lock_guard lock(impl_->mutex);
    Status status = Status::Ok;
    const BlockSlotRecord* slot = impl_->resolve_slot_locked(handle, status);
    if (slot == nullptr) {
        return std::nullopt;
    }
    BlockSnapshot snap{};
    snap.handle = handle;
    snap.logical_id = slot->logical_id;
    snap.state = slot->state;
    snap.ref_count = slot->ref_count;
    snap.domain = slot->domain;
    snap.block_granularity = slot->block_granularity;
    snap.resource_count = slot->resources.size();
    snap.attached_fence_count = slot->fences.size();
    snap.fence_faulted = slot->fence_faulted;
    snap.last_fence_error = slot->last_fence_error;
    return snap;
}

Status HuamBlockManager::copy_resources(BlockHandle handle,
                                        std::span<PhysicalResource> out,
                                        std::size_t& out_count) const {
    std::lock_guard lock(impl_->mutex);
    out_count = 0;
    Status status = Status::Ok;
    const BlockSlotRecord* slot = impl_->resolve_slot_locked(handle, status);
    if (slot == nullptr) {
        return status;
    }
    out_count = slot->resources.size();
    if (out.size() < slot->resources.size()) {
        return Status::InvalidArgument;
    }
    std::copy(slot->resources.begin(), slot->resources.end(), out.begin());
    return Status::Ok;
}

Status HuamBlockManager::is_compatible(BlockHandle handle,
                                       const CompatibilityDomain& expected) const {
    std::lock_guard lock(impl_->mutex);
    Status status = Status::Ok;
    const BlockSlotRecord* slot = impl_->resolve_slot_locked(handle, status);
    if (slot == nullptr) {
        return status;
    }
    return slot->domain == expected ? Status::Ok : Status::DomainMismatch;
}

ManagerStats HuamBlockManager::stats() const {
    std::lock_guard lock(impl_->mutex);
    ManagerStats s = impl_->stats;
    s.pending_recycle_blocks = impl_->pending_recycle_slots.size();
    s.free_logical_slots = impl_->free_slots.size();
    s.active_blocks = impl_->slots.size() - impl_->free_slots.size() -
                      impl_->pending_recycle_slots.size() - impl_->quarantined_slots.size();
    s.registered_pools = impl_->pools.size();
    return s;
}

MetadataFootprint HuamBlockManager::metadata_footprint() const {
    std::lock_guard lock(impl_->mutex);
    MetadataFootprint fp{};
    fp.block_record_bytes = sizeof(BlockSlotRecord);
    fp.physical_resource_bytes = sizeof(PhysicalResource);
    fp.fence_handle_bytes = sizeof(std::shared_ptr<ExecutionFence>);
    fp.logical_slot_capacity = impl_->slots.capacity();
    fp.registered_pools = impl_->pools.size();

    std::size_t res_cap_bytes = 0;
    std::size_t fence_cap_bytes = 0;
    for (const auto& slot : impl_->slots) {
        if (slot.state != BlockState::Free) {
            ++fp.live_logical_blocks;
        }
        fp.total_physical_resource_entries += slot.resources.size();
        fp.total_attached_fences += slot.fences.size();
        res_cap_bytes += slot.resources.capacity() * sizeof(PhysicalResource);
        fence_cap_bytes += slot.fences.capacity() * sizeof(std::shared_ptr<ExecutionFence>);
    }

    fp.estimated_total_bytes =
        sizeof(*this) + sizeof(Impl) +
        impl_->slots.capacity() * sizeof(BlockSlotRecord) +
        impl_->free_slots.capacity() * sizeof(std::uint32_t) +
        impl_->pending_recycle_slots.capacity() * sizeof(std::uint32_t) +
        impl_->quarantined_slots.capacity() * sizeof(std::uint32_t) +
        impl_->pools.size() * (sizeof(PoolId) + sizeof(RegisteredPool) + sizeof(void*)) +
        res_cap_bytes + fence_cap_bytes;
    return fp;
}

}  // namespace homeengine::huam

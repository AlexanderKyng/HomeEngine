#include "homeengine/lora_policy.hpp"

#include "homeengine/lora_adapter.hpp"
#include "homeengine/tensor.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace homeengine::lora {

namespace {

using cuda::cuda_check;

AttentionProjection as_projection(int index) {
    return static_cast<AttentionProjection>(index);
}

bool row_parallel(AttentionProjection projection) {
    return projection == AttentionProjection::O;
}

// Local (k, n) of one projection on one rank, derived from the checkpoint geometry the same
// way DeviceAttentionLora::upload slices the factors: q/k/v split their output width, o splits
// its input width.
void local_shape(const AttentionGeometry& geometry, int tp_rank, int tp_size,
                 AttentionProjection projection, int& k, int& n) {
    const int q = geometry.q_proj_width() / tp_size;
    const int kv = geometry.kv_proj_width() / tp_size;
    const int o = geometry.o_proj_width() / tp_size;
    (void)tp_rank;
    switch (projection) {
        case AttentionProjection::Q: k = geometry.hidden_size; n = q; break;
        case AttentionProjection::K: k = geometry.hidden_size; n = kv; break;
        case AttentionProjection::V: k = geometry.hidden_size; n = kv; break;
        case AttentionProjection::O: k = o; n = geometry.hidden_size; break;
    }
}

}  // namespace

PolicyRegistry::PolicyRegistry(int layer_count, std::vector<int> tp_devices,
                               const AttentionGeometry& geometry, int max_resident)
    : layer_count_(layer_count),
      tp_size_(std::max(1, geometry.tp_size)),
      max_resident_(std::max(1, max_resident)),
      geometry_(geometry),
      devices_(std::move(tp_devices)) {
    if (layer_count_ <= 0) throw std::runtime_error("policy registry: layer count must be positive");
    if (static_cast<int>(devices_.size()) < tp_size_)
        throw std::runtime_error("policy registry: fewer devices (" + std::to_string(devices_.size()) +
                                 ") than tensor-parallel ranks (" + std::to_string(tp_size_) + ")");
    if (geometry_.num_attention_heads % tp_size_ != 0 || geometry_.num_key_value_heads % tp_size_ != 0)
        throw std::runtime_error("policy registry: attention heads are not divisible by tp_size " +
                                 std::to_string(tp_size_));
    if (max_resident_ > 2)
        throw std::runtime_error("policy registry: at most two policies can be resident");
    regions_.resize(static_cast<std::size_t>(tp_size_));
}

PolicyRegistry::~PolicyRegistry() {
    for (int rank = 0; rank < tp_size_; ++rank) {
        RankRegion& region = regions_[static_cast<std::size_t>(rank)];
        cuda::DeviceGuard guard(devices_[static_cast<std::size_t>(rank)]);
        if (region.device != nullptr) cudaFree(region.device);
        if (region.scratch != nullptr) cudaFree(region.scratch);
        region.device = nullptr;
        region.scratch = nullptr;
    }
}

PolicyRegistry::RankRegion& PolicyRegistry::region_for(int tp_rank) {
    RankRegion& region = regions_[static_cast<std::size_t>(tp_rank)];
    if (region.device != nullptr) return region;
    cuda::DeviceGuard guard(devices_[static_cast<std::size_t>(tp_rank)]);
    const std::size_t count = static_cast<std::size_t>(layer_count_) * kAttentionProjectionCount;
    void* slots = nullptr;
    cuda_check(cudaMalloc(&slots, count * sizeof(ProjectionSlot)), "cudaMalloc(policy slots)");
    float* scratch = nullptr;
    cuda_check(cudaMalloc(&scratch, policy_scratch_floats() * sizeof(float)),
               "cudaMalloc(policy scratch)");
    // Cleared, not left to the allocator: a null descriptor is what base means, and a forward
    // must serve the checkpoint correctly before any policy is loaded.
    cuda_check(cudaMemset(slots, 0, count * sizeof(ProjectionSlot)), "cudaMemset(policy slots)");
    region.device = static_cast<ProjectionSlot*>(slots);
    region.scratch = scratch;
    region.host.assign(count, ProjectionSlot{});
    region.binding.rank_scratch = scratch;
    for (int p = 0; p < kAttentionProjectionCount; ++p)
        local_shape(geometry_, tp_rank, tp_size_, as_projection(p), region.binding.shape[p].k,
                    region.binding.shape[p].n);
    return region;
}

PolicyBinding PolicyRegistry::binding(int layer_idx, int tp_rank) {
    PolicyBinding out;
    if (layer_idx < 0 || layer_idx >= layer_count_ || tp_rank < 0 || tp_rank >= tp_size_) return out;
    const RankRegion& region = region_for(tp_rank);
    out = region.binding;
    out.slots = region.device + static_cast<std::size_t>(layer_idx) * kAttentionProjectionCount;
    return out;
}

const PolicyRegistry::Bank* PolicyRegistry::find(const std::string& identity) const {
    for (const Bank& bank : banks_)
        if (bank.identity == identity) return &bank;
    return nullptr;
}

std::string PolicyRegistry::load(const std::filesystem::path& dir) {
    const std::lock_guard<std::mutex> lock(mutex_);
    TargetSpec targets;
    targets.attention = true;
    targets.gdn = false;
    targets.shared_expert = false;
    targets.router = false;
    const Adapter adapter = load_adapter(dir, targets);
    const AttentionPlan plan = AttentionPlan::build(adapter, geometry_);

    if (plan.rank() > DeviceAttentionLora::kSlotMaxRank)
        throw std::runtime_error("policy '" + plan.name() + "': rank " + std::to_string(plan.rank()) +
                                 " exceeds the swappable slot limit " +
                                 std::to_string(DeviceAttentionLora::kSlotMaxRank));
    const std::string identity = plan.identity();
    if (find(identity) != nullptr) return identity;
    if (static_cast<int>(banks_.size()) >= max_resident_)
        throw std::runtime_error(
            "policy '" + plan.name() + "' cannot be resident: " + std::to_string(banks_.size()) +
            " adapter(s) already hold the " + std::to_string(max_resident_) +
            " slots this registry keeps. Unload one first, or start the backend with a larger "
            "resident limit.");

    Bank bank;
    bank.identity = identity;
    bank.name = plan.name();
    bank.rank = plan.rank();
    bank.scale = plan.scale();
    bank.layers.resize(static_cast<std::size_t>(layer_count_));
    for (int layer = 0; layer < layer_count_; ++layer) {
        for (int rank = 0; rank < tp_size_; ++rank) {
            auto holder = std::make_unique<DeviceAttentionLora>();
            holder->upload(plan, layer, rank, devices_[static_cast<std::size_t>(rank)], nullptr);
            bank.layers[static_cast<std::size_t>(layer)][static_cast<std::size_t>(rank)] =
                std::move(holder);
        }
    }
    // upload() enqueues host-to-device copies on each device's default stream; a descriptor
    // must never be able to point at factors that are still in flight.
    for (int rank = 0; rank < tp_size_; ++rank) {
        cuda::DeviceGuard guard(devices_[static_cast<std::size_t>(rank)]);
        cuda_check(cudaDeviceSynchronize(), "policy load sync");
        bank.bytes_per_rank[static_cast<std::size_t>(rank)] = plan.device_bytes(rank);
    }
    banks_.push_back(std::move(bank));
    return identity;
}

void PolicyRegistry::install(const Bank* bank) {
    for (int rank = 0; rank < tp_size_; ++rank) {
        RankRegion& region = region_for(rank);
        for (int layer = 0; layer < layer_count_; ++layer) {
            for (int p = 0; p < kAttentionProjectionCount; ++p) {
                ProjectionSlot slot;
                if (bank != nullptr) {
                    const DeviceAttentionLora& holder =
                        *bank->layers[static_cast<std::size_t>(layer)][static_cast<std::size_t>(rank)];
                    slot = holder.descriptor(as_projection(p));
                }
                region.host[static_cast<std::size_t>(layer) * kAttentionProjectionCount + p] = slot;
            }
        }
        cuda::DeviceGuard guard(devices_[static_cast<std::size_t>(rank)]);
        cuda_check(cudaMemcpy(region.device, region.host.data(),
                              region.host.size() * sizeof(ProjectionSlot), cudaMemcpyHostToDevice),
                   "cudaMemcpy(policy slots)");
        // The caller guarantees no rollout is in flight, so nothing can be reading the region
        // while it is written. Waiting here makes the write visible to every stream before the
        // next launch is enqueued.
        cuda_check(cudaDeviceSynchronize(), "policy install sync");
    }
    active_ = bank != nullptr ? bank->identity : std::string{};
    active_name_ = bank != nullptr ? bank->name : std::string{};
    ++generation_;
    pending_.clear();
    has_pending_ = false;
}

bool PolicyRegistry::activate(const std::string& identity, std::string& reason) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!identity.empty() && find(identity) == nullptr)
        throw std::runtime_error("policy " + identity + " is not resident in this registry");
    if (in_flight_.load() > 0) {
        pending_ = identity;
        has_pending_ = true;
        reason = "activation parked until the batch drains: " + std::to_string(in_flight_.load()) +
                 " rollout(s) in flight, and a rollout must not span a policy change";
        return false;
    }
    install(identity.empty() ? nullptr : find(identity));
    reason.clear();
    return true;
}

bool PolicyRegistry::install_pending_if_idle() {
    std::string identity;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!has_pending_ || in_flight_.load() > 0) return false;
        identity = pending_;
    }
    std::string ignored;
    return activate(identity, ignored);
}

void PolicyRegistry::unload(const std::string& identity) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (identity.empty()) throw std::runtime_error("policy registry: base is always resident");
    const auto it = std::find_if(banks_.begin(), banks_.end(),
                                 [&](const Bank& bank) { return bank.identity == identity; });
    if (it == banks_.end()) throw std::runtime_error("policy " + identity + " is not resident");
    if (has_pending_ && pending_ == identity) {
        pending_.clear();
        has_pending_ = false;
    }
    // A policy's factors cannot be freed while a forward reads them: fall back to base first,
    // which is an atomic install, and only then release.
    if (active_ == identity) install(nullptr);
    banks_.erase(it);
}

PolicySnapshot PolicyRegistry::rollout_begin() {
    const std::lock_guard<std::mutex> lock(mutex_);
    // The batch is empty on entry, which is the one moment a parked activation can land
    // without a sequence crossing it.
    if (in_flight_.load() == 0 && has_pending_) {
        install(pending_.empty() ? nullptr : find(pending_));
    }
    in_flight_.fetch_add(1);
    return PolicySnapshot{active_, active_name_, generation_};
}

void PolicyRegistry::rollout_end() {
    in_flight_.fetch_sub(1);
}

PolicyStatus PolicyRegistry::status() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    PolicyStatus out;
    out.active = active_;
    out.active_name = active_name_;
    out.generation = generation_;
    out.pending = pending_;
    out.rollouts_in_flight = in_flight_.load();
    for (const Bank& bank : banks_) out.resident.push_back(bank.identity);
    out.device_bytes = device_bytes(0);
    return out;
}

std::size_t PolicyRegistry::device_bytes(int tp_rank) const {
    if (tp_rank < 0 || tp_rank >= tp_size_) return 0;
    const auto rank = static_cast<std::size_t>(tp_rank);
    std::size_t bytes = static_cast<std::size_t>(layer_count_) * kAttentionProjectionCount *
                        sizeof(ProjectionSlot);
    bytes += policy_scratch_floats() * sizeof(float);
    for (const Bank& bank : banks_) bytes += bank.bytes_per_rank[rank];
    return bytes;
}

}  // namespace homeengine::lora

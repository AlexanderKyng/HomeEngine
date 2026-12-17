#pragma once

// Hot-swappable policy adapters for the Qwen4-35B-A3B EXL3 serving path.
//
// The forward reads its LoRA contribution from a device descriptor per (layer, projection)
// rather than from kernel arguments, so installing a policy is a write into that region and
// nothing else: no layer rebuild, no graph recapture, no server restart. See lora_forward.hpp
// for the descriptor and the kernel that consumes it.
//
// A registry owns, per tensor-parallel rank, the descriptor region every layer reads, plus the
// factor memory of the policies it currently holds resident. Its contract around swaps:
//
//   * load()     uploads factors and changes nothing the forward computes.
//   * activate() rewrites the descriptors. The region is one contiguous array copied with a
//                single memcpy per rank, so no forward can observe half a policy.
//   * No sequence ever spans a swap. activate() refuses while a rollout is in flight and
//     parks the request; the park is completed by the next rollout_begin(), which is the
//     moment the batch is known to be empty. That is what keeps a rollout's KV cache, GDN
//     state and PLE state consistent with the policy that produced them -- they are never
//     re-read under another policy.
//   * unload() frees a non-active policy's factors immediately. Unloading the active policy
//     installs base first, because the alternative is serving factors that no longer exist.

#include "homeengine/lora_forward.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace homeengine::lora {

struct PolicySnapshot {
    std::string identity;
    std::string name;
    std::uint64_t generation = 0;
};

struct PolicyStatus {
    std::string active;       // identity of the installed policy, empty when base is served
    std::string active_name;  // adapter directory name, for operator-facing output
    std::uint64_t generation = 0;       // bumped on every descriptor write
    std::vector<std::string> resident;  // identities held in device memory
    std::string pending;                // identity waiting for the batch to drain, empty if none
    int rollouts_in_flight = 0;
    std::size_t device_bytes = 0;  // factor + scratch + descriptor bytes on one rank
};

class PolicyRegistry {
public:
    // `tp_devices` is indexed by tensor-parallel rank; `geometry.tp_size` must match its
    // length. `max_resident` bounds how many adapters are held at once: a swap needs the
    // outgoing and the incoming one, so two is the useful default, and each costs about
    // 9.5 MiB per rank for a rank-32 attention adapter.
    PolicyRegistry(int layer_count, std::vector<int> tp_devices,
                   const AttentionGeometry& geometry, int max_resident = 2);
    ~PolicyRegistry();

    PolicyRegistry(const PolicyRegistry&) = delete;
    PolicyRegistry& operator=(const PolicyRegistry&) = delete;

    // What a layer must hold to read this rank's descriptors. Allocates the rank's region on
    // first use, so this is the layer's load-time hook. Never returns an empty binding for a
    // valid (layer, rank): serving base through the slot path still needs the descriptors.
    [[nodiscard]] PolicyBinding binding(int layer_idx, int tp_rank);

    // Loads a PEFT directory and uploads its factors to every rank. Returns the policy
    // identity, which is what activate() and unload() take. Already-resident adapters are
    // recognised by identity and cost nothing.
    std::string load(const std::filesystem::path& dir);
    // Installs a resident policy by identity; an empty identity installs base. When a rollout
    // is in flight the request is parked instead and `reason` says so.
    bool activate(const std::string& identity, std::string& reason);
    void unload(const std::string& identity);
    // Completes a parked activation when no rollout is in flight. Called by rollout_begin(),
    // and worth calling from any control-plane path that wants the swap to land now.
    bool install_pending_if_idle();

    // A rollout is one request's whole life, so these bracket create_session/destroy_session.
    // begin() is also where a parked activation lands, because that is the moment the batch is
    // known to be empty. Returns the atomic snapshot of the policy that governs this rollout.
    PolicySnapshot rollout_begin();
    void rollout_end();
    [[nodiscard]] int rollouts_in_flight() const noexcept { return in_flight_.load(); }

    [[nodiscard]] PolicyStatus status() const;
    [[nodiscard]] std::size_t device_bytes(int tp_rank) const;
    [[nodiscard]] bool empty() const noexcept { return banks_.empty(); }

private:
    struct RankRegion {
        ProjectionSlot* device = nullptr;  // layer_count * kAttentionProjectionCount
        std::vector<ProjectionSlot> host;  // mirror, so an install is one contiguous copy
        float* scratch = nullptr;
        PolicyBinding binding;
    };
    struct Bank {
        std::string identity;
        std::string name;
        int rank = 0;
        float scale = 0.0f;
        // [layer][tp_rank]; a layer the plan does not touch holds a disabled adapter.
        std::vector<std::array<std::unique_ptr<DeviceAttentionLora>, 2>> layers;
        std::array<std::size_t, 2> bytes_per_rank{};
    };

    void install(const Bank* bank);
    // Allocates the rank's descriptor region on first use. An activation can legitimately
    // arrive before the layers have asked for their bindings -- a startup adapter is installed
    // while the backend is still being constructed -- so install() cannot assume it exists.
    RankRegion& region_for(int tp_rank);
    [[nodiscard]] const Bank* find(const std::string& identity) const;

    int layer_count_ = 0;
    int tp_size_ = 1;
    int max_resident_ = 2;
    AttentionGeometry geometry_;
    std::vector<int> devices_;
    std::vector<RankRegion> regions_;
    std::vector<Bank> banks_;
    std::string active_;
    std::string active_name_;
    std::string pending_;
    bool has_pending_ = false;
    std::uint64_t generation_ = 0;
    // Installs write device descriptors and a swap must not interleave with another swap, so
    // every control-plane entry point serialises on this.
    mutable std::mutex mutex_;
    std::atomic<int> in_flight_{0};
};

}  // namespace homeengine::lora

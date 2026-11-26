#include "homeengine/huam/backends/kvarn_storage.hpp"
#include "homeengine/huam/cuda_fence.hpp"
#include "homeengine/kvarn_kv_cache.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace huam = homeengine::huam;
namespace backend = homeengine::huam::backends;
namespace runtime = homeengine::runtime;

namespace {

struct StreamGate {
    std::atomic<bool> open{false};
    ~StreamGate() { open.store(true, std::memory_order_release); }
};

void wait_for_stream_gate(void *opaque) {
    auto &gate = *static_cast<StreamGate *>(opaque);
    while (!gate.open.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
}

void check(cudaError_t status, const char *what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void require(bool condition, const char *what) {
    if (!condition) throw std::runtime_error(what);
}

struct DeviceBuffer {
    void *ptr = nullptr;
    explicit DeviceBuffer(std::size_t bytes) { check(cudaMalloc(&ptr, bytes), "cudaMalloc"); }
    ~DeviceBuffer() { if (ptr) (void)cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

void compare_device_bytes(const void *a, const void *b, std::size_t bytes,
                          const char *what) {
    std::vector<std::uint8_t> lhs(bytes), rhs(bytes);
    check(cudaMemcpy(lhs.data(), a, bytes, cudaMemcpyDeviceToHost), "copy lhs");
    check(cudaMemcpy(rhs.data(), b, bytes, cudaMemcpyDeviceToHost), "copy rhs");
    if (lhs != rhs) throw std::runtime_error(std::string(what) + " differs");
}

void compare_bf16(const void *a, const void *b, std::size_t elems, const char *what) {
    std::vector<__nv_bfloat16> lhs(elems), rhs(elems);
    check(cudaMemcpy(lhs.data(), a, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy bf16 lhs");
    check(cudaMemcpy(rhs.data(), b, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "copy bf16 rhs");
    for (std::size_t i = 0; i < elems; ++i) {
        if (lhs[i] != rhs[i]) {
            std::fprintf(stderr, "%s first mismatch index=%zu lhs=%g rhs=%g\n", what, i,
                static_cast<double>(__bfloat162float(lhs[i])),
                static_cast<double>(__bfloat162float(rhs[i])));
            throw std::runtime_error(std::string(what) + " differs");
        }
    }
}

std::uint32_t resource_id(huam::HuamBlockManager &manager,
                          huam::BlockHandle block,
                          huam::PoolId pool_id,
                          backend::KvarnResourceRole role) {
    std::array<huam::PhysicalResource, 16> resources{};
    std::size_t count = 0;
    require(manager.copy_resources(block, resources, count) == huam::Status::Ok,
            "copy HUAM block resources");
    for (std::size_t i = 0; i < count; ++i) {
        if (resources[i].pool_id == pool_id &&
            resources[i].role_tag == static_cast<std::uint32_t>(role)) {
            return static_cast<std::uint32_t>(resources[i].physical_id);
        }
    }
    throw std::runtime_error("HUAM physical resource was not found");
}

float median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    return values.size() % 2 == 0
        ? (values[mid - 1] + values[mid]) * 0.5f
        : values[mid];
}

float measure_cuda_ms(const char *label, const std::function<void()> &prepare,
                      const std::function<void()> &launch) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "create benchmark start event");
    check(cudaEventCreate(&stop), "create benchmark stop event");
    std::vector<float> samples;
    for (int i = 0; i < 3; ++i) {
        prepare();
        launch();
        check(cudaDeviceSynchronize(), "warm benchmark iteration");
    }
    for (int i = 0; i < 15; ++i) {
        prepare();
        check(cudaEventRecord(start), "record benchmark start");
        launch();
        check(cudaEventRecord(stop), "record benchmark stop");
        check(cudaEventSynchronize(stop), "wait benchmark stop");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start, stop), "read benchmark time");
        samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    const float result = median(samples);
    std::printf("GPU_TIMING: %s median_ms=%.6f min_ms=%.6f max_ms=%.6f samples=%zu\n",
        label, result, samples.front(), samples.back(), samples.size());
    (void)cudaEventDestroy(stop);
    (void)cudaEventDestroy(start);
    return result;
}

float measure_cpu_launch_us(const char *label, const std::function<void()> &prepare,
                            const std::function<void()> &launch) {
    std::vector<float> samples;
    for (int i = 0; i < 3; ++i) {
        prepare();
        launch();
    }
    for (int i = 0; i < 50; ++i) {
        prepare();
        const auto start = std::chrono::steady_clock::now();
        launch();
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<float, std::micro>(stop - start).count());
    }
    check(cudaDeviceSynchronize(), "finish CPU launch samples");
    std::sort(samples.begin(), samples.end());
    const float result = median(samples);
    std::printf("CPU_TIMING: %s median_us=%.3f min_us=%.3f max_us=%.3f samples=%zu\n",
        label, result, samples.front(), samples.back(), samples.size());
    return result;
}

void run() {
    constexpr int kHeads = 1;
    constexpr int kTokens = 128;
    constexpr int kDim = 256;
    const std::uint32_t layers[] = {0};
    const int devices[] = {0};
    auto cfg = backend::KvarnStorageConfig::make_uniform(layers, devices, kHeads, 2, 2);
    cfg.shards[0].allocate_tail_k_pool = true;
    cfg.shards[0].page_allocation_order = {1, 0};
    cfg.shards[0].bf16_slot_allocation_order = {1, 0};
    backend::KvarnStorageAdapter adapter(std::move(cfg));
    huam::HuamBlockManager manager;
    require(adapter.register_with(manager) == huam::Status::Ok, "register adapter");
    const auto domain = adapter.make_compatibility_domain(901);
    auto allocation = adapter.allocate_block(manager, domain,
        backend::KvarnBf16AllocationMode::Bundled);
    require(allocation.status == huam::Status::Ok, "allocate HUAM KVarN page");
    const auto huam_page_id = resource_id(manager, allocation.kv_block,
        adapter.page_pool_id(0), backend::KvarnResourceRole::KvPage);
    const auto huam_slot_id = resource_id(manager, allocation.kv_block,
        adapter.bf16_pool_id(0), backend::KvarnResourceRole::Bf16Slot);

    runtime::KvarnPagedKvCacheConfig legacy_cfg{};
    legacy_cfg.device_id = 0;
    legacy_cfg.max_sequences = 1;
    legacy_cfg.max_seq_len = kTokens;
    legacy_cfg.max_physical_pages = 1;
    legacy_cfg.max_forward_tokens = kTokens;
    legacy_cfg.num_kv_heads = kHeads;
    legacy_cfg.sink_tokens = 0;
    runtime::KvarnPagedKvCache legacy(legacy_cfg);
    const int legacy_sequence = legacy.create_sequence();

    std::vector<__nv_bfloat16> host_k(kTokens * kDim), host_v(kTokens * kDim);
    for (int i = 0; i < kTokens * kDim; ++i) {
        host_k[i] = __float2bfloat16((static_cast<int>(i % 37) - 18) * 0.015625f);
        host_v[i] = __float2bfloat16((static_cast<int>(i % 29) - 14) * 0.03125f);
    }
    DeviceBuffer d_k(host_k.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_v(host_v.size() * sizeof(__nv_bfloat16));
    check(cudaMemcpy(d_k.ptr, host_k.data(), host_k.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice), "copy K input");
    check(cudaMemcpy(d_v.ptr, host_v.data(), host_v.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice), "copy V input");

    DeviceBuffer d_table(sizeof(std::int32_t));
    DeviceBuffer d_flush_page(sizeof(std::int32_t));
    DeviceBuffer d_flush_slot(sizeof(std::int32_t));
    const std::int32_t huam_page_index = static_cast<std::int32_t>(huam_page_id);
    const std::int32_t huam_slot_index = static_cast<std::int32_t>(huam_slot_id);
    check(cudaMemcpy(d_table.ptr, &huam_page_index, sizeof(huam_page_index), cudaMemcpyHostToDevice),
          "set HUAM page table");
    runtime::KvarnStorageView huam_view{};
    const std::array<std::uint32_t, 1> addressed_pages{huam_page_id};
    require(adapter.resolve_mutable_storage_view(allocation, manager, 0,
        addressed_pages, static_cast<const std::int32_t *>(d_table.ptr),
        1, 1, kTokens, 0, huam_view) == huam::Status::Ok,
        "resolve mutable HUAM storage view");
    check(cudaMemcpy(huam_view.page_to_pool_slot + huam_page_id, &huam_slot_index,
                     sizeof(huam_slot_index), cudaMemcpyHostToDevice), "bind HUAM tail slot");
    check(cudaMemcpy(d_flush_page.ptr, &huam_page_id, sizeof(huam_page_id), cudaMemcpyHostToDevice),
          "set HUAM flush page");
    check(cudaMemcpy(d_flush_slot.ptr, &huam_slot_id, sizeof(huam_slot_id), cudaMemcpyHostToDevice),
          "set HUAM flush slot");

    const int huam_sequence = 0;
    const runtime::KvarnAppendFlushPlan plan{
        huam_sequence, 0, kTokens, 1, 8,
        static_cast<const std::int32_t *>(d_flush_page.ptr),
        static_cast<const std::int32_t *>(d_flush_slot.ptr)};
    runtime::launch_kvarn_append_kv(huam_view, d_k.ptr, d_v.ptr, plan, true);
    legacy.append_kv(legacy_sequence, d_k.ptr, d_v.ptr, kTokens, true);
    check(cudaDeviceSynchronize(), "finish KVarN append and flush");

    const auto legacy_view = legacy.storage_view();
    constexpr int legacy_page_id = 0;
    constexpr int legacy_stage_slot = 2;
    DeviceBuffer d_legacy_flush_page(sizeof(std::int32_t));
    DeviceBuffer d_legacy_flush_slot(sizeof(std::int32_t));
    check(cudaMemcpy(d_legacy_flush_page.ptr, &legacy_page_id, sizeof(legacy_page_id),
                     cudaMemcpyHostToDevice), "set legacy flush page");
    check(cudaMemcpy(d_legacy_flush_slot.ptr, &legacy_stage_slot, sizeof(legacy_stage_slot),
                     cudaMemcpyHostToDevice), "set legacy flush slot");
    const runtime::KvarnAppendFlushPlan legacy_plan{
        legacy_sequence, 0, kTokens, 1, 8,
        static_cast<const std::int32_t *>(d_legacy_flush_page.ptr),
        static_cast<const std::int32_t *>(d_legacy_flush_slot.ptr)};
    const runtime::KvarnAppendFlushPlan legacy_append_plan{
        legacy_sequence, 0, kTokens, 0, 8, nullptr, nullptr};
    const runtime::KvarnAppendFlushPlan huam_append_plan{
        huam_sequence, 0, kTokens, 0, 8, nullptr, nullptr};
    const auto prepare_legacy_slot = [&] {
        check(cudaMemcpy(legacy_view.page_to_pool_slot + legacy_page_id,
                         &legacy_stage_slot, sizeof(legacy_stage_slot),
                         cudaMemcpyHostToDevice), "reset legacy append slot");
    };
    const auto prepare_huam_slot = [&] {
        check(cudaMemcpy(huam_view.page_to_pool_slot + huam_page_id,
                         &huam_slot_index, sizeof(huam_slot_index),
                         cudaMemcpyHostToDevice), "reset HUAM append slot");
    };
    const float legacy_append_ms = measure_cuda_ms("legacy.append", prepare_legacy_slot, [&] {
        runtime::launch_kvarn_append_kv(legacy_view, d_k.ptr, d_v.ptr,
                                        legacy_append_plan, true);
    });
    const float huam_append_ms = measure_cuda_ms("huam.append", prepare_huam_slot, [&] {
        runtime::launch_kvarn_append_kv(huam_view, d_k.ptr, d_v.ptr,
                                        huam_append_plan, true);
    });
    const float legacy_append_cpu_us = measure_cpu_launch_us("legacy.append", prepare_legacy_slot, [&] {
        runtime::launch_kvarn_append_kv(legacy_view, d_k.ptr, d_v.ptr,
                                        legacy_append_plan, true);
    });
    const float huam_append_cpu_us = measure_cpu_launch_us("huam.append", prepare_huam_slot, [&] {
        runtime::launch_kvarn_append_kv(huam_view, d_k.ptr, d_v.ptr,
                                        huam_append_plan, true);
    });
    const auto legacy_flush_launch = [&] { runtime::launch_kvarn_flush(legacy_view, legacy_plan); };
    const auto huam_flush_launch = [&] { runtime::launch_kvarn_flush(huam_view, plan); };
    const float legacy_flush_ms = measure_cuda_ms("legacy.flush", prepare_legacy_slot, legacy_flush_launch);
    const float huam_flush_ms = measure_cuda_ms("huam.flush", prepare_huam_slot, huam_flush_launch);
    const float legacy_flush_cpu_us = measure_cpu_launch_us("legacy.flush", prepare_legacy_slot, legacy_flush_launch);
    const float huam_flush_cpu_us = measure_cpu_launch_us("huam.flush", prepare_huam_slot, huam_flush_launch);
    std::printf("KVARN_AB_APPEND_FLUSH_GPU_MS page_tokens=128 append=%.6f/%.6f flush=%.6f/%.6f samples=15 median\n",
        legacy_append_ms, huam_append_ms, legacy_flush_ms, huam_flush_ms);
    std::printf("KVARN_AB_APPEND_FLUSH_CPU_US page_tokens=128 append=%.3f/%.3f flush=%.3f/%.3f samples=50 median\n",
        legacy_append_cpu_us, huam_append_cpu_us, legacy_flush_cpu_us, huam_flush_cpu_us);

    require(manager.seal(allocation.kv_block) == huam::Status::Ok,
            "seal appended HUAM page");
    backend::KvarnScopedBlockUse use;
    require(use.acquire_shared(manager, allocation.kv_block) == huam::Status::Ok,
            "retain HUAM page for consumers");
    require(adapter.resolve_storage_view(use, 0, addressed_pages,
        static_cast<const std::int32_t *>(d_table.ptr), 1, 1, kTokens, 0,
        huam_view) == huam::Status::Ok, "resolve retained HUAM storage view");
    runtime::KvarnStorageView invalid_geometry_view{};
    require(adapter.resolve_storage_view(use, 0, addressed_pages,
        static_cast<const std::int32_t *>(d_table.ptr), 1, 1, 4097, 0,
        invalid_geometry_view) == huam::Status::InvalidArgument,
        "reject a page table shorter than max_seq_len");

    const int huam_physical_page_id = static_cast<int>(huam_page_id);
    std::int32_t legacy_mapped_page = -1;
    std::int32_t huam_mapped_page = -1;
    std::int32_t legacy_slot_after_flush = 0;
    std::int32_t huam_slot_after_flush = 0;
    check(cudaMemcpy(&legacy_mapped_page, legacy_view.page_table,
                     sizeof(legacy_mapped_page), cudaMemcpyDeviceToHost),
          "read legacy page table");
    check(cudaMemcpy(&huam_mapped_page, d_table.ptr, sizeof(huam_mapped_page),
                     cudaMemcpyDeviceToHost), "read HUAM page table");
    check(cudaMemcpy(&legacy_slot_after_flush,
                     legacy_view.page_to_pool_slot + legacy_page_id,
                     sizeof(legacy_slot_after_flush), cudaMemcpyDeviceToHost),
          "read legacy page slot map");
    check(cudaMemcpy(&huam_slot_after_flush,
                     huam_view.page_to_pool_slot + huam_page_id,
                     sizeof(huam_slot_after_flush), cudaMemcpyDeviceToHost),
          "read HUAM page slot map");
    require(legacy_mapped_page == legacy_page_id &&
            huam_mapped_page == static_cast<std::int32_t>(huam_page_id),
            "logical page tables do not map the expected physical pages");
    require(legacy_slot_after_flush == -1 && huam_slot_after_flush == -1,
            "completed V2 flush left a BF16 slot bound to the page");
    compare_device_bytes(legacy_view.k_data + legacy_page_id *
        (legacy_view.k_data_page_stride_bytes),
        huam_view.k_data + huam_page_id *
        (huam_view.k_data_page_stride_bytes), huam_view.k_data_page_stride_bytes, "K8 payload");
    compare_device_bytes(legacy_view.k_meta + legacy_page_id * kHeads,
        huam_view.k_meta + huam_page_id * kHeads,
        huam_view.k_meta_page_stride_bytes, "K8 metadata");
    compare_device_bytes(legacy_view.v_data + legacy_page_id *
        (legacy_view.v_data_page_stride_bytes),
        huam_view.v_data + huam_page_id *
        (huam_view.v_data_page_stride_bytes), huam_view.v_data_page_stride_bytes, "V2 payload");
    compare_device_bytes(legacy_view.v_meta + legacy_page_id * kHeads,
        huam_view.v_meta + huam_page_id * kHeads,
        huam_view.v_meta_page_stride_bytes, "V2 metadata");
    compare_device_bytes(static_cast<const std::uint8_t *>(legacy_view.tail_k_pool_bf16) +
            legacy_stage_slot * legacy_view.tail_k_slot_stride_bytes,
        static_cast<const std::uint8_t *>(huam_view.tail_k_pool_bf16) +
            huam_slot_id * huam_view.tail_k_slot_stride_bytes,
        legacy_view.tail_k_slot_stride_bytes, "BF16 K staging page");
    compare_device_bytes(static_cast<const std::uint8_t *>(legacy_view.tail_v_pool_bf16) +
            legacy_stage_slot * legacy_view.tail_v_slot_stride_bytes,
        static_cast<const std::uint8_t *>(huam_view.tail_v_pool_bf16) +
            huam_slot_id * huam_view.tail_v_slot_stride_bytes,
        legacy_view.tail_v_slot_stride_bytes, "BF16 V staging page");

    DeviceBuffer d_k_dequant_legacy(kTokens * kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_k_dequant_huam(kTokens * kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_v_dequant_legacy(kTokens * kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_v_dequant_huam(kTokens * kDim * sizeof(__nv_bfloat16));
    runtime::launch_kvarn_debug_dequant_page(legacy, legacy_page_id, 0,
        d_k_dequant_legacy.ptr, d_v_dequant_legacy.ptr);
    runtime::launch_kvarn_debug_dequant_page(huam_view,
        huam_physical_page_id, 0,
        d_k_dequant_huam.ptr, d_v_dequant_huam.ptr);
    check(cudaDeviceSynchronize(), "finish KVarN debug dequantization");
    compare_bf16(d_k_dequant_legacy.ptr, d_k_dequant_huam.ptr,
                 kTokens * kDim, "dequantized K page");
    compare_bf16(d_v_dequant_legacy.ptr, d_v_dequant_huam.ptr,
                 kTokens * kDim, "dequantized V page");

    const int legacy_sequence_ids[] = {legacy_sequence};
    const int past_lens[] = {kTokens - 1};
    DeviceBuffer d_q(kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_gate(kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_q_i8(kDim);
    DeviceBuffer d_q_scales(sizeof(float));
    DeviceBuffer d_out_legacy(kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_out_huam(kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_partial(kDim * sizeof(float));
    DeviceBuffer d_lse(sizeof(float));
    std::vector<__nv_bfloat16> q(kDim), gate(kDim);
    for (int i = 0; i < kDim; ++i) {
        q[i] = __float2bfloat16((i % 17 - 8) * 0.02f);
        gate[i] = __float2bfloat16((i % 11 - 5) * 0.05f);
    }
    check(cudaMemcpy(d_q.ptr, q.data(), q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
          "copy Q");
    check(cudaMemcpy(d_gate.ptr, gate.data(), gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
          "copy gate");
    runtime::KvarnAttentionScratch scratch{};
    scratch.q_i8 = static_cast<std::int8_t *>(d_q_i8.ptr);
    scratch.q_scales = static_cast<float *>(d_q_scales.ptr);
    scratch.partial_output_f32 = static_cast<float *>(d_partial.ptr);
    scratch.partial_lse_f32 = static_cast<float *>(d_lse.ptr);
    runtime::launch_kvarn_sm86_prefill_gqa(legacy, legacy_sequence, d_q.ptr, d_gate.ptr,
        scratch, d_out_legacy.ptr, 1, kTokens - 1, 1, runtime::KvarnPvMmaMode::Bf16Fp32Mma);
    runtime::launch_kvarn_sm86_prefill_gqa(huam_view, huam_sequence, d_q.ptr, d_gate.ptr,
        scratch, d_out_huam.ptr, 1, kTokens - 1, 1, runtime::KvarnPvMmaMode::Bf16Fp32Mma);
    check(cudaDeviceSynchronize(), "finish KVarN prefill consumers");
    compare_bf16(d_out_legacy.ptr, d_out_huam.ptr, kDim, "prefill output");

    runtime::launch_kvarn_sm86_decode_splitkv(legacy, legacy_sequence_ids, past_lens, false,
        d_q.ptr, d_gate.ptr, scratch, d_out_legacy.ptr, 1, 1, 1,
        runtime::KvarnPvMmaMode::Bf16Fp32Mma);
    runtime::launch_kvarn_sm86_decode_splitkv(huam_view, legacy_sequence_ids, past_lens, false,
        d_q.ptr, d_gate.ptr, scratch, d_out_huam.ptr, 1, 1, 1,
        runtime::KvarnPvMmaMode::Bf16Fp32Mma);
    check(cudaDeviceSynchronize(), "finish KVarN decode consumers");
    compare_bf16(d_out_legacy.ptr, d_out_huam.ptr, kDim, "decode output");

    const auto legacy_prefill_launch = [&] {
        runtime::launch_kvarn_sm86_prefill_gqa(legacy, legacy_sequence,
            d_q.ptr, d_gate.ptr, scratch, d_out_legacy.ptr, 1, kTokens - 1, 1,
            runtime::KvarnPvMmaMode::Bf16Fp32Mma);
    };
    const auto huam_prefill_launch = [&] {
        runtime::launch_kvarn_sm86_prefill_gqa(huam_view, 0,
            d_q.ptr, d_gate.ptr, scratch, d_out_huam.ptr, 1, kTokens - 1, 1,
            runtime::KvarnPvMmaMode::Bf16Fp32Mma);
    };
    const auto legacy_decode_launch = [&] {
        runtime::launch_kvarn_sm86_decode_splitkv(legacy, legacy_sequence_ids,
            past_lens, false, d_q.ptr, d_gate.ptr, scratch, d_out_legacy.ptr,
            1, 1, 1, runtime::KvarnPvMmaMode::Bf16Fp32Mma);
    };
    const auto huam_decode_launch = [&] {
        runtime::launch_kvarn_sm86_decode_splitkv(huam_view, legacy_sequence_ids,
            past_lens, false, d_q.ptr, d_gate.ptr, scratch, d_out_huam.ptr,
            1, 1, 1, runtime::KvarnPvMmaMode::Bf16Fp32Mma);
    };
    const auto no_prepare = [] {};
    const float legacy_prefill_ms = measure_cuda_ms("legacy.prefill", no_prepare, legacy_prefill_launch);
    const float huam_prefill_ms = measure_cuda_ms("huam.prefill", no_prepare, huam_prefill_launch);
    const float legacy_decode_ms = measure_cuda_ms("legacy.decode", no_prepare, legacy_decode_launch);
    const float huam_decode_ms = measure_cuda_ms("huam.decode", no_prepare, huam_decode_launch);
    const float legacy_prefill_cpu_us = measure_cpu_launch_us("legacy.prefill", no_prepare, legacy_prefill_launch);
    const float huam_prefill_cpu_us = measure_cpu_launch_us("huam.prefill", no_prepare, huam_prefill_launch);
    const float legacy_decode_cpu_us = measure_cpu_launch_us("legacy.decode", no_prepare, legacy_decode_launch);
    const float huam_decode_cpu_us = measure_cpu_launch_us("huam.decode", no_prepare, huam_decode_launch);

    runtime::KvarnStorageView resolved_view{};
    const float legacy_view_cpu_us = measure_cpu_launch_us("legacy.storage_view", no_prepare, [&] {
        resolved_view = legacy.storage_view();
    });
    const float huam_view_resolve_cpu_us = measure_cpu_launch_us("huam.storage_view_resolve", no_prepare, [&] {
        require(adapter.resolve_storage_view(use, 0, addressed_pages,
            static_cast<const std::int32_t *>(d_table.ptr), 1, 1, kTokens, 0,
            resolved_view) == huam::Status::Ok, "resolve HUAM view benchmark sample");
    });
    std::printf("KVARN_AB_GPU_MS page_tokens=128 prefill=%.6f/%.6f decode=%.6f/%.6f samples=15 median\n",
        legacy_prefill_ms, huam_prefill_ms,
        legacy_decode_ms, huam_decode_ms);
    std::printf("KVARN_AB_CPU_US page_tokens=128 prefill=%.3f/%.3f decode=%.3f/%.3f storage_view=%.3f/%.3f samples=50 median\n",
        legacy_prefill_cpu_us, huam_prefill_cpu_us, legacy_decode_cpu_us, huam_decode_cpu_us,
        legacy_view_cpu_us, huam_view_resolve_cpu_us);

    auto prep_allocation = adapter.allocate_block(manager, domain,
        backend::KvarnBf16AllocationMode::Bundled);
    require(prep_allocation.status == huam::Status::Ok,
            "allocate HUAM fused-prep page");
    const auto prep_page_id_u32 = resource_id(manager, prep_allocation.kv_block,
        adapter.page_pool_id(0), backend::KvarnResourceRole::KvPage);
    const auto prep_slot_id_u32 = resource_id(manager, prep_allocation.kv_block,
        adapter.bf16_pool_id(0), backend::KvarnResourceRole::Bf16Slot);

    DeviceBuffer d_prep_table(sizeof(std::int32_t));
    DeviceBuffer d_prep_flush_page(sizeof(std::int32_t));
    DeviceBuffer d_prep_flush_slot(sizeof(std::int32_t));
    const auto prep_page_id = static_cast<std::int32_t>(prep_page_id_u32);
    const auto prep_slot_id = static_cast<std::int32_t>(prep_slot_id_u32);
    check(cudaMemcpy(d_prep_table.ptr, &prep_page_id, sizeof(prep_page_id), cudaMemcpyHostToDevice),
          "set fused-prep page table");
    runtime::KvarnStorageView prep_view{};
    const std::array<std::uint32_t, 1> prep_page_ids{prep_page_id_u32};
    require(adapter.resolve_mutable_storage_view(prep_allocation, manager, 0,
        prep_page_ids, static_cast<const std::int32_t *>(d_prep_table.ptr),
        1, 1, kTokens, 0, prep_view) == huam::Status::Ok,
        "resolve mutable fused-prep storage view");
    check(cudaMemcpy(prep_view.page_to_pool_slot + prep_page_id_u32, &prep_slot_id,
                     sizeof(prep_slot_id), cudaMemcpyHostToDevice),
          "bind fused-prep tail slot");
    check(cudaMemcpy(d_prep_flush_page.ptr, &prep_page_id, sizeof(prep_page_id), cudaMemcpyHostToDevice),
          "set fused-prep flush page");
    check(cudaMemcpy(d_prep_flush_slot.ptr, &prep_slot_id, sizeof(prep_slot_id), cudaMemcpyHostToDevice),
          "set fused-prep flush slot");

    constexpr int kQHeads = 1;
    constexpr float kRmsEps = 1.0e-6f;
    std::vector<__nv_bfloat16> q_proj(kTokens * kQHeads * 2 * kDim);
    std::vector<__nv_bfloat16> k_proj(kTokens * kHeads * kDim);
    std::vector<__nv_bfloat16> v_proj(kTokens * kHeads * kDim);
    std::vector<__nv_bfloat16> norm_w(kDim, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> pos_cos(kTokens * 32), pos_sin(kTokens * 32);
    for (std::size_t i = 0; i < q_proj.size(); ++i)
        q_proj[i] = __float2bfloat16((static_cast<int>(i % 31) - 15) * 0.01f);
    for (std::size_t i = 0; i < k_proj.size(); ++i)
        k_proj[i] = __float2bfloat16((static_cast<int>(i % 23) - 11) * 0.02f);
    for (std::size_t i = 0; i < v_proj.size(); ++i)
        v_proj[i] = __float2bfloat16((static_cast<int>(i % 19) - 9) * 0.025f);
    for (int pos = 0; pos < kTokens; ++pos) {
        for (int i = 0; i < 32; ++i) {
            const float angle = (pos + 1) * (i + 1) * 0.0005f;
            pos_cos[pos * 32 + i] = __float2bfloat16(std::cos(angle));
            pos_sin[pos * 32 + i] = __float2bfloat16(std::sin(angle));
        }
    }
    DeviceBuffer d_q_proj(q_proj.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_k_proj(k_proj.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_v_proj(v_proj.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_norm_w(norm_w.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos_cos(pos_cos.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos_sin(pos_sin.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_q_rot_legacy(kTokens * kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_q_rot_huam(kTokens * kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_gate_legacy(kTokens * kDim * sizeof(__nv_bfloat16));
    DeviceBuffer d_gate_huam(kTokens * kDim * sizeof(__nv_bfloat16));
    check(cudaMemcpy(d_q_proj.ptr, q_proj.data(), q_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy fused-prep Q");
    check(cudaMemcpy(d_k_proj.ptr, k_proj.data(), k_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy fused-prep K");
    check(cudaMemcpy(d_v_proj.ptr, v_proj.data(), v_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy fused-prep V");
    check(cudaMemcpy(d_norm_w.ptr, norm_w.data(), norm_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy fused-prep norm");
    check(cudaMemcpy(d_pos_cos.ptr, pos_cos.data(), pos_cos.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy fused-prep cosine");
    check(cudaMemcpy(d_pos_sin.ptr, pos_sin.data(), pos_sin.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy fused-prep sine");
    runtime::KvarnPagedKvCache prep_legacy(legacy_cfg);
    const int prep_legacy_sequence = prep_legacy.create_sequence();
    const runtime::KvarnAppendFlushPlan prep_plan{
        0, 0, kTokens, 1, 8,
        static_cast<const std::int32_t *>(d_prep_flush_page.ptr),
        static_cast<const std::int32_t *>(d_prep_flush_slot.ptr)};
    runtime::launch_kvarn_append_fused_prep(prep_view, d_q_proj.ptr, d_k_proj.ptr,
        d_v_proj.ptr, d_norm_w.ptr, d_norm_w.ptr, d_pos_cos.ptr, d_pos_sin.ptr,
        d_q_rot_huam.ptr, d_gate_huam.ptr, prep_plan, kQHeads, 64, kRmsEps);
    prep_legacy.append_fused_prep(prep_legacy_sequence, d_q_proj.ptr, d_k_proj.ptr,
        d_v_proj.ptr, d_norm_w.ptr, d_norm_w.ptr, d_pos_cos.ptr, d_pos_sin.ptr,
        d_q_rot_legacy.ptr, d_gate_legacy.ptr, kTokens, kQHeads, 64, kRmsEps);
    check(cudaDeviceSynchronize(), "finish fused QKV/RoPE/Hadamard append");
    require(manager.seal(prep_allocation.kv_block) == huam::Status::Ok,
            "seal fused-prep HUAM page");
    backend::KvarnScopedBlockUse prep_use;
    require(prep_use.acquire_shared(manager, prep_allocation.kv_block) == huam::Status::Ok,
            "retain fused-prep page for comparison");
    require(adapter.resolve_storage_view(prep_use, 0, prep_page_ids,
        static_cast<const std::int32_t *>(d_prep_table.ptr), 1, 1, kTokens, 0,
        prep_view) == huam::Status::Ok, "resolve retained fused-prep view");
    compare_bf16(d_q_rot_legacy.ptr, d_q_rot_huam.ptr, kTokens * kDim,
                 "fused-prep rotated Q");
    compare_bf16(d_gate_legacy.ptr, d_gate_huam.ptr, kTokens * kDim,
                 "fused-prep gate");
    compare_device_bytes(prep_legacy.storage_view().k_data,
        prep_view.k_data + prep_page_id_u32 * prep_view.k_data_page_stride_bytes,
        prep_view.k_data_page_stride_bytes, "fused-prep K8 payload");
    compare_device_bytes(prep_legacy.storage_view().v_data,
        prep_view.v_data + prep_page_id_u32 * prep_view.v_data_page_stride_bytes,
        prep_view.v_data_page_stride_bytes, "fused-prep V2 payload");
    require(prep_use.release() == huam::Status::Ok,
            "release retained fused-prep use");
    require(adapter.release_block_allocation(manager, prep_allocation) == huam::Status::Ok,
            "release fused-prep allocation");

    cudaStream_t pending_stream = nullptr;
    cudaStream_t gate_stream = nullptr;
    cudaEvent_t gate_event = nullptr;
    check(cudaStreamCreateWithFlags(&pending_stream, cudaStreamNonBlocking),
          "create retained-use stream");
    check(cudaStreamCreateWithFlags(&gate_stream, cudaStreamNonBlocking),
          "create stream-gate stream");
    check(cudaEventCreateWithFlags(&gate_event, cudaEventDisableTiming),
          "create stream-gate event");
    StreamGate stream_gate;
    check(cudaLaunchHostFunc(gate_stream, wait_for_stream_gate, &stream_gate),
          "queue stream-gate callback");
    check(cudaEventRecord(gate_event, gate_stream), "record stream-gate event");
    check(cudaStreamWaitEvent(pending_stream, gate_event), "gate retained-use stream");
    runtime::launch_kvarn_sm86_prefill_gqa(huam_view, huam_sequence,
        d_q.ptr, d_gate.ptr, scratch, d_out_huam.ptr, 1, kTokens - 1, 1,
        runtime::KvarnPvMmaMode::Bf16Fp32Mma, pending_stream);
    huam::CudaFencePool fence_pool;
    const auto pending_fence = fence_pool.record(0, pending_stream);
    use.add_fence(pending_fence);
    const auto retained_block = allocation.kv_block;
    require(use.release() == huam::Status::Ok,
            "release retained use with stream fence");
    require(adapter.release_block_allocation(manager, allocation, pending_fence) ==
                huam::Status::Ok,
            "defer HUAM allocation release behind stream fence");
    const auto pending_snapshot = manager.inspect(retained_block);
    require(pending_snapshot.has_value() &&
                pending_snapshot->state == huam::BlockState::PendingRecycle,
            "in-flight KVarN consumer keeps its HUAM block pending");

    auto probe_allocation = adapter.allocate_block(manager, domain,
        backend::KvarnBf16AllocationMode::Bundled);
    require(probe_allocation.status == huam::Status::Ok,
            "allocate page while fenced HUAM page is pending");
    require(resource_id(manager, probe_allocation.kv_block,
                adapter.page_pool_id(0), backend::KvarnResourceRole::KvPage) !=
                huam_page_id,
            "in-flight page was not recycled");
    require(adapter.release_block_allocation(manager, probe_allocation) ==
                huam::Status::Ok,
            "release fence probe allocation");
    stream_gate.open.store(true, std::memory_order_release);
    check(cudaStreamSynchronize(pending_stream), "wait for retained-use stream");
    const auto reclaimed = manager.reclaim_ready_blocks();
    require(reclaimed.reclaimed_blocks > 0,
            "reclaim HUAM block after its stream fence completes");
    check(cudaStreamDestroy(pending_stream), "destroy retained-use stream");

    auto reuse_allocation = adapter.allocate_block(manager, domain,
        backend::KvarnBf16AllocationMode::Bundled);
    require(reuse_allocation.status == huam::Status::Ok,
            "allocate after fenced HUAM page reclaim");
    require(resource_id(manager, reuse_allocation.kv_block,
                adapter.page_pool_id(0), backend::KvarnResourceRole::KvPage) ==
                huam_page_id,
            "reclaimed HUAM physical page is reusable");
    require(adapter.release_block_allocation(manager, reuse_allocation) ==
                huam::Status::Ok,
            "release reused HUAM allocation");
    check(cudaStreamSynchronize(gate_stream), "release stream-gate callback");
    check(cudaEventDestroy(gate_event), "destroy stream-gate event");
    check(cudaStreamDestroy(gate_stream), "destroy stream-gate stream");
}

}  // namespace

int main() {
    try {
        run();
        std::puts("HUAM_KVARN_KERNEL_PARITY_STATUS: PASS");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "HUAM_KVARN_KERNEL_PARITY_STATUS: FAIL: %s\n", e.what());
        return 1;
    }
}

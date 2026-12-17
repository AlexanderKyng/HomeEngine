cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

project(homeengine LANGUAGES CXX CUDA)

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0 OR
   NOT CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 14.0)
    message(FATAL_ERROR "HomeEngine requires CUDA Toolkit 13.x (found ${CMAKE_CUDA_COMPILER_VERSION})")
endif()

find_package(CUDAToolkit 13 REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

option(HOMEENGINE_ENABLE_QSA_BF16_TC "Enable the native BF16 QSA Tensor Core path" ON)

add_executable(homeengine
    src/main.cpp
    src/probe.cu
    src/p2p_bench.cu
    src/cuda_buffer_pool.cu
    src/memory_bench.cu
    src/w8a8_gemm.cu
)

target_include_directories(homeengine PRIVATE include)
target_link_libraries(homeengine PRIVATE CUDA::cudart CUDA::cublasLt)
target_compile_definitions(homeengine PRIVATE
    HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

add_library(homeengine_safetensors STATIC
    src/safetensors.cpp
    src/safetensors_cuda.cu
    src/cuda_buffer_pool.cu
)
target_include_directories(homeengine_safetensors PUBLIC include)
target_link_libraries(homeengine_safetensors PUBLIC CUDA::cudart)

add_executable(safetensors_info
    src/safetensors_info.cpp
)
target_include_directories(safetensors_info PRIVATE include)
target_link_libraries(safetensors_info PRIVATE homeengine_safetensors)

add_executable(safetensors_bench
    benchmarks/safetensors_bench.cpp
)
target_include_directories(safetensors_bench PRIVATE include)
target_link_libraries(safetensors_bench PRIVATE homeengine_safetensors)

add_executable(w8a8_gemm_bench
    benchmarks/w8a8_gemm_bench.cu
    src/cuda_buffer_pool.cu
    src/w8a8_gemm.cu
)
target_include_directories(w8a8_gemm_bench PRIVATE include)
target_link_libraries(w8a8_gemm_bench PRIVATE CUDA::cudart CUDA::cublasLt)

add_executable(w8a8_epilogue_bench
    benchmarks/w8a8_epilogue_bench.cu
    src/cuda_buffer_pool.cu
    src/w8a8_gemm.cu
)
target_include_directories(w8a8_epilogue_bench PRIVATE include)
target_link_libraries(w8a8_epilogue_bench PRIVATE CUDA::cudart CUDA::cublasLt)

add_executable(activation_quantization_bench
    benchmarks/activation_quantization_bench.cu
    src/cuda_buffer_pool.cu
    src/activation_quantization.cu
)
target_include_directories(activation_quantization_bench PRIVATE include)
target_link_libraries(activation_quantization_bench PRIVATE CUDA::cudart)

add_executable(w8a8_linear_bench
    benchmarks/w8a8_linear_bench.cu
    src/cuda_buffer_pool.cu
    src/activation_quantization.cu
    src/w8a8_gemm.cu
    src/w8a8_linear.cu
)
target_include_directories(w8a8_linear_bench PRIVATE include)
target_link_libraries(w8a8_linear_bench PRIVATE CUDA::cudart CUDA::cublasLt)

add_executable(exl3_w6a8_bench
    benchmarks/exl3_w6a8_bench.cu
)
target_include_directories(exl3_w6a8_bench PRIVATE include)
target_link_libraries(exl3_w6a8_bench PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)

add_executable(qwen38_27b_tp2_w6a8_bench
    benchmarks/qwen38_27b_tp2_w6a8_bench.cu
)
target_include_directories(qwen38_27b_tp2_w6a8_bench PRIVATE include)
target_link_libraries(qwen38_27b_tp2_w6a8_bench PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)

add_executable(qwen38_k8v2_kvarn_bench
    benchmarks/qwen38_k8v2_kvarn_bench.cu
)
target_include_directories(qwen38_k8v2_kvarn_bench PRIVATE include)
target_link_libraries(qwen38_k8v2_kvarn_bench PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)

add_executable(qwen38_yarn_512k_eval
    benchmarks/qwen38_yarn_512k_eval.cu
)
target_include_directories(qwen38_yarn_512k_eval PRIVATE include)
target_link_libraries(qwen38_yarn_512k_eval PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)

add_executable(qwen38_long_context_eval
    benchmarks/qwen38_long_context_eval.cu
)
target_include_directories(qwen38_long_context_eval PRIVATE include)
target_link_libraries(qwen38_long_context_eval PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)

add_executable(qwen4_decode_check
    benchmarks/qwen4_decode_check.cu
)
target_include_directories(qwen4_decode_check PRIVATE include)
target_link_libraries(qwen4_decode_check PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas)
set_target_properties(qwen4_decode_check PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(qwen4_smallm_probe
    benchmarks/qwen4_smallm_probe.cu
)
target_include_directories(qwen4_smallm_probe PRIVATE include)
target_link_libraries(qwen4_smallm_probe PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)
set_target_properties(qwen4_smallm_probe PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(gdn_decode_rows_bench
    benchmarks/gdn_decode_rows_bench.cu
)
target_include_directories(gdn_decode_rows_bench PRIVATE include)
target_link_libraries(gdn_decode_rows_bench PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)
set_target_properties(gdn_decode_rows_bench PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(qwen4_multiseq_check
    benchmarks/qwen4_multiseq_check.cu
)
target_include_directories(qwen4_multiseq_check PRIVATE include)
target_link_libraries(qwen4_multiseq_check PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas)
set_target_properties(qwen4_multiseq_check PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(qwen4_teacher_forcing_qual
    benchmarks/qwen4_teacher_forcing_qual.cu
)
target_include_directories(qwen4_teacher_forcing_qual PRIVATE include)
target_link_libraries(qwen4_teacher_forcing_qual PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas pthread)
set_target_properties(qwen4_teacher_forcing_qual PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(qwen4_context_pressure
    benchmarks/qwen4_context_pressure.cu
)
target_include_directories(qwen4_context_pressure PRIVATE include)
target_link_libraries(qwen4_context_pressure PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas)
set_target_properties(qwen4_context_pressure PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(qwen4_multiseq_bench
    benchmarks/qwen4_multiseq_bench.cu
)
target_include_directories(qwen4_multiseq_bench PRIVATE include)
target_link_libraries(qwen4_multiseq_bench PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas)
set_target_properties(qwen4_multiseq_bench PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(qwen4_readout_ab
    benchmarks/qwen4_readout_ab.cu
)
target_include_directories(qwen4_readout_ab PRIVATE include)
target_link_libraries(qwen4_readout_ab PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas)
set_target_properties(qwen4_readout_ab PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(qwen4_sampler_ab
    benchmarks/qwen4_sampler_ab.cu
)
target_include_directories(qwen4_sampler_ab PRIVATE include)
target_link_libraries(qwen4_sampler_ab PRIVATE homeengine_runtime CUDA::cudart CUDA::cublas)
set_target_properties(qwen4_sampler_ab PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(nvlink_allreduce_bench
    benchmarks/nvlink_allreduce_bench.cu
)
target_include_directories(nvlink_allreduce_bench PRIVATE include)
target_link_libraries(nvlink_allreduce_bench PRIVATE homeengine_runtime CUDA::cudart)
set_target_properties(nvlink_allreduce_bench PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(looped_qwen4_bench
    benchmarks/looped_qwen4_bench.cu
    src/looped_qwen4.cpp
    src/looped_qwen4_kernels.cu
    src/safetensors.cpp
    src/huam/block_manager.cpp
)
target_include_directories(looped_qwen4_bench PRIVATE include)
set_target_properties(looped_qwen4_bench PROPERTIES CUDA_ARCHITECTURES 86)
target_link_libraries(looped_qwen4_bench PRIVATE CUDA::cudart CUDA::cublas)

add_executable(qsa_sm86_bench
    benchmarks/qsa_sm86_bench.cu
)
set_target_properties(qsa_sm86_bench PROPERTIES CUDA_ARCHITECTURES 86)
target_link_libraries(qsa_sm86_bench PRIVATE CUDA::cudart)

find_package(OpenMP REQUIRED)

set(HOMEENGINE_CPU_MARCH "native" CACHE STRING
    "Target CPU microarchitecture for -march on AVX-512 VNNI targets (empty uses explicit AVX-512 VNNI flags)")
if(HOMEENGINE_CPU_MARCH)
    set(HOMEENGINE_CPU_OPT_FLAGS -O3 -march=${HOMEENGINE_CPU_MARCH})
else()
    set(HOMEENGINE_CPU_OPT_FLAGS -O3 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mf16c -mfma)
endif()

add_library(homeengine_cpu_exl3 STATIC
    src/cpu/cpu_exl3_expert.cpp
)
target_include_directories(homeengine_cpu_exl3 PUBLIC include)
target_compile_options(homeengine_cpu_exl3 PRIVATE ${HOMEENGINE_CPU_OPT_FLAGS})
target_link_libraries(homeengine_cpu_exl3 PUBLIC OpenMP::OpenMP_CXX)

find_path(HOMEENGINE_NVTX3_INCLUDE_DIR nvtx3/nvToolsExt.h
    PATHS
        /opt/nvidia/nsight-systems/2026.1.3/target-linux-x64/nvtx/include
        /opt/nvidia/nsight-systems/2025.3.2/target-linux-x64/nvtx/include
    NO_DEFAULT_PATH
)

add_library(homeengine_moe_placement STATIC
    src/moe_ep_placement.cpp
)
target_include_directories(homeengine_moe_placement PUBLIC include)

add_library(homeengine_moe_ep_reference STATIC
    src/moe_ep_aggregation_reference.cpp
)
target_include_directories(homeengine_moe_ep_reference PUBLIC include)
target_link_libraries(homeengine_moe_ep_reference PUBLIC homeengine_moe_placement)

add_library(homeengine_runtime STATIC
    src/tensor.cu
    src/model_loader.cpp
    src/ops.cu
    src/exl3_kernel.cu
    src/w4a16_expert.cu
    src/hybrid_moe.cu
    src/qsa_attention.cu
    src/qsa_k8v8.cu
    src/qsa_block_union.cu
    src/qsa_k8v8_attention.cu
    src/qsa_k8v8_transposed.cu
    src/sage_attention_sm86.cu
    src/paged_kv_cache.cu
    src/kvarn_kv_cache.cu
    src/kvarn_attention.cu
    src/qwen38_flash_next_layer.cu
    src/qwen38_flash_next_model.cu
    src/qwen35_dense.cu
    src/qwen35_text_model.cu
    src/gdn_wy_prefill.cu
    src/qwen38_checkpoint.cpp
    src/moe_ep_exl3_binding.cpp
    src/moe_bf16_to_exl3_mapping.cpp
    src/qwen38_text_runtime.cu
    src/nvlink_all_reduce.cu
    src/prefill_cuda_graph.cu
    src/activation_quantization.cu
    src/w8a8_gemm.cu
    src/w8a8_linear.cu
    src/looped_qwen4.cpp
    src/looped_qwen4_kernels.cu
    src/looped_qwen4_executor.cu
    src/looped_qwen4_tp2.cu
    src/looped_qwen4_runtime.cu
    src/state_row_exchange.cu
    src/virtual_device_memory.cu
    src/json.cpp
    src/openai_server.cpp
    src/training_actor.cpp
    src/lora_adapter.cpp
    src/lora_apply.cu
    src/lora_forward.cu
    src/lora_policy.cu
    src/mock_backend.cpp
    src/chat_worker.cpp
    src/gpu_readout_sampler.cu
    src/qwen4_looped_backend.cu
)
set_source_files_properties(src/qsa_k8v8_transposed.cu PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--maxrregcount=80>"
)
target_include_directories(homeengine_runtime PUBLIC include)
target_compile_definitions(homeengine_runtime PUBLIC
    HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
if(HOMEENGINE_ENABLE_QSA_BF16_TC)
    target_compile_definitions(homeengine_runtime PUBLIC HOMEENGINE_ENABLE_QSA_BF16_TC=1)
else()
    target_compile_definitions(homeengine_runtime PUBLIC HOMEENGINE_ENABLE_QSA_BF16_TC=0)
endif()
if(HOMEENGINE_NVTX3_INCLUDE_DIR)
    target_include_directories(homeengine_runtime PUBLIC ${HOMEENGINE_NVTX3_INCLUDE_DIR})
endif()
target_link_libraries(homeengine_runtime PUBLIC
    homeengine_safetensors
    homeengine_cpu_exl3
    homeengine_moe_placement
    homeengine_huam_core
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
    ${CMAKE_DL_LIBS}
)
target_link_libraries(homeengine PRIVATE homeengine_runtime)

add_library(homeengine_huam_core STATIC
    src/huam/block_manager.cpp
)
target_include_directories(homeengine_huam_core PUBLIC include)

add_library(homeengine_huam_cuda STATIC
    src/huam/cuda_fence.cpp
)
target_include_directories(homeengine_huam_cuda PUBLIC include)
target_link_libraries(homeengine_huam_cuda PUBLIC homeengine_huam_core CUDA::cudart)

add_library(homeengine_huam_kvarn STATIC
    src/huam/backends/kvarn_storage.cu
)
target_include_directories(homeengine_huam_kvarn PUBLIC include)
target_compile_options(homeengine_huam_kvarn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)
target_link_libraries(homeengine_huam_kvarn PUBLIC homeengine_huam_cuda CUDA::cudart)

add_executable(cpu_exl3_expert_bench
    benchmarks/cpu_exl3_expert_bench.cpp
)
target_compile_options(cpu_exl3_expert_bench PRIVATE ${HOMEENGINE_CPU_OPT_FLAGS})
target_compile_definitions(cpu_exl3_expert_bench PRIVATE
    HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(cpu_exl3_expert_bench PRIVATE homeengine_cpu_exl3)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME qsa_paged_attention_sm86 COMMAND qsa_sm86_bench --self-test)
    set_tests_properties(qsa_paged_attention_sm86 PROPERTIES
        PASS_REGULAR_EXPRESSION "VERIFY_PAGED_ATTENTION_STATUS,PASS"
    )

    add_executable(safetensors_test
        tests/safetensors_test.cpp
        src/safetensors.cpp
    )
    target_include_directories(safetensors_test PRIVATE include)
    add_test(NAME safetensors_cpu COMMAND safetensors_test)
    set_tests_properties(safetensors_cpu PROPERTIES
        PASS_REGULAR_EXPRESSION "SAFETENSORS_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(safetensors_cuda_test
        tests/safetensors_cuda_test.cu
    )
    target_include_directories(safetensors_cuda_test PRIVATE include)
    target_link_libraries(safetensors_cuda_test PRIVATE homeengine_safetensors CUDA::cudart)
    add_test(NAME safetensors_cuda_pool COMMAND safetensors_cuda_test)
    set_tests_properties(safetensors_cuda_pool PROPERTIES
        PASS_REGULAR_EXPRESSION "SAFETENSORS_CUDA_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_test(NAME homeengine_probe COMMAND homeengine probe)
    set_tests_properties(homeengine_probe PROPERTIES
        PASS_REGULAR_EXPRESSION "PROBE_STATUS: PASS"
        TIMEOUT 60
    )
    add_test(NAME homeengine_qwen38_exl3_cli_help COMMAND homeengine qwen38-exl3 --help)
    set_tests_properties(homeengine_qwen38_exl3_cli_help PROPERTIES
        PASS_REGULAR_EXPRESSION "--n-cpu-moe"
        TIMEOUT 60
    )
    add_test(NAME homeengine_generate_cli_help COMMAND homeengine generate --help)
    set_tests_properties(homeengine_generate_cli_help PROPERTIES
        PASS_REGULAR_EXPRESSION "--prompt TEXT"
        TIMEOUT 60
    )
    add_test(NAME homeengine_chat_cli_help COMMAND homeengine chat --help)
    set_tests_properties(homeengine_chat_cli_help PROPERTIES
        PASS_REGULAR_EXPRESSION "--max-context"
        TIMEOUT 60
    )
    add_executable(incremental_text_test tests/incremental_text_test.cpp)
    target_include_directories(incremental_text_test PRIVATE include)
    add_test(NAME incremental_text_streaming COMMAND incremental_text_test)
    set_tests_properties(incremental_text_streaming PROPERTIES
        PASS_REGULAR_EXPRESSION "INCREMENTAL_TEXT_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(w6a8_temp_i8_dispatch_test tests/w6a8_temp_i8_dispatch_test.cpp)
    target_include_directories(w6a8_temp_i8_dispatch_test PRIVATE include)
    add_test(NAME w6a8_temp_i8_dispatch COMMAND w6a8_temp_i8_dispatch_test)
    set_tests_properties(w6a8_temp_i8_dispatch PROPERTIES
        PASS_REGULAR_EXPRESSION "W6A8_TEMP_I8_DISPATCH_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(qwen38_checkpoint_test tests/qwen38_checkpoint_test.cpp)
    target_include_directories(qwen38_checkpoint_test PRIVATE include)
    target_link_libraries(qwen38_checkpoint_test PRIVATE homeengine_runtime)
    add_test(NAME qwen38_checkpoint_inspection COMMAND qwen38_checkpoint_test)
    set_tests_properties(qwen38_checkpoint_inspection PROPERTIES
        PASS_REGULAR_EXPRESSION "QWEN38_CHECKPOINT_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(qwen36_35b_a3b_checkpoint_test tests/qwen36_35b_a3b_checkpoint_test.cpp)
    target_include_directories(qwen36_35b_a3b_checkpoint_test PRIVATE include)
    target_link_libraries(qwen36_35b_a3b_checkpoint_test PRIVATE homeengine_runtime)
    add_test(NAME qwen36_35b_a3b_checkpoint_inspection COMMAND qwen36_35b_a3b_checkpoint_test)
    set_tests_properties(qwen36_35b_a3b_checkpoint_inspection PROPERTIES
        PASS_REGULAR_EXPRESSION "QWEN36_35B_A3B_CHECKPOINT_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(qwen4_35b_a3b_checkpoint_test tests/qwen4_35b_a3b_checkpoint_test.cpp)
    target_include_directories(qwen4_35b_a3b_checkpoint_test PRIVATE include)
    target_link_libraries(qwen4_35b_a3b_checkpoint_test PRIVATE homeengine_runtime)
    add_test(NAME qwen4_35b_a3b_checkpoint_inspection COMMAND qwen4_35b_a3b_checkpoint_test)
    set_tests_properties(qwen4_35b_a3b_checkpoint_inspection PROPERTIES
        PASS_REGULAR_EXPRESSION "QWEN4_35B_A3B_CHECKPOINT_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(moe_ep_placement_test tests/moe_ep_placement_test.cpp)
    target_include_directories(moe_ep_placement_test PRIVATE include)
    target_link_libraries(moe_ep_placement_test PRIVATE homeengine_moe_placement)
    add_test(NAME moe_ep_placement COMMAND moe_ep_placement_test)
    set_tests_properties(moe_ep_placement PROPERTIES
        PASS_REGULAR_EXPRESSION "MOE_EP_PLACEMENT_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(moe_ep_exl3_binding_test tests/moe_ep_exl3_binding_test.cpp)
    target_include_directories(moe_ep_exl3_binding_test PRIVATE include)
    target_link_libraries(moe_ep_exl3_binding_test PRIVATE homeengine_runtime)
    add_test(NAME moe_ep_exl3_binding COMMAND moe_ep_exl3_binding_test)
    set_tests_properties(moe_ep_exl3_binding PROPERTIES
        PASS_REGULAR_EXPRESSION "MOE_EP_EXL3_BINDING_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(moe_bf16_to_exl3_mapping_test tests/moe_bf16_to_exl3_mapping_test.cpp)
    target_include_directories(moe_bf16_to_exl3_mapping_test PRIVATE include)
    target_link_libraries(moe_bf16_to_exl3_mapping_test PRIVATE homeengine_runtime)
    add_test(NAME moe_bf16_to_exl3_mapping COMMAND moe_bf16_to_exl3_mapping_test)
    set_tests_properties(moe_bf16_to_exl3_mapping PROPERTIES
        PASS_REGULAR_EXPRESSION "MOE_BF16_TO_EXL3_MAPPING_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(moe_ep_aggregation_reference_test tests/moe_ep_aggregation_reference_test.cpp)
    target_include_directories(moe_ep_aggregation_reference_test PRIVATE include)
    target_link_libraries(moe_ep_aggregation_reference_test PRIVATE homeengine_moe_ep_reference)
    add_test(NAME moe_ep_aggregation_reference COMMAND moe_ep_aggregation_reference_test)
    set_tests_properties(moe_ep_aggregation_reference PROPERTIES
        PASS_REGULAR_EXPRESSION "MOE_EP_AGGREGATION_REFERENCE_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(hybrid_moe_routed_only_host_test tests/hybrid_moe_routed_only_host_test.cpp)
    target_include_directories(hybrid_moe_routed_only_host_test PRIVATE include ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(hybrid_moe_routed_only_host_test PRIVATE homeengine_moe_ep_reference)
    add_test(NAME hybrid_moe_routed_only_host COMMAND hybrid_moe_routed_only_host_test)
    set_tests_properties(hybrid_moe_routed_only_host PROPERTIES
        PASS_REGULAR_EXPRESSION "HYBRID_MOE_ROUTED_ONLY_HOST_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(hybrid_moe_routed_only_cuda_test tests/hybrid_moe_routed_only_cuda_test.cu)
    target_include_directories(hybrid_moe_routed_only_cuda_test PRIVATE include)
    target_compile_options(hybrid_moe_routed_only_cuda_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    target_link_libraries(hybrid_moe_routed_only_cuda_test PRIVATE
        homeengine_runtime
        homeengine_moe_ep_reference
        CUDA::cudart
    )
    add_test(NAME hybrid_moe_routed_only_cuda COMMAND hybrid_moe_routed_only_cuda_test)
    set_tests_properties(hybrid_moe_routed_only_cuda PROPERTIES
        PASS_REGULAR_EXPRESSION "HYBRID_MOE_ROUTED_ONLY_CUDA_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(cuda_buffer_pool_test
        tests/cuda_buffer_pool_test.cu
        src/cuda_buffer_pool.cu
    )
    target_include_directories(cuda_buffer_pool_test PRIVATE include)
    target_link_libraries(cuda_buffer_pool_test PRIVATE CUDA::cudart)
    add_test(NAME cuda_buffer_pool COMMAND cuda_buffer_pool_test)
    # cudaMemGetInfo reports the whole device, so a test that reads a delta from it is only
    # meaningful while nothing else on the device is allocating. These tests share one lock.
    set_tests_properties(cuda_buffer_pool PROPERTIES
        PASS_REGULAR_EXPRESSION "CUDA_BUFFER_POOL_TEST_STATUS: PASS"
        RESOURCE_LOCK gpu_vram_delta
        TIMEOUT 60
    )
    add_executable(state_row_exchange_test tests/state_row_exchange_test.cu)
    target_include_directories(state_row_exchange_test PRIVATE include ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(state_row_exchange_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME state_row_exchange COMMAND state_row_exchange_test)
    set_tests_properties(state_row_exchange PROPERTIES
        PASS_REGULAR_EXPRESSION "STATE_ROW_EXCHANGE_TEST_STATUS: PASS"
        TIMEOUT 120
    )
    add_executable(virtual_device_memory_test tests/virtual_device_memory_test.cu)
    target_include_directories(virtual_device_memory_test PRIVATE include ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(virtual_device_memory_test PRIVATE
        homeengine_runtime CUDA::cudart CUDA::cuda_driver)
    add_test(NAME virtual_device_memory COMMAND virtual_device_memory_test)
    set_tests_properties(virtual_device_memory PROPERTIES
        PASS_REGULAR_EXPRESSION "VIRTUAL_DEVICE_MEMORY_TEST_STATUS: PASS"
        RESOURCE_LOCK gpu_vram_delta
        TIMEOUT 180
    )
    add_executable(qsa_paged_state_test tests/qsa_paged_state_test.cu)
    target_include_directories(qsa_paged_state_test PRIVATE include ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(qsa_paged_state_test PRIVATE
        homeengine_runtime CUDA::cudart CUDA::cuda_driver)
    add_test(NAME qsa_paged_state COMMAND qsa_paged_state_test)
    set_tests_properties(qsa_paged_state PROPERTIES
        PASS_REGULAR_EXPRESSION "QSA_PAGED_STATE_TEST_STATUS: PASS"
        RESOURCE_LOCK gpu_vram_delta
        TIMEOUT 180
    )
    add_executable(qsa_state_row_move_test tests/qsa_state_row_move_test.cu)
    target_include_directories(qsa_state_row_move_test PRIVATE include ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(qsa_state_row_move_test PRIVATE
        homeengine_runtime CUDA::cudart CUDA::cuda_driver)
    add_test(NAME qsa_state_row_move COMMAND qsa_state_row_move_test)
    set_tests_properties(qsa_state_row_move PROPERTIES
        PASS_REGULAR_EXPRESSION "QSA_STATE_ROW_MOVE_TEST_STATUS: PASS"
        RESOURCE_LOCK gpu_vram_delta
        TIMEOUT 180
    )

    add_test(NAME cuda_buffer_pool_async COMMAND cuda_buffer_pool_test async)
    set_tests_properties(cuda_buffer_pool_async PROPERTIES
        PASS_REGULAR_EXPRESSION "CUDA_BUFFER_POOL_TEST_STATUS: PASS"
        TIMEOUT 60
    )
    add_test(NAME cuda_buffer_pool_gpu_isolation COMMAND cuda_buffer_pool_test isolation)
    set_tests_properties(cuda_buffer_pool_gpu_isolation PROPERTIES
        PASS_REGULAR_EXPRESSION "CUDA_BUFFER_POOL_TEST_STATUS: PASS"
        TIMEOUT 60
    )

    add_executable(w8a8_gemm_test
        tests/w8a8_gemm_test.cu
        src/cuda_buffer_pool.cu
        src/w8a8_gemm.cu
    )
    target_include_directories(w8a8_gemm_test PRIVATE include)
    target_link_libraries(w8a8_gemm_test PRIVATE CUDA::cudart CUDA::cublasLt)
    add_test(NAME w8a8_gemm_cpu_int32_reference COMMAND w8a8_gemm_test)
    set_tests_properties(w8a8_gemm_cpu_int32_reference PROPERTIES
        PASS_REGULAR_EXPRESSION "W8A8_GEMM_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(w8a8_epilogue_test
        tests/w8a8_epilogue_test.cu
        src/cuda_buffer_pool.cu
        src/w8a8_gemm.cu
    )
    target_include_directories(w8a8_epilogue_test PRIVATE include)
    target_link_libraries(w8a8_epilogue_test PRIVATE CUDA::cudart CUDA::cublasLt)
    add_test(NAME w8a8_int32_bf16_epilogue COMMAND w8a8_epilogue_test)
    set_tests_properties(w8a8_int32_bf16_epilogue PROPERTIES
        PASS_REGULAR_EXPRESSION "W8A8_EPILOGUE_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(activation_quantization_test
        tests/activation_quantization_test.cu
        src/cuda_buffer_pool.cu
        src/activation_quantization.cu
    )
    target_include_directories(activation_quantization_test PRIVATE include)
    target_link_libraries(activation_quantization_test PRIVATE CUDA::cudart)
    add_test(NAME activation_bf16_to_int8_cpu_reference COMMAND activation_quantization_test)
    set_tests_properties(activation_bf16_to_int8_cpu_reference PROPERTIES
        PASS_REGULAR_EXPRESSION "ACTIVATION_QUANTIZATION_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(w8a8_linear_test
        tests/w8a8_linear_test.cu
        src/cuda_buffer_pool.cu
        src/activation_quantization.cu
        src/w8a8_gemm.cu
        src/w8a8_linear.cu
    )
    target_include_directories(w8a8_linear_test PRIVATE include)
    target_link_libraries(w8a8_linear_test PRIVATE CUDA::cudart CUDA::cublasLt)
    add_test(NAME w8a8_bf16_int8_int32_bf16_pipeline COMMAND w8a8_linear_test)
    set_tests_properties(w8a8_bf16_int8_int32_bf16_pipeline PROPERTIES
        PASS_REGULAR_EXPRESSION "W8A8_LINEAR_TEST_STATUS: PASS"
        TIMEOUT 600
    )

    add_executable(w8a8_fidelity_test
        tests/w8a8_fidelity_test.cu
        src/cuda_buffer_pool.cu
        src/activation_quantization.cu
        src/w8a8_gemm.cu
        src/w8a8_linear.cu
    )
    target_include_directories(w8a8_fidelity_test PRIVATE include)
    target_link_libraries(w8a8_fidelity_test PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
    add_test(NAME w8a8_dense_numerical_fidelity COMMAND w8a8_fidelity_test)
    set_tests_properties(w8a8_dense_numerical_fidelity PROPERTIES
        PASS_REGULAR_EXPRESSION "W8A8_FIDELITY_TEST_STATUS: PASS"
        TIMEOUT 3600
    )

    add_executable(w8a8_moe_tile_bound_test tests/w8a8_moe_tile_bound_test.cu)
    target_include_directories(w8a8_moe_tile_bound_test PRIVATE include)
    target_link_libraries(w8a8_moe_tile_bound_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME w8a8_moe_tile_bound COMMAND w8a8_moe_tile_bound_test)
    set_tests_properties(w8a8_moe_tile_bound PROPERTIES
        PASS_REGULAR_EXPRESSION "W8A8_MOE_TILE_BOUND_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(moe_router_width_invariance_test tests/moe_router_width_invariance_test.cu)
    target_include_directories(moe_router_width_invariance_test PRIVATE include)
    target_link_libraries(moe_router_width_invariance_test PRIVATE
        homeengine_runtime
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    add_test(NAME moe_router_width_invariance COMMAND moe_router_width_invariance_test)
    set_tests_properties(moe_router_width_invariance PROPERTIES
        PASS_REGULAR_EXPRESSION "MOE_ROUTER_WIDTH_INVARIANCE_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(dense_small_n_width_invariance_test tests/dense_small_n_width_invariance_test.cu)
    target_include_directories(dense_small_n_width_invariance_test PRIVATE include)
    target_link_libraries(dense_small_n_width_invariance_test PRIVATE
        homeengine_runtime
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    add_test(NAME dense_small_n_width_invariance COMMAND dense_small_n_width_invariance_test)
    set_tests_properties(dense_small_n_width_invariance PROPERTIES
        PASS_REGULAR_EXPRESSION "DENSE_SMALL_N_WIDTH_INVARIANCE_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(f16_decode_width_invariance_test tests/f16_decode_width_invariance_test.cu)
    target_include_directories(f16_decode_width_invariance_test PRIVATE include)
    target_link_libraries(f16_decode_width_invariance_test PRIVATE
        homeengine_runtime
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    add_test(NAME f16_decode_width_invariance COMMAND f16_decode_width_invariance_test)
    set_tests_properties(f16_decode_width_invariance PROPERTIES
        PASS_REGULAR_EXPRESSION "F16_DECODE_WIDTH_INVARIANCE_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(f16_narrow_width_invariance_test tests/f16_narrow_width_invariance_test.cu)
    target_include_directories(f16_narrow_width_invariance_test PRIVATE include)
    target_link_libraries(f16_narrow_width_invariance_test PRIVATE
        homeengine_runtime
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    add_test(NAME f16_narrow_width_invariance COMMAND f16_narrow_width_invariance_test)
    set_tests_properties(f16_narrow_width_invariance PROPERTIES
        PASS_REGULAR_EXPRESSION "F16_NARROW_WIDTH_INVARIANCE_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(gdn_decode_width_invariance_test tests/gdn_decode_width_invariance_test.cu)
    target_include_directories(gdn_decode_width_invariance_test PRIVATE include)
    target_link_libraries(gdn_decode_width_invariance_test PRIVATE
        homeengine_runtime
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    add_test(NAME gdn_decode_width_invariance COMMAND gdn_decode_width_invariance_test)
    set_tests_properties(gdn_decode_width_invariance PROPERTIES
        PASS_REGULAR_EXPRESSION "GDN_DECODE_WIDTH_INVARIANCE_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(gdn_prefill_decode_parity_test tests/gdn_prefill_decode_parity_test.cu)
    target_include_directories(gdn_prefill_decode_parity_test PRIVATE include)
    target_link_libraries(gdn_prefill_decode_parity_test PRIVATE
        homeengine_runtime
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    add_test(NAME gdn_prefill_decode_parity COMMAND gdn_prefill_decode_parity_test)
    set_tests_properties(gdn_prefill_decode_parity PROPERTIES
        PASS_REGULAR_EXPRESSION "GDN_PREFILL_DECODE_PARITY_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(hc_fused_m1_parity_test tests/hc_fused_m1_parity_test.cu)
    target_include_directories(hc_fused_m1_parity_test PRIVATE include)
    target_link_libraries(hc_fused_m1_parity_test PRIVATE
        homeengine_runtime
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
    add_test(NAME hc_fused_m1_parity COMMAND hc_fused_m1_parity_test)
    set_tests_properties(hc_fused_m1_parity PROPERTIES
        PASS_REGULAR_EXPRESSION "HC_FUSED_M1_PARITY_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(cpu_exl3_expert_test
        tests/cpu_exl3_expert_test.cpp
    )
    target_compile_options(cpu_exl3_expert_test PRIVATE ${HOMEENGINE_CPU_OPT_FLAGS})
    target_compile_definitions(cpu_exl3_expert_test PRIVATE
        HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(cpu_exl3_expert_test PRIVATE homeengine_cpu_exl3)
    add_test(NAME cpu_exl3_expert COMMAND cpu_exl3_expert_test)

    add_executable(cpu_exl3_35_checkpoint_test
        tests/cpu_exl3_35_checkpoint_test.cpp
    )
    target_compile_options(cpu_exl3_35_checkpoint_test PRIVATE ${HOMEENGINE_CPU_OPT_FLAGS})
    target_link_libraries(cpu_exl3_35_checkpoint_test PRIVATE homeengine_cpu_exl3)

    add_executable(cpu_exl3_35_routed_bench
        benchmarks/cpu_exl3_35_routed_bench.cpp
    )
    target_compile_options(cpu_exl3_35_routed_bench PRIVATE ${HOMEENGINE_CPU_OPT_FLAGS})
    target_link_libraries(cpu_exl3_35_routed_bench PRIVATE homeengine_cpu_exl3)
    set_tests_properties(cpu_exl3_expert PROPERTIES
        PASS_REGULAR_EXPRESSION "CPU_EXL3_EXPERT_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(qwen38_flash_next_layer_test
        tests/qwen38_flash_next_layer_test.cu
    )
    target_compile_definitions(qwen38_flash_next_layer_test PRIVATE
        HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        HOMEENGINE_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    )
    target_link_libraries(qwen38_flash_next_layer_test PRIVATE homeengine_runtime)
    add_test(NAME qwen38_flash_next_layer0 COMMAND qwen38_flash_next_layer_test)
    set_tests_properties(qwen38_flash_next_layer0 PROPERTIES
        PASS_REGULAR_EXPRESSION "QWEN38_FLASH_NEXT_LAYER_TEST_STATUS: PASS"
        TIMEOUT 600
    )

    add_executable(qwen38_flash_next_layer3_test
        tests/qwen38_flash_next_layer3_test.cu
    )
    target_compile_definitions(qwen38_flash_next_layer3_test PRIVATE
        HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        HOMEENGINE_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    )
    target_link_libraries(qwen38_flash_next_layer3_test PRIVATE homeengine_runtime)
    add_test(NAME qwen38_flash_next_layer3 COMMAND qwen38_flash_next_layer3_test)

    add_executable(qsa_dense_attention_test
        tests/qsa_dense_attention_test.cu
    )
    target_include_directories(qsa_dense_attention_test PRIVATE include)
    target_link_libraries(qsa_dense_attention_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME qsa_dense_attention COMMAND qsa_dense_attention_test)

    add_executable(qsa_indexer_parity_test tests/qsa_indexer_parity_test.cu)
    target_include_directories(qsa_indexer_parity_test PRIVATE include)
    target_link_libraries(qsa_indexer_parity_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME qsa_indexer_parity COMMAND qsa_indexer_parity_test)

    add_executable(qsa_k8v8_prepare_test tests/qsa_k8v8_prepare_test.cu)
    target_include_directories(qsa_k8v8_prepare_test PRIVATE include)
    target_link_libraries(qsa_k8v8_prepare_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME qsa_k8v8_prepare COMMAND qsa_k8v8_prepare_test)

    add_executable(qsa_kv_state_width_invariance_test tests/qsa_kv_state_width_invariance_test.cu)
    target_include_directories(qsa_kv_state_width_invariance_test PRIVATE include)
    target_link_libraries(qsa_kv_state_width_invariance_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME qsa_kv_state_width_invariance COMMAND qsa_kv_state_width_invariance_test)
    set_tests_properties(qsa_kv_state_width_invariance PROPERTIES
        ENVIRONMENT "HOMEENGINE_QSA_KV_K8V8=1;HOMEENGINE_QSA_K8V8=off")

    add_executable(qsa_block_union_test tests/qsa_block_union_test.cu)
    target_include_directories(qsa_block_union_test PRIVATE include)
    target_link_libraries(qsa_block_union_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME qsa_block_union COMMAND qsa_block_union_test)

    add_executable(qsa_k8v8_attention_test tests/qsa_k8v8_attention_test.cu)
    target_include_directories(qsa_k8v8_attention_test PRIVATE include)
    target_link_libraries(qsa_k8v8_attention_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME qsa_k8v8_attention COMMAND qsa_k8v8_attention_test)
    add_test(NAME homeattention_k8v8_pv_u16_parity COMMAND qsa_k8v8_attention_test)
    set_tests_properties(homeattention_k8v8_pv_u16_parity PROPERTIES
        ENVIRONMENT "HOMEENGINE_QSA_K8V8_PV_U16=1"
    )
    add_test(NAME homeattention_k8v8_parity
        COMMAND ${CMAKE_COMMAND}
            "-DPREPARE_TEST=$<TARGET_FILE:qsa_k8v8_prepare_test>"
            "-DATTENTION_TEST=$<TARGET_FILE:qsa_k8v8_attention_test>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/homeattention_k8v8_parity.cmake"
    )

    add_executable(qsa_k8v8_state_test tests/qsa_k8v8_state_test.cu)
    target_include_directories(qsa_k8v8_state_test PRIVATE include)
    target_link_libraries(qsa_k8v8_state_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME qsa_k8v8_state_native COMMAND qsa_k8v8_state_test native)
    set_tests_properties(qsa_k8v8_state_native PROPERTIES ENVIRONMENT "HOMEENGINE_QSA_KV_K8V8=1;HOMEENGINE_QSA_K8V8=off")
    add_test(NAME qsa_k8v8_state_default COMMAND qsa_k8v8_state_test bf16)
    set_tests_properties(qsa_k8v8_state_default PROPERTIES ENVIRONMENT "HOMEENGINE_QSA_KV_K8V8=0;HOMEENGINE_QSA_K8V8=off")
    add_test(NAME qsa_k8v8_state_conflict COMMAND qsa_k8v8_state_test conflict)
    set_tests_properties(qsa_k8v8_state_conflict PROPERTIES ENVIRONMENT "HOMEENGINE_QSA_KV_K8V8=1;HOMEENGINE_QSA_K8V8=h64d-g64")
    add_test(NAME qsa_k8v8_state_legacy COMMAND qsa_k8v8_state_test legacy)
    set_tests_properties(qsa_k8v8_state_legacy PROPERTIES ENVIRONMENT "HOMEENGINE_QSA_KV_K8V8=0;HOMEENGINE_QSA_K8V8=h64d-g64")
    set_tests_properties(qsa_dense_attention PROPERTIES
        PASS_REGULAR_EXPRESSION "QSA_DENSE_ATTENTION_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(kvarn_k8v2_test
        tests/kvarn_k8v2_test.cu
    )
    target_include_directories(kvarn_k8v2_test PRIVATE include)
    target_link_libraries(kvarn_k8v2_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME kvarn_k8v2_backend COMMAND kvarn_k8v2_test)
    set_tests_properties(kvarn_k8v2_backend PROPERTIES
        PASS_REGULAR_EXPRESSION "KVARN_K8V2_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(yarn_mrope_test
        tests/yarn_mrope_test.cu
    )
    target_include_directories(yarn_mrope_test PRIVATE include)
    target_link_libraries(yarn_mrope_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME yarn_mrope_validation COMMAND yarn_mrope_test)
    set_tests_properties(yarn_mrope_validation PROPERTIES
        PASS_REGULAR_EXPRESSION "YARN_MROPE_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(nvlink_all_reduce_test
        tests/nvlink_all_reduce_test.cu
    )
    target_link_libraries(nvlink_all_reduce_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME nvlink_all_reduce COMMAND nvlink_all_reduce_test)
    set_tests_properties(nvlink_all_reduce PROPERTIES
        PASS_REGULAR_EXPRESSION "NVLINK_ALL_REDUCE_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    # The one-shot collectives are exercised on both dispatch arms: the historical
    # implementation and the custom one-shot kernels.
    add_executable(nvlink_oneshot_all_reduce_test
        tests/nvlink_oneshot_all_reduce_test.cu
    )
    target_include_directories(nvlink_oneshot_all_reduce_test PRIVATE include)
    target_link_libraries(nvlink_oneshot_all_reduce_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME nvlink_oneshot_all_reduce_legacy COMMAND nvlink_oneshot_all_reduce_test)
    set_tests_properties(nvlink_oneshot_all_reduce_legacy PROPERTIES
        ENVIRONMENT "HOMEENGINE_CUSTOM_ALLREDUCE=0"
        PASS_REGULAR_EXPRESSION "NVLINK_ONESHOT_ALL_REDUCE_TEST_STATUS: PASS"
        TIMEOUT 600
    )
    add_test(NAME nvlink_oneshot_all_reduce_custom COMMAND nvlink_oneshot_all_reduce_test)
    set_tests_properties(nvlink_oneshot_all_reduce_custom PROPERTIES
        ENVIRONMENT "HOMEENGINE_CUSTOM_ALLREDUCE=1"
        PASS_REGULAR_EXPRESSION "NVLINK_ONESHOT_ALL_REDUCE_TEST_STATUS: PASS"
        TIMEOUT 600
    )

    add_executable(exl3_tp_shard_test
        tests/exl3_tp_shard_test.cu
    )
    target_link_libraries(exl3_tp_shard_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME exl3_tp_shard COMMAND exl3_tp_shard_test)
    set_tests_properties(exl3_tp_shard PROPERTIES
        PASS_REGULAR_EXPRESSION "EXL3_TP_SHARD_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(exl3_w8a8_dual_transform_cuda_test
        tests/exl3_w8a8_dual_transform_cuda_test.cu
    )
    target_link_libraries(exl3_w8a8_dual_transform_cuda_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME exl3_w8a8_dual_transform_cuda COMMAND exl3_w8a8_dual_transform_cuda_test)
    set_tests_properties(exl3_w8a8_dual_transform_cuda PROPERTIES
        PASS_REGULAR_EXPRESSION "EXL3_W8A8_DUAL_TRANSFORM_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(qwen4_tp2_parity_test
        tests/qwen4_tp2_parity_test.cu
    )
    target_link_libraries(qwen4_tp2_parity_test PRIVATE homeengine_runtime CUDA::cudart pthread)
    add_test(NAME qwen4_tp2_parity COMMAND qwen4_tp2_parity_test)
    set_tests_properties(qwen4_tp2_parity PROPERTIES
        PASS_REGULAR_EXPRESSION "QWEN4_TP2_PARITY_TEST_STATUS: PASS"
        TIMEOUT 240
    )
    set_tests_properties(qwen38_flash_next_layer3 PROPERTIES
        PASS_REGULAR_EXPRESSION "QWEN38_FLASH_NEXT_LAYER3_TEST_STATUS: PASS"
        TIMEOUT 600
    )

    add_executable(qwen38_flash_next_layer0_exl3_test
        tests/qwen38_flash_next_layer0_exl3_test.cu
    )
    target_compile_definitions(qwen38_flash_next_layer0_exl3_test PRIVATE
        HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        HOMEENGINE_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    )
    target_link_libraries(qwen38_flash_next_layer0_exl3_test PRIVATE homeengine_runtime)
    add_test(NAME qwen38_flash_next_layer0_exl3 COMMAND qwen38_flash_next_layer0_exl3_test)
    set_tests_properties(qwen38_flash_next_layer0_exl3 PROPERTIES
        PASS_REGULAR_EXPRESSION "QWEN38_FLASH_NEXT_LAYER0_EXL3_TEST_STATUS: PASS"
        TIMEOUT 600
    )

    add_executable(qwen38_flash_next_layers0_3_exl3_test
        tests/qwen38_flash_next_layers0_3_exl3_test.cu
    )
    target_compile_definitions(qwen38_flash_next_layers0_3_exl3_test PRIVATE
        HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        HOMEENGINE_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    )
    target_link_libraries(qwen38_flash_next_layers0_3_exl3_test PRIVATE homeengine_runtime)
    add_test(NAME qwen38_flash_next_layers0_3_exl3 COMMAND qwen38_flash_next_layers0_3_exl3_test)
    set_tests_properties(qwen38_flash_next_layers0_3_exl3 PROPERTIES
        PASS_REGULAR_EXPRESSION "QWEN38_FLASH_NEXT_LAYERS0_3_EXL3_TEST_STATUS: PASS"
        TIMEOUT 600
    )

    add_executable(qwen38_flash_next_text_model_test
        tests/qwen38_flash_next_text_model_test.cpp
    )
    target_link_libraries(qwen38_flash_next_text_model_test PRIVATE homeengine_runtime)

    add_executable(prefill_cuda_graph_test
        tests/prefill_cuda_graph_test.cu
    )
    target_include_directories(prefill_cuda_graph_test PRIVATE include)
    target_link_libraries(prefill_cuda_graph_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME prefill_cuda_graph COMMAND prefill_cuda_graph_test)
    set_tests_properties(prefill_cuda_graph PROPERTIES TIMEOUT 600)

    add_executable(gdn_wy_prefill_test
        tests/gdn_wy_prefill_test.cu
    )
    target_include_directories(gdn_wy_prefill_test PRIVATE include)
    target_link_libraries(gdn_wy_prefill_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME gdn_wy_prefill COMMAND gdn_wy_prefill_test)
    set_tests_properties(gdn_wy_prefill PROPERTIES
        PASS_REGULAR_EXPRESSION "GDN_WY_PREFILL_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(w6a8_quality_eval
        tests/w6a8_quality_eval.cu
    )
    target_include_directories(w6a8_quality_eval PRIVATE include)
    target_link_libraries(w6a8_quality_eval PRIVATE homeengine_runtime CUDA::cudart)

    add_executable(huam_block_manager_test
        tests/huam_block_manager_test.cu
    )
    target_include_directories(huam_block_manager_test PRIVATE include)
    target_compile_options(huam_block_manager_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    target_link_libraries(huam_block_manager_test PRIVATE homeengine_huam_cuda CUDA::cudart)
    add_test(NAME huam_block_manager COMMAND huam_block_manager_test)
    set_tests_properties(huam_block_manager PROPERTIES
        PASS_REGULAR_EXPRESSION "HUAM_BLOCK_MANAGER_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(huam_kvarn_storage_test
        tests/huam_kvarn_storage_test.cu
    )
    target_include_directories(huam_kvarn_storage_test PRIVATE include)
    target_compile_options(huam_kvarn_storage_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    target_link_libraries(huam_kvarn_storage_test PRIVATE homeengine_huam_kvarn CUDA::cudart)
    add_test(NAME huam_kvarn_storage COMMAND huam_kvarn_storage_test)
    set_tests_properties(huam_kvarn_storage PROPERTIES
        PASS_REGULAR_EXPRESSION "HUAM_KVARN_STORAGE_TEST_STATUS: PASS"
        TIMEOUT 180
    )

    add_executable(huam_kvarn_kernel_parity_test
        tests/huam_kvarn_kernel_parity_test.cu
    )
    target_include_directories(huam_kvarn_kernel_parity_test PRIVATE include)
    target_compile_options(huam_kvarn_kernel_parity_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    target_link_libraries(huam_kvarn_kernel_parity_test PRIVATE
        homeengine_huam_kvarn homeengine_runtime CUDA::cudart
    )
    add_test(NAME huam_kvarn_kernel_parity COMMAND huam_kvarn_kernel_parity_test)
    set_tests_properties(huam_kvarn_kernel_parity PROPERTIES
        PASS_REGULAR_EXPRESSION "HUAM_KVARN_KERNEL_PARITY_STATUS: PASS"
        TIMEOUT 180
    )

    add_executable(looped_qwen4_adapter_test
        tests/looped_qwen4_adapter_test.cpp
        src/looped_qwen4.cpp
        src/safetensors.cpp
        src/huam/block_manager.cpp
    )
    target_include_directories(looped_qwen4_adapter_test PRIVATE include ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(looped_qwen4_adapter_test PRIVATE CUDA::cudart)
    add_test(NAME looped_qwen4_adapter COMMAND looped_qwen4_adapter_test)
    set_tests_properties(looped_qwen4_adapter PROPERTIES
        PASS_REGULAR_EXPRESSION "LOOPED_QWEN4_ADAPTER_TEST_STATUS: PASS"
        TIMEOUT 120
    )

    add_executable(looped_qwen4_kernel_test
        tests/looped_qwen4_kernel_test.cu
        src/looped_qwen4.cpp
        src/looped_qwen4_kernels.cu
        src/looped_qwen4_executor.cu
        src/safetensors.cpp
        src/huam/block_manager.cpp
    )
    target_include_directories(looped_qwen4_kernel_test PRIVATE include)
    target_compile_options(looped_qwen4_kernel_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    target_link_libraries(looped_qwen4_kernel_test PRIVATE CUDA::cudart CUDA::cublas)
    add_test(NAME looped_qwen4_kernel COMMAND looped_qwen4_kernel_test)
    set_tests_properties(looped_qwen4_kernel PROPERTIES
        PASS_REGULAR_EXPRESSION "LOOPED_QWEN4_KERNEL_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(looped_qwen4_tp2_test
        tests/looped_qwen4_tp2_test.cu
        src/looped_qwen4.cpp
        src/looped_qwen4_kernels.cu
        src/looped_qwen4_executor.cu
        src/looped_qwen4_tp2.cu
        src/nvlink_all_reduce.cu
        src/cuda_buffer_pool.cu
        src/tensor.cu
        src/safetensors.cpp
        src/huam/block_manager.cpp
    )
    target_include_directories(looped_qwen4_tp2_test PRIVATE include)
    target_compile_options(looped_qwen4_tp2_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    target_link_libraries(looped_qwen4_tp2_test PRIVATE CUDA::cudart CUDA::cublas pthread)
    add_test(NAME looped_qwen4_tp2 COMMAND looped_qwen4_tp2_test)
    set_tests_properties(looped_qwen4_tp2 PROPERTIES
        PASS_REGULAR_EXPRESSION "LOOPED_QWEN4_TP2_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(gpu_readout_sampler_test
        tests/gpu_readout_sampler_test.cu
    )
    target_include_directories(gpu_readout_sampler_test PRIVATE include)
    target_link_libraries(gpu_readout_sampler_test PRIVATE homeengine_runtime CUDA::cudart)
    add_test(NAME gpu_readout_sampler COMMAND gpu_readout_sampler_test)
    set_tests_properties(gpu_readout_sampler PROPERTIES
        PASS_REGULAR_EXPRESSION "GPU_READOUT_SAMPLER_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(lora_test
        tests/lora_test.cu
        src/lora_adapter.cpp
        src/lora_apply.cu
        src/ops.cu
        src/tensor.cu
        src/cuda_buffer_pool.cu
        src/activation_quantization.cu
        src/safetensors.cpp
        src/json.cpp
    )
    target_include_directories(lora_test PRIVATE include)
    target_link_libraries(lora_test PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
    add_test(NAME lora_adapter_and_apply COMMAND lora_test)
    set_tests_properties(lora_adapter_and_apply PROPERTIES
        PASS_REGULAR_EXPRESSION "LORA_TEST_STATUS: PASS"
        TIMEOUT 300
    )

    add_executable(lora_forward_bench
        benchmarks/lora_forward_bench.cu
        src/lora_forward.cu
        src/lora_adapter.cpp
        src/tensor.cu
        src/cuda_buffer_pool.cu
        src/safetensors.cpp
        src/json.cpp
    )
    target_include_directories(lora_forward_bench PRIVATE include)
    target_link_libraries(lora_forward_bench PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)

    add_executable(lora_forward_test
        tests/lora_forward_test.cu
        src/lora_forward.cu
        src/lora_adapter.cpp
        src/lora_apply.cu
        src/ops.cu
        src/tensor.cu
        src/cuda_buffer_pool.cu
        src/activation_quantization.cu
        src/safetensors.cpp
        src/json.cpp
    )
    target_include_directories(lora_forward_test PRIVATE include)
    target_link_libraries(lora_forward_test PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
    add_test(NAME lora_forward_contribution COMMAND lora_forward_test)
    set_tests_properties(lora_forward_contribution PROPERTIES
        PASS_REGULAR_EXPRESSION "LORA_FORWARD_TEST: PASS"
        TIMEOUT 600
    )

    add_executable(lora_policy_test
        tests/lora_policy_test.cu
        src/lora_policy.cu
        src/lora_forward.cu
        src/lora_adapter.cpp
        src/lora_apply.cu
        src/ops.cu
        src/tensor.cu
        src/cuda_buffer_pool.cu
        src/activation_quantization.cu
        src/safetensors.cpp
        src/json.cpp
    )
    target_include_directories(lora_policy_test PRIVATE include)
    target_link_libraries(lora_policy_test PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
    add_test(NAME lora_policy_attribution COMMAND lora_policy_test)
    set_tests_properties(lora_policy_attribution PROPERTIES
        PASS_REGULAR_EXPRESSION "LORA_POLICY_TEST: PASS"
        TIMEOUT 120
    )

    add_executable(openai_server_test
        tests/openai_server_test.cpp
        src/json.cpp
        src/openai_server.cpp
        src/training_actor.cpp
        src/mock_backend.cpp
        src/chat_worker.cpp
    )
    target_include_directories(openai_server_test PRIVATE include)
    target_compile_definitions(openai_server_test PRIVATE
        HOMEENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(openai_server_test PRIVATE pthread)
    add_test(NAME openai_server COMMAND openai_server_test)
    set_tests_properties(openai_server PROPERTIES
        PASS_REGULAR_EXPRESSION "OPENAI_SERVER_TEST_STATUS: PASS"
        TIMEOUT 180
    )
endif()

cmake_minimum_required(VERSION 3.24)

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

add_executable(qsa_sm86_bench
    benchmarks/qsa_sm86_bench.cu
)
set_target_properties(qsa_sm86_bench PROPERTIES CUDA_ARCHITECTURES 86)
target_link_libraries(qsa_sm86_bench PRIVATE CUDA::cudart)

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

    add_executable(cuda_buffer_pool_test
        tests/cuda_buffer_pool_test.cu
        src/cuda_buffer_pool.cu
    )
    target_include_directories(cuda_buffer_pool_test PRIVATE include)
    target_link_libraries(cuda_buffer_pool_test PRIVATE CUDA::cudart)
    add_test(NAME cuda_buffer_pool COMMAND cuda_buffer_pool_test)
    set_tests_properties(cuda_buffer_pool PROPERTIES
        PASS_REGULAR_EXPRESSION "CUDA_BUFFER_POOL_TEST_STATUS: PASS"
        TIMEOUT 60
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
endif()

cmake_minimum_required(VERSION 3.24)
if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
endif()

# Use /Z7 (Embedded) instead of /Zi (mspdbsrv.exe) for fast, race-free parallel Ninja builds on Windows
if(WIN32)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded" CACHE STRING "MSVC debug info format")
endif()

# Target Blackwell RTX 5080 (sm_120) by default; configurable e.g. -DFK_CUDA_ARCHS="89;120"
set(FK_CUDA_ARCHS "120" CACHE STRING "CUDA architectures to compile for (e.g. 120 for RTX 5080 Blackwell)")
set(CMAKE_CUDA_ARCHITECTURES "${FK_CUDA_ARCHS}" CACHE STRING "CUDA architectures" FORCE)

# Allow MSVC 19.50+ (VS 2026 / v18) during CUDA compiler ID check and build with CUDA 13.1
if(WIN32)
    string(APPEND CMAKE_CUDA_FLAGS_INIT " -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler=/utf-8")
endif()

project(fast-krea VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit 12.8 REQUIRED)

# Optional cuDNN detection (engine works standalone without cuDNN via native CUDA kernels)
find_path(CUDNN_INCLUDE_DIR cudnn.h
    HINTS
        "${CUDAToolkit_INCLUDE_DIRS}"
        "$ENV{CUDNN_PATH}/include"
        "C:/Program Files/NVIDIA/CUDNN/v9.8/include"
        "C:/Program Files/NVIDIA/CUDNN/v9.7/include"
        "C:/Program Files/NVIDIA/CUDNN/v9.6/include"
)
find_library(CUDNN_LIBRARY cudnn
    HINTS
        "${CUDAToolkit_LIBRARY_DIR}"
        "$ENV{CUDNN_PATH}/lib/x64"
        "$ENV{CUDNN_PATH}/lib"
)
if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
    set(FK_HAS_CUDNN ON)
    message(STATUS "fast-krea: cuDNN found at ${CUDNN_LIBRARY}")
else()
    set(FK_HAS_CUDNN OFF)
    message(STATUS "fast-krea: cuDNN not found; using native CUDA attention/ops fallback")
endif()

# MSVC 19.50+ (Visual Studio 18 / 2026) exceeds CUDA 13.1 host_config.h upper bound (1950)
set(FK_NVCC_FLAGS
    --expt-relaxed-constexpr
    --use_fast_math
    -lineinfo
)
if(MSVC AND MSVC_VERSION GREATER_EQUAL 1950)
    message(STATUS "fast-krea: MSVC ${MSVC_VERSION} detected; passing -allow-unsupported-compiler and -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH to nvcc")
    list(APPEND FK_NVCC_FLAGS -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH)
endif()

add_library(fast_krea_core STATIC
    src/safetensors.cpp
    src/json_mini.cpp
    src/lora.cpp
    src/memory.cpp
    src/cuda_ops.cu
    src/flash_attn.cu
    src/krea2_dit.cpp
    src/qwen21_dit.cpp
    src/qwen21_dit_cuda.cu
    src/qwen3_tokenizer.cpp
    src/prompt_weight.cpp
    src/qwen3_encoder.cu
    src/qwen3_vision.cu
    src/qwen_vae.cu
    src/qwen_vae_enc.cu
    src/qwen21_vae.cu
    src/flux2_vae.cu
    src/qwen35_encoder.cu
    src/moss_dit.cpp
    src/moss_dit_cuda.cu
    src/image_io.cpp
    src/png_writer.cpp
)

target_include_directories(fast_krea_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CUDAToolkit_INCLUDE_DIRS}"
)

target_link_libraries(fast_krea_core PUBLIC
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
)
if(WIN32)
    target_link_libraries(fast_krea_core PUBLIC windowscodecs ole32)
endif()

if(FK_HAS_CUDNN)
    target_include_directories(fast_krea_core PUBLIC "${CUDNN_INCLUDE_DIR}")
    target_link_libraries(fast_krea_core PUBLIC "${CUDNN_LIBRARY}")
    target_compile_definitions(fast_krea_core PUBLIC FK_HAS_CUDNN=1)
else()
    target_compile_definitions(fast_krea_core PUBLIC FK_HAS_CUDNN=0)
endif()

if(MSVC)
    target_compile_options(fast_krea_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /permissive- /utf-8 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:${FK_NVCC_FLAGS} -Xcompiler=/W3,/O2,/utf-8,/EHsc>
    )
    target_compile_definitions(fast_krea_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(fast_krea_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
        $<$<COMPILE_LANGUAGE:CUDA>:${FK_NVCC_FLAGS} -O3>
    )
endif()

enable_testing()

# Verification suites (each test is a standalone CUDA executable)
set(FK_TESTS
    test_core
    test_dit_e2e
    test_qwen21_dit
    test_qwen21_encoder
    test_qwen21_vision
    test_qwen21_vae
    test_vae
    test_encoder
    test_lora
)
foreach(test_name IN LISTS FK_TESTS)
    add_executable(${test_name} tests/${test_name}.cu)
    target_link_libraries(${test_name} PRIVATE fast_krea_core)
    if(MSVC)
        target_compile_options(${test_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:${FK_NVCC_FLAGS} -Xcompiler=/W3,/O2,/utf-8,/EHsc>
        )
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

add_executable(fast-krea src/main.cpp)
target_link_libraries(fast-krea PRIVATE fast_krea_core)
if(MSVC)
    target_compile_options(fast-krea PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /permissive- /utf-8 /EHsc>
    )
endif()

add_executable(test_prompt_weight tests/test_prompt_weight.cpp)
target_link_libraries(test_prompt_weight PRIVATE fast_krea_core)
if(MSVC)
    target_compile_options(test_prompt_weight PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /permissive- /utf-8 /EHsc>
    )
endif()
add_test(NAME test_prompt_weight COMMAND test_prompt_weight)

add_executable(test_moss tests/test_moss.cpp)
target_link_libraries(test_moss PRIVATE fast_krea_core)
if(MSVC)
    target_compile_options(test_moss PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /permissive- /utf-8 /EHsc>
    )
endif()
add_test(NAME test_moss COMMAND test_moss)

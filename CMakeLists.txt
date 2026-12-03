cmake_minimum_required(VERSION 3.20)
project(orbiq_engine VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ORBIQ_BUILD_TESTS "Build orbiq-engine test suite" ON)
set(ORBIQ_NVRTC_DIR "" CACHE PATH "Directory containing build-time NVRTC shared library")
set(ORBIQ_PTX_ARCHES "compute_75,compute_80,compute_86,compute_89,compute_90"
    CACHE STRING "Comma-separated CUDA virtual architectures for AOT PTX")

if(MSVC)
    set(ORBIQ_CXX_FLAGS /O2 /W4 /WX /utf-8)
    set(ORBIQ_C11_FLAGS /O2 /W4 /WX /utf-8)
else()
    set(ORBIQ_CXX_FLAGS -O3 -Wall -Wextra -Werror)
    set(ORBIQ_C11_FLAGS -O3 -Wall -Wextra -Werror -Wpedantic)
endif()

add_library(orbiq_core STATIC
    src/core/sha256.cpp
    src/core/crc32.cpp
    src/core/json_reader.cpp
    src/core/wav_io.cpp
    src/core/mmap_file.cpp
)
target_include_directories(orbiq_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(orbiq_core PRIVATE ${ORBIQ_CXX_FLAGS})

add_library(orbiq_format STATIC
    src/format/omoe_reader.cpp
    src/format/torch_zip_reader.cpp
)
target_link_libraries(orbiq_format PUBLIC orbiq_core)
target_compile_options(orbiq_format PRIVATE ${ORBIQ_CXX_FLAGS})

add_library(orbiq_tokenizer STATIC
    src/tokenizer/bpe_tokenizer.cpp
    src/tokenizer/drama3_prompt.cpp
)
target_link_libraries(orbiq_tokenizer PUBLIC orbiq_core)
target_compile_options(orbiq_tokenizer PRIVATE ${ORBIQ_CXX_FLAGS})

# Build-time AOT PTX generator (`ptxgen`)
add_executable(ptxgen src/apps/ptxgen.cpp)
target_compile_options(ptxgen PRIVATE ${ORBIQ_CXX_FLAGS})
if(UNIX AND NOT APPLE)
    target_link_libraries(ptxgen PRIVATE ${CMAKE_DL_LIBS})
endif()

set(ORBIQ_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/gen")
set(ORBIQ_AOT_PTX_INC "${ORBIQ_GEN_DIR}/orbiq_aot_ptx.inc")
set(ORBIQ_PTXGEN_ARGS
    --out "${ORBIQ_AOT_PTX_INC}"
    --arches "${ORBIQ_PTX_ARCHES}"
    --include-dir "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
    --kernel "rht=${CMAKE_CURRENT_SOURCE_DIR}/cuda/rht.cu"
    --kernel "repack=${CMAKE_CURRENT_SOURCE_DIR}/cuda/repack.cu"
)
if(ORBIQ_NVRTC_DIR)
    list(APPEND ORBIQ_PTXGEN_ARGS --nvrtc-dir "${ORBIQ_NVRTC_DIR}")
endif()

add_custom_command(
    OUTPUT "${ORBIQ_AOT_PTX_INC}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${ORBIQ_GEN_DIR}"
    COMMAND $<TARGET_FILE:ptxgen> ${ORBIQ_PTXGEN_ARGS}
    DEPENDS
        ptxgen
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/common.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/rht.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/repack.cu"
    COMMENT "Generating header-free AOT PTX (${ORBIQ_PTX_ARCHES}, fast_math=false)"
    VERBATIM
)
add_custom_target(orbiq_aot_ptx_gen DEPENDS "${ORBIQ_AOT_PTX_INC}")

add_library(orbiq_cuda_base STATIC
    src/backend/cuda/cuda_driver.cpp
    src/backend/cuda/ptx_registry.cpp
)
add_dependencies(orbiq_cuda_base orbiq_aot_ptx_gen)
target_include_directories(orbiq_cuda_base PRIVATE "${ORBIQ_GEN_DIR}")
target_link_libraries(orbiq_cuda_base PUBLIC orbiq_core)
if(UNIX AND NOT APPLE)
    target_link_libraries(orbiq_cuda_base PRIVATE ${CMAKE_DL_LIBS})
endif()
target_compile_options(orbiq_cuda_base PRIVATE ${ORBIQ_CXX_FLAGS})

if(ORBIQ_BUILD_TESTS)
    enable_testing()

    add_executable(test_core_utils tests/test_core_utils.cpp)
    target_link_libraries(test_core_utils PRIVATE orbiq_core)
    target_compile_options(test_core_utils PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_core_utils COMMAND test_core_utils)

    add_executable(test_c11_abi tests/test_c11_abi.c)
    target_include_directories(test_c11_abi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(test_c11_abi PRIVATE ${ORBIQ_C11_FLAGS})
    add_test(NAME test_c11_abi COMMAND test_c11_abi)

    add_executable(test_format_and_tok tests/test_format_and_tok.cpp)
    target_link_libraries(test_format_and_tok PRIVATE orbiq_tokenizer orbiq_format orbiq_core)
    target_compile_options(test_format_and_tok PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_format_and_tok COMMAND test_format_and_tok)

    add_executable(test_cuda_rht tests/test_cuda_rht.cpp)
    target_link_libraries(test_cuda_rht PRIVATE orbiq_cuda_base orbiq_core)
    target_compile_options(test_cuda_rht PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_cuda_rht COMMAND test_cuda_rht)
endif()

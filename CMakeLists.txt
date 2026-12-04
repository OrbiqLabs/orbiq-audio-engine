cmake_minimum_required(VERSION 3.20)
project(orbiq_engine VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ORBIQ_BUILD_TESTS "Build orbiq-engine test suite" ON)
set(ORBIQ_NVRTC_DIR "" CACHE PATH "Directory containing build-time NVRTC shared library")
set(ORBIQ_PTX_ARCHES "compute_75,compute_80,compute_86,compute_89,compute_90"
    CACHE STRING "Comma-separated CUDA virtual architectures for AOT PTX")

# Installed Linux executables find `liborbiq_engine.so` in `<prefix>/lib` from any working directory.
if(UNIX AND NOT APPLE)
    set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
endif()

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
    --kernel "codec_alu_f12=${CMAKE_CURRENT_SOURCE_DIR}/cuda/codec_alu_f12.cu"
    --kernel "codec_q4_l16=${CMAKE_CURRENT_SOURCE_DIR}/cuda/codec_q4_l16.cu"
    --kernel "ops_norm_rope_sample=${CMAKE_CURRENT_SOURCE_DIR}/cuda/ops_norm_rope_sample.cu"
    --kernel "ops_deltanet=${CMAKE_CURRENT_SOURCE_DIR}/cuda/ops_deltanet.cu"
    --kernel "ops_attention=${CMAKE_CURRENT_SOURCE_DIR}/cuda/ops_attention.cu"
    --kernel "ops_dac=${CMAKE_CURRENT_SOURCE_DIR}/cuda/ops_dac.cu"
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
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/codec_alu_f12.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/codec_q4_l16.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/ops_norm_rope_sample.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/ops_deltanet.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/ops_attention.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda/ops_dac.cu"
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

add_library(orbiq_cuda_codecs STATIC
    src/backend/cuda/cuda_codec_backend.cpp
)
target_link_libraries(orbiq_cuda_codecs PUBLIC orbiq_cuda_base orbiq_core)
target_compile_options(orbiq_cuda_codecs PRIVATE ${ORBIQ_CXX_FLAGS})

add_library(orbiq_cuda_ops STATIC
    src/backend/cuda/ops_dispatcher.cpp
)
target_link_libraries(orbiq_cuda_ops PUBLIC orbiq_cuda_base orbiq_core)
target_compile_options(orbiq_cuda_ops PRIVATE ${ORBIQ_CXX_FLAGS})

add_library(orbiq_audio_dac STATIC
    src/audio/dac_decoder.cpp
    src/audio/dac_encoder.cpp
)
target_link_libraries(orbiq_audio_dac PUBLIC orbiq_cuda_base orbiq_format orbiq_core)
target_compile_options(orbiq_audio_dac PRIVATE ${ORBIQ_CXX_FLAGS})

add_library(orbiq_runtime STATIC
    src/runtime/memory_planner.cpp
    src/runtime/expert_lru_cache.cpp
    src/runtime/pinned_dma.cpp
    src/runtime/kv_gdn_pool.cpp
    src/runtime/cuda_graph_cache.cpp
    src/runtime/scheduler.cpp
)
target_link_libraries(orbiq_runtime PUBLIC orbiq_cuda_base orbiq_format orbiq_core)
if(WIN32)
    target_link_libraries(orbiq_runtime PRIVATE psapi)
endif()
target_compile_options(orbiq_runtime PRIVATE ${ORBIQ_CXX_FLAGS})

add_library(orbiq_drama3 STATIC
    src/models/drama3/drama3_config.cpp
    src/models/drama3/drama3_loader.cpp
    src/models/drama3/drama3_prefill.cpp
    src/models/drama3/drama3_mtp.cpp
    src/models/drama3/drama3_runner.cpp
)
target_link_libraries(orbiq_drama3 PUBLIC
    orbiq_runtime
    orbiq_audio_dac
    orbiq_cuda_codecs
    orbiq_cuda_ops
    orbiq_cuda_base
    orbiq_tokenizer
    orbiq_format
    orbiq_core
)
if(WIN32)
    target_link_libraries(orbiq_drama3 PRIVATE psapi)
endif()
target_compile_options(orbiq_drama3 PRIVATE ${ORBIQ_CXX_FLAGS})

# Layer 5: Public C11 ABI Shared Library (`orbiq_engine.dll` / `liborbiq_engine.so`)
add_library(orbiq_engine SHARED
    src/api/engine_impl.cpp
    src/api/c_api.cpp
)
target_include_directories(orbiq_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(orbiq_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(orbiq_engine PRIVATE ORBIQ_BUILD_SHARED INTERFACE ORBIQ_USE_SHARED)
target_compile_options(orbiq_engine PRIVATE ${ORBIQ_CXX_FLAGS})
target_link_libraries(orbiq_engine PRIVATE
    orbiq_drama3
    orbiq_runtime
    orbiq_audio_dac
    orbiq_cuda_codecs
    orbiq_cuda_ops
    orbiq_cuda_base
    orbiq_tokenizer
    orbiq_format
    orbiq_core
)
if(WIN32)
    target_link_libraries(orbiq_engine PRIVATE psapi)
elseif(UNIX AND NOT APPLE)
    target_link_libraries(orbiq_engine PRIVATE ${CMAKE_DL_LIBS})
endif()

# Layer 6: Standalone CLI, OpenAI HTTP Server & Benchmark Harness
add_executable(orbiq-cli src/apps/orbiq_cli.cpp)
target_link_libraries(orbiq-cli PRIVATE orbiq_engine orbiq_core)
if(WIN32)
    target_link_libraries(orbiq-cli PRIVATE shell32)
endif()
target_compile_options(orbiq-cli PRIVATE ${ORBIQ_CXX_FLAGS})

add_executable(orbiq-server
    src/apps/orbiq_server.cpp
    src/apps/http_server.cpp
)
target_link_libraries(orbiq-server PRIVATE orbiq_engine orbiq_core)
if(WIN32)
    target_link_libraries(orbiq-server PRIVATE ws2_32 shell32)
elseif(UNIX AND NOT APPLE)
    target_link_libraries(orbiq-server PRIVATE pthread)
endif()
target_compile_options(orbiq-server PRIVATE ${ORBIQ_CXX_FLAGS})

add_executable(orbiq-bench src/apps/orbiq_bench.cpp)
target_link_libraries(orbiq-bench PRIVATE
    orbiq_engine
    orbiq_cuda_codecs
    orbiq_cuda_base
    orbiq_format
    orbiq_core
)
if(WIN32)
    target_link_libraries(orbiq-bench PRIVATE shell32)
elseif(UNIX AND NOT APPLE)
    target_link_libraries(orbiq-bench PRIVATE ${CMAKE_DL_LIBS})
endif()
target_compile_options(orbiq-bench PRIVATE ${ORBIQ_CXX_FLAGS})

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

    add_executable(test_cuda_codecs tests/test_cuda_codecs.cpp)
    target_link_libraries(test_cuda_codecs PRIVATE orbiq_cuda_codecs orbiq_cuda_base orbiq_format orbiq_core)
    target_compile_options(test_cuda_codecs PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_cuda_codecs COMMAND test_cuda_codecs)

    add_executable(test_cuda_ops tests/test_cuda_ops.cpp)
    target_link_libraries(test_cuda_ops PRIVATE orbiq_cuda_ops orbiq_cuda_base orbiq_core)
    target_compile_options(test_cuda_ops PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_cuda_ops COMMAND test_cuda_ops)

    add_executable(test_dac_gpu tests/test_dac_gpu.cpp)
    target_link_libraries(test_dac_gpu PRIVATE orbiq_audio_dac orbiq_cuda_base orbiq_format orbiq_core)
    target_compile_options(test_dac_gpu PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_dac_gpu COMMAND test_dac_gpu)

    add_executable(test_tierh_and_graph tests/test_tierh_and_graph.cpp)
    target_link_libraries(test_tierh_and_graph PRIVATE orbiq_runtime orbiq_cuda_ops orbiq_cuda_codecs orbiq_cuda_base orbiq_format orbiq_core)
    if(WIN32)
        target_link_libraries(test_tierh_and_graph PRIVATE psapi)
    endif()
    target_compile_options(test_tierh_and_graph PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_tierh_and_graph COMMAND test_tierh_and_graph)

    add_executable(test_drama3_runner tests/test_drama3_runner.cpp)
    target_link_libraries(test_drama3_runner PRIVATE
        orbiq_drama3
        orbiq_runtime
        orbiq_audio_dac
        orbiq_cuda_codecs
        orbiq_cuda_ops
        orbiq_cuda_base
        orbiq_tokenizer
        orbiq_format
        orbiq_core
    )
    if(WIN32)
        target_link_libraries(test_drama3_runner PRIVATE psapi)
    endif()
    target_compile_options(test_drama3_runner PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_drama3_runner COMMAND test_drama3_runner)

    add_executable(test_c_api_and_server
        tests/test_c_api_and_server.cpp
        src/apps/http_server.cpp
    )
    target_link_libraries(test_c_api_and_server PRIVATE
        orbiq_engine
        orbiq_cuda_base
        orbiq_core
    )
    if(WIN32)
        target_link_libraries(test_c_api_and_server PRIVATE ws2_32)
    elseif(UNIX AND NOT APPLE)
        target_link_libraries(test_c_api_and_server PRIVATE ${CMAKE_DL_LIBS} pthread)
    endif()
    target_compile_options(test_c_api_and_server PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_c_api_and_server COMMAND test_c_api_and_server)

    add_executable(test_e2e_drama3 tests/test_e2e_drama3.cpp)
    target_link_libraries(test_e2e_drama3 PRIVATE orbiq_engine orbiq_core)
    target_compile_options(test_e2e_drama3 PRIVATE ${ORBIQ_CXX_FLAGS})
    add_test(NAME test_e2e_drama3 COMMAND test_e2e_drama3)
endif()

cmake_minimum_required(VERSION 3.20)
project(rdna-infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "rdna-infer requires Linux (io_uring and amdgpu). See docs/AGENT_SETUP.md")
endif()
find_package(Vulkan REQUIRED)
include(CheckCXXSymbolExists)
set(CMAKE_REQUIRED_INCLUDES "${Vulkan_INCLUDE_DIRS}")
check_cxx_symbol_exists(VK_VALVE_shader_mixed_float_dot_product "vulkan/vulkan.h" HAVE_MIXED_DOT)
unset(CMAKE_REQUIRED_INCLUDES)
if(NOT HAVE_MIXED_DOT)
    message(FATAL_ERROR "Update Vulkan headers for VK_VALVE_shader_mixed_float_dot_product. "
                        "Check glslc and spirv-val too. See docs/AGENT_SETUP.md")
endif()
find_library(URING_LIB uring REQUIRED)
find_path(URING_INCLUDE_DIR liburing.h REQUIRED)

add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
find_package(Threads REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
option(RDNA_STATIC_IMAGE_LIBS "Statically link PNG, JPEG, and WebP for portable Linux releases" OFF)
add_library(rdna_core STATIC src/tokenizer.cpp src/chat.cpp src/image.cpp src/server.cpp)
if(RDNA_STATIC_IMAGE_LIBS)
    find_library(PNG_STATIC_LIB NAMES libpng16.a libpng.a REQUIRED)
    find_library(ZLIB_STATIC_LIB NAMES libz.a REQUIRED)
    find_library(JPEG_STATIC_LIB NAMES libjpeg.a REQUIRED)
    find_library(WEBP_STATIC_LIB NAMES libwebpdecoder.a libwebp.a)
    find_path(WEBP_INCLUDE_DIR webp/decode.h)
    find_library(SHARPYUV_STATIC_LIB NAMES libsharpyuv.a)
    target_include_directories(rdna_core PRIVATE ${PNG_INCLUDE_DIRS} ${JPEG_INCLUDE_DIRS})
    target_link_libraries(rdna_core PUBLIC ${PNG_STATIC_LIB} ${ZLIB_STATIC_LIB} ${JPEG_STATIC_LIB})
    if(WEBP_STATIC_LIB AND WEBP_INCLUDE_DIR)
        target_compile_definitions(rdna_core PRIVATE RDNA_HAVE_WEBP=1)
        target_include_directories(rdna_core PRIVATE ${WEBP_INCLUDE_DIR})
        target_link_libraries(rdna_core PUBLIC ${WEBP_STATIC_LIB})
        if(SHARPYUV_STATIC_LIB)
            target_link_libraries(rdna_core PUBLIC ${SHARPYUV_STATIC_LIB})
        endif()
    endif()
    target_link_libraries(rdna_core PUBLIC m Threads::Threads)
else()
    find_library(WEBP_LIB NAMES webpdecoder webp)
    find_path(WEBP_INCLUDE_DIR webp/decode.h)
    target_link_libraries(rdna_core PUBLIC Threads::Threads PNG::PNG JPEG::JPEG)
    if(WEBP_LIB AND WEBP_INCLUDE_DIR)
        target_compile_definitions(rdna_core PRIVATE RDNA_HAVE_WEBP=1)
        target_include_directories(rdna_core PRIVATE ${WEBP_INCLUDE_DIR})
        target_link_libraries(rdna_core PUBLIC ${WEBP_LIB})
    endif()
endif()
target_include_directories(rdna_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(test_phase4_cpu tests/test_phase4_cpu.cpp)
target_compile_definitions(test_phase4_cpu PRIVATE _GLIBCXX_ASSERTIONS)
target_link_libraries(test_phase4_cpu PRIVATE rdna_core ${URING_LIB})
target_include_directories(test_phase4_cpu PRIVATE ${URING_INCLUDE_DIR})
enable_testing()
add_test(NAME phase4_cpu COMMAND test_phase4_cpu)

add_executable(expert_reference probes/expert_reference.cpp)
add_executable(prefill_state_test probes/prefill_state_test.cpp)

set(SWIFT_ROOT "" CACHE PATH "Pinned reference checkout for the optional capture probe")
if(SWIFT_ROOT)
    add_executable(swift_capture probes/swift_capture.cpp)
    target_include_directories(swift_capture SYSTEM PRIVATE
        ${SWIFT_ROOT}/include ${SWIFT_ROOT}/ggml/include)
    foreach(lib llama ggml ggml-base ggml-cpu ggml-vulkan)
        target_link_libraries(swift_capture PRIVATE ${SWIFT_ROOT}/build/bin/lib${lib}.so)
    endforeach()
endif()

add_executable(vk_dma_probe probes/vk_dma_probe.cpp)
target_link_libraries(vk_dma_probe PRIVATE Vulkan::Vulkan)
target_compile_options(vk_dma_probe PRIVATE -Wno-missing-field-initializers)

find_program(GLSLC glslc REQUIRED)
find_program(SPIRV_VAL spirv-val REQUIRED)
set(SHADER ${CMAKE_CURRENT_BINARY_DIR}/iq3_xxs_matvec.spv)
add_custom_command(OUTPUT ${SHADER}
    COMMAND ${GLSLC} --target-env=vulkan1.2 -Werror ${CMAKE_CURRENT_SOURCE_DIR}/shaders/iq3_xxs_matvec.comp -o ${SHADER}
    COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${SHADER}
    DEPENDS shaders/iq3_xxs_matvec.comp VERBATIM)
add_custom_target(expert_shader DEPENDS ${SHADER})

set(LIVE_SHADER ${CMAKE_CURRENT_BINARY_DIR}/live_expert.spv)
add_custom_command(OUTPUT ${LIVE_SHADER}
    COMMAND ${GLSLC} --target-env=vulkan1.2 -Werror -DLIVE=1 ${CMAKE_CURRENT_SOURCE_DIR}/shaders/iq3_xxs_matvec.comp -o ${LIVE_SHADER}
    COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${LIVE_SHADER}
    DEPENDS shaders/iq3_xxs_matvec.comp shaders/live_expert.glsl shaders/q8k.glsl VERBATIM)
add_custom_target(live_shader DEPENDS ${LIVE_SHADER})

foreach(probe vk_expert_parity vk_async_overlap_probe vk_expert_bridge)
    add_executable(${probe} probes/${probe}.cpp)
    if(probe STREQUAL "vk_expert_bridge")
        target_compile_definitions(${probe} PRIVATE EXPERT_SPV="${LIVE_SHADER}")
        add_dependencies(${probe} live_shader)
    else()
        target_compile_definitions(${probe} PRIVATE EXPERT_SPV="${SHADER}")
        add_dependencies(${probe} expert_shader)
    endif()
    target_link_libraries(${probe} PRIVATE Vulkan::Vulkan)
endforeach()

add_executable(vk_slice probes/vk_slice.cpp)
# Retire the probe alias in existing build trees before linking the CLI.
if(IS_SYMLINK "${CMAKE_CURRENT_BINARY_DIR}/rdna-infer")
    file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/rdna-infer")
endif()
target_link_libraries(vk_slice PRIVATE Vulkan::Vulkan)
target_compile_definitions(vk_slice PRIVATE SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
foreach(kernel projection dense block norm router routed verify_routed qsa nextn nano nano_gdp nano_attention nano_routed
               prefill_projection prefill_dense prefill_block prefill_norm prefill_router
               prefill_routed prefill_qsa prefill_select prefill_group prefill_mmq prefill_mmq4 prefill_mmq64 prefill_moe prefill_moe_gu
               prefill_gdn_prepare prefill_gdn_apply)
    string(REGEX REPLACE "^prefill_" "" source "${kernel}")
    set(flags)
    if(kernel MATCHES "^prefill_")
        set(flags -DPREFILL=1)
    elseif(kernel STREQUAL "nano_routed")
        set(source routed)
        set(flags -DNANO=1)
    elseif(kernel STREQUAL "verify_routed")
        set(source routed)
        set(flags -DVERIFY=1)
    endif()
    if(source STREQUAL "mmq4")
        set(source mmq)
        list(APPEND flags -DCOMPACT=1)
    endif()
    set(tile_source)
    if(source MATCHES "^mmq(64)?$")
        set(tile_source shaders/mmq_tile.glsl)
    elseif(source MATCHES "^moe(_gu)?$")
        set(tile_source shaders/moe_tile.glsl shaders/iq1.glsl)
    elseif(source STREQUAL "routed")
        set(tile_source shaders/iq1.glsl shaders/moe_tile.glsl)
    elseif(source STREQUAL "dense")
        set(tile_source shaders/q5_accumulate.glsl shaders/q8_accumulate.glsl)
    endif()
    set(spv ${CMAKE_CURRENT_BINARY_DIR}/${kernel}.spv)
    add_custom_command(OUTPUT ${spv}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -Werror ${flags} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${source}.comp -o ${spv}
        COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${spv}
        DEPENDS shaders/${source}.comp shaders/slice.glsl shaders/q8k.glsl shaders/lru.glsl shaders/dot2.glsl ${tile_source} VERBATIM)
    target_sources(vk_slice PRIVATE ${spv})
    list(APPEND engine_shaders ${spv})
    if(kernel MATCHES "^(prefill_gdn_apply|prefill_block|router|qsa)$")
        set(variant ${CMAKE_CURRENT_BINARY_DIR}/engine_${kernel}.spv)
        add_custom_command(OUTPUT ${variant}
            COMMAND ${GLSLC} --target-env=vulkan1.2 -Werror ${flags} -DPERSISTENT=1
                    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${source}.comp -o ${variant}
            COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${variant}
            DEPENDS shaders/${source}.comp shaders/slice.glsl shaders/lru.glsl VERBATIM)
        list(APPEND engine_shaders ${variant})
    endif()
endforeach()

set(selection ${CMAKE_CURRENT_BINARY_DIR}/select.spv)
target_sources(vk_slice PRIVATE ${selection})
add_custom_command(OUTPUT ${selection}
    COMMAND ${GLSLC} --target-env=vulkan1.2 -Werror ${CMAKE_CURRENT_SOURCE_DIR}/shaders/select.comp -o ${selection}
    COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${selection}
    DEPENDS shaders/select.comp shaders/slice.glsl VERBATIM)

set(vision_shaders)
foreach(vkernel vit_ops vit_attn vit_gemm)
    set(vspv ${CMAKE_CURRENT_BINARY_DIR}/${vkernel}.spv)
    add_custom_command(OUTPUT ${vspv}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -Werror ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${vkernel}.comp -o ${vspv}
        COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${vspv}
        DEPENDS shaders/${vkernel}.comp shaders/dot2.glsl VERBATIM)
    list(APPEND vision_shaders ${vspv})
endforeach()
add_executable(vk_qsa_stress probes/vk_qsa_stress.cpp ${selection} ${CMAKE_CURRENT_BINARY_DIR}/qsa.spv)
target_link_libraries(vk_qsa_stress PRIVATE Vulkan::Vulkan)
target_compile_definitions(vk_qsa_stress PRIVATE SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")

add_library(rdna_engine STATIC src/vk_engine.cpp src/nano_engine.cpp ${engine_shaders} ${selection} ${vision_shaders})
add_dependencies(rdna_engine expert_shader live_shader)
target_include_directories(rdna_engine PRIVATE probes ${URING_INCLUDE_DIR})
target_link_libraries(rdna_engine PUBLIC rdna_core PRIVATE Vulkan::Vulkan ${URING_LIB})
add_executable(rdna-infer src/main.cpp)
target_link_libraries(rdna-infer PRIVATE rdna_core rdna_engine Vulkan::Vulkan ${URING_LIB})
install(TARGETS rdna-infer RUNTIME DESTINATION build)
install(FILES ${engine_shaders} ${selection} ${vision_shaders} DESTINATION build)
install(PROGRAMS scripts/safe_gpu_run.sh scripts/opencode_rdna.py DESTINATION scripts)
install(FILES tools/pack_slab.py tools/benchmark_receipt.py DESTINATION tools)
install(FILES LICENSE README.md STATUS.md DESTINATION .)
install(DIRECTORY docs benchmarks DESTINATION . FILES_MATCHING
        PATTERN "*.md" PATTERN "*.png" PATTERN "*.json")
add_executable(test_prefill EXCLUDE_FROM_ALL tests/test_prefill.cpp)
add_executable(test_nano EXCLUDE_FROM_ALL tests/test_nano.cpp)
target_link_libraries(test_nano PRIVATE rdna_engine)
add_executable(test_iq1_s EXCLUDE_FROM_ALL tests/test_iq1_s.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/routed.spv ${CMAKE_CURRENT_BINARY_DIR}/verify_routed.spv
    ${CMAKE_CURRENT_BINARY_DIR}/prefill_moe.spv ${CMAKE_CURRENT_BINARY_DIR}/nano_routed.spv)
target_include_directories(test_iq1_s PRIVATE probes)
target_compile_definitions(test_iq1_s PRIVATE SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_iq1_s PRIVATE Vulkan::Vulkan)
add_executable(test_mxfp4 EXCLUDE_FROM_ALL tests/test_mxfp4.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/verify_routed.spv ${CMAKE_CURRENT_BINARY_DIR}/nano_routed.spv)
target_include_directories(test_mxfp4 PRIVATE probes src ${URING_INCLUDE_DIR})
target_compile_definitions(test_mxfp4 PRIVATE SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_mxfp4 PRIVATE Vulkan::Vulkan ${URING_LIB} Threads::Threads)
target_link_libraries(test_prefill PRIVATE rdna_engine)

cmake_minimum_required(VERSION 3.20)
project(rdna-infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)

add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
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
add_custom_command(TARGET vk_slice POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:vk_slice>
            ${CMAKE_CURRENT_BINARY_DIR}/rdna-infer VERBATIM)
target_link_libraries(vk_slice PRIVATE Vulkan::Vulkan)
target_compile_definitions(vk_slice PRIVATE SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")
foreach(kernel projection dense block norm router routed qsa nextn
               prefill_projection prefill_dense prefill_block prefill_norm prefill_router
               prefill_routed prefill_qsa prefill_select prefill_group prefill_mmq prefill_mmq64 prefill_moe prefill_moe_gu
               prefill_gdn_prepare prefill_gdn_apply)
    string(REGEX REPLACE "^prefill_" "" source "${kernel}")
    set(flags)
    if(kernel MATCHES "^prefill_")
        set(flags -DPREFILL=1)
    endif()
    set(tile_source)
    if(source MATCHES "^mmq(64)?$")
        set(tile_source shaders/mmq_tile.glsl)
    elseif(source MATCHES "^moe(_gu)?$")
        set(tile_source shaders/moe_tile.glsl)
    endif()
    set(spv ${CMAKE_CURRENT_BINARY_DIR}/${kernel}.spv)
    add_custom_command(OUTPUT ${spv}
        COMMAND ${GLSLC} --target-env=vulkan1.2 -Werror ${flags} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${source}.comp -o ${spv}
        COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${spv}
        DEPENDS shaders/${source}.comp shaders/slice.glsl shaders/q8k.glsl shaders/lru.glsl shaders/dot2.glsl ${tile_source} VERBATIM)
    target_sources(vk_slice PRIVATE ${spv})
endforeach()

set(selection ${CMAKE_CURRENT_BINARY_DIR}/select.spv)
target_sources(vk_slice PRIVATE ${selection})
add_custom_command(OUTPUT ${selection}
    COMMAND ${GLSLC} --target-env=vulkan1.2 -Werror ${CMAKE_CURRENT_SOURCE_DIR}/shaders/select.comp -o ${selection}
    COMMAND ${SPIRV_VAL} --target-env vulkan1.2 ${selection}
    DEPENDS shaders/select.comp shaders/slice.glsl VERBATIM)
add_executable(vk_qsa_stress probes/vk_qsa_stress.cpp ${selection} ${CMAKE_CURRENT_BINARY_DIR}/qsa.spv)
target_link_libraries(vk_qsa_stress PRIVATE Vulkan::Vulkan)
target_compile_definitions(vk_qsa_stress PRIVATE SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}")

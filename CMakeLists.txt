cmake_minimum_required(VERSION 3.20)
project(rdna-infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)

add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
add_executable(expert_reference probes/expert_reference.cpp)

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

foreach(probe vk_expert_parity vk_async_overlap_probe vk_expert_bridge)
    add_executable(${probe} probes/${probe}.cpp)
    target_compile_definitions(${probe} PRIVATE EXPERT_SPV="${SHADER}")
    target_link_libraries(${probe} PRIVATE Vulkan::Vulkan)
    add_dependencies(${probe} expert_shader)
endforeach()

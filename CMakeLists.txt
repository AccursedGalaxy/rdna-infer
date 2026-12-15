cmake_minimum_required(VERSION 3.20)
project(rdna-infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)

add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
add_executable(expert_reference probes/expert_reference.cpp)

add_executable(vk_dma_probe probes/vk_dma_probe.cpp)
target_link_libraries(vk_dma_probe PRIVATE Vulkan::Vulkan)
target_compile_options(vk_dma_probe PRIVATE -Wno-missing-field-initializers)

cmake_minimum_required(VERSION 3.20)
project(vectorforge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)
if(MINGW)
  add_compile_options(-Wa,-muse-unaligned-vector-move)
endif()

find_package(Threads REQUIRED)

add_library(vectorforge INTERFACE)
target_include_directories(vectorforge INTERFACE include)
target_link_libraries(vectorforge INTERFACE Threads::Threads)

enable_testing()
foreach(name test_flat test_hnsw test_ivf test_simd test_quant test_io test_filter)
  add_executable(${name} tests/${name}.cpp)
  target_link_libraries(${name} PRIVATE vectorforge)
  add_test(NAME ${name} COMMAND ${name})
endforeach()

add_executable(benchmark benchmarks/benchmark.cpp)
target_link_libraries(benchmark PRIVATE vectorforge psapi)

foreach(name simd_benchmark quant_benchmark io_benchmark filter_benchmark)
  add_executable(${name} benchmarks/${name}.cpp)
  target_link_libraries(${name} PRIVATE vectorforge)
endforeach()
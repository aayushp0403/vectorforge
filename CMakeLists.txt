cmake_minimum_required(VERSION 3.20)
project(vectorforge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

add_library(vectorforge INTERFACE)
target_include_directories(vectorforge INTERFACE include)

enable_testing()
add_executable(test_flat tests/test_flat.cpp)
target_link_libraries(test_flat PRIVATE vectorforge)
add_test(NAME test_flat COMMAND test_flat)


add_executable(test_hnsw tests/test_hnsw.cpp)
target_link_libraries(test_hnsw PRIVATE vectorforge)
add_test(NAME test_hnsw COMMAND test_hnsw)


add_executable(test_ivf tests/test_ivf.cpp)
target_link_libraries(test_ivf PRIVATE vectorforge)
add_test(NAME test_ivf COMMAND test_ivf)


add_executable(benchmark benchmarks/benchmark.cpp)
target_link_libraries(benchmark PRIVATE vectorforge psapi)
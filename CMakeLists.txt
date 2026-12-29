cmake_minimum_required(VERSION 3.20)
project(vectorforge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

add_executable(sanity src/sanity.cpp)
target_include_directories(sanity PRIVATE include)

enable_testing()
add_test(NAME sanity COMMAND sanity)

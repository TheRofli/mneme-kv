cmake_minimum_required(VERSION 3.20)
project(mneme_kv VERSION 4.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

find_package(Threads REQUIRED)

option(MNEME_KV_BUILD_TESTS "Build mneme-kv unit & integration tests" ON)
option(MNEME_KV_BUILD_BENCH "Build mneme-kv bare-metal benchmark" ON)

add_library(mneme_kv_obj OBJECT
    src/avx2_kernels.cpp
    src/nvme_async_store.cpp
    src/kv_engine.cpp
    src/mneme_kv_c_api.cpp
)
target_include_directories(mneme_kv_obj PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(mneme_kv_obj PUBLIC Threads::Threads)

if(MSVC)
    target_compile_options(mneme_kv_obj PRIVATE /O2 /arch:AVX2 /W4 /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
    target_compile_definitions(mneme_kv_obj PRIVATE MNEME_KV_BUILDING_DLL)
else()
    target_compile_options(mneme_kv_obj PRIVATE -O3 -mavx2 -mfma -mf16c -Wall -Wextra -fPIC)
endif()

# Static library for C++ linking
add_library(mneme_kv_static STATIC $<TARGET_OBJECTS:mneme_kv_obj>)
target_include_directories(mneme_kv_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(mneme_kv_static PUBLIC MNEME_KV_STATIC)

# Shared library (DLL / .so) for C ABI, Python ctypes, llama.cpp / Rust plugins
add_library(mneme_kv SHARED $<TARGET_OBJECTS:mneme_kv_obj>)
target_include_directories(mneme_kv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WIN32)
    set_target_properties(mneme_kv PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS OFF)
endif()

if(MNEME_KV_BUILD_TESTS)
    enable_testing()
    add_executable(test_mneme_kv tests/test_mneme_kv.cpp)
    target_link_libraries(test_mneme_kv PRIVATE mneme_kv_static)
    if(MSVC)
        target_compile_options(test_mneme_kv PRIVATE /O2 /arch:AVX2 /W4 /EHsc /DNOMINMAX)
    else()
        target_compile_options(test_mneme_kv PRIVATE -O3 -mavx2 -mfma -mf16c)
    endif()
    add_test(NAME mneme_kv_all COMMAND test_mneme_kv)
endif()

if(MNEME_KV_BUILD_BENCH)
    add_executable(bench_mneme_kv bench/bench_mneme_kv.cpp)
    target_link_libraries(bench_mneme_kv PRIVATE mneme_kv_static)
    if(MSVC)
        target_compile_options(bench_mneme_kv PRIVATE /O2 /arch:AVX2 /W4 /EHsc /DNOMINMAX)
    else()
        target_compile_options(bench_mneme_kv PRIVATE -O3 -mavx2 -mfma -mf16c)
    endif()
    add_executable(bench_prefill bench/bench_prefill.cpp)
    target_link_libraries(bench_prefill PRIVATE mneme_kv_static)
    if(MSVC)
        target_compile_options(bench_prefill PRIVATE /O2 /arch:AVX2 /W4 /EHsc /DNOMINMAX)
    else()
        target_compile_options(bench_prefill PRIVATE -O3 -mavx2 -mfma -mf16c)
    endif()
endif()

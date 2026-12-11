cmake_minimum_required(VERSION 3.20)
project(mnemo_kv VERSION 5.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

find_package(Threads REQUIRED)

option(MNEMO_KV_BUILD_TESTS "Build mnemo-kv unit & integration tests" ON)
option(MNEMO_KV_BUILD_BENCH "Build mnemo-kv bare-metal benchmark" ON)

add_library(mnemo_kv_obj OBJECT
    src/avx2_kernels.cpp
    src/nvme_async_store.cpp
    src/kv_engine.cpp
    src/mnemo_kv_c_api.cpp
)
target_include_directories(mnemo_kv_obj PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(mnemo_kv_obj PUBLIC Threads::Threads)

if(MSVC)
    target_compile_options(mnemo_kv_obj PRIVATE /O2 /arch:AVX2 /W4 /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
    target_compile_definitions(mnemo_kv_obj PRIVATE MNEMO_KV_BUILDING_DLL)
else()
    target_compile_options(mnemo_kv_obj PRIVATE -O3 -mavx2 -mfma -mf16c -Wall -Wextra -fPIC)
endif()

# Static library for C++ linking
add_library(mnemo_kv_static STATIC $<TARGET_OBJECTS:mnemo_kv_obj>)
target_include_directories(mnemo_kv_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(mnemo_kv_static PUBLIC MNEMO_KV_STATIC)

# Shared library (DLL / .so) for C ABI, Python ctypes, llama.cpp / Rust plugins
add_library(mnemo_kv SHARED $<TARGET_OBJECTS:mnemo_kv_obj>)
target_include_directories(mnemo_kv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(WIN32)
    set_target_properties(mnemo_kv PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS OFF)
endif()

if(MNEMO_KV_BUILD_TESTS)
    enable_testing()
    add_executable(test_mnemo_kv tests/test_mnemo_kv.cpp)
    target_link_libraries(test_mnemo_kv PRIVATE mnemo_kv_static)
    if(MSVC)
        target_compile_options(test_mnemo_kv PRIVATE /O2 /arch:AVX2 /W4 /EHsc /DNOMINMAX)
    else()
        target_compile_options(test_mnemo_kv PRIVATE -O3 -mavx2 -mfma -mf16c)
    endif()
    add_test(NAME mnemo_kv_all COMMAND test_mnemo_kv)
endif()

if(MNEMO_KV_BUILD_BENCH)
    add_executable(bench_mnemo_kv bench/bench_mnemo_kv.cpp)
    target_link_libraries(bench_mnemo_kv PRIVATE mnemo_kv_static)
    if(MSVC)
        target_compile_options(bench_mnemo_kv PRIVATE /O2 /arch:AVX2 /W4 /EHsc /DNOMINMAX)
    else()
        target_compile_options(bench_mnemo_kv PRIVATE -O3 -mavx2 -mfma -mf16c)
    endif()
    add_executable(bench_prefill bench/bench_prefill.cpp)
    target_link_libraries(bench_prefill PRIVATE mnemo_kv_static)
    if(MSVC)
        target_compile_options(bench_prefill PRIVATE /O2 /arch:AVX2 /W4 /EHsc /DNOMINMAX)
    else()
        target_compile_options(bench_prefill PRIVATE -O3 -mavx2 -mfma -mf16c)
    endif()
endif()

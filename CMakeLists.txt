cmake_minimum_required(VERSION 3.21)

set(KVFOLD_HIP_ARCH "" CACHE STRING "Override HIP architecture list (default: gfx906)")
if (NOT KVFOLD_HIP_ARCH STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "${KVFOLD_HIP_ARCH}")
elseif (NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906)
endif()

project(kvfold VERSION 4.4.0 LANGUAGES C CXX HIP)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(KVFOLD_BUILD_TESTS "Build kvfold unit and GPU parity tests" ON)
option(KVFOLD_BUILD_BENCHMARKS "Build kvfold GPU benchmarks" OFF)
option(KVFOLD_BUILD_EXAMPLES "Build kvfold minimal examples" OFF)

find_package(hip REQUIRED)

add_library(kvfold STATIC
    src/fold_kv_cache.hip
    src/kvfold_c.cpp
)
add_library(kvfold::kvfold ALIAS kvfold)

target_include_directories(kvfold
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_options(kvfold
    PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-function -Wno-pass-failed>
)

# Preserve deterministic FP32 rounding (no FMA contraction) across gfx906 kernels.
set_source_files_properties(src/fold_kv_cache.hip PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_link_libraries(kvfold PUBLIC hip::host)

# ---- Install & CMake package export ----
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS kvfold
    EXPORT kvfoldTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/kvfold DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT kvfoldTargets
    FILE kvfoldTargets.cmake
    NAMESPACE kvfold::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kvfold
)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/kvfoldConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/kvfoldConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kvfold
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/kvfoldConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/kvfoldConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/kvfoldConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kvfold
)

if (KVFOLD_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    enable_testing()
    add_subdirectory(tests)
endif()

if (KVFOLD_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/CMakeLists.txt")
    add_subdirectory(benchmarks)
endif()

if (KVFOLD_BUILD_EXAMPLES AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt")
    add_subdirectory(examples)
endif()

cmake_minimum_required(VERSION 3.16)
project(hhts VERSION 1.0.0 LANGUAGES CXX)

option(HHTS_BUILD_CLI "Build the HHTS command-line application" ON)
option(HHTS_BUILD_EXAMPLES "Build HHTS example programs" ON)
option(HHTS_BUILD_TESTS "Build HHTS unit and regression tests" ON)
option(HHTS_BUILD_BENCHMARKS "Build HHTS performance benchmarks" OFF)

find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)

# Core HHTS library (headless: depends only on opencv_core, opencv_imgproc, and Threads)
add_library(hhts
    src/hhts.cpp
    src/labelutil.cpp
)
add_library(hhts::hhts ALIAS hhts)

target_compile_features(hhts PUBLIC cxx_std_17)
target_include_directories(hhts
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(hhts
    PUBLIC
        opencv_core
        opencv_imgproc
    PRIVATE
        Threads::Threads
)

if(MSVC)
    target_compile_options(hhts PRIVATE /W4 /wd4100 /permissive-)
else()
    target_compile_options(hhts PRIVATE -Wall -Wextra)
endif()

# Command-line interface
if(HHTS_BUILD_CLI)
    find_package(OpenCV REQUIRED COMPONENTS imgcodecs highgui)
    add_executable(hhts_cli cli/main.cpp)
    target_link_libraries(hhts_cli PRIVATE hhts opencv_imgcodecs opencv_highgui)
    target_compile_definitions(hhts_cli PRIVATE
        HHTS_DEFAULT_SAMPLE="${CMAKE_CURRENT_SOURCE_DIR}/samples/247012.jpg"
    )
endif()

# Example programs
if(HHTS_BUILD_EXAMPLES)
    find_package(OpenCV REQUIRED COMPONENTS imgcodecs highgui)

    add_executable(example_basic_usage examples/basic_usage.cpp)
    target_link_libraries(example_basic_usage PRIVATE hhts opencv_imgcodecs opencv_highgui)
    target_compile_definitions(example_basic_usage PRIVATE
        HHTS_DEFAULT_SAMPLE="${CMAKE_CURRENT_SOURCE_DIR}/samples/247012.jpg"
    )

    add_executable(example_prelabels_refinement examples/prelabels_refinement.cpp)
    target_link_libraries(example_prelabels_refinement PRIVATE hhts opencv_imgcodecs opencv_highgui)
    target_compile_definitions(example_prelabels_refinement PRIVATE
        HHTS_DEFAULT_SAMPLE="${CMAKE_CURRENT_SOURCE_DIR}/samples/247012.jpg"
    )
endif()

# Baseline library (used by tests and benchmarks)
if(HHTS_BUILD_TESTS OR HHTS_BUILD_BENCHMARKS)
    add_library(hhts_baseline STATIC
        tests/baseline/hhts_baseline.cpp
    )
    target_compile_features(hhts_baseline PUBLIC cxx_std_17)
    target_include_directories(hhts_baseline PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/baseline
    )
    target_link_libraries(hhts_baseline PUBLIC opencv_core opencv_imgproc)
endif()

# Unit and exactness regression tests
if(HHTS_BUILD_TESTS)
    enable_testing()
    find_package(OpenCV REQUIRED COMPONENTS imgcodecs)
    add_executable(test_hhts tests/test_hhts.cpp)
    target_link_libraries(test_hhts PRIVATE hhts hhts_baseline opencv_imgcodecs)
    target_compile_definitions(test_hhts PRIVATE
        HHTS_SAMPLE_IMAGE="${CMAKE_CURRENT_SOURCE_DIR}/samples/247012.jpg"
    )
    add_test(NAME hhts_tests COMMAND test_hhts)
endif()

# Performance benchmarks
if(HHTS_BUILD_BENCHMARKS)
    find_package(OpenCV REQUIRED COMPONENTS imgcodecs)
    add_executable(bench_hhts benchmarks/bench_hhts.cpp)
    target_link_libraries(bench_hhts PRIVATE hhts hhts_baseline opencv_imgcodecs)
    target_compile_definitions(bench_hhts PRIVATE
        HHTS_SAMPLE_IMAGE="${CMAKE_CURRENT_SOURCE_DIR}/samples/247012.jpg"
    )
endif()

# Installation rules
include(GNUInstallDirs)
install(TARGETS hhts
    EXPORT hhtsTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT hhtsTargets
    FILE hhtsTargets.cmake
    NAMESPACE hhts::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/hhts
)

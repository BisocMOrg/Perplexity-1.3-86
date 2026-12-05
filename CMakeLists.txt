cmake_minimum_required(VERSION 3.22)
project(pplx_decider_sm86 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED libpcre2-8)
pkg_check_modules(UTF8PROC REQUIRED libutf8proc)
pkg_check_modules(WEBP REQUIRED libwebp)

add_executable(pplx-decider-server src/main.cu)

target_include_directories(pplx-decider-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCRE2_INCLUDE_DIRS}
    ${UTF8PROC_INCLUDE_DIRS}
    ${WEBP_INCLUDE_DIRS}
)

target_compile_options(pplx-decider-server PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-pthread>
)

target_link_libraries(pplx-decider-server PRIVATE
    CUDA::cublas
    CUDA::cudart
    Threads::Threads
    JPEG::JPEG
    PNG::PNG
    ${PCRE2_LIBRARIES}
    ${UTF8PROC_LIBRARIES}
    ${WEBP_LIBRARIES}
)

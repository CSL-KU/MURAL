cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(slice_and_batch_trt_plugin LANGUAGES CXX CUDA)
set(TRT_ROOT "/root/TensorRT")
set(TRT_INCLUDES "${TRT_ROOT}/include;${TRT_ROOT}/samples/common;${TRT_ROOT}/samples")

# Set TRT_LIBS based on architecture
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(TRT_LIBS "/root/TensorRT/lib")
    message(STATUS "Detected ARM64 architecture, using: ${TRT_LIBS}")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(TRT_LIBS "/usr/lib/x86_64-linux-gnu/")
    message(STATUS "Detected x86_64 architecture, using: ${TRT_LIBS}")
else()
    message(FATAL_ERROR "Unsupported architecture: ${CMAKE_SYSTEM_PROCESSOR}")
endif()

# CUDA 13 dropped sm_61 and requires at least C++17. Default to Jetson
# AGX Orin (sm_87); callers can override with -DCUDA_ARCH=87.
if(NOT DEFINED CUDA_ARCH)
  set(CUDA_ARCH "8.7")
endif()
string(REPLACE "." "" CUDA_ARCH_NODOT "${CUDA_ARCH}")
set(CMAKE_CUDA_ARCHITECTURES "${CUDA_ARCH_NODOT}")
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(slice_and_batch_lib SHARED
  src/sliceAndBatchKernel.cu  src/sliceAndBatchKernel.h  src/sliceAndBatchPlugin.cpp src/sliceAndBatchPlugin.h
  ${TRT_ROOT}/samples/common/logger.cpp 
)

# As this is a public compile feature anything that links to slice_and_batch_lib
# will also build with C++17.
target_compile_features(slice_and_batch_lib PUBLIC cxx_std_17)

# We need to explicitly state that we need all CUDA files in the slice_and_batch
# library to be built with -dc as the member functions could be called by
# other libraries and executables
set_target_properties( slice_and_batch_lib
                       PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(slice_and_batch_lib PUBLIC  ${TRT_INCLUDES} /usr/local/cuda/include)
target_link_libraries(slice_and_batch_lib PUBLIC 
  "${TRT_LIBS}/libnvinfer.so"
  "${TRT_LIBS}/libnvinfer_plugin.so"
  "${TRT_LIBS}/libnvonnxparser.so"
)

#include dirs:
# /home/a249s197/work/libraries/TensorRT/samples/common
# /home/a249s197/work/libraries/TensorRT-10.0.1.6/include

add_executable(slice_and_batch_test src/main.cpp)
set_target_properties(slice_and_batch_test PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_include_directories(slice_and_batch_test PUBLIC  ${TRT_INCLUDES})
target_link_libraries(slice_and_batch_test PRIVATE slice_and_batch_lib)

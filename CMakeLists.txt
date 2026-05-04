cmake_minimum_required(VERSION 3.16)
project(hailo_image_processor CXX)
set(CMAKE_CXX_STANDARD 17)

find_package(HailoRT REQUIRED)
find_package(OpenCV   REQUIRED)
find_package(Threads  REQUIRED)

# Crow: try system package, fall back to /opt/crow/include
find_package(Crow QUIET)
if(NOT Crow_FOUND)
    include_directories(/opt/crow/include)
endif()

# Asio (required by Crow)
find_path(ASIO_INCLUDE_DIR asio.hpp
    PATHS /usr/include /usr/local/include)
if(NOT ASIO_INCLUDE_DIR)
    message(FATAL_ERROR "asio.hpp not found — run: sudo apt install libasio-dev")
endif()

# onnxruntime for DDColor CPU inference
include_directories(/usr/local/include)
find_library(ORT_LIB onnxruntime PATHS /usr/local/lib)
if(NOT ORT_LIB)
    message(WARNING "onnxruntime not found — DDColorCPU will not be available")
    set(ORT_LIB "")
endif()

add_executable(hailo_processor
    src/main.cpp
    src/upscaler.cpp
    src/dncnn_processor.cpp
    src/zero_dce_processor.cpp
    src/ddcolor_cpu_processor.cpp
)

target_include_directories(hailo_processor PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${ASIO_INCLUDE_DIR}
    src
)

target_link_libraries(hailo_processor
    HailoRT::libhailort
    ${OpenCV_LIBS}
    Threads::Threads
    ${ORT_LIB}
)

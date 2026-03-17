cmake_minimum_required(VERSION 3.5)
project(SemanticSegmentationLidarFusion LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# 设置libtorch路径
set(Torch_DIR "/home/feifan/software/libtorch/share/cmake/Torch")

# 依赖
find_package(Torch REQUIRED)
find_package(OpenCV 3.4.12 REQUIRED)
find_package(Sophus REQUIRED)
find_package(Pangolin REQUIRED)
find_package(PCL REQUIRED)

# 编译目标
add_executable(fusion
    main.cpp
    processFrame.cpp
    parameters.cpp
    clustering.cpp
)

# 包含头文件
target_include_directories(fusion PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${Sophus_INCLUDE_DIRS}
    ${Pangolin_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
    /usr/include/eigen3
)

# 链接库
target_link_libraries(fusion PRIVATE
    "${TORCH_LIBRARIES}"
    ${OpenCV_LIBS}
    ${Pangolin_LIBRARIES}
    ${PCL_LIBRARIES}
    fmt
)

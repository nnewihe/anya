# The OpenCV calls camera registration makes, as one small JNI library: the
# Android twin of ios/.../Sources/Anya2OpenCV/Anya2OpenCV.mm. OpenCV comes from
# the org.opencv:opencv 4.12.0 AAR's prefab package (the release iOS builds).
cmake_minimum_required(VERSION 3.22.1)
project(anya2opencv CXX)

find_package(OpenCV REQUIRED CONFIG)

add_library(anya2opencv SHARED anya2_opencv.cpp)
target_compile_features(anya2opencv PRIVATE cxx_std_17)
target_link_libraries(anya2opencv OpenCV::opencv_java4 log)

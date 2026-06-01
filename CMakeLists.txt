cmake_minimum_required(VERSION 3.8)
project(demo)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)

find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)

find_package(Boost REQUIRED COMPONENTS system)
find_package(Threads REQUIRED)

# add_executable(camera_pub_landmark_sub
#   src/camera_pub_landmark_sub.cpp
# )

add_executable(hand_driver
  src/hand_driver_v2.cpp
)

add_executable(position_to_angles
  src/position_to_angles_v4.cpp
)

# ament_target_dependencies(camera_pub_landmark_sub
#   rclcpp
#   sensor_msgs
#   std_msgs
#   cv_bridge
# )

ament_target_dependencies(hand_driver
  rclcpp
  std_msgs
  sensor_msgs
)

ament_target_dependencies(position_to_angles
  rclcpp
  std_msgs
  sensor_msgs
)

# target_link_libraries(camera_pub_landmark_sub
#   ${OpenCV_LIBRARIES}
# )

target_link_libraries(hand_driver
  Boost::system
  Threads::Threads
)

add_executable(position_to_angles_like_ik
  src/position_to_angles_like_ik.cpp
)

ament_target_dependencies(position_to_angles_like_ik
  rclcpp
  std_msgs
)

install(TARGETS
  position_to_angles_like_ik
  DESTINATION lib/${PROJECT_NAME}
)

# target_include_directories(camera_pub_landmark_sub PUBLIC
#   $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
#   $<INSTALL_INTERFACE:include>
# )

target_include_directories(hand_driver PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_include_directories(position_to_angles PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

install(TARGETS
  # camera_pub_landmark_sub
  hand_driver
  position_to_angles
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  src/mediapipe_node_v2.py
  src/test.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  include/
  DESTINATION include
)

install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
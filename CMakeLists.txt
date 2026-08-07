cmake_minimum_required(VERSION 3.8)
project(demo)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)

find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(urdf REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(NLoptCxx REQUIRED IMPORTED_TARGET nlopt_cxx)

find_package(Boost REQUIRED COMPONENTS system)
find_package(Threads REQUIRED)

add_executable(hand_driver
  src/hand_driver.cpp
)

add_executable(position_to_angles
  src/position_to_angles.cpp
)

ament_target_dependencies(hand_driver
  rclcpp
  std_msgs
  std_srvs
  sensor_msgs
  urdf
  ament_index_cpp
)

ament_target_dependencies(position_to_angles
  rclcpp
  std_msgs
  urdf
  ament_index_cpp
)

target_link_libraries(hand_driver
  Boost::system
  Threads::Threads
)
target_link_libraries(position_to_angles
  PkgConfig::NLoptCxx
)
target_include_directories(hand_driver PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_include_directories(position_to_angles PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

install(TARGETS
  hand_driver
  position_to_angles
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  src/mediapipe_node.py
  src/dg5f_gazebo.py
  DESTINATION lib/${PROJECT_NAME}
)

install(FILES
  src/hand_tracking_filters.py
  src/hand_tracking_visualizer.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  include/
  DESTINATION include
)

install(FILES
  launch/demo.launch.py
  DESTINATION share/${PROJECT_NAME}/launch
)

install(DIRECTORY
  urdf/
  DESTINATION share/${PROJECT_NAME}/urdf
)

install(DIRECTORY
  config/
  DESTINATION share/${PROJECT_NAME}/config
)

set(DG5F_RUNTIME_ASSET_ARCHIVE
  "${CMAKE_CURRENT_SOURCE_DIR}/assets/runtime_assets.tar.gz"
)
set(DG5F_RUNTIME_ASSET_BUILD_DIR
  "${CMAKE_CURRENT_BINARY_DIR}/dg5f_runtime_assets"
)
file(REMOVE_RECURSE "${DG5F_RUNTIME_ASSET_BUILD_DIR}")
file(MAKE_DIRECTORY "${DG5F_RUNTIME_ASSET_BUILD_DIR}")
execute_process(
  COMMAND
    "${CMAKE_COMMAND}" -E tar xzf
    "${DG5F_RUNTIME_ASSET_ARCHIVE}"
  WORKING_DIRECTORY "${DG5F_RUNTIME_ASSET_BUILD_DIR}"
  RESULT_VARIABLE DG5F_RUNTIME_ASSET_EXTRACT_RESULT
)
if(NOT DG5F_RUNTIME_ASSET_EXTRACT_RESULT EQUAL 0)
  message(FATAL_ERROR "Failed to extract runtime assets")
endif()

install(DIRECTORY
  "${DG5F_RUNTIME_ASSET_BUILD_DIR}/meshes/"
  DESTINATION share/${PROJECT_NAME}/meshes
)

install(DIRECTORY
  "${DG5F_RUNTIME_ASSET_BUILD_DIR}/models/"
  DESTINATION share/${PROJECT_NAME}/models
)

install(DIRECTORY
  third_party/
  DESTINATION share/${PROJECT_NAME}/third_party
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  add_test(
    NAME test_hand_tracking_filters
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/test_hand_tracking_filters.py
  )
  add_test(
    NAME test_gazebo_bridge
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/test_gazebo_bridge.py
  )
  set_tests_properties(
    test_hand_tracking_filters
    test_gazebo_bridge
    PROPERTIES ENVIRONMENT
      "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/src:$ENV{PYTHONPATH}"
  )

  ament_add_gtest(test_hand_retargeting
    test/test_hand_retargeting.cpp
  )
  target_include_directories(test_hand_retargeting PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  ament_target_dependencies(test_hand_retargeting
    urdf
    ament_index_cpp
  )
  target_link_libraries(test_hand_retargeting
    PkgConfig::NLoptCxx
  )
  target_compile_definitions(test_hand_retargeting PRIVATE
    DEMO_TEST_URDF_PATH="${CMAKE_CURRENT_SOURCE_DIR}/urdf/dg5f_right.urdf"
    DEMO_TEST_LEFT_URDF_PATH="${CMAKE_CURRENT_SOURCE_DIR}/urdf/dg5f_left.urdf"
  )
endif()

ament_package()

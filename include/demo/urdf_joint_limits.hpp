#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <urdf/model.h>

namespace demo
{

struct JointLimits
{
  std::vector<std::string> names;
  std::vector<double> lower;
  std::vector<double> upper;
  std::vector<double> velocity;
};

inline std::string default_dg5f_urdf_path()
{
  return ament_index_cpp::get_package_share_directory("demo") +
         "/urdf/dg5f_right.urdf";
}

inline JointLimits load_dg5f_joint_limits(
  const std::string & urdf_path,
  const std::string & hand_type)
{
  if (hand_type != "left" && hand_type != "right") {
    throw std::invalid_argument("hand_type must be 'left' or 'right'");
  }

  urdf::Model model;
  if (!model.initFile(urdf_path)) {
    throw std::runtime_error("failed to read URDF: " + urdf_path);
  }

  JointLimits result;
  const std::string prefix = hand_type == "left" ? "lj_dg_" : "rj_dg_";

  for (int finger = 1; finger <= 5; ++finger) {
    for (int joint_index = 1; joint_index <= 4; ++joint_index) {
      const std::string name =
        prefix + std::to_string(finger) + "_" + std::to_string(joint_index);
      const auto joint = model.getJoint(name);

      if (!joint || !joint->limits) {
        throw std::runtime_error("URDF joint or limit missing: " + name);
      }

      result.names.push_back(name);
      result.lower.push_back(joint->limits->lower);
      result.upper.push_back(joint->limits->upper);
      result.velocity.push_back(joint->limits->velocity);
    }
  }

  return result;
}

inline double clamp_to_joint(
  const JointLimits & limits,
  const std::size_t index,
  const double value)
{
  return std::clamp(value, limits.lower.at(index), limits.upper.at(index));
}

}  // namespace demo

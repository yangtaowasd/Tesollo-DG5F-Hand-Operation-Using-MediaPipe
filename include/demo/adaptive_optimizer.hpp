#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlopt.hpp>
#include <urdf/model.h>

#include "demo/hand_retargeting.hpp"
#include "demo/urdf_joint_limits.hpp"

namespace demo
{

struct AdaptiveOptimizerConfig
{
  double huber_delta_cm{2.0};
  double huber_direction_delta{0.5};
  double norm_delta{0.06};
  double position_weight{1.0};
  double direction_weight{10.0};
  double full_hand_weight{1.0};
  double pinch_distance_near_cm{2.0};
  double pinch_distance_far_cm{4.0};
  double maximum_tip_mix{0.7};
  int maximum_evaluations{50};
  double absolute_tolerance{1e-4};
};

struct Mat3
{
  std::array<std::array<double, 3>, 3> v{{
    {{1.0, 0.0, 0.0}},
    {{0.0, 1.0, 0.0}},
    {{0.0, 0.0, 1.0}}
  }};
};

inline Vec3 operator*(const Mat3 & matrix, const Vec3 & vector)
{
  return {
    matrix.v[0][0] * vector.x + matrix.v[0][1] * vector.y + matrix.v[0][2] * vector.z,
    matrix.v[1][0] * vector.x + matrix.v[1][1] * vector.y + matrix.v[1][2] * vector.z,
    matrix.v[2][0] * vector.x + matrix.v[2][1] * vector.y + matrix.v[2][2] * vector.z
  };
}

inline Mat3 operator*(const Mat3 & left, const Mat3 & right)
{
  Mat3 result;
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t column = 0; column < 3; ++column) {
      result.v[row][column] = 0.0;
      for (std::size_t index = 0; index < 3; ++index) {
        result.v[row][column] += left.v[row][index] * right.v[index][column];
      }
    }
  }
  return result;
}

inline Mat3 rotation_matrix(const Vec3 & axis_raw, const double angle)
{
  const Vec3 axis = normalized(axis_raw);
  const double cosine = std::cos(angle);
  const double sine = std::sin(angle);
  const double one_minus_cosine = 1.0 - cosine;
  Mat3 result;
  result.v = {{
    {{
      cosine + axis.x * axis.x * one_minus_cosine,
      axis.x * axis.y * one_minus_cosine - axis.z * sine,
      axis.x * axis.z * one_minus_cosine + axis.y * sine
    }},
    {{
      axis.y * axis.x * one_minus_cosine + axis.z * sine,
      cosine + axis.y * axis.y * one_minus_cosine,
      axis.y * axis.z * one_minus_cosine - axis.x * sine
    }},
    {{
      axis.z * axis.x * one_minus_cosine - axis.y * sine,
      axis.z * axis.y * one_minus_cosine + axis.x * sine,
      cosine + axis.z * axis.z * one_minus_cosine
    }}
  }};
  return result;
}

inline Mat3 rotation_matrix(const urdf::Rotation & rotation)
{
  double x;
  double y;
  double z;
  double w;
  rotation.getQuaternion(x, y, z, w);
  Mat3 result;
  result.v = {{
    {{1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)}},
    {{2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)}},
    {{2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)}}
  }};
  return result;
}

inline Vec3 to_vec3(const urdf::Vector3 & vector)
{
  return {vector.x, vector.y, vector.z};
}

class AdaptiveOptimizerAnalytical
{
public:
  struct Target
  {
    std::array<Vec3, 5> pip_cm;
    std::array<Vec3, 5> dip_cm;
    std::array<Vec3, 5> tip_cm;
    std::array<Vec3, 5> tip_direction;
    std::array<double, 5> tip_mix;
  };

  AdaptiveOptimizerAnalytical(
    JointLimits limits,
    const std::string & urdf_path,
    const std::string & hand_type,
    AdaptiveOptimizerConfig config = {})
  : limits_(std::move(limits)), config_(config)
  {
    validate_config();
    for (std::size_t i = 0; i < neutral_position_.size(); ++i) {
      neutral_position_[i] = clamp_to_joint(limits_, i, 0.0);
    }
    load_kinematics(urdf_path, hand_type);
  }

  Target make_target(
    const std::array<Vec3, kLandmarkCount> & normalized_landmarks) const
  {
    constexpr std::array<std::size_t, 5> pip_ids{{2, 6, 10, 14, 18}};
    constexpr std::array<std::size_t, 5> dip_ids{{3, 7, 11, 15, 19}};
    constexpr std::array<std::size_t, 5> tip_ids{{4, 8, 12, 16, 20}};

    const double human_palm_length = norm(normalized_landmarks[9] - normalized_landmarks[0]);
    if (!std::isfinite(human_palm_length) || human_palm_length < 1e-6) {
      throw std::runtime_error("invalid normalized palm length");
    }
    const double scale_m = robot_palm_length_m_ / human_palm_length;

    Target target{};
    for (std::size_t finger = 0; finger < 5; ++finger) {
      target.pip_cm[finger] =
        human_to_robot(normalized_landmarks[pip_ids[finger]] - normalized_landmarks[0]) *
        (100.0 * scale_m);
      target.dip_cm[finger] =
        human_to_robot(normalized_landmarks[dip_ids[finger]] - normalized_landmarks[0]) *
        (100.0 * scale_m);
      target.tip_cm[finger] =
        human_to_robot(normalized_landmarks[tip_ids[finger]] - normalized_landmarks[0]) *
        (100.0 * scale_m);
      target.tip_direction[finger] = normalized(
        human_to_robot(
          normalized_landmarks[tip_ids[finger]] -
          normalized_landmarks[dip_ids[finger]]));
    }

    double thumb_mix = 0.0;
    for (std::size_t finger = 1; finger < 5; ++finger) {
      const double distance_cm = norm(target.tip_cm[0] - target.tip_cm[finger]);
      const double mix = std::clamp(
        (config_.pinch_distance_far_cm - distance_cm) /
        (config_.pinch_distance_far_cm - config_.pinch_distance_near_cm),
        0.0,
        config_.maximum_tip_mix);
      target.tip_mix[finger] = mix;
      thumb_mix = std::max(thumb_mix, mix);
    }
    target.tip_mix[0] = thumb_mix;
    return target;
  }

  std::array<double, kJointCount> optimize(const Target & target)
  {
    const std::array<double, kJointCount> regularization_reference =
      has_previous_ ? previous_ : neutral_position_;
    EvaluationContext context{this, &target, &regularization_reference};

    std::vector<double> q(
      regularization_reference.begin(),
      regularization_reference.end());

    nlopt::opt optimizer(nlopt::LD_SLSQP, kJointCount);
    optimizer.set_lower_bounds(limits_.lower);
    optimizer.set_upper_bounds(limits_.upper);
    optimizer.set_min_objective(&AdaptiveOptimizerAnalytical::objective_callback, &context);
    optimizer.set_maxeval(config_.maximum_evaluations);
    optimizer.set_ftol_abs(config_.absolute_tolerance);

    double minimum = std::numeric_limits<double>::infinity();
    try {
      optimizer.optimize(q, minimum);
    } catch (const nlopt::roundoff_limited &) {
      // SLSQP may report round-off after already producing a valid improvement.
    } catch (const std::exception &) {
      return regularization_reference;
    }

    std::array<double, kJointCount> result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
      if (!std::isfinite(q[i])) {
        return regularization_reference;
      }
      result[i] = clamp_to_joint(limits_, i, q[i]);
    }
    previous_ = result;
    has_previous_ = true;
    return result;
  }

  double evaluate(
    const std::array<double, kJointCount> & q,
    const Target & target,
    const std::array<double, kJointCount> & regularization_reference,
    std::array<double, kJointCount> * gradient = nullptr) const
  {
    std::array<double, kJointCount> local_gradient{};
    double loss = 0.0;

    for (std::size_t finger = 0; finger < 5; ++finger) {
      const FingerState state = forward_kinematics(finger, q);
      const double mix = target.tip_mix[finger];
      const double full_mix = 1.0 - mix;

      std::array<double, kJointCount> tip_position_gradient{};
      std::array<double, kJointCount> tip_direction_gradient{};
      const double tip_position_loss = add_vector_huber(
          state.tip_cm - target.tip_cm[finger],
          state.tip_jacobian_cm,
          config_.huber_delta_cm,
          tip_position_gradient);
      const double tip_direction_loss = add_direction_huber(
          state.tip_cm - state.dip_cm,
          target.tip_direction[finger],
          subtract(state.tip_jacobian_cm, state.dip_jacobian_cm),
          config_.huber_direction_delta,
          tip_direction_gradient);
      loss += mix * (
        config_.position_weight * tip_position_loss +
        config_.direction_weight * tip_direction_loss);
      for (std::size_t i = 0; i < kJointCount; ++i) {
        local_gradient[i] += mix * (
          config_.position_weight * tip_position_gradient[i] +
          config_.direction_weight * tip_direction_gradient[i]);
      }

      std::array<double, kJointCount> full_gradient{};
      const double full_loss =
        add_vector_huber(
          state.pip_cm - target.pip_cm[finger],
          state.pip_jacobian_cm,
          config_.huber_delta_cm,
          full_gradient) +
        add_vector_huber(
          state.dip_cm - target.dip_cm[finger],
          state.dip_jacobian_cm,
          config_.huber_delta_cm,
          full_gradient) +
        add_vector_huber(
          state.tip_cm - target.tip_cm[finger],
          state.tip_jacobian_cm,
          config_.huber_delta_cm,
          full_gradient);
      loss += full_mix * config_.full_hand_weight * full_loss / 3.0;
      for (std::size_t i = 0; i < kJointCount; ++i) {
        local_gradient[i] +=
          full_mix * config_.full_hand_weight * full_gradient[i] / 3.0;
      }
    }

    for (std::size_t i = 0; i < kJointCount; ++i) {
      const double delta = q[i] - regularization_reference[i];
      loss += config_.norm_delta * delta * delta;
      local_gradient[i] += 2.0 * config_.norm_delta * delta;
    }
    if (gradient) {
      *gradient = local_gradient;
    }
    return loss;
  }

  const AdaptiveOptimizerConfig & config() const {return config_;}

private:
  using Jacobian = std::array<Vec3, kJointCount>;

  struct JointGeometry
  {
    Vec3 origin;
    Mat3 origin_rotation;
    Vec3 axis;
  };

  struct FingerGeometry
  {
    std::array<JointGeometry, 4> joints;
    Vec3 tip_origin;
    Mat3 tip_rotation;
  };

  struct FingerState
  {
    Vec3 pip_cm;
    Vec3 dip_cm;
    Vec3 tip_cm;
    Jacobian pip_jacobian_cm{};
    Jacobian dip_jacobian_cm{};
    Jacobian tip_jacobian_cm{};
  };

  struct EvaluationContext
  {
    const AdaptiveOptimizerAnalytical * optimizer;
    const Target * target;
    const std::array<double, kJointCount> * reference;
  };

  static double objective_callback(
    const std::vector<double> & q,
    std::vector<double> & gradient,
    void * raw_context)
  {
    const auto * context = static_cast<EvaluationContext *>(raw_context);
    std::array<double, kJointCount> q_array{};
    std::copy(q.begin(), q.end(), q_array.begin());
    std::array<double, kJointCount> gradient_array{};
    const double value = context->optimizer->evaluate(
      q_array,
      *context->target,
      *context->reference,
      gradient.empty() ? nullptr : &gradient_array);
    if (!gradient.empty()) {
      std::copy(gradient_array.begin(), gradient_array.end(), gradient.begin());
    }
    return value;
  }

  static Vec3 human_to_robot(const Vec3 & value)
  {
    return {value.z, value.x, value.y};
  }

  static Jacobian subtract(const Jacobian & left, const Jacobian & right)
  {
    Jacobian result{};
    for (std::size_t i = 0; i < kJointCount; ++i) {
      result[i] = left[i] - right[i];
    }
    return result;
  }

  static double huber(const double residual_norm, const double delta)
  {
    if (residual_norm <= delta) {
      return 0.5 * residual_norm * residual_norm;
    }
    return delta * (residual_norm - 0.5 * delta);
  }

  static double add_vector_huber(
    const Vec3 & residual,
    const Jacobian & jacobian,
    const double delta,
    std::array<double, kJointCount> & gradient)
  {
    const double residual_norm = norm(residual);
    const double multiplier =
      residual_norm <= delta || residual_norm < 1e-12 ? 1.0 : delta / residual_norm;
    for (std::size_t i = 0; i < kJointCount; ++i) {
      gradient[i] += multiplier * dot(residual, jacobian[i]);
    }
    return huber(residual_norm, delta);
  }

  static double add_direction_huber(
    const Vec3 & robot_direction_raw,
    const Vec3 & target_direction,
    const Jacobian & direction_jacobian,
    const double delta,
    std::array<double, kJointCount> & gradient)
  {
    const double direction_norm = norm(robot_direction_raw);
    if (direction_norm < 1e-9) {
      return 0.0;
    }
    const Vec3 robot_direction = robot_direction_raw * (1.0 / direction_norm);
    const Vec3 residual = robot_direction - target_direction;
    const double residual_norm = norm(residual);
    const double multiplier =
      residual_norm <= delta || residual_norm < 1e-12 ? 1.0 : delta / residual_norm;

    for (std::size_t i = 0; i < kJointCount; ++i) {
      const Vec3 projected =
        (direction_jacobian[i] -
        robot_direction * dot(robot_direction, direction_jacobian[i])) *
        (1.0 / direction_norm);
      gradient[i] += multiplier * dot(residual, projected);
    }
    return huber(residual_norm, delta);
  }

  FingerState forward_kinematics(
    const std::size_t finger,
    const std::array<double, kJointCount> & q) const
  {
    const FingerGeometry & geometry = fingers_[finger];
    const std::size_t q_offset = finger * 4;
    Vec3 position{};
    Mat3 rotation{};
    std::array<Vec3, 4> joint_positions{};
    std::array<Vec3, 4> joint_axes{};
    Vec3 pip;
    Vec3 dip;

    for (std::size_t joint = 0; joint < 4; ++joint) {
      position = position + rotation * geometry.joints[joint].origin;
      rotation = rotation * geometry.joints[joint].origin_rotation;
      joint_positions[joint] = position;
      joint_axes[joint] = rotation * geometry.joints[joint].axis;
      rotation = rotation * rotation_matrix(geometry.joints[joint].axis, q[q_offset + joint]);
      if (joint == 2) {
        pip = position;
      } else if (joint == 3) {
        dip = position;
      }
    }
    position = position + rotation * geometry.tip_origin;
    const Vec3 tip = position;

    FingerState state;
    state.pip_cm = pip * 100.0;
    state.dip_cm = dip * 100.0;
    state.tip_cm = tip * 100.0;
    for (std::size_t joint = 0; joint < 4; ++joint) {
      const std::size_t index = q_offset + joint;
      if (joint <= 2) {
        state.pip_jacobian_cm[index] =
          cross(joint_axes[joint], pip - joint_positions[joint]) * 100.0;
      }
      state.dip_jacobian_cm[index] =
        cross(joint_axes[joint], dip - joint_positions[joint]) * 100.0;
      state.tip_jacobian_cm[index] =
        cross(joint_axes[joint], tip - joint_positions[joint]) * 100.0;
    }
    return state;
  }

  void validate_config() const
  {
    if (limits_.names.size() != kJointCount ||
      limits_.lower.size() != kJointCount ||
      limits_.upper.size() != kJointCount)
    {
      throw std::invalid_argument("adaptive optimizer requires exactly 20 joints");
    }
    if (config_.pinch_distance_far_cm <= config_.pinch_distance_near_cm) {
      throw std::invalid_argument("pinch far distance must be larger than near distance");
    }
    if (config_.huber_delta_cm <= 0.0 ||
      config_.huber_direction_delta <= 0.0 ||
      config_.norm_delta < 0.0 ||
      config_.position_weight < 0.0 ||
      config_.direction_weight < 0.0 ||
      config_.full_hand_weight < 0.0 ||
      config_.maximum_tip_mix < 0.0 ||
      config_.maximum_tip_mix > 1.0)
    {
      throw std::invalid_argument("adaptive optimizer weights and deltas are invalid");
    }
    if (config_.maximum_evaluations <= 0) {
      throw std::invalid_argument("maximum_evaluations must be positive");
    }
  }

  void load_kinematics(
    const std::string & urdf_path,
    const std::string & hand_type)
  {
    urdf::Model model;
    if (!model.initFile(urdf_path)) {
      throw std::runtime_error("failed to read URDF kinematics: " + urdf_path);
    }
    const std::string prefix = hand_type == "left" ? "lj_dg_" : "rj_dg_";
    for (std::size_t finger = 0; finger < 5; ++finger) {
      for (std::size_t joint = 0; joint < 4; ++joint) {
        const std::string name =
          prefix + std::to_string(finger + 1) + "_" + std::to_string(joint + 1);
        const auto urdf_joint = model.getJoint(name);
        if (!urdf_joint) {
          throw std::runtime_error("URDF kinematic joint missing: " + name);
        }
        fingers_[finger].joints[joint] = {
          to_vec3(urdf_joint->parent_to_joint_origin_transform.position),
          rotation_matrix(urdf_joint->parent_to_joint_origin_transform.rotation),
          to_vec3(urdf_joint->axis)
        };
      }
      const std::string tip_name =
        prefix + std::to_string(finger + 1) + "_tip";
      const auto tip_joint = model.getJoint(tip_name);
      if (!tip_joint) {
        throw std::runtime_error("URDF fingertip joint missing: " + tip_name);
      }
      fingers_[finger].tip_origin =
        to_vec3(tip_joint->parent_to_joint_origin_transform.position);
      fingers_[finger].tip_rotation =
        rotation_matrix(tip_joint->parent_to_joint_origin_transform.rotation);
    }

    const FingerGeometry & middle = fingers_[2];
    Vec3 middle_mcp;
    Mat3 middle_rotation;
    for (std::size_t joint = 0; joint < 2; ++joint) {
      middle_mcp =
        middle_mcp + middle_rotation * middle.joints[joint].origin;
      middle_rotation =
        middle_rotation * middle.joints[joint].origin_rotation;
    }
    robot_palm_length_m_ = norm(middle_mcp);
    if (robot_palm_length_m_ < 1e-4) {
      throw std::runtime_error("invalid robot palm scale in URDF");
    }
  }

  JointLimits limits_;
  AdaptiveOptimizerConfig config_;
  std::array<FingerGeometry, 5> fingers_{};
  double robot_palm_length_m_{0.0};
  bool has_previous_{false};
  std::array<double, kJointCount> neutral_position_{};
  std::array<double, kJointCount> previous_{};
};

}  // namespace demo

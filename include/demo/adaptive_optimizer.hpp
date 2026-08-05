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
  // Tip position is activated by pinch_mix; direction covers all 15 bones.
  double position_weight{1.0};
  double direction_weight{10.0};
  double full_hand_weight{1.0};
  double pinch_distance_near_cm{2.0};
  double pinch_distance_far_cm{4.0};
  double maximum_tip_mix{0.7};
  double thumb_specialization_weight{4.0};
  double pinky_specialization_weight{4.0};
  // Maximum anatomically allowed backward bend of PIP/DIP joints, in radians.
  double maximum_hyperextension{0.0};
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
    std::array<std::array<Vec3, kFingerSegmentCount>, kFingerCount>
    segment_direction;
    std::array<Vec3, kFingerCount> tip_cm;
    std::array<double, kFingerCount> tip_mix;
    std::array<double, kJointCount> joint_target{};
    std::array<double, kJointCount> joint_weight{};
  };

  AdaptiveOptimizerAnalytical(
    JointLimits limits,
    const std::string & urdf_path,
    const std::string & hand_type,
    AdaptiveOptimizerConfig config = {})
  : limits_(std::move(limits)), config_(config)
  {
    validate_config();
    lateral_sign_ = hand_type == "left" ? -1.0 : 1.0;
    apply_anatomical_flexion_limits(hand_type);
    for (std::size_t i = 0; i < neutral_position_.size(); ++i) {
      neutral_position_[i] = clamp_to_joint(limits_, i, 0.0);
    }
    load_kinematics(urdf_path, hand_type);
  }

  Target make_target(
    const std::array<Vec3, kLandmarkCount> & normalized_landmarks) const
  {
    const double human_palm_length = norm(normalized_landmarks[9] - normalized_landmarks[0]);
    if (!std::isfinite(human_palm_length) || human_palm_length < 1e-6) {
      throw std::runtime_error("invalid normalized palm length");
    }
    const double scale_m = robot_palm_length_m_ / human_palm_length;

    Target target{};
    for (std::size_t finger = 0; finger < kFingerCount; ++finger) {
      const auto & ids = kFingerLandmarks[finger];
      target.tip_cm[finger] =
        human_to_robot(normalized_landmarks[ids[3]] - normalized_landmarks[0]) *
        (100.0 * scale_m);
      for (std::size_t segment = 0; segment < kFingerSegmentCount; ++segment) {
        target.segment_direction[finger][segment] = normalized(
          human_to_robot(
            normalized_landmarks[ids[segment + 1]] -
            normalized_landmarks[ids[segment]]));
      }
    }
    make_special_joint_targets(normalized_landmarks, target);
    make_special_segment_targets(target);

    double thumb_mix = 0.0;
    for (std::size_t finger = 1; finger < kFingerCount; ++finger) {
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

    constexpr double inverse_segment_count =
      1.0 / static_cast<double>(kFingerSegmentCount);
    const double segment_weight =
      config_.direction_weight * config_.full_hand_weight * inverse_segment_count;

    for (std::size_t finger = 0; finger < kFingerCount; ++finger) {
      const FingerState state = forward_kinematics(finger, q);
      const double mix = target.tip_mix[finger];

      for (std::size_t segment = 0; segment < kFingerSegmentCount; ++segment) {
        std::array<double, kJointCount> segment_gradient{};
        const Vec3 robot_segment =
          state.point_cm[segment + 1] - state.point_cm[segment];
        const Jacobian segment_jacobian = subtract(
          state.point_jacobian_cm[segment + 1],
          state.point_jacobian_cm[segment]);
        const double segment_loss = add_direction_huber(
          robot_segment,
          target.segment_direction[finger][segment],
          segment_jacobian,
          config_.huber_direction_delta,
          segment_gradient);
        loss += segment_weight * segment_loss;
        for (std::size_t i = 0; i < kJointCount; ++i) {
          local_gradient[i] += segment_weight * segment_gradient[i];
        }
      }

      if (mix > 0.0) {
        std::array<double, kJointCount> tip_gradient{};
        const double tip_loss = add_vector_huber(
          state.point_cm.back() - target.tip_cm[finger],
          state.point_jacobian_cm.back(),
          config_.huber_delta_cm,
          tip_gradient);
        const double tip_weight = mix * config_.position_weight;
        loss += tip_weight * tip_loss;
        for (std::size_t i = 0; i < kJointCount; ++i) {
          local_gradient[i] += tip_weight * tip_gradient[i];
        }
      }
    }

    for (std::size_t i = 0; i < kJointCount; ++i) {
      const double delta = q[i] - regularization_reference[i];
      loss += config_.norm_delta * delta * delta;
      local_gradient[i] += 2.0 * config_.norm_delta * delta;

      const double joint_delta = q[i] - target.joint_target[i];
      loss += target.joint_weight[i] * joint_delta * joint_delta;
      local_gradient[i] += 2.0 * target.joint_weight[i] * joint_delta;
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
  };

  struct FingerState
  {
    std::array<Vec3, 4> point_cm;
    std::array<Jacobian, 4> point_jacobian_cm{};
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

  Vec3 human_to_robot(const Vec3 & value) const
  {
    return
      robot_lateral_ * value.x +
      robot_forward_ * value.y -
      robot_normal_ * value.z;
  }

  void make_special_joint_targets(
    const std::array<Vec3, kLandmarkCount> & landmarks,
    Target & target) const
  {
    const Vec3 forward = normalized(landmarks[9] - landmarks[0]);
    const Vec3 lateral = normalized(landmarks[5] - landmarks[17]);
    const Vec3 palm_normal = normalized(cross(lateral, forward));

    make_thumb_joint_targets(landmarks, forward, palm_normal, target);
    make_pinky_joint_targets(landmarks, forward, palm_normal, target);
  }

  void make_thumb_joint_targets(
    const std::array<Vec3, kLandmarkCount> & landmarks,
    const Vec3 & forward,
    const Vec3 & palm_normal,
    Target & target) const
  {
    const auto & ids = kFingerLandmarks[0];
    const Vec3 base = normalized(landmarks[ids[0]] - landmarks[0]);
    const Vec3 proximal = normalized(landmarks[ids[1]] - landmarks[ids[0]]);
    const double opposition = std::atan2(
      std::abs(dot(base, palm_normal)),
      std::max(norm(project_to_plane(base, palm_normal)), 1e-9));
    const Vec3 proximal_in_palm = normalized_or(
      project_to_plane(proximal, palm_normal), forward);
    const double sweep = std::max(
      0.0, kHalfPi - angle_between(proximal_in_palm, forward));

    target.joint_target[0] = clamp_to_joint(
      limits_, 0, lateral_sign_ * opposition);
    target.joint_target[1] = clamp_to_joint(
      limits_, 1, -lateral_sign_ * sweep);
    target.joint_target[2] = clamp_to_joint(
      limits_, 2, lateral_sign_ * joint_flexion(
        landmarks[ids[0]], landmarks[ids[1]], landmarks[ids[2]]));
    target.joint_target[3] = clamp_to_joint(
      limits_, 3, lateral_sign_ * joint_flexion(
        landmarks[ids[1]], landmarks[ids[2]], landmarks[ids[3]]));
    std::fill_n(
      target.joint_weight.begin(), 4, config_.thumb_specialization_weight);
  }

  void make_pinky_joint_targets(
    const std::array<Vec3, kLandmarkCount> & landmarks,
    const Vec3 & forward,
    const Vec3 & palm_normal,
    Target & target) const
  {
    constexpr std::size_t offset = 16;
    const auto & ids = kFingerLandmarks[4];
    const Vec3 base = landmarks[ids[0]] - landmarks[0];
    const double cup = std::atan2(
      std::max(0.0, -dot(base, palm_normal)),
      std::max(norm(project_to_plane(base, palm_normal)), 1e-9));
    const Vec3 proximal = normalized(landmarks[ids[1]] - landmarks[ids[0]]);
    const Vec3 proximal_in_palm = normalized_or(
      project_to_plane(proximal, palm_normal), forward);
    const double spread = std::atan2(
      dot(palm_normal, cross(forward, proximal_in_palm)),
      dot(forward, proximal_in_palm));

    target.joint_target[offset] = clamp_to_joint(
      limits_, offset, lateral_sign_ * cup);
    target.joint_target[offset + 1] = clamp_to_joint(
      limits_, offset + 1, lateral_sign_ * spread);
    target.joint_target[offset + 2] = clamp_to_joint(
      limits_, offset + 2, joint_flexion(
        landmarks[ids[0]], landmarks[ids[1]], landmarks[ids[2]]));
    target.joint_target[offset + 3] = clamp_to_joint(
      limits_, offset + 3, joint_flexion(
        landmarks[ids[1]], landmarks[ids[2]], landmarks[ids[3]]));
    std::fill_n(
      target.joint_weight.begin() + offset, 4,
      config_.pinky_specialization_weight);
  }

  void make_special_segment_targets(Target & target) const
  {
    std::array<double, kJointCount> q{};
    for (const std::size_t finger : {std::size_t{0}, std::size_t{4}}) {
      const std::size_t offset = finger * 4;
      std::copy_n(
        target.joint_target.begin() + offset, 4, q.begin() + offset);
      const FingerState state = forward_kinematics(finger, q);
      for (std::size_t segment = 0; segment < kFingerSegmentCount; ++segment) {
        target.segment_direction[finger][segment] = normalized(
          state.point_cm[segment + 1] - state.point_cm[segment]);
      }
    }
  }

  void apply_anatomical_flexion_limits(const std::string & hand_type)
  {
    for (std::size_t finger = 0; finger < kFingerCount; ++finger) {
      const bool negative_flexion = hand_type == "left" && finger == 0;
      for (std::size_t joint = 2; joint < 4; ++joint) {
        const std::size_t index = finger * 4 + joint;
        if (negative_flexion) {
          limits_.upper[index] = std::min(
            limits_.upper[index], config_.maximum_hyperextension);
        } else {
          limits_.lower[index] = std::max(
            limits_.lower[index], -config_.maximum_hyperextension);
        }
        if (limits_.lower[index] > limits_.upper[index]) {
          throw std::invalid_argument(
                  "anatomical flexion limit conflicts with URDF joint limits");
        }
      }
    }
  }

  static Jacobian subtract(const Jacobian & left, const Jacobian & right)
  {
    Jacobian result{};
    for (std::size_t i = 0; i < kJointCount; ++i) {
      result[i] = left[i] - right[i];
    }
    return result;
  }

  static Vec3 normalized_or(const Vec3 & value, const Vec3 & fallback)
  {
    const double length = norm(value);
    return length < 1e-9 ? fallback : value * (1.0 / length);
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

    for (std::size_t joint = 0; joint < 4; ++joint) {
      position = position + rotation * geometry.joints[joint].origin;
      rotation = rotation * geometry.joints[joint].origin_rotation;
      joint_positions[joint] = position;
      joint_axes[joint] = rotation * geometry.joints[joint].axis;
      rotation = rotation * rotation_matrix(geometry.joints[joint].axis, q[q_offset + joint]);
    }
    position = position + rotation * geometry.tip_origin;

    FingerState state;
    const std::array<Vec3, 4> points_m{{
      joint_positions[1],
      joint_positions[2],
      joint_positions[3],
      position
    }};
    for (std::size_t point = 0; point < points_m.size(); ++point) {
      state.point_cm[point] = points_m[point] * 100.0;
      const std::size_t active_joint_count =
        point < kFingerSegmentCount ? point + 2 : 4;
      for (std::size_t joint = 0; joint < active_joint_count; ++joint) {
        const std::size_t index = q_offset + joint;
        state.point_jacobian_cm[point][index] =
          cross(joint_axes[joint], points_m[point] - joint_positions[joint]) * 100.0;
      }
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
      !std::isfinite(config_.thumb_specialization_weight) ||
      config_.thumb_specialization_weight < 0.0 ||
      !std::isfinite(config_.pinky_specialization_weight) ||
      config_.pinky_specialization_weight < 0.0 ||
      config_.maximum_tip_mix < 0.0 ||
      config_.maximum_tip_mix > 1.0 ||
      !std::isfinite(config_.maximum_hyperextension) ||
      config_.maximum_hyperextension < 0.0)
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
    for (std::size_t finger = 0; finger < kFingerCount; ++finger) {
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
    }

    std::array<double, kJointCount> neutral{};
    const FingerState index = forward_kinematics(1, neutral);
    const FingerState middle = forward_kinematics(2, neutral);
    const FingerState pinky = forward_kinematics(4, neutral);
    robot_forward_ = normalized(middle.point_cm[0]);
    robot_lateral_ = normalized(project_to_plane(
      index.point_cm[0] - pinky.point_cm[0], robot_forward_));
    robot_normal_ = normalized(cross(robot_lateral_, robot_forward_));
    robot_palm_length_m_ = norm(middle.point_cm[0]) * 0.01;
    if (robot_palm_length_m_ < 1e-4) {
      throw std::runtime_error("invalid robot palm scale in URDF");
    }
  }

  JointLimits limits_;
  AdaptiveOptimizerConfig config_;
  std::array<FingerGeometry, kFingerCount> fingers_{};
  double robot_palm_length_m_{0.0};
  Vec3 robot_lateral_{};
  Vec3 robot_forward_{};
  Vec3 robot_normal_{};
  double lateral_sign_{1.0};
  bool has_previous_{false};
  std::array<double, kJointCount> neutral_position_{};
  std::array<double, kJointCount> previous_{};
};

}  // namespace demo

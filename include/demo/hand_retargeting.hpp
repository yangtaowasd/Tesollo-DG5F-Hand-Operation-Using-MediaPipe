#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <stdexcept>
#include <utility>

#include "demo/urdf_joint_limits.hpp"

namespace demo
{

constexpr std::size_t kLandmarkCount = 21;
constexpr std::size_t kJointCount = 20;
constexpr std::size_t kFingerCount = 5;
constexpr std::size_t kFingerSegmentCount = 3;
constexpr double kPi = 3.14159265358979323846;
constexpr double kHalfPi = kPi / 2.0;
constexpr double kMinimumBoneToPalmRatio = 0.005;
constexpr double kMaximumBoneToPalmRatio = 1.5;
constexpr std::array<std::array<std::size_t, 4>, kFingerCount> kFingerLandmarks{{
  {{1, 2, 3, 4}},
  {{5, 6, 7, 8}},
  {{9, 10, 11, 12}},
  {{13, 14, 15, 16}},
  {{17, 18, 19, 20}}
}};

struct Vec3
{
  double x{};
  double y{};
  double z{};

  Vec3 operator+(const Vec3 & other) const
  {
    return {x + other.x, y + other.y, z + other.z};
  }

  Vec3 operator-(const Vec3 & other) const
  {
    return {x - other.x, y - other.y, z - other.z};
  }

  Vec3 operator*(const double scale) const
  {
    return {x * scale, y * scale, z * scale};
  }
};

inline double dot(const Vec3 & a, const Vec3 & b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3 & a, const Vec3 & b)
{
  return {
    a.y * b.z - a.z * b.y,
    a.z * b.x - a.x * b.z,
    a.x * b.y - a.y * b.x
  };
}

inline double norm(const Vec3 & value)
{
  return std::sqrt(dot(value, value));
}

inline Vec3 normalized(const Vec3 & value)
{
  const double length = norm(value);
  if (length < 1e-9) {
    throw std::runtime_error("degenerate landmark vector");
  }
  return value * (1.0 / length);
}

inline Vec3 project_to_plane(const Vec3 & value, const Vec3 & normal)
{
  return value - normal * dot(value, normal);
}

inline double angle_between(const Vec3 & a, const Vec3 & b)
{
  const double denominator = norm(a) * norm(b);
  if (denominator < 1e-9) {
    throw std::runtime_error("cannot calculate angle from zero-length vector");
  }
  return std::acos(std::clamp(dot(a, b) / denominator, -1.0, 1.0));
}

inline double joint_flexion(const Vec3 & proximal, const Vec3 & joint, const Vec3 & distal)
{
  return std::clamp(
    std::acos(-std::clamp(
      dot(normalized(proximal - joint), normalized(distal - joint)),
      -1.0,
      1.0)),
    0.0,
    kPi);
}

inline void validate_hand_landmarks(
  const std::array<Vec3, kLandmarkCount> & landmarks)
{
  const double palm_scale = std::max(
    norm(landmarks[9] - landmarks[0]),
    norm(landmarks[5] - landmarks[17]));
  if (!std::isfinite(palm_scale) || palm_scale < 1e-6) {
    throw std::runtime_error("invalid palm scale");
  }

  for (const auto & finger : kFingerLandmarks) {
    const std::array<std::array<std::size_t, 2>, 4> bones{{
      {{0, finger[0]}},
      {{finger[0], finger[1]}},
      {{finger[1], finger[2]}},
      {{finger[2], finger[3]}}
    }};
    for (const auto & bone : bones) {
      const double length = norm(landmarks[bone[1]] - landmarks[bone[0]]);
      const double relative_length = length / palm_scale;
      if (!std::isfinite(relative_length) ||
        relative_length < kMinimumBoneToPalmRatio ||
        relative_length > kMaximumBoneToPalmRatio)
      {
        throw std::runtime_error(
          "invalid MediaPipe bone " + std::to_string(bone[0]) + "->" +
          std::to_string(bone[1]) + " ratio=" +
          std::to_string(relative_length));
      }
    }
  }
}

inline std::array<Vec3, kLandmarkCount> normalize_single_camera_landmarks(
  const std::array<Vec3, kLandmarkCount> & image_landmarks,
  const double relative_depth_scale)
{
  const auto camera_vector =
    [relative_depth_scale](const Vec3 & value) -> Vec3 {
      return {value.x, value.y, value.z * relative_depth_scale};
    };
  const Vec3 image_forward_raw = camera_vector(
    image_landmarks[9] - image_landmarks[0]);
  const Vec3 lateral_raw = camera_vector(
    image_landmarks[5] - image_landmarks[17]);
  const double palm_length = norm(image_forward_raw);
  const double palm_width = norm(lateral_raw);
  const double palm_scale = std::max(palm_length, palm_width);
  if (!std::isfinite(palm_scale) ||
    palm_length < 1e-4 || palm_width < 1e-4)
  {
    throw std::runtime_error("hand is too small or palm landmarks are invalid");
  }

  const Vec3 image_forward = normalized(image_forward_raw);
  const Vec3 image_lateral = normalized(
    lateral_raw - image_forward * dot(lateral_raw, image_forward));
  const Vec3 image_normal = normalized(cross(image_lateral, image_forward));

  std::array<Vec3, kLandmarkCount> normalized_landmarks;
  for (std::size_t i = 0; i < image_landmarks.size(); ++i) {
    const Vec3 delta = camera_vector(
      image_landmarks[i] - image_landmarks[0]);
    normalized_landmarks[i] = {
      dot(delta, image_lateral) / palm_scale,
      dot(delta, image_forward) / palm_scale,
      dot(delta, image_normal) / palm_scale
    };
  }
  validate_hand_landmarks(normalized_landmarks);
  return normalized_landmarks;
}

class LowPassFilter
{
public:
  double filter(const double value, const double alpha)
  {
    if (!initialized_) {
      initialized_ = true;
      value_ = value;
    } else {
      value_ = alpha * value + (1.0 - alpha) * value_;
    }
    return value_;
  }

  bool initialized() const {return initialized_;}
  double value() const {return value_;}

private:
  bool initialized_{false};
  double value_{0.0};
};

class OneEuroFilter
{
public:
  OneEuroFilter(const double min_cutoff, const double beta, const double derivative_cutoff)
  : min_cutoff_(min_cutoff), beta_(beta), derivative_cutoff_(derivative_cutoff)
  {
  }

  double filter(const double value, const double timestamp_seconds)
  {
    if (!std::isfinite(value)) {
      return value_filter_.initialized() ? value_filter_.value() : 0.0;
    }

    if (!has_timestamp_) {
      has_timestamp_ = true;
      last_timestamp_ = timestamp_seconds;
      return value_filter_.filter(value, 1.0);
    }

    const double dt = std::clamp(timestamp_seconds - last_timestamp_, 1e-3, 0.2);
    last_timestamp_ = timestamp_seconds;

    const double derivative =
      value_filter_.initialized() ? (value - value_filter_.value()) / dt : 0.0;
    const double filtered_derivative =
      derivative_filter_.filter(derivative, smoothing_factor(dt, derivative_cutoff_));
    const double cutoff = min_cutoff_ + beta_ * std::abs(filtered_derivative);
    return value_filter_.filter(value, smoothing_factor(dt, cutoff));
  }

private:
  static double smoothing_factor(const double dt, const double cutoff)
  {
    constexpr double kTwoPi = 2.0 * kPi;
    const double time_constant = 1.0 / (kTwoPi * std::max(cutoff, 1e-3));
    return 1.0 / (1.0 + time_constant / dt);
  }

  double min_cutoff_;
  double beta_;
  double derivative_cutoff_;
  bool has_timestamp_{false};
  double last_timestamp_{0.0};
  LowPassFilter value_filter_;
  LowPassFilter derivative_filter_;
};

class HandRetargeter
{
public:
  HandRetargeter(
    JointLimits limits,
    const double min_cutoff,
    const double beta,
    const double max_human_flexion,
    const double abduction_gain,
    const double relative_depth_scale = 0.35)
  : limits_(std::move(limits)),
    max_human_flexion_(max_human_flexion),
    abduction_gain_(abduction_gain),
    relative_depth_scale_(relative_depth_scale)
  {
    if (limits_.names.size() != kJointCount) {
      throw std::invalid_argument("DG5F retargeter requires exactly 20 joints");
    }
    for (auto & filter : filters_) {
      filter = OneEuroFilter(min_cutoff, beta, 1.0);
    }
  }

  std::array<double, kJointCount> calculate(
    const std::array<Vec3, kLandmarkCount> & landmarks,
    const double timestamp_seconds)
  {
    validate_hand_landmarks(landmarks);

    const Vec3 forward = normalized(landmarks[9] - landmarks[0]);
    const Vec3 lateral = normalized(landmarks[5] - landmarks[17]);
    const Vec3 palm_normal = normalized(cross(lateral, forward));

    std::array<double, kJointCount> target{};

    calculate_thumb(landmarks, forward, palm_normal, target);

    for (std::size_t finger = 1; finger < kFingerLandmarks.size(); ++finger) {
      const auto & ids = kFingerLandmarks[finger];
      const std::size_t output = finger * 4;

      const Vec3 proximal = normalized(landmarks[ids[1]] - landmarks[ids[0]]);
      const Vec3 proximal_in_palm = normalized(project_to_plane(proximal, palm_normal));

      const double abduction = std::atan2(
        dot(palm_normal, cross(forward, proximal_in_palm)),
        dot(forward, proximal_in_palm));
      const double mcp_flexion = std::atan2(
        std::abs(dot(proximal, palm_normal)),
        std::max(norm(project_to_plane(proximal, palm_normal)), 1e-9));

      target[output] = clamp_to_joint(
        limits_, output, abduction_gain_ * abduction);
      target[output + 1] = map_flexion(output + 1, mcp_flexion);
      target[output + 2] = map_flexion(
        output + 2,
        joint_flexion(landmarks[ids[0]], landmarks[ids[1]], landmarks[ids[2]]));
      target[output + 3] = map_flexion(
        output + 3,
        joint_flexion(landmarks[ids[1]], landmarks[ids[2]], landmarks[ids[3]]));
    }

    for (std::size_t i = 0; i < target.size(); ++i) {
      target[i] = clamp_to_joint(
        limits_, i, filters_[i].filter(target[i], timestamp_seconds));
    }
    return target;
  }

  std::array<double, kJointCount> calculate_image(
    const std::array<Vec3, kLandmarkCount> & image_landmarks,
    const double timestamp_seconds)
  {
    return calculate(
      normalize_single_camera_landmarks(
        image_landmarks,
        relative_depth_scale_),
      timestamp_seconds);
  }

private:
  void calculate_thumb(
    const std::array<Vec3, kLandmarkCount> & p,
    const Vec3 & forward,
    const Vec3 & palm_normal,
    std::array<double, kJointCount> & target) const
  {
    const auto & thumb = kFingerLandmarks[0];
    const Vec3 thumb_base = normalized(p[thumb[0]] - p[0]);
    const Vec3 thumb_proximal = normalized(p[thumb[1]] - p[thumb[0]]);
    const double opposition = std::atan2(
      std::abs(dot(thumb_base, palm_normal)),
      std::max(norm(project_to_plane(thumb_base, palm_normal)), 1e-9));

    const Vec3 thumb_in_palm = normalized(project_to_plane(thumb_proximal, palm_normal));
    const double sweep = angle_between(thumb_in_palm, forward);
    const double sweep_flexion = std::max(0.0, kHalfPi - sweep);

    target[0] = map_flexion(0, opposition);
    target[1] = map_flexion(1, sweep_flexion);
    target[2] = map_flexion(
      2, joint_flexion(p[thumb[0]], p[thumb[1]], p[thumb[2]]));
    target[3] = map_flexion(
      3, joint_flexion(p[thumb[1]], p[thumb[2]], p[thumb[3]]));
  }

  double map_flexion(const std::size_t index, const double human_angle) const
  {
    const double ratio = std::clamp(human_angle / max_human_flexion_, 0.0, 1.0);
    const double lower = limits_.lower[index];
    const double upper = limits_.upper[index];
    const double closing_limit = std::abs(upper) >= std::abs(lower) ? upper : lower;
    return clamp_to_joint(limits_, index, ratio * closing_limit);
  }

  JointLimits limits_;
  double max_human_flexion_;
  double abduction_gain_;
  double relative_depth_scale_;
  std::array<OneEuroFilter, kJointCount> filters_{{
    {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0},
    {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0},
    {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0},
    {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0},
    {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}, {1.0, 0.05, 1.0}
  }};
};

}  // namespace demo

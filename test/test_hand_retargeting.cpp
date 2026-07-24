#include <array>
#include <cmath>

#include <gtest/gtest.h>

#include "demo/adaptive_optimizer.hpp"
#include "demo/hand_retargeting.hpp"
#include "demo/urdf_joint_limits.hpp"

namespace
{

constexpr char kRightUrdf[] = DEMO_TEST_URDF_PATH;

std::array<demo::Vec3, demo::kLandmarkCount> open_hand()
{
  return {{
    {0.000, 0.000, 0.000},
    {0.035, 0.020, 0.000}, {0.055, 0.040, 0.000},
    {0.075, 0.060, 0.000}, {0.095, 0.080, 0.000},
    {0.030, 0.080, 0.000}, {0.030, 0.120, 0.000},
    {0.030, 0.155, 0.000}, {0.030, 0.185, 0.000},
    {0.000, 0.090, 0.000}, {0.000, 0.135, 0.000},
    {0.000, 0.175, 0.000}, {0.000, 0.210, 0.000},
    {-0.025, 0.080, 0.000}, {-0.025, 0.120, 0.000},
    {-0.025, 0.155, 0.000}, {-0.025, 0.185, 0.000},
    {-0.045, 0.070, 0.000}, {-0.045, 0.105, 0.000},
    {-0.045, 0.135, 0.000}, {-0.045, 0.160, 0.000}
  }};
}

std::array<demo::Vec3, demo::kLandmarkCount> transform_image_hand(
  const std::array<demo::Vec3, demo::kLandmarkCount> & input,
  const double angle,
  const double scale,
  const demo::Vec3 & translation)
{
  std::array<demo::Vec3, demo::kLandmarkCount> output;
  const double cosine = std::cos(angle);
  const double sine = std::sin(angle);
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = {
      scale * (cosine * input[i].x - sine * input[i].y) + translation.x,
      scale * (sine * input[i].x + cosine * input[i].y) + translation.y,
      scale * input[i].z + translation.z
    };
  }
  return output;
}

}  // namespace

TEST(UrdfLimits, LoadsAllRightHandJoints)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  ASSERT_EQ(limits.names.size(), demo::kJointCount);
  EXPECT_EQ(limits.names.front(), "rj_dg_1_1");
  EXPECT_EQ(limits.names.back(), "rj_dg_5_4");
  EXPECT_LT(limits.lower[1], 0.0);
  EXPECT_DOUBLE_EQ(limits.upper[1], 0.0);
}

TEST(HandRetargeter, StraightFingersProduceOpenFlexion)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::HandRetargeter retargeter(limits, 1.2, 0.08, 1.7, 1.0);

  const auto target = retargeter.calculate(open_hand(), 1.0);

  for (std::size_t finger = 1; finger < 5; ++finger) {
    const std::size_t base = finger * 4;
    EXPECT_NEAR(target[base], 0.0, 1e-6);
    EXPECT_NEAR(target[base + 1], 0.0, 1e-6);
    EXPECT_NEAR(target[base + 2], 0.0, 1e-6);
    EXPECT_NEAR(target[base + 3], 0.0, 1e-6);
  }
}

TEST(HandRetargeter, BentFingerProducesBoundedFlexion)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::HandRetargeter retargeter(limits, 1.2, 0.08, 1.7, 1.0);
  auto landmarks = open_hand();

  landmarks[6] = {0.030, 0.105, -0.025};
  landmarks[7] = {0.030, 0.105, -0.060};
  landmarks[8] = {0.030, 0.105, -0.090};

  const auto target = retargeter.calculate(landmarks, 1.0);
  EXPECT_GT(target[5], 0.2);
  EXPECT_GT(target[6], 0.2);

  for (std::size_t i = 0; i < target.size(); ++i) {
    EXPECT_GE(target[i], limits.lower[i]);
    EXPECT_LE(target[i], limits.upper[i]);
  }
}

TEST(HandRetargeter, RejectsDegenerateLandmarks)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::HandRetargeter retargeter(limits, 1.2, 0.08, 1.7, 1.0);
  std::array<demo::Vec3, demo::kLandmarkCount> invalid{};

  EXPECT_THROW(retargeter.calculate(invalid, 1.0), std::runtime_error);
}

TEST(HandRetargeter, ImageModeIsTranslationScaleAndRotationInvariant)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::HandRetargeter original_retargeter(limits, 1.2, 0.08, 1.7, 1.0);
  demo::HandRetargeter transformed_retargeter(limits, 1.2, 0.08, 1.7, 1.0);

  const auto original = original_retargeter.calculate_image(open_hand(), 1.0);
  const auto transformed_landmarks = transform_image_hand(
    open_hand(),
    0.73,
    1.8,
    {0.42, -0.17, 0.08});
  const auto transformed =
    transformed_retargeter.calculate_image(transformed_landmarks, 1.0);

  for (std::size_t i = 0; i < original.size(); ++i) {
    EXPECT_NEAR(original[i], transformed[i], 1e-6);
  }
}

TEST(SingleCameraNormalization, DoesNotRequireGeometricRetargeter)
{
  const auto original =
    demo::normalize_single_camera_landmarks(open_hand(), 0.35);
  const auto transformed = demo::normalize_single_camera_landmarks(
    transform_image_hand(open_hand(), 0.73, 1.8, {0.42, -0.17, 0.08}),
    0.35);

  for (std::size_t i = 0; i < original.size(); ++i) {
    EXPECT_NEAR(original[i].x, transformed[i].x, 1e-6);
    EXPECT_NEAR(original[i].y, transformed[i].y, 1e-6);
    EXPECT_NEAR(original[i].z, transformed[i].z, 1e-6);
  }
}

TEST(HandRetargeter, ImageModeUsesRelativeDepthForFlexion)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::HandRetargeter retargeter(limits, 1.2, 0.08, 1.7, 1.0, 0.35);
  auto landmarks = open_hand();

  landmarks[6].z = -0.035;
  landmarks[7].z = -0.060;
  landmarks[8].z = -0.070;

  const auto target = retargeter.calculate_image(landmarks, 1.0);
  EXPECT_GT(target[5], 0.05);
  EXPECT_GT(target[6], 0.03);
}

TEST(AdaptiveOptimizer, AnalyticalGradientMatchesFiniteDifference)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::AdaptiveOptimizerAnalytical optimizer(
    limits, kRightUrdf, "right");
  const auto target = optimizer.make_target(open_hand());

  std::array<double, demo::kJointCount> q{};
  std::array<double, demo::kJointCount> reference{};
  for (std::size_t i = 0; i < q.size(); ++i) {
    q[i] = 0.37 * limits.lower[i] + 0.63 * limits.upper[i];
  }

  std::array<double, demo::kJointCount> gradient{};
  optimizer.evaluate(q, target, reference, &gradient);
  constexpr double epsilon = 1e-6;
  for (std::size_t i = 0; i < q.size(); ++i) {
    auto plus = q;
    auto minus = q;
    plus[i] += epsilon;
    minus[i] -= epsilon;
    const double numerical =
      (optimizer.evaluate(plus, target, reference) -
      optimizer.evaluate(minus, target, reference)) /
      (2.0 * epsilon);
    EXPECT_NEAR(gradient[i], numerical, 2e-4) << "joint " << i;
  }
}

TEST(AdaptiveOptimizer, PinchDistanceSelectsTipDirectionMode)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::AdaptiveOptimizerAnalytical optimizer(
    limits, kRightUrdf, "right");
  auto landmarks = open_hand();

  const auto open_target = optimizer.make_target(landmarks);
  EXPECT_DOUBLE_EQ(open_target.tip_mix[1], 0.0);

  landmarks[4] = landmarks[8];
  landmarks[3] = landmarks[4] + demo::Vec3{-0.01, -0.01, 0.0};
  const auto pinch_target = optimizer.make_target(landmarks);
  EXPECT_NEAR(
    pinch_target.tip_mix[0],
    optimizer.config().maximum_tip_mix,
    1e-12);
  EXPECT_NEAR(
    pinch_target.tip_mix[1],
    optimizer.config().maximum_tip_mix,
    1e-12);
}

TEST(AdaptiveOptimizer, SlSQPReducesLossAndRespectsUrdfBounds)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::AdaptiveOptimizerConfig config;
  config.maximum_evaluations = 80;
  demo::AdaptiveOptimizerAnalytical optimizer(
    limits, kRightUrdf, "right", config);
  const auto target = optimizer.make_target(open_hand());

  std::array<double, demo::kJointCount> seed{};
  const double initial_loss = optimizer.evaluate(seed, target, seed);
  const auto result = optimizer.optimize(target);
  const double final_loss = optimizer.evaluate(result, target, seed);

  EXPECT_LT(final_loss, initial_loss);
  for (std::size_t i = 0; i < result.size(); ++i) {
    EXPECT_GE(result[i], limits.lower[i]);
    EXPECT_LE(result[i], limits.upper[i]);
  }
}

#include <array>
#include <cmath>
#include <string>

#include <gtest/gtest.h>
#include <urdf/model.h>

#include "demo/adaptive_optimizer.hpp"
#include "demo/hand_retargeting.hpp"
#include "demo/retargeting_pipeline.hpp"
#include "demo/urdf_joint_limits.hpp"

namespace
{

constexpr char kRightUrdf[] = DEMO_TEST_URDF_PATH;
constexpr char kLeftUrdf[] = DEMO_TEST_LEFT_URDF_PATH;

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

std::array<demo::Vec3, demo::kLandmarkCount> tilt_image_hand(
  const std::array<demo::Vec3, demo::kLandmarkCount> & input,
  const double angle,
  const double relative_depth_scale)
{
  std::array<demo::Vec3, demo::kLandmarkCount> output;
  const double cosine = std::cos(angle);
  const double sine = std::sin(angle);
  for (std::size_t i = 0; i < input.size(); ++i) {
    const double weighted_depth = input[i].z * relative_depth_scale;
    output[i] = {
      input[i].x,
      cosine * input[i].y - sine * weighted_depth,
      (sine * input[i].y + cosine * weighted_depth) /
      relative_depth_scale
    };
  }
  return output;
}

std::array<demo::Vec3, demo::kLandmarkCount> bend_finger(
  std::array<demo::Vec3, demo::kLandmarkCount> hand,
  const std::size_t finger)
{
  const auto & ids = demo::kFingerLandmarks[finger];
  std::array<double, demo::kFingerSegmentCount> lengths{};
  for (std::size_t segment = 0; segment < lengths.size(); ++segment) {
    lengths[segment] = demo::norm(
      hand[ids[segment + 1]] - hand[ids[segment]]);
  }

  const std::array<demo::Vec3, demo::kFingerSegmentCount> directions =
    finger == 0 ?
    std::array<demo::Vec3, demo::kFingerSegmentCount>{{
      demo::normalized({0.55, 0.45, -0.70}),
      demo::normalized({0.35, 0.10, -0.93}),
      demo::normalized({0.10, -0.35, -0.93})
    }} :
    std::array<demo::Vec3, demo::kFingerSegmentCount>{{
      demo::normalized({0.00, 0.65, -0.76}),
      demo::normalized({0.00, 0.10, -0.99}),
      demo::normalized({0.00, -0.40, -0.92})
    }};

  for (std::size_t segment = 0; segment < lengths.size(); ++segment) {
    hand[ids[segment + 1]] =
      hand[ids[segment]] + directions[segment] * lengths[segment];
  }
  return hand;
}

std::array<demo::Vec3, demo::kLandmarkCount> hyperextend_finger(
  std::array<demo::Vec3, demo::kLandmarkCount> hand,
  const std::size_t finger)
{
  hand = bend_finger(hand, finger);
  const auto & ids = demo::kFingerLandmarks[finger];
  for (std::size_t point = 1; point < ids.size(); ++point) {
    hand[ids[point]].z *= -1.0;
  }
  return hand;
}

std::array<demo::Vec3, demo::kLandmarkCount> cup_pinky(
  std::array<demo::Vec3, demo::kLandmarkCount> hand)
{
  for (const std::size_t id : demo::kFingerLandmarks[4]) {
    hand[id].z -= 0.03;
  }
  return hand;
}

demo::Vec3 neutral_finger_mcp(
  const char * urdf_path,
  const std::string & hand,
  const std::size_t finger)
{
  urdf::Model model;
  if (!model.initFile(urdf_path)) {
    throw std::runtime_error("failed to load test URDF");
  }
  const std::string prefix = hand == "left" ? "lj_dg_" : "rj_dg_";
  demo::Vec3 position{};
  demo::Mat3 rotation{};
  for (std::size_t joint = 0; joint < 2; ++joint) {
    const auto urdf_joint = model.getJoint(
      prefix + std::to_string(finger + 1) + "_" +
      std::to_string(joint + 1));
    if (!urdf_joint) {
      throw std::runtime_error("missing test URDF joint");
    }
    position = position + rotation * demo::to_vec3(
      urdf_joint->parent_to_joint_origin_transform.position);
    rotation = rotation * demo::rotation_matrix(
      urdf_joint->parent_to_joint_origin_transform.rotation);
  }
  return position;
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

TEST(UrdfLimits, LoadsAllLeftHandJoints)
{
  const auto limits = demo::load_dg5f_joint_limits(kLeftUrdf, "left");
  ASSERT_EQ(limits.names.size(), demo::kJointCount);
  EXPECT_EQ(limits.names.front(), "lj_dg_1_1");
  EXPECT_EQ(limits.names.back(), "lj_dg_5_4");
  EXPECT_DOUBLE_EQ(limits.lower[1], 0.0);
  EXPECT_GT(limits.upper[1], 0.0);
}

TEST(AdaptiveOptimizer, MirrorsHumanLateralAxisForLeftHand)
{
  demo::AdaptiveOptimizerAnalytical right(
    demo::load_dg5f_joint_limits(kRightUrdf, "right"),
    kRightUrdf,
    "right");
  demo::AdaptiveOptimizerAnalytical left(
    demo::load_dg5f_joint_limits(kLeftUrdf, "left"),
    kLeftUrdf,
    "left");

  const auto normalized = demo::normalize_single_camera_landmarks(open_hand(), 0.35);
  const auto right_target = right.make_target(normalized);
  const auto left_target = left.make_target(normalized);

  EXPECT_GT(right_target.tip_cm[1].y, 0.0);
  EXPECT_LT(left_target.tip_cm[1].y, 0.0);
  EXPECT_NEAR(
    right_target.tip_cm[1].y,
    -left_target.tip_cm[1].y,
    1e-9);
}

TEST(HandTopology, UsesMediaPipeFingerLandmarkOrder)
{
  constexpr std::array<std::array<std::size_t, 4>, 5> expected{{
    {{1, 2, 3, 4}},
    {{5, 6, 7, 8}},
    {{9, 10, 11, 12}},
    {{13, 14, 15, 16}},
    {{17, 18, 19, 20}}
  }};
  EXPECT_EQ(demo::kFingerLandmarks, expected);
}

TEST(RetargetingPipeline, ParsesModeAndSelectsLandmarkSpace)
{
  EXPECT_EQ(
    demo::parse_retarget_mode("adaptive_analytical"),
    demo::RetargetMode::kAdaptiveAnalytical);
  EXPECT_EQ(
    demo::parse_retarget_mode("single_camera_2d"),
    demo::RetargetMode::kSingleCamera2d);
  EXPECT_EQ(
    demo::parse_retarget_mode("mediapipe_world"),
    demo::RetargetMode::kMediaPipeWorld);
  EXPECT_THROW(demo::parse_retarget_mode("unknown"), std::invalid_argument);

  auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::RetargetingConfig config;
  config.mode = demo::RetargetMode::kMediaPipeWorld;
  demo::RetargetingPipeline pipeline(
    std::move(limits), kRightUrdf, "right", config);
  EXPECT_EQ(pipeline.input_space(), demo::LandmarkSpace::kWorld);
}

TEST(RetargetingPipeline, RoutesSingleCameraModeWithoutChangingResult)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::RetargetingConfig config;
  config.mode = demo::RetargetMode::kSingleCamera2d;
  demo::RetargetingPipeline pipeline(limits, kRightUrdf, "right", config);
  demo::HandRetargeter direct(
    limits,
    config.filter_min_cutoff,
    config.filter_beta,
    config.max_human_flexion,
    config.abduction_gain,
    config.relative_depth_scale);

  const auto routed = pipeline.calculate(open_hand(), 1.0);
  const auto expected = direct.calculate_image(open_hand(), 1.0);
  for (std::size_t i = 0; i < routed.size(); ++i) {
    EXPECT_DOUBLE_EQ(routed[i], expected[i]);
  }

  auto next_hand = open_hand();
  next_hand[8].z = -0.02;
  const auto next_routed = pipeline.calculate(next_hand, 1.03);
  const auto next_expected = direct.calculate_image(next_hand, 1.03);
  for (std::size_t i = 0; i < next_routed.size(); ++i) {
    EXPECT_DOUBLE_EQ(next_routed[i], next_expected[i]);
  }
}

TEST(RetargetingPipeline, RoutesWorldModeWithoutChangingResult)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::RetargetingConfig config;
  config.mode = demo::RetargetMode::kMediaPipeWorld;
  demo::RetargetingPipeline pipeline(limits, kRightUrdf, "right", config);
  demo::HandRetargeter direct(
    limits,
    config.filter_min_cutoff,
    config.filter_beta,
    config.max_human_flexion,
    config.abduction_gain,
    config.relative_depth_scale);

  const auto routed = pipeline.calculate(open_hand(), 1.0);
  const auto expected = direct.calculate(open_hand(), 1.0);
  for (std::size_t i = 0; i < routed.size(); ++i) {
    EXPECT_DOUBLE_EQ(routed[i], expected[i]);
  }
}

TEST(RetargetingPipeline, RoutesAdaptiveModeWithoutChangingState)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::RetargetingConfig config;
  config.mode = demo::RetargetMode::kAdaptiveAnalytical;
  demo::RetargetingPipeline pipeline(limits, kRightUrdf, "right", config);
  demo::AdaptiveOptimizerAnalytical direct(
    limits, kRightUrdf, "right", config.optimizer);

  auto hand = open_hand();
  for (int frame = 0; frame < 2; ++frame) {
    hand[8].z -= 0.01 * frame;
    const auto routed = pipeline.calculate(hand, 1.0 + frame * 0.03);
    const auto normalized = demo::normalize_single_camera_landmarks(
      hand, config.relative_depth_scale);
    const auto expected = direct.optimize(direct.make_target(normalized));

    for (std::size_t i = 0; i < routed.size(); ++i) {
      EXPECT_DOUBLE_EQ(routed[i], expected[i]);
    }
  }
}

TEST(RetargetingPipeline, AdaptiveAnglesIgnoreWholeHandThreeDimensionalTilt)
{
  demo::RetargetingConfig config;
  config.mode = demo::RetargetMode::kAdaptiveAnalytical;
  config.optimizer.maximum_evaluations = 100;
  demo::RetargetingPipeline reference_pipeline(
    demo::load_dg5f_joint_limits(kRightUrdf, "right"),
    kRightUrdf, "right", config);
  demo::RetargetingPipeline tilted_pipeline(
    demo::load_dg5f_joint_limits(kRightUrdf, "right"),
    kRightUrdf, "right", config);

  const auto reference = reference_pipeline.calculate(open_hand(), 1.0);
  const auto tilted = tilted_pipeline.calculate(
    tilt_image_hand(open_hand(), 0.65, config.relative_depth_scale), 1.0);

  for (std::size_t joint = 0; joint < reference.size(); ++joint) {
    EXPECT_NEAR(tilted[joint], reference[joint], 1e-5) << "joint " << joint;
  }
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

TEST(SingleCameraNormalization, RemovesWholeHandThreeDimensionalTilt)
{
  constexpr double depth_scale = 0.35;
  const auto reference = demo::normalize_single_camera_landmarks(
    open_hand(), depth_scale);
  const auto tilted = demo::normalize_single_camera_landmarks(
    tilt_image_hand(open_hand(), 0.65, depth_scale), depth_scale);

  for (std::size_t i = 0; i < reference.size(); ++i) {
    EXPECT_NEAR(tilted[i].x, reference[i].x, 1e-9) << "landmark " << i;
    EXPECT_NEAR(tilted[i].y, reference[i].y, 1e-9) << "landmark " << i;
    EXPECT_NEAR(tilted[i].z, reference[i].z, 1e-9) << "landmark " << i;
  }
}

TEST(SingleCameraNormalization, AcceptsStrongPerspectiveForeshortening)
{
  auto hand = open_hand();
  const double palm_scale = demo::norm(hand[9] - hand[0]);
  const demo::Vec3 distal_direction = demo::normalized(hand[8] - hand[7]);
  hand[8] = hand[7] + distal_direction * (0.015 * palm_scale);

  EXPECT_NO_THROW(demo::normalize_single_camera_landmarks(hand, 0.35));
}

TEST(SingleCameraNormalization, AcceptsForeshortenedPalmWithVisiblePalmWidth)
{
  auto hand = open_hand();

  // The palm points towards the camera while the index finger remains
  // visible across the image plane. This produces the 5->6 / 0->9 ratio
  // reported by the real camera (approximately 1.67).
  hand[9].y = 0.024;

  EXPECT_NO_THROW(demo::normalize_single_camera_landmarks(hand, 0.35));
}

TEST(SingleCameraNormalization, RejectsCollapsedBone)
{
  auto hand = open_hand();
  hand[8] = hand[7];

  EXPECT_THROW(
    demo::normalize_single_camera_landmarks(hand, 0.35),
    std::runtime_error);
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

TEST(AdaptiveOptimizer, BuildsThreeMappedBoneVectorsForEveryFinger)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::AdaptiveOptimizerAnalytical optimizer(
    limits, kRightUrdf, "right");
  const auto landmarks = open_hand();
  const auto target = optimizer.make_target(landmarks);

  for (std::size_t finger = 0; finger < demo::kFingerCount; ++finger) {
    for (std::size_t segment = 0;
      segment < demo::kFingerSegmentCount; ++segment)
    {
      const demo::Vec3 actual = target.segment_direction[finger][segment];
      EXPECT_NEAR(demo::norm(actual), 1.0, 1e-12);
    }
  }
}

TEST(AdaptiveOptimizer, UsesUrdfPalmFrameForRegularFingerVectors)
{
  for (const auto & hand : {std::string("right"), std::string("left")}) {
    const char * urdf = hand == "left" ? kLeftUrdf : kRightUrdf;
    demo::AdaptiveOptimizerAnalytical optimizer(
      demo::load_dg5f_joint_limits(urdf, hand), urdf, hand);
    const auto landmarks = open_hand();
    const auto target = optimizer.make_target(landmarks);

    const demo::Vec3 forward = demo::normalized(
      neutral_finger_mcp(urdf, hand, 2));
    const demo::Vec3 lateral_raw =
      neutral_finger_mcp(urdf, hand, 1) -
      neutral_finger_mcp(urdf, hand, 4);
    const demo::Vec3 lateral = demo::normalized(
      demo::project_to_plane(lateral_raw, forward));
    const demo::Vec3 normal = demo::normalized(demo::cross(lateral, forward));

    const auto & ids = demo::kFingerLandmarks[1];
    const demo::Vec3 human = landmarks[ids[1]] - landmarks[ids[0]];
    const demo::Vec3 expected = demo::normalized(
      lateral * human.x + forward * human.y - normal * human.z);
    const demo::Vec3 actual = target.segment_direction[1][0];

    EXPECT_NEAR(actual.x, expected.x, 1e-12) << hand;
    EXPECT_NEAR(actual.y, expected.y, 1e-12) << hand;
    EXPECT_NEAR(actual.z, expected.z, 1e-12) << hand;
  }
}

TEST(AdaptiveOptimizer, BentFingerPrimarilyMovesItsOwnJointVector)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::AdaptiveOptimizerConfig config;
  config.norm_delta = 0.01;
  config.maximum_evaluations = 100;

  demo::AdaptiveOptimizerAnalytical open_optimizer(
    limits, kRightUrdf, "right", config);
  const auto open_result = open_optimizer.optimize(
    open_optimizer.make_target(open_hand()));

  for (std::size_t finger = 0; finger < demo::kFingerCount; ++finger) {
    demo::AdaptiveOptimizerAnalytical bent_optimizer(
      limits, kRightUrdf, "right", config);
    const auto bent_result = bent_optimizer.optimize(
      bent_optimizer.make_target(bend_finger(open_hand(), finger)));

    std::array<double, demo::kFingerCount> block_change{};
    for (std::size_t block = 0; block < block_change.size(); ++block) {
      for (std::size_t joint = 0; joint < 4; ++joint) {
        const std::size_t index = block * 4 + joint;
        block_change[block] += std::abs(
          bent_result[index] - open_result[index]);
      }
    }
    double other_max = 0.0;
    for (std::size_t block = 0; block < block_change.size(); ++block) {
      if (block != finger) {
        other_max = std::max(other_max, block_change[block]);
      }
    }
    EXPECT_GT(block_change[finger], 0.05) << "finger " << finger;
    EXPECT_GT(block_change[finger], other_max) << "finger " << finger;
  }
}

TEST(AdaptiveOptimizer, CurlTowardCameraUsesForwardFlexion)
{
  const auto limits = demo::load_dg5f_joint_limits(kRightUrdf, "right");
  demo::AdaptiveOptimizerConfig config;
  config.norm_delta = 0.01;
  config.maximum_evaluations = 100;
  demo::AdaptiveOptimizerAnalytical optimizer(
    limits, kRightUrdf, "right", config);

  const auto result = optimizer.optimize(
    optimizer.make_target(bend_finger(open_hand(), 1)));

  EXPECT_GT(result[6] + result[7], 0.05);
}

TEST(AdaptiveOptimizer, PreventsDistalJointsFromBendingBackward)
{
  demo::AdaptiveOptimizerConfig config;
  config.norm_delta = 0.01;
  config.maximum_evaluations = 100;

  for (const auto & hand : {std::string("right"), std::string("left")}) {
    const char * urdf = hand == "left" ? kLeftUrdf : kRightUrdf;
    for (std::size_t bent_finger = 0;
      bent_finger < demo::kFingerCount; ++bent_finger)
    {
      demo::AdaptiveOptimizerAnalytical optimizer(
        demo::load_dg5f_joint_limits(urdf, hand), urdf, hand, config);
      const auto result = optimizer.optimize(
        optimizer.make_target(hyperextend_finger(open_hand(), bent_finger)));

      for (std::size_t finger = 0; finger < demo::kFingerCount; ++finger) {
        for (std::size_t joint = 2; joint < 4; ++joint) {
          const double angle = result[finger * 4 + joint];
          if (hand == "left" && finger == 0) {
            EXPECT_LE(angle, 1e-9);
          } else {
            EXPECT_GE(angle, -1e-9);
          }
        }
      }
    }
  }
}

TEST(AdaptiveOptimizer, ThumbCurlUsesThumbFlexionPlaneOnBothHands)
{
  demo::AdaptiveOptimizerConfig config;
  config.norm_delta = 0.01;
  config.maximum_evaluations = 100;

  demo::AdaptiveOptimizerAnalytical right(
    demo::load_dg5f_joint_limits(kRightUrdf, "right"),
    kRightUrdf, "right", config);
  const auto right_result = right.optimize(
    right.make_target(bend_finger(open_hand(), 0)));
  EXPECT_GT(right_result[2], 0.05);
  EXPECT_GT(right_result[3], 0.05);

  demo::AdaptiveOptimizerAnalytical left(
    demo::load_dg5f_joint_limits(kLeftUrdf, "left"),
    kLeftUrdf, "left", config);
  const auto left_result = left.optimize(
    left.make_target(bend_finger(open_hand(), 0)));
  EXPECT_LT(left_result[2], -0.05);
  EXPECT_LT(left_result[3], -0.05);
}

TEST(AdaptiveOptimizer, PinkyCupUsesDedicatedPalmJoint)
{
  demo::AdaptiveOptimizerConfig config;
  config.norm_delta = 0.01;
  config.maximum_evaluations = 100;

  demo::AdaptiveOptimizerAnalytical right(
    demo::load_dg5f_joint_limits(kRightUrdf, "right"),
    kRightUrdf, "right", config);
  const auto right_result = right.optimize(
    right.make_target(cup_pinky(open_hand())));
  EXPECT_GT(right_result[16], 0.05);

  demo::AdaptiveOptimizerAnalytical left(
    demo::load_dg5f_joint_limits(kLeftUrdf, "left"),
    kLeftUrdf, "left", config);
  const auto left_result = left.optimize(
    left.make_target(cup_pinky(open_hand())));
  EXPECT_LT(left_result[16], -0.05);
}

TEST(AdaptiveOptimizer, PinkyCurlPrimarilyUsesItsFlexionJoints)
{
  demo::AdaptiveOptimizerConfig config;
  config.norm_delta = 0.01;
  config.maximum_evaluations = 100;
  demo::AdaptiveOptimizerAnalytical optimizer(
    demo::load_dg5f_joint_limits(kRightUrdf, "right"),
    kRightUrdf, "right", config);

  const auto result = optimizer.optimize(
    optimizer.make_target(bend_finger(open_hand(), 4)));

  EXPECT_GT(result[18], 0.05);
  EXPECT_GT(result[19], 0.05);
  EXPECT_LT(std::abs(result[16]), 0.2);
  EXPECT_LT(std::abs(result[17]), 0.2);
}

TEST(AdaptiveOptimizer, RejectsNegativeHyperextensionLimit)
{
  demo::AdaptiveOptimizerConfig config;
  config.maximum_hyperextension = -0.01;
  EXPECT_THROW(
    demo::AdaptiveOptimizerAnalytical(
      demo::load_dg5f_joint_limits(kRightUrdf, "right"),
      kRightUrdf,
      "right",
      config),
    std::invalid_argument);
}

TEST(AdaptiveOptimizer, PinchDistanceEnablesTipPositionTerm)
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

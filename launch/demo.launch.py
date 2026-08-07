"""Unified entry point for DG5F hardware and Gazebo operation."""

import importlib.util
import os

from ament_index_python.packages import (
    PackageNotFoundError,
    get_package_prefix,
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def typed_argument(name, value_type):
    return ParameterValue(LaunchConfiguration(name), value_type=value_type)


def argument_value(context, name):
    return LaunchConfiguration(name).perform(context).strip()


def boolean_value(context, name):
    value = argument_value(context, name).lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be true or false, got: {value}")


def camera_node():
    return Node(
        package="demo",
        executable="mediapipe_node.py",
        name="mediapipe_node",
        output="screen",
        parameters=[{
            "use_camera_topic": typed_argument("use_camera_topic", bool),
            "camera_id": typed_argument("camera_id", int),
            "image_topic": LaunchConfiguration("image_topic"),
            "show_gui": typed_argument("show_gui", bool),
            "num_hands": typed_argument("num_hands", int),
            "min_hand_detection_confidence": typed_argument(
                "min_hand_detection_confidence", float
            ),
            "min_hand_presence_confidence": typed_argument(
                "min_hand_presence_confidence", float
            ),
            "min_tracking_confidence": typed_argument(
                "min_tracking_confidence", float
            ),
            "enable_landmark_smoothing": typed_argument(
                "enable_landmark_smoothing", bool
            ),
            "landmark_smoothing_alpha": typed_argument(
                "landmark_smoothing_alpha", float
            ),
            "occlusion_threshold": typed_argument(
                "occlusion_threshold", float
            ),
            "max_finger_jump_ratio": typed_argument(
                "max_finger_jump_ratio", float
            ),
            "draw_palm_coordinate_system": typed_argument(
                "draw_palm_coordinate_system", bool
            ),
        }],
    )


def retarget_parameters():
    return {
        "retarget_mode": LaunchConfiguration("retarget_mode"),
        "relative_depth_scale": typed_argument("relative_depth_scale", float),
        "filter_min_cutoff": typed_argument("filter_min_cutoff", float),
        "filter_beta": typed_argument("filter_beta", float),
        "optimizer.norm_delta": typed_argument("optimizer_norm_delta", float),
        "optimizer.direction_weight": typed_argument(
            "optimizer_direction_weight", float
        ),
        "optimizer.position_weight": typed_argument(
            "optimizer_position_weight", float
        ),
        "optimizer.full_hand_weight": typed_argument(
            "optimizer_full_hand_weight", float
        ),
        "optimizer.maximum_evaluations": typed_argument(
            "optimizer_maximum_evaluations", int
        ),
        "optimizer.pinch_distance_near_cm": typed_argument(
            "pinch_distance_near_cm", float
        ),
        "optimizer.pinch_distance_far_cm": typed_argument(
            "pinch_distance_far_cm", float
        ),
        "optimizer.maximum_tip_mix": typed_argument("maximum_tip_mix", float),
        "optimizer.thumb_specialization_weight": typed_argument(
            "thumb_specialization_weight", float
        ),
        "optimizer.pinky_specialization_weight": typed_argument(
            "pinky_specialization_weight", float
        ),
        "optimizer.maximum_hyperextension": typed_argument(
            "maximum_hyperextension", float
        ),
    }


def position_node(hand, package_share, simulated):
    parameters = retarget_parameters()
    if simulated:
        parameters.update({
            "world_landmarks_topic": f"/{hand}_hand_world_landmarks",
            "image_landmarks_topic": f"/{hand}_hand_image_landmarks",
            "target_joint_topic": f"/{hand}_target_joint",
            "hand_type": hand,
            "urdf_path": os.path.join(
                package_share, "urdf", f"dg5f_{hand}.urdf"
            ),
        })
        node_name = f"position_to_angles_{hand}"
    else:
        parameters.update({
            "world_landmarks_topic": LaunchConfiguration(
                "retarget_world_landmarks_topic"
            ),
            "image_landmarks_topic": LaunchConfiguration(
                "retarget_image_landmarks_topic"
            ),
            "target_joint_topic": "/target_joint",
            "hand_type": LaunchConfiguration("hand_type"),
            "urdf_path": LaunchConfiguration("urdf_path"),
        })
        node_name = "position_to_angles"

    return Node(
        package="demo",
        executable="position_to_angles",
        name=node_name,
        output="screen",
        parameters=[parameters],
    )


def hardware_actions(package_share):
    require_mediapipe()
    return [
        camera_node(),
        position_node("right", package_share, simulated=False),
        Node(
            package="demo",
            executable="hand_driver",
            name="hand_driver",
            output="screen",
            parameters=[{
                "dry_run": typed_argument("dry_run", bool),
                "ip": LaunchConfiguration("hand_ip"),
                "hand_type": LaunchConfiguration("hand_type"),
                "urdf_path": LaunchConfiguration("urdf_path"),
                "max_command_velocity": typed_argument(
                    "max_command_velocity", float
                ),
            }],
        ),
    ]


def require_gazebo_packages():
    required = (
        "controller_manager",
        "gz_ros2_control",
        "robot_state_publisher",
        "ros_gz_sim",
        "xacro",
    )
    missing = []
    for package in required:
        try:
            get_package_prefix(package)
        except PackageNotFoundError:
            missing.append(package)

    if missing:
        names = ", ".join(missing)
        raise RuntimeError(
            "Gazebo 模式缺少 ROS 依赖: " + names + ". "
            "请在工作空间根目录运行: "
            "rosdep install --from-paths src --ignore-src -r -y"
        )


def require_mediapipe():
    if importlib.util.find_spec("mediapipe") is None:
        raise RuntimeError(
            "缺少 Python 模块 mediapipe. 请运行: "
            "python3 -m pip install mediapipe"
        )


def gazebo_actions(context, package_share):
    require_gazebo_packages()

    headless = boolean_value(context, "headless")
    demo_motion = boolean_value(context, "demo_motion")
    world = os.path.join(package_share, "config", "dg5f_world.sdf")
    model = os.path.join(package_share, "urdf", "dg5f_both_gazebo.xacro")
    controllers = os.path.join(
        package_share, "config", "dg5f_both_gazebo_controller.yaml"
    )
    robot_description = {
        "robot_description": ParameterValue(
            Command([FindExecutable(name="xacro"), " ", model]),
            value_type=str,
        )
    }
    gz_args = f"-r {'-s ' if headless else ''}{world} -v 2"

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("ros_gz_sim"),
                "launch",
                "gz_sim.launch.py",
            )
        ),
        launch_arguments={
            "gz_args": gz_args,
            "on_exit_shutdown": "true",
        }.items(),
    )
    state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[robot_description, {"use_sim_time": True}],
    )
    spawn_model = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-topic", "/robot_description",
            "-name", "dg5f_both",
            "-x", "0.0", "-y", "0.0", "-z", "0.0",
        ],
    )
    spawn_joint_states = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager-timeout", "60",
        ],
    )
    spawn_trajectory = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "joint_trajectory_controller",
            "--controller-manager-timeout", "60",
            "--param-file", controllers,
        ],
    )
    gazebo_control = Node(
        package="demo",
        executable="dg5f_gazebo.py",
        name="dg5f_gazebo",
        output="screen",
        parameters=[{
            "demo_motion": demo_motion,
            "use_sim_time": True,
        }],
    )

    actions = [
        gazebo,
        state_publisher,
        spawn_model,
        RegisterEventHandler(
            OnProcessExit(target_action=spawn_model, on_exit=[spawn_joint_states])
        ),
        RegisterEventHandler(
            OnProcessExit(
                target_action=spawn_joint_states,
                on_exit=[spawn_trajectory],
            )
        ),
        RegisterEventHandler(
            OnProcessExit(
                target_action=spawn_trajectory,
                on_exit=[gazebo_control],
            )
        ),
    ]
    if not demo_motion:
        require_mediapipe()
        actions.extend([
            camera_node(),
            position_node("left", package_share, simulated=True),
            position_node("right", package_share, simulated=True),
        ])
    return actions


def launch_setup(context):
    mode = argument_value(context, "mode").lower()
    aliases = {"real": "hardware", "sim": "gazebo"}
    mode = aliases.get(mode, mode)
    if mode not in {"hardware", "gazebo"}:
        raise RuntimeError(
            f"mode must be hardware or gazebo, got: {mode}"
        )

    package_share = get_package_share_directory("demo")
    if mode == "hardware":
        return hardware_actions(package_share)
    return gazebo_actions(context, package_share)


def launch_argument(name, default, description=""):
    return DeclareLaunchArgument(
        name,
        default_value=default,
        description=description,
    )


def generate_launch_description():
    return LaunchDescription([
        launch_argument(
            "mode", "hardware", "Run hardware or gazebo mode."
        ),
        launch_argument("use_camera_topic", "false"),
        launch_argument("camera_id", "0"),
        launch_argument("image_topic", "/front_camera/image_raw"),
        launch_argument("show_gui", "true"),
        launch_argument("num_hands", "2"),
        launch_argument("min_hand_detection_confidence", "0.5"),
        launch_argument("min_hand_presence_confidence", "0.5"),
        launch_argument("min_tracking_confidence", "0.5"),
        launch_argument("enable_landmark_smoothing", "true"),
        launch_argument("landmark_smoothing_alpha", "0.45"),
        launch_argument("occlusion_threshold", "0.45"),
        launch_argument("max_finger_jump_ratio", "0.16"),
        launch_argument("draw_palm_coordinate_system", "true"),
        launch_argument(
            "retarget_world_landmarks_topic",
            "/right_hand_world_landmarks",
        ),
        launch_argument(
            "retarget_image_landmarks_topic",
            "/right_hand_image_landmarks",
        ),
        launch_argument("dry_run", "true"),
        launch_argument("hand_ip", "169.254.186.72"),
        launch_argument("hand_type", "right"),
        launch_argument("max_command_velocity", "0.35"),
        launch_argument("retarget_mode", "adaptive_analytical"),
        launch_argument("relative_depth_scale", "0.35"),
        launch_argument("filter_min_cutoff", "1.2"),
        launch_argument("filter_beta", "0.08"),
        launch_argument("optimizer_norm_delta", "0.06"),
        launch_argument("optimizer_direction_weight", "10.0"),
        launch_argument("optimizer_position_weight", "1.0"),
        launch_argument("optimizer_full_hand_weight", "1.0"),
        launch_argument("optimizer_maximum_evaluations", "50"),
        launch_argument("pinch_distance_near_cm", "2.0"),
        launch_argument("pinch_distance_far_cm", "4.0"),
        launch_argument("maximum_tip_mix", "0.7"),
        launch_argument("thumb_specialization_weight", "4.0"),
        launch_argument("pinky_specialization_weight", "4.0"),
        launch_argument("maximum_hyperextension", "0.0"),
        launch_argument(
            "urdf_path",
            [
                get_package_share_directory("demo"),
                "/urdf/dg5f_right.urdf",
            ],
        ),
        launch_argument("headless", "false"),
        launch_argument("demo_motion", "false"),
        OpaqueFunction(function=launch_setup),
    ])

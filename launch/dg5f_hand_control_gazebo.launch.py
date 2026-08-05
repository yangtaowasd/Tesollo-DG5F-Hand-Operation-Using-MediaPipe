"""Run MediaPipe retargeting for both hands and control both Gazebo models."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def position_to_angles(
    hand,
    package_share,
    retarget_mode,
    depth_scale,
    maximum_hyperextension,
    thumb_specialization_weight,
    pinky_specialization_weight,
):
    return Node(
        package="demo",
        executable="position_to_angles",
        name=f"position_to_angles_{hand}",
        parameters=[{
            "retarget_mode": retarget_mode,
            "world_landmarks_topic": f"/{hand}_hand_world_landmarks",
            "image_landmarks_topic": f"/{hand}_hand_image_landmarks",
            "target_joint_topic": f"/{hand}_target_joint",
            "hand_type": hand,
            "urdf_path": PathJoinSubstitution(
                [package_share, "urdf", f"dg5f_{hand}.urdf"]
            ),
            "relative_depth_scale": ParameterValue(depth_scale, value_type=float),
            "optimizer.maximum_hyperextension": ParameterValue(
                maximum_hyperextension, value_type=float
            ),
            "optimizer.thumb_specialization_weight": ParameterValue(
                thumb_specialization_weight, value_type=float
            ),
            "optimizer.pinky_specialization_weight": ParameterValue(
                pinky_specialization_weight, value_type=float
            ),
        }],
        output="screen",
    )


def generate_launch_description():
    package_share = FindPackageShare("demo")
    use_camera_topic = LaunchConfiguration("use_camera_topic")
    camera_id = LaunchConfiguration("camera_id")
    image_topic = LaunchConfiguration("image_topic")
    show_camera = LaunchConfiguration("show_camera")
    headless = LaunchConfiguration("headless")
    retarget_mode = LaunchConfiguration("retarget_mode")
    depth_scale = LaunchConfiguration("relative_depth_scale")
    maximum_hyperextension = LaunchConfiguration("maximum_hyperextension")
    thumb_specialization_weight = LaunchConfiguration(
        "thumb_specialization_weight"
    )
    pinky_specialization_weight = LaunchConfiguration(
        "pinky_specialization_weight"
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [package_share, "dg5f_both_gazebo.launch.py"]
            )
        ),
        launch_arguments={
            "headless": headless,
            "demo_motion": "false",
        }.items(),
    )
    camera = Node(
        package="demo",
        executable="mediapipe_node.py",
        name="mediapipe_node",
        parameters=[{
            "use_camera_topic": ParameterValue(use_camera_topic, value_type=bool),
            "camera_id": ParameterValue(camera_id, value_type=int),
            "image_topic": image_topic,
            "show_gui": ParameterValue(show_camera, value_type=bool),
            "num_hands": 2,
        }],
        output="screen",
    )
    bridge = Node(
        package="demo",
        executable="dg5f_gazebo_bridge.py",
        name="dg5f_gazebo_bridge",
        output="screen",
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_camera_topic", default_value="false"),
        DeclareLaunchArgument("camera_id", default_value="0"),
        DeclareLaunchArgument("image_topic", default_value="/front_camera/image_raw"),
        DeclareLaunchArgument("show_camera", default_value="true"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument(
            "retarget_mode", default_value="adaptive_analytical"
        ),
        DeclareLaunchArgument("relative_depth_scale", default_value="0.35"),
        DeclareLaunchArgument("maximum_hyperextension", default_value="0.0"),
        DeclareLaunchArgument(
            "thumb_specialization_weight", default_value="4.0"
        ),
        DeclareLaunchArgument(
            "pinky_specialization_weight", default_value="4.0"
        ),
        gazebo,
        camera,
        position_to_angles(
            "left", package_share, retarget_mode, depth_scale,
            maximum_hyperextension, thumb_specialization_weight,
            pinky_specialization_weight
        ),
        position_to_angles(
            "right", package_share, retarget_mode, depth_scale,
            maximum_hyperextension, thumb_specialization_weight,
            pinky_specialization_weight
        ),
        bridge,
    ])

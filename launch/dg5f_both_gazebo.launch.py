"""Launch the imported left and right DG5F models in Gazebo Sim."""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    RegisterEventHandler,
    Shutdown,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("demo")
    world = PathJoinSubstitution([package_share, "config", "dg5f_world.sdf"])
    model = PathJoinSubstitution([package_share, "urdf", "dg5f_both_gazebo.xacro"])
    controllers = PathJoinSubstitution(
        [package_share, "config", "dg5f_both_gazebo_controller.yaml"]
    )
    robot_description = {
        "robot_description": ParameterValue(
            Command([FindExecutable(name="xacro"), " ", model]), value_type=str
        )
    }

    headless = LaunchConfiguration("headless")
    demo_motion = LaunchConfiguration("demo_motion")
    gazebo_launch = PathJoinSubstitution(
        [FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"]
    )

    gazebo_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={
            "gz_args": ["-r -s ", world, " -v 2"],
            "on_exit_shutdown": "true",
        }.items(),
    )
    gazebo_gui = ExecuteProcess(
        cmd=["ign", "gazebo", "-g", "-v", "2"],
        condition=UnlessCondition(headless),
        output="screen",
        on_exit=Shutdown(reason="Gazebo GUI closed"),
    )

    state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[robot_description, {"use_sim_time": True}],
        output="screen",
    )
    spawn_model = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-topic", "/robot_description",
            "-name", "dg5f_both",
            "-x", "0.0", "-y", "0.0", "-z", "0.0",
        ],
        output="screen",
    )
    spawn_joint_states = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager-timeout", "60",
        ],
        output="screen",
    )
    spawn_trajectory = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_trajectory_controller",
            "--controller-manager-timeout", "60",
            "--param-file", controllers,
        ],
        output="screen",
    )
    motion_demo = Node(
        package="demo",
        executable="dg5f_gazebo_demo.py",
        condition=IfCondition(demo_motion),
        output="screen",
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "headless", default_value="false",
            description="Run only the Gazebo server without its GUI.",
        ),
        DeclareLaunchArgument(
            "demo_motion", default_value="false",
            description="Cycle both simulated hands between open and closed poses.",
        ),
        gazebo_server,
        gazebo_gui,
        state_publisher,
        spawn_model,
        RegisterEventHandler(
            OnProcessExit(target_action=spawn_model, on_exit=[spawn_joint_states])
        ),
        RegisterEventHandler(
            OnProcessExit(target_action=spawn_joint_states, on_exit=[spawn_trajectory])
        ),
        RegisterEventHandler(
            OnProcessExit(target_action=spawn_trajectory, on_exit=[motion_demo])
        ),
    ])

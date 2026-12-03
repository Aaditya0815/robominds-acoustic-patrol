import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("robominds_patrol")
    ros_gz_share = get_package_share_directory("ros_gz_sim")

    worlds_dir = os.path.join(pkg_share, "worlds")
    urdf_path = os.path.join(pkg_share, "urdf", "robominds_rover.urdf")
    rviz_path = os.path.join(pkg_share, "rviz", "robominds_patrol.rviz")

    with open(urdf_path, "r") as f:
        robot_desc = f.read()

    project_root_arg = DeclareLaunchArgument(
        "project_root",
        default_value="/media/aaditya/Geonix PowerShell S4 - PHDD/Aaaaaaaa",
        description="Path to RoboMinds repository containing dataset/ and results/best_model.pt",
    )
    use_live_mic_arg = DeclareLaunchArgument(
        "use_live_mic",
        default_value="false",
        description="Set true to record live laptop microphone audio at each station",
    )
    headless_arg = DeclareLaunchArgument(
        "headless",
        default_value="false",
        description="Set true to run Gazebo server only without GUI/RViz2",
    )

    set_ign_res = SetEnvironmentVariable(
        name="IGN_GAZEBO_RESOURCE_PATH",
        value=os.pathsep.join([worlds_dir, os.environ.get("IGN_GAZEBO_RESOURCE_PATH", "")]),
    )
    set_gz_res = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=os.pathsep.join([worlds_dir, os.environ.get("GZ_SIM_RESOURCE_PATH", "")]),
    )

    gz_args = PythonExpression([
        "'-s -r industrial_plant.sdf' if '", LaunchConfiguration("headless"), "' == 'true' else '-r industrial_plant.sdf'"
    ])

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_share, "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": gz_args}.items(),
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        ],
        output="screen",
    )

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_desc, "use_sim_time": True}],
        output="screen",
    )

    acoustic_listener = Node(
        package="robominds_patrol",
        executable="acoustic_listener",
        parameters=[{
            "project_root": LaunchConfiguration("project_root"),
            "use_live_mic": LaunchConfiguration("use_live_mic"),
            "use_sim_time": True,
        }],
        output="screen",
    )

    fault_classifier = Node(
        package="robominds_patrol",
        executable="fault_classifier",
        parameters=[{
            "project_root": LaunchConfiguration("project_root"),
            "use_gpu": True,
            "use_sim_time": True,
        }],
        output="screen",
    )

    patrol_coordinator = Node(
        package="robominds_patrol",
        executable="patrol_coordinator",
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", rviz_path],
        parameters=[{"use_sim_time": True}],
        condition=UnlessCondition(LaunchConfiguration("headless")),
        output="screen",
    )

    return LaunchDescription([
        project_root_arg,
        use_live_mic_arg,
        headless_arg,
        set_ign_res,
        set_gz_res,
        gz_sim,
        bridge,
        rsp,
        acoustic_listener,
        fault_classifier,
        patrol_coordinator,
        rviz,
    ])

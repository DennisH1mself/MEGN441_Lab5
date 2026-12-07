from launch import LaunchDescription
from launch.actions import (
    EmitEvent,
    IncludeLaunchDescription,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    camera_launch = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        PathJoinSubstitution([
            FindPackageShare('rosbot'), 'launch', 'sensors_launch.py',
        ]),
    ))
    arm_launch = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        PathJoinSubstitution([
            FindPackageShare('rosbot_arm'), 'launch', 'arm_launch.py',
        ]),
    ))
    workflow = Node(
        package='rosbot_pick_place',
        executable='pick_place',
        name='pick_place',
        output='screen',
    )
    stop_after_workflow = RegisterEventHandler(OnProcessExit(
        target_action=workflow,
        on_exit=[EmitEvent(event=Shutdown(reason='Pick and place cycle exited'))],
    ))

    return LaunchDescription([
        stop_after_workflow, camera_launch, arm_launch, workflow,
    ])

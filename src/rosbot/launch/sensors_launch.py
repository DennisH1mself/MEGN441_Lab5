from ament_index_python.packages import get_package_share_directory
import launch
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
import os
def generate_launch_description():
    # Find the location of the package on your computer
    camera_pkg_path = get_package_share_directory('orbbec_camera')

    camera_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(camera_pkg_path, 'launch/dabai_dcw.launch.py')),
            launch_arguments = {"camera_name": "depth_cam", "publish_tf": "true"}.items()
    )

    return launch.LaunchDescription([
        camera_launch,
    ])


if __name__ == '__main__':
    # Create a LaunchDescription object
    ld = generate_launch_description()

    ls = launch.LaunchService()
    ls.include_launch_description(ld)
    ls.run()

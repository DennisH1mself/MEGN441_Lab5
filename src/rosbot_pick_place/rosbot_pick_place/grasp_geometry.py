from math import acos, atan2, cos, degrees, isfinite, radians, sin, sqrt

import cv2
import numpy as np
from rosbot_arm.ik_node import inverse_kinematics, l0, l1, l2, l3, tool_link
from rosbot_msgs.action import Move


MIN_GRASP_HEIGHT = 0.025
MAX_GRASP_HEIGHT = 0.12
MIN_GRASP_X = 0.17
MIN_APPROACH_HEIGHT = 0.08
MIN_GRASP_PITCH_DEG = 80.0
MAX_GRASP_PITCH_DEG = 90.0
REACH_HINT_MARGIN = 0.005

# JetRover depth_camera.urdf.xacro mount measured from link4, in meters.
CAMERA_FORWARD_OFFSET = 0.050706
CAMERA_MOUNT_DISTANCE = 0.050538 + 0.014475


def _camera_calibration(camera_info):
    intrinsics = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(camera_info.d, dtype=np.float64)
    if (not np.isfinite(intrinsics).all() or not np.isfinite(distortion).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0):
        raise ValueError('CameraInfo is missing valid camera calibration')
    coefficient_count = {'plumb_bob': 5, 'rational_polynomial': 8}
    if distortion.size and distortion.size != coefficient_count.get(camera_info.distortion_model):
        raise ValueError(f'Unsupported camera distortion model: {camera_info.distortion_model}')
    return intrinsics, distortion if distortion.size else None


def _photo_geometry(photo_pose):
    if photo_pose.pitch != -90.0:
        raise ValueError('Grasp projection requires the downward photo pose')
    yaw = atan2(photo_pose.y, photo_pose.x)
    forward = np.array([cos(yaw), sin(yaw)])
    left = np.array([-sin(yaw), cos(yaw)])
    camera_center = np.array([photo_pose.x, photo_pose.y]) + CAMERA_FORWARD_OFFSET * forward
    camera_height = photo_pose.z + l3 + tool_link - CAMERA_MOUNT_DISTANCE
    # Image right points robot-right and image down points back.
    optical_to_arm = np.column_stack((-left, -forward))
    return camera_center, optical_to_arm, camera_height


def reachable_grasp_pixels(camera_info, photo_pose) -> list[list[int]]:
    """Project an approximate low-grasp workspace for guidance during detection."""
    if camera_info.width < 2 or camera_info.height < 2:
        return []
    intrinsics, distortion = _camera_calibration(camera_info)
    camera_center, optical_to_arm, camera_height = _photo_geometry(photo_pose)
    camera_to_grasp = camera_height - MIN_GRASP_HEIGHT
    if camera_to_grasp <= 0:
        raise ValueError('The pickup plane must be below the camera')

    wrist_height = MIN_APPROACH_HEIGHT - l0 + l3 + tool_link
    reach = sqrt((l1 + l2 - REACH_HINT_MARGIN)**2 - wrist_height**2)
    sweep = acos((MIN_GRASP_X + REACH_HINT_MARGIN) / reach)
    angles = np.linspace(-sweep, sweep, 9)
    arm_points = reach * np.column_stack((np.cos(angles), np.sin(angles)))
    optical_xy = (arm_points - camera_center) @ optical_to_arm / camera_to_grasp
    rays = np.column_stack((optical_xy, np.ones(len(optical_xy))))
    right, bottom = camera_info.width - 1, camera_info.height - 1
    frame = np.array([(0, 0), (right, 0), (right, bottom), (0, bottom)], dtype=np.float32)
    try:
        pixels, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), intrinsics, distortion)
        if not np.isfinite(pixels).all():
            raise ValueError('Could not project a valid pickup region')
        boundary = cv2.convexHull(pixels.astype(np.float32))
        area, clipped = cv2.intersectConvexConvex(frame, boundary)
    except cv2.error as error:
        raise ValueError('CameraInfo could not project the pickup region') from error
    if area <= 0 or clipped is None:
        return []
    rounded = np.rint(clipped.reshape(-1, 2)).astype(int).tolist()
    polygon = [list(vertex) for vertex in dict.fromkeys(map(tuple, rounded))]
    return polygon if len(polygon) >= 3 else []


def project_grasp(camera_info, photo_pose, center_x, center_y, angle_deg, height_m,
                  grasp_pitch_deg=MAX_GRASP_PITCH_DEG):
    """Map a raw color pixel and across-jaws angle to the arm's pickup plane."""
    measurements = (center_x, center_y, angle_deg, height_m)
    if not all(isfinite(value) for value in measurements):
        raise ValueError('Grasp coordinates, angle and height must be finite')
    if not (0 <= center_x < camera_info.width and 0 <= center_y < camera_info.height):
        raise ValueError('Grasp center is outside the camera image')
    if not MIN_GRASP_HEIGHT <= height_m <= MAX_GRASP_HEIGHT:
        raise ValueError('Grasp height is outside the configured pickup range')
    if not MIN_GRASP_PITCH_DEG <= grasp_pitch_deg <= MAX_GRASP_PITCH_DEG:
        raise ValueError('Grasp pitch must be between 80 and 90 degrees downward')
    intrinsics, distortion = _camera_calibration(camera_info)

    image_angle = radians(angle_deg % 180.0)
    pixels = np.array([[[center_x, center_y]],
                       [[center_x + cos(image_angle), center_y + sin(image_angle)]]],
                      dtype=np.float64)
    try:
        rays = cv2.undistortPoints(pixels, intrinsics, distortion)
    except cv2.error as error:
        raise ValueError('CameraInfo could not project the grasp point') from error

    camera_center, optical_to_arm, camera_height = _photo_geometry(photo_pose)
    camera_to_grasp = camera_height - height_m
    if camera_to_grasp <= 0:
        raise ValueError('The pickup plane must be below the camera')

    center, across = camera_to_grasp * (rays.reshape(2, 2) @ optical_to_arm.T)
    x, y = camera_center + center
    jaw_x, jaw_y = across - center
    if not np.isfinite((x, y, jaw_x, jaw_y)).all() or np.hypot(jaw_x, jaw_y) < 1e-9:
        raise ValueError('Could not project a valid grasp direction')
    if x < MIN_GRASP_X:
        raise ValueError('Grasp is too close to the robot body')

    # At roll zero the jaws point left. Gripper tilt foreshortens the
    # forward component of the jaw axis in the horizontal pickup plane.
    heading = atan2(jaw_y, jaw_x) - atan2(y, x)
    roll = degrees(atan2(cos(heading) / sin(radians(grasp_pitch_deg)), sin(heading)))
    roll = (roll + 90.0) % 180.0 - 90.0
    goal = Move.Goal(x=float(x), y=float(y), z=height_m, roll=roll, pitch=-float(grasp_pitch_deg))
    inverse_kinematics(goal)
    return goal

import json
from http import HTTPStatus
from http.client import HTTPException
from math import ceil, isfinite
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen
from uuid import uuid4

import cv2
import rclpy
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosbot_arm.ik_node import inverse_kinematics
from rosbot_msgs.action import Move
from sensor_msgs.msg import CameraInfo, Image

from rosbot_pick_place.grasp_geometry import (
    MAX_GRASP_HEIGHT,
    MAX_GRASP_PITCH_DEG,
    MIN_APPROACH_HEIGHT,
    MIN_GRASP_HEIGHT,
    MIN_GRASP_PITCH_DEG,
    project_grasp,
    reachable_grasp_pixels,
)


MAC_IP = '192.168.55.100'
IMAGE_TOPIC = '/depth_cam/color/image_raw'
CAMERA_INFO_TOPIC = '/depth_cam/color/camera_info'
MAX_GRASP_DIAMETER_MM = 50.0
MIN_APPROACH_CLEARANCE = 0.05
MAX_DETECTION_RESPONSE = 65536
MAX_SORT_ATTEMPTS = 20
MAX_ATTEMPTS_PER_PIECE = 3

# Arm coordinates: x, y, z in meters, roll and pitch in degrees.
PHOTO_POSE = (0.18, 0.0, 0.15, 0.0, -90.0)
LEFT_DROP_POSE = (0.0, 0.15, 0.18, 0.0, -90.0)
RIGHT_DROP_POSE = (0.0, -0.15, 0.18, 0.0, -90.0)


def checked_goal(name, pose):
    x, y, z, roll, pitch = pose
    goal = Move.Goal(x=x, y=y, z=z, roll=roll, pitch=pitch)
    try:
        inverse_kinematics(goal)
    except ValueError as error:
        raise ValueError(f'{name} pose: {error}') from error
    return goal


def plan_approach(pick, preferred_height):
    pick_elbow = inverse_kinematics(pick)[2]
    lowest = max(MIN_APPROACH_HEIGHT, pick.z + MIN_APPROACH_CLEARANCE)
    highest = max(lowest, preferred_height)
    steps = max(1, ceil((highest - lowest) / 0.005))
    for step in range(steps + 1):
        height = highest + (lowest - highest) * step / steps
        approach, midpoint = [
            Move.Goal(x=pick.x, y=pick.y, z=z, roll=pick.roll, pitch=pick.pitch)
            for z in (height, (height + pick.z) / 2)
        ]
        try:
            approach_elbow = inverse_kinematics(approach)[2]
            midpoint_elbow = inverse_kinematics(midpoint)[2]
        except ValueError:
            continue
        # Keep one elbow bend throughout the lowered approach.
        if approach_elbow * pick_elbow >= 0 and midpoint_elbow * pick_elbow >= 0:
            return approach
    raise ValueError(f'Target has no reachable pickup approach with at least '
                     f'{MIN_APPROACH_CLEARANCE * 100:.0f} cm of clearance')


def same_pick_area(box, previous):
    left, top, right, bottom = box
    old_left, old_top, old_right, old_bottom = previous
    overlap_width = max(0, min(right, old_right) - max(left, old_left) + 1)
    overlap_height = max(0, min(bottom, old_bottom) - max(top, old_top) + 1)
    intersection = overlap_width * overlap_height
    union = (right - left + 1) * (bottom - top + 1) + (
        old_right - old_left + 1) * (old_bottom - old_top + 1) - intersection
    return intersection >= 0.65 * union


class PickPlace(Node):
    def __init__(self):
        super().__init__('pick_place')
        self.arm = {name: ActionClient(self, Move, f'/{name}')
                    for name in ('move', 'pick_from_photo', 'place', 'stow')}
        self.bridge = CvBridge()
        self.camera_info = None
        self.create_subscription(
            CameraInfo, CAMERA_INFO_TOPIC, self.remember_camera_info, qos_profile_sensor_data)

    def run(self):
        photo = checked_goal('Photo', PHOTO_POSE)
        self.wait_until(
            lambda: all(client.server_is_ready() for client in self.arm.values())
            and self.count_subscribers('/joint_control') > 0
            and self.count_subscribers('/ros_robot_controller/bus_servo/set_state') > 0,
            'arm nodes and factory servo controller',
        )
        self.next_image()  # Check the camera stream before moving the arm.
        session_id = uuid4().hex
        attempted = []
        for attempts_completed in range(MAX_SORT_ATTEMPTS + 1):
            frame, camera_info, items = self.capture_scene(photo, session_id, attempts_completed)
            if not items:
                self.get_logger().info(f'No trash detected after {attempts_completed} attempts. Returning to stow.')
                self.arm_command('stow', Move.Goal())
                return
            if attempts_completed == MAX_SORT_ATTEMPTS:
                self.get_logger().warn(f'Reached the {MAX_SORT_ATTEMPTS}-attempt limit. Returning to stow.')
                self.arm_command('stow', Move.Goal())
                return

            for index, item in enumerate(items, start=1):
                try:
                    approach, pick, drop = self.plan_pick(frame, photo, camera_info, item)
                except ValueError as error:
                    self.get_logger().warn(f'Skipping detection {index} of {len(items)}. {error}')
                    continue
                box = item['bbox']
                previous_index, attempts = next(
                    ((i, count) for i, (previous, count) in enumerate(attempted)
                     if same_pick_area(box, previous)),
                    (None, 0),
                )
                if attempts >= MAX_ATTEMPTS_PER_PIECE:
                    self.get_logger().info(f'Skipping detection {index} after {attempts} attempts')
                    continue

                attempt = attempts + 1
                self.get_logger().info(
                    f'Picking detection {index} from the latest photo, attempt {attempt} of {MAX_ATTEMPTS_PER_PIECE}')
                self.arm_command('move', approach)
                self.arm_command('pick_from_photo', pick)
                side = 'left (recyclable)' if item['recyclable'] else 'right (trash)'
                self.get_logger().info(f'Dropping to the {side}')
                self.arm_command('place', drop)
                if previous_index is None:
                    attempted.append((box, attempt))
                else:
                    attempted[previous_index] = (box, attempt)
                break
            else:
                self.get_logger().info(
                    f'No reachable grasp with retries left after {attempts_completed} attempts. Returning to stow.')
                self.arm_command('stow', Move.Goal())
                return

    def capture_scene(self, photo, session_id, attempts_completed):
        self.get_logger().info(f'Moving to the camera pose for photo {attempts_completed + 1}')
        self.arm_command('move', photo)
        try:
            frame = self.next_image()
            items = self.upload_photo(frame, photo, session_id)
            if items:
                self.wait_until(
                    lambda: self.camera_calibration_matches(frame),
                    f'camera calibration matching {frame.width}x{frame.height} photo',
                    timeout=3.0,
                )
            return frame, self.camera_info, items
        except (OSError, ValueError, RuntimeError):
            self.get_logger().warn('Returning to stow before pickup')
            self.arm_command('stow', Move.Goal())
            raise

    def remember_camera_info(self, info):
        self.camera_info = info

    def camera_calibration_matches(self, frame):
        return (self.camera_info is not None
                and (self.camera_info.width, self.camera_info.height) == (frame.width, frame.height)
                and self.camera_info.header.frame_id == frame.header.frame_id)

    def plan_pick(self, frame, photo, camera_info, item):
        try:
            x, y = item['x'], item['y']
            xmin, ymin, xmax, ymax = item['bbox']
            angle = float(item['grasp_angle_deg'])
            pitch = float(item['grasp_pitch_deg'])
            diameter = float(item['grasp_diameter_mm'])
            height = float(item['grasp_height_mm'])
            recyclable = item['recyclable']
            label = ' '.join(item['label'].split())[:80]
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as error:
            raise ValueError('The computer returned an invalid trash detection') from error
        if (not all(type(value) is int for value in (x, y, xmin, ymin, xmax, ymax))
                or not (0 <= xmin <= x <= xmax < frame.width
                        and 0 <= ymin <= y <= ymax < frame.height)
                or type(recyclable) is not bool
                or not all(isfinite(value) for value in (angle, pitch, diameter, height))
                or not MIN_GRASP_PITCH_DEG <= pitch <= MAX_GRASP_PITCH_DEG
                or diameter <= 0 or not 0 <= height / 1000 <= MAX_GRASP_HEIGHT):
            raise ValueError('The detection has an invalid grasp point or dimensions')
        if diameter > MAX_GRASP_DIAMETER_MM:
            raise ValueError(f'The grasp is too wide for the gripper ({diameter:.0f} mm)')

        pick = project_grasp(
            camera_info, photo, x, y, angle, max(MIN_GRASP_HEIGHT, height / 1000),
            grasp_pitch_deg=pitch)
        approach = plan_approach(pick, photo.z)
        drop = checked_goal('Drop', LEFT_DROP_POSE if recyclable else RIGHT_DROP_POSE)
        self.get_logger().info(
            f'Grasping {label}, width {diameter:.0f} mm, wrist roll {pick.roll:.1f}°, pitch {pitch:.1f}° down, '
            f'approach height {approach.z * 100:.1f} cm')
        return approach, pick, drop

    def wait_until(self, ready, description, timeout=15.0):
        deadline = monotonic() + timeout
        while rclpy.ok():
            if ready():
                return
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f'Timed out waiting for {description}')
            rclpy.spin_once(self, timeout_sec=min(remaining, 0.2))
        raise ExternalShutdownException()

    def arm_command(self, name, pose):
        response = self.arm[name].send_goal_async(pose)
        self.wait_until(response.done, f'/{name} goal acceptance', timeout=5.0)
        goal = response.result()
        if not goal.accepted:
            raise RuntimeError(f'Arm rejected /{name}')

        result = goal.get_result_async()
        try:
            self.wait_until(result.done, f'/{name} to finish', timeout=20.0)
        except TimeoutError:
            rclpy.spin_until_future_complete(self, goal.cancel_goal_async(), timeout_sec=2.0)
            raise
        outcome = result.result()
        if outcome.status != GoalStatus.STATUS_SUCCEEDED or not outcome.result.succeeded:
            raise RuntimeError(f'Arm /{name} failed')

    def next_image(self):
        frame = None

        def receive(message):
            nonlocal frame
            frame = message

        subscription = self.create_subscription(
            Image, IMAGE_TOPIC, receive, qos_profile_sensor_data)
        try:
            self.wait_until(lambda: frame is not None, f'a frame from {IMAGE_TOPIC}')
            return frame
        finally:
            self.destroy_subscription(subscription)

    def upload_photo(self, frame, photo, session_id):
        image = self.bridge.imgmsg_to_cv2(frame, desired_encoding='bgr8')
        encoded, jpeg = cv2.imencode('.jpg', image)
        if not encoded:
            raise RuntimeError('Could not encode the camera frame as JPEG')
        data = jpeg.tobytes()
        capture_id = uuid4().hex
        pending_dir = Path.home() / '.ros' / 'pick_place' / 'pending'
        pending_dir.mkdir(parents=True, exist_ok=True)
        pending = pending_dir / f'{capture_id}.jpg'
        pending.write_bytes(data)

        headers = {'Content-Type': 'image/jpeg', 'X-Sort-Session': session_id}
        if self.camera_calibration_matches(frame):
            try:
                polygon = reachable_grasp_pixels(self.camera_info, photo)
            except ValueError as error:
                self.get_logger().warn(f'Could not calculate the image reach window: {error}')
            else:
                if polygon:
                    headers['X-Reach-Polygon'] = json.dumps(polygon, separators=(',', ':'))
        request = Request(
            f'http://{MAC_IP}:8000/images/{capture_id}', data=data, method='PUT', headers=headers)
        try:
            with urlopen(request, timeout=90) as response:
                body = response.read(MAX_DETECTION_RESPONSE + 1)
                if response.status != HTTPStatus.OK or len(body) > MAX_DETECTION_RESPONSE:
                    raise ValueError('Unexpected detection response from the computer')
            result = json.loads(body)
            if not isinstance(result, dict) or result.get('capture_id') != capture_id:
                raise ValueError('The Mac response did not match this capture')
            if result.get('session_id') != session_id:
                raise ValueError('The Mac server did not confirm the sort session. Restart the updated Mac server.')
            if (not isinstance(result.get('items'), list)
                    or not all(isinstance(item, dict) for item in result['items'])):
                raise ValueError('The Mac server did not return the detection list')
        except (OSError, HTTPException, ValueError) as error:
            raise RuntimeError(f'Image analysis failed. Original photo saved at {pending}: {error}') from error
        pending.unlink()
        self.get_logger().info(f'Computer saved and analyzed {capture_id}.jpg')
        return result['items']


def main(args=None):
    rclpy.init(args=args)
    node = PickPlace()
    try:
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    except Exception as error:
        node.get_logger().error(str(error))
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0

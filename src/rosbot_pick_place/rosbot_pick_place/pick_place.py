from http import HTTPStatus
from http.client import HTTPException
from pathlib import Path
from time import monotonic, sleep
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
from sensor_msgs.msg import Image


MAC_IP = '192.168.55.100'
IMAGE_TOPIC = '/depth_cam/color/image_raw'
PICK_ROLL = 90.0

# Arm coordinates: x, y, z in meters, roll and pitch in degrees.
PHOTO_POSE = (0.23, 0.0, 0.15, 0.0, -90.0)
PICK_POSE = (0.23, 0.0, 0.025, PICK_ROLL, -90.0)
DROP_POSE = (0.0, -0.17, 0.15, 0.0, -90.0)


def checked_goal(name, pose):
    x, y, z, roll, pitch = pose
    goal = Move.Goal(x=x, y=y, z=z, roll=roll, pitch=pitch)
    try:
        inverse_kinematics(goal)
    except ValueError as error:
        raise ValueError(f'{name} pose: {error}') from error
    return goal


class PickPlace(Node):
    def __init__(self):
        super().__init__('pick_place')
        self.arm = {name: ActionClient(self, Move, f'/{name}')
                    for name in ('move', 'pick_from_photo', 'place')}
        self.bridge = CvBridge()

    def run(self):
        photo = checked_goal('Photo', PHOTO_POSE)
        pick = checked_goal('Pick', PICK_POSE)
        approach = checked_goal(
            'Pickup approach', (photo.x, photo.y, photo.z, pick.roll, photo.pitch))
        drop = checked_goal('Drop', DROP_POSE)

        self.wait_until(
            lambda: all(client.server_is_ready() for client in self.arm.values())
            and self.count_subscribers('/joint_control') > 0
            and self.count_subscribers('/ros_robot_controller/bus_servo/set_state') > 0,
            'arm nodes and factory servo controller',
        )
        self.next_image()  # Check the camera stream before moving the arm.
        self.get_logger().info('Moving to the camera pose')
        self.arm_command('move', photo)
        self.upload_photo(self.next_image())
        self.get_logger().info('Rotating the gripper for pickup')
        self.arm_command('move', approach)
        self.get_logger().info('Lowering the gripper straight down to pick up the object')
        self.arm_command('pick_from_photo', pick)
        self.get_logger().info('Dropping the object to the right')
        self.arm_command('place', drop)
        self.get_logger().info('Cycle finished. Arm returned to its stow pose.')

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

    def upload_photo(self, frame):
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

        request = Request(
            f'http://{MAC_IP}:8000/images/{capture_id}', data=data, method='PUT',
            headers={'Content-Type': 'image/jpeg'},
        )
        for attempt in range(1, 4):
            try:
                with urlopen(request, timeout=5) as response:
                    if (response.status != HTTPStatus.OK
                            or response.read(128).strip() != capture_id.encode('ascii')):
                        raise OSError('Unexpected upload acknowledgment')
            except (OSError, HTTPException) as error:
                if attempt == 3:
                    raise RuntimeError(f'Upload failed. Photo saved on robot at {pending}: {error}') from error
                self.get_logger().warn(f'Upload attempt {attempt} failed: {error}. Retrying.')
                sleep(1)
            else:
                pending.unlink()
                self.get_logger().info(f'Computer saved {capture_id}.jpg')
                return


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

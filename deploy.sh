#!/usr/bin/env bash
set -e

cd "$(dirname "${BASH_SOURCE[0]}")"
robot=ubuntu@192.168.55.1

rsync -avz ./src "$robot:~/l5drd_ws/"

ssh "$robot" 'bash -se' <<'REMOTE'
source /opt/ros/humble/setup.bash
source ~/third_party/orbbec_ws/install/local_setup.bash
cd ~/l5drd_ws
colcon build --symlink-install \
  --packages-select rosbot_msgs rosbot_arm rosbot rosbot_pick_place \
  --packages-ignore orbbec_camera orbbec_camera_msgs orbbec_description
REMOTE

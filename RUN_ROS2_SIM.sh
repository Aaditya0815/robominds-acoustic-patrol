#!/usr/bin/env bash
# =============================================================================
# RoboMinds — ROS 2 Humble + Ignition Gazebo + RViz2 Acoustic Patrol Launcher
# =============================================================================
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$SCRIPT_DIR/robominds_ros2_ws"

export ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash

cd "$WS_DIR"
if [ ! -f "$WS_DIR/install/setup.bash" ]; then
  echo "[*] Building robominds_patrol ROS 2 package..."
  colcon build --packages-select robominds_patrol
fi

source "$WS_DIR/install/setup.bash"
echo "[*] Launching Ignition Gazebo + RViz2 + AcousticCNN Patrol Nodes..."
ros2 launch robominds_patrol patrol_sim.launch.py project_root:="$SCRIPT_DIR" "$@"

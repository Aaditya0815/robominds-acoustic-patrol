"""
ROS 2 Node: /patrol_coordinator
Autonomous waypoint navigation & perception-action coordinator.
Subscribes to /odom, /scan (LiDAR safety shield), and /machine_health/status.
Drives the rover via /cmd_vel between the 4 plant machinery stations, requests
acoustic inspection at each standoff pose, executes the 4-tier robotic policy,
and publishes the rover's path trail for RViz2 visualization.
"""

import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


def yaw_from_quat(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


CHECKPOINTS = [
    {
        "station_id": "HVAC_A3",
        "machine_name": "Fan id_00 (Engg Block A)",
        "wp_x": -2.2, "wp_y": 2.1,
        "machine_x": -3.5, "machine_y": 3.2,
        "rel_wav": "dataset/fan/id_00/normal/00000000.wav",
    },
    {
        "station_id": "HVAC_A2",
        "machine_name": "Fan id_02 (Engg Block A)",
        "wp_x": 2.2, "wp_y": 2.1,
        "machine_x": 3.5, "machine_y": 3.2,
        "rel_wav": "dataset/fan/id_02/abnormal/00000000.wav",
    },
    {
        "station_id": "PUMP_W1",
        "machine_name": "Pump id_00 (Workshop)",
        "wp_x": 2.2, "wp_y": -2.1,
        "machine_x": 3.5, "machine_y": -3.2,
        "rel_wav": "dataset/pump/id_00/abnormal/00000000.wav",
    },
    {
        "station_id": "PUMP_L4",
        "machine_name": "Pump id_04 (Library Sump)",
        "wp_x": -2.2, "wp_y": -2.1,
        "machine_x": -3.5, "machine_y": -3.2,
        "rel_wav": "dataset/pump/id_04/normal/00000005.wav",
    },
]


class PatrolCoordinatorNode(Node):
    def __init__(self):
        super().__init__("patrol_coordinator")
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.have_odom = False
        self.min_front_range = 10.0

        self.idx = 0
        self.state = "NAVIGATING"  # NAVIGATING -> WAITING_RESULT -> DWELL_ACTION -> DONE
        self.dwell_until = 0.0
        self.mission_log = []

        self.path_msg = Path()
        self.path_msg.header.frame_id = "odom"

        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_req = self.create_publisher(String, "/acoustic/inspect_request", 10)
        self.pub_path = self.create_publisher(Path, "/patrol/path", 10)

        self.sub_odom = self.create_subscription(Odometry, "/odom", self.on_odom, 20)
        self.sub_scan = self.create_subscription(LaserScan, "/scan", self.on_scan, 10)
        self.sub_health = self.create_subscription(String, "/machine_health/status", self.on_health, 10)

        self.timer = self.create_timer(0.1, self.control_loop)
        self.get_logger().info("PatrolCoordinator initialized. Waiting for /odom...")

    def on_odom(self, msg: Odometry):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        self.yaw = yaw_from_quat(msg.pose.pose.orientation)
        self.have_odom = True

        ps = PoseStamped()
        ps.header = msg.header
        ps.pose = msg.pose.pose
        if not self.path_msg.poses or math.hypot(
            ps.pose.position.x - self.path_msg.poses[-1].pose.position.x,
            ps.pose.position.y - self.path_msg.poses[-1].pose.position.y,
        ) > 0.12:
            self.path_msg.poses.append(ps)
            self.path_msg.header.stamp = msg.header.stamp
            self.pub_path.publish(self.path_msg)

    def on_scan(self, msg: LaserScan):
        # Inspect front 60-degree cone for obstacle avoidance
        valid = [r for i, r in enumerate(msg.ranges)
                 if msg.range_min < r < msg.range_max
                 and abs(wrap_angle(msg.angle_min + i * msg.angle_increment)) < 0.52]
        self.min_front_range = min(valid) if valid else 10.0

    def on_health(self, msg: String):
        if self.state != "WAITING_RESULT":
            return
        res = json.loads(msg.data)
        self.mission_log.append(res)
        action = res["action"]
        if action == "IMMEDIATE_ALERT":
            dwell = 3.5
            self.get_logger().error(
                f"!!! IMMEDIATE_ALERT at {res['machine_name']} (P={res['anom_conf']*100:.1f}%) !!!"
            )
        elif action == "DISPATCH_ROBOT":
            dwell = 3.0
            self.get_logger().warn(f"DISPATCH_ROBOT audit at {res['machine_name']}")
        else:
            dwell = 1.0
            self.get_logger().info(f"{action} at {res['machine_name']} -> proceeding")

        self.dwell_until = time.monotonic() + dwell
        self.state = "DWELL_ACTION"

    def stop_robot(self):
        self.pub_cmd.publish(Twist())

    def control_loop(self):
        if not self.have_odom or self.state == "DONE":
            return

        if self.state == "WAITING_RESULT":
            self.stop_robot()
            return

        if self.state == "DWELL_ACTION":
            self.stop_robot()
            if time.monotonic() >= self.dwell_until:
                self.idx += 1
                if self.idx >= len(CHECKPOINTS):
                    self.state = "DONE"
                    self.get_logger().info(
                        f"=== PATROL COMPLETE: {len(self.mission_log)} stations audited ==="
                    )
                else:
                    self.state = "NAVIGATING"
            return

        # NAVIGATING toward current checkpoint
        cp = CHECKPOINTS[self.idx]
        dx = cp["wp_x"] - self.x
        dy = cp["wp_y"] - self.y
        dist = math.hypot(dx, dy)

        if dist < 0.30:
            self.stop_robot()
            self.get_logger().info(
                f"Arrived at standoff for {cp['machine_name']} (dist={dist:.2f}m). Triggering acoustic audit..."
            )
            req = String()
            req.data = json.dumps(cp)
            self.pub_req.publish(req)
            self.state = "WAITING_RESULT"
            return

        target_yaw = math.atan2(dy, dx)
        err_yaw = wrap_angle(target_yaw - self.yaw)

        cmd = Twist()
        if self.min_front_range < 0.55:
            # Obstacle shield: turn in place cleanly
            cmd.linear.x = 0.0
            cmd.angular.z = 0.65
        elif abs(err_yaw) > 0.35:
            cmd.linear.x = 0.08
            cmd.angular.z = max(-1.1, min(1.1, 1.6 * err_yaw))
        else:
            cmd.linear.x = min(0.55, 0.45 * dist + 0.15)
            cmd.angular.z = max(-0.9, min(0.9, 1.4 * err_yaw))
        self.pub_cmd.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = PatrolCoordinatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

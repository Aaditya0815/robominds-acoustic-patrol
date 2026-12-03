"""
ROS 2 Node: /acoustic_listener
Monitors robot /odom and /acoustic/inspect_request triggers.
Captures 10-second 16 kHz audio (from MIMII station feed or live ALSA mic)
and publishes clip metadata to /acoustic/captured_clip for AI inference.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class AcousticListenerNode(Node):
    def __init__(self):
        super().__init__("acoustic_listener")
        self.declare_parameter("project_root", "/media/aaditya/Geonix PowerShell S4 - PHDD/Aaaaaaaa")
        self.declare_parameter("use_live_mic", False)

        self.project_root = Path(self.get_parameter("project_root").value)
        self.use_live_mic = bool(self.get_parameter("use_live_mic").value)

        self.sub_req = self.create_subscription(
            String, "/acoustic/inspect_request", self.on_request, 10
        )
        self.pub_clip = self.create_publisher(String, "/acoustic/captured_clip", 10)
        self.get_logger().info(
            f"AcousticListenerNode ready (use_live_mic={self.use_live_mic}, root={self.project_root})"
        )

    def on_request(self, msg: String):
        req = json.loads(msg.data)
        station_id = req["station_id"]
        wav_path = str(self.project_root / req["rel_wav"])

        if self.use_live_mic:
            # Optional real-world ALSA microphone capture (3 s window padded to 10 s by classifier)
            tmp_wav = Path(tempfile.gettempdir()) / f"robominds_{station_id}.wav"
            try:
                subprocess.run(
                    ["arecord", "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", "3", str(tmp_wav)],
                    check=True,
                    capture_output=True,
                )
                wav_path = str(tmp_wav)
                self.get_logger().info(f"[{station_id}] Captured live ALSA mic audio -> {wav_path}")
            except Exception as exc:
                self.get_logger().warn(f"ALSA capture failed ({exc}); falling back to {wav_path}")

        out = dict(req)
        out["wav_path"] = wav_path
        out_msg = String()
        out_msg.data = json.dumps(out)
        self.pub_clip.publish(out_msg)
        self.get_logger().info(f"[{station_id}] Audio buffer published -> /acoustic/captured_clip")


def main(args=None):
    rclpy.init(args=args)
    node = AcousticListenerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

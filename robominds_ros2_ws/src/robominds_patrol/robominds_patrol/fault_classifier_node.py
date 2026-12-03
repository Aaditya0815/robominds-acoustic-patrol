"""
ROS 2 Node: /fault_classifier
Subscribes to /acoustic/captured_clip, computes Log-Mel spectrogram, executes
AcousticCNN (results/best_model.pt), applies the 4-tier dispatch policy,
publishes diagnostics on /machine_health/status, and updates 3D RViz2
MarkerArray heatmaps on /machine_health/markers.
"""

import json
import sys
import time
from pathlib import Path

# Prepend project .venv BEFORE rclpy/rosidl imports so NumPy 2.2.6 + CUDA PyTorch + librosa load cleanly
_PROJECT_ROOT_DEFAULT = Path("/media/aaditya/Geonix PowerShell S4 - PHDD/Aaaaaaaa")
_VENV_SITE = _PROJECT_ROOT_DEFAULT / ".venv" / "lib" / "python3.10" / "site-packages"
if _VENV_SITE.exists() and str(_VENV_SITE) not in sys.path:
    sys.path.insert(0, str(_VENV_SITE))
sys.modules.setdefault("coverage", None)

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
import torch


class FaultClassifierNode(Node):
    def __init__(self):
        super().__init__("fault_classifier")
        self.declare_parameter("project_root", "/media/aaditya/Geonix PowerShell S4 - PHDD/Aaaaaaaa")
        self.declare_parameter("use_gpu", True)

        self.project_root = Path(self.get_parameter("project_root").value)
        if str(self.project_root) not in sys.path:
            sys.path.insert(0, str(self.project_root))

        from robominds_core import MODEL_PATH, get_robotic_action, load_pretrained_cnn, load_wav, spec_to_tensor

        self._load_wav = load_wav
        self._spec_to_tensor = spec_to_tensor
        self._get_action = get_robotic_action

        want_gpu = bool(self.get_parameter("use_gpu").value)
        self.device = torch.device("cuda" if (want_gpu and torch.cuda.is_available()) else "cpu")
        self.model = load_pretrained_cnn(MODEL_PATH, self.device)
        # Warmup pass for accurate latency measurement
        with torch.no_grad():
            _ = self.model(torch.zeros(1, 1, 128, 128, device=self.device))

        self.stations_state: dict[str, dict] = {
            "HVAC_A3": {"station_id": "HVAC_A3", "machine_name": "Fan id_00 (Engg Block A)", "x": -3.5, "y": 3.2, "prediction": "PENDING", "anom_conf": -1.0, "action": "QUEUED"},
            "HVAC_A2": {"station_id": "HVAC_A2", "machine_name": "Fan id_02 (Engg Block A)", "x": 3.5, "y": 3.2, "prediction": "PENDING", "anom_conf": -1.0, "action": "QUEUED"},
            "PUMP_W1": {"station_id": "PUMP_W1", "machine_name": "Pump id_00 (Workshop)", "x": 3.5, "y": -3.2, "prediction": "PENDING", "anom_conf": -1.0, "action": "QUEUED"},
            "PUMP_L4": {"station_id": "PUMP_L4", "machine_name": "Pump id_04 (Library Sump)", "x": -3.5, "y": -3.2, "prediction": "PENDING", "anom_conf": -1.0, "action": "QUEUED"},
        }
        self.sub_clip = self.create_subscription(String, "/acoustic/captured_clip", self.on_clip, 10)
        self.pub_status = self.create_publisher(String, "/machine_health/status", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/machine_health/markers", 10)
        self.marker_timer = self.create_timer(0.5, self.publish_markers)

        self.get_logger().info(f"FaultClassifierNode active on {self.device} | weights={MODEL_PATH.name}")

    def on_clip(self, msg: String):
        data = json.loads(msg.data)
        wav_path = data["wav_path"]

        t0 = time.perf_counter()
        y = self._load_wav(wav_path)
        tensor = self._spec_to_tensor(y).unsqueeze(0).to(self.device)
        prep_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(tensor)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            probs = torch.softmax(logits, dim=1)[0]
        infer_ms = (time.perf_counter() - t1) * 1000.0

        p_anom = float(probs[1].item())
        pred = "ANOMALOUS" if p_anom >= 0.60 else "NORMAL"
        action, action_desc = self._get_action(p_anom)

        result = {
            "station_id": data["station_id"],
            "machine_name": data["machine_name"],
            "x": data["machine_x"],
            "y": data["machine_y"],
            "prediction": pred,
            "anom_conf": round(p_anom, 4),
            "infer_ms": round(infer_ms, 2),
            "prep_ms": round(prep_ms, 2),
            "action": action,
            "action_desc": action_desc,
        }
        self.stations_state[data["station_id"]] = result

        out_msg = String()
        out_msg.data = json.dumps(result)
        self.pub_status.publish(out_msg)
        self.publish_markers()

        self.get_logger().info(
            f"[{result['station_id']}] {pred} (P={p_anom*100:.1f}%, {infer_ms:.2f} ms on {self.device}) -> {action}"
        )

    def publish_markers(self):
        if not self.stations_state:
            return
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()
        for idx, (sid, st) in enumerate(self.stations_state.items()):
            # 3D Machine Body (Cube for Fan, Cylinder for Pump)
            body = Marker()
            body.header.frame_id = "odom"
            body.header.stamp = now
            body.ns = "machine_bodies"
            body.id = idx * 3 + 2
            body.type = Marker.CUBE if "Fan" in st["machine_name"] else Marker.CYLINDER
            body.action = Marker.ADD
            body.pose.position.x = float(st["x"])
            body.pose.position.y = float(st["y"])
            body.pose.position.z = 0.40
            body.scale.x = body.scale.y = 0.85
            body.scale.z = 0.80
            body.color.r, body.color.g, body.color.b, body.color.a = 0.35, 0.42, 0.52, 0.90
            ma.markers.append(body)

            # Sphere status beacon above machine
            m = Marker()
            m.header.frame_id = "odom"
            m.header.stamp = now
            m.ns = "machine_beacons"
            m.id = idx * 3
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(st["x"])
            m.pose.position.y = float(st["y"])
            m.pose.position.z = 1.25
            m.scale.x = m.scale.y = m.scale.z = 0.55
            conf = st["anom_conf"]
            if conf < 0.0:
                m.color.r, m.color.g, m.color.b, m.color.a = 0.45, 0.55, 0.70, 0.75
            elif conf < 0.60:
                m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.85, 0.35, 0.9
            elif conf < 0.90:
                m.color.r, m.color.g, m.color.b, m.color.a = 0.95, 0.65, 0.05, 0.95
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = 0.95, 0.12, 0.12, 0.95
            ma.markers.append(m)

            # Floating 3D text label
            t = Marker()
            t.header.frame_id = "odom"
            t.header.stamp = now
            t.ns = "machine_labels"
            t.id = idx * 3 + 1
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = float(st["x"])
            t.pose.position.y = float(st["y"])
            t.pose.position.z = 1.90
            t.scale.z = 0.28
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            if conf < 0.0:
                t.text = f"{st['machine_name']}\n[AWAITING AUDIT]"
            else:
                t.text = f"{st['machine_name']}\n{st['prediction']} ({conf*100:.1f}%)\n{st['action']}"
            ma.markers.append(t)

        self.pub_markers.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = FaultClassifierNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

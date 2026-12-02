from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


DEFAULT_PORT = 8000
DEFAULT_DASHBOARD_PORT = 8501
DB_PATH = "edge_orchestrator.db"


@dataclass
class DeviceProfile:
    id: str
    name: str
    cpu_capacity: float
    ram_capacity: float
    gpu_capacity: float = 0.0
    supports_gpu: bool = False
    battery_capacity: float = 100.0
    network_latency_ms: float = 20.0
    queue_capacity: int = 8
    power_mode: str = "balanced"
    notes: str = ""


DEFAULT_DEVICE_PROFILES: List[DeviceProfile] = [
    DeviceProfile(
        id="edge-node-1",
        name="Edge Node 1",
        cpu_capacity=60.0,
        ram_capacity=12.0,
        gpu_capacity=0.0,
        supports_gpu=False,
        battery_capacity=40.0,
        network_latency_ms=55.0,
        queue_capacity=3,
        power_mode="low-power",
        notes="Low CPU, limited RAM, low battery proxy.",
    ),
    DeviceProfile(
        id="edge-node-2",
        name="Edge Node 2",
        cpu_capacity=80.0,
        ram_capacity=24.0,
        gpu_capacity=35.0,
        supports_gpu=True,
        battery_capacity=65.0,
        network_latency_ms=28.0,
        queue_capacity=5,
        power_mode="balanced",
        notes="Medium-capacity node with moderate inference capability.",
    ),
    DeviceProfile(
        id="edge-node-3",
        name="Edge Node 3",
        cpu_capacity=100.0,
        ram_capacity=32.0,
        gpu_capacity=80.0,
        supports_gpu=True,
        battery_capacity=88.0,
        network_latency_ms=18.0,
        queue_capacity=7,
        power_mode="performance",
        notes="Higher-capacity node with more RAM and optional GPU support.",
    ),
]


# Configurable estimated model costs for deadline gating; these are scheduling proxies,
# not measured inference latency. The API reports actual latency with each result.
MODEL_LATENCY_PROXY_MS = {"mobilenet_v3_small": 80.0, "resnet18": 180.0}
DECISION_WEIGHTS = {
    "cpu_available": 0.25,
    "ram_available": 0.20,
    "network_available": 0.10,
    "risk_avoidance": 0.35,
    "queue_penalty": 5.0,
    "heavy_model_penalty": 8.0,
    "low_battery_penalty": 20.0,
}
SLA_THRESHOLDS = {"max_cpu_percent": 95.0, "max_ram_percent": 95.0}
RISK_SCORING = {
    "cpu_weight": 0.35, "cpu_cap": 35.0, "ram_weight": 0.28, "ram_cap": 25.0,
    "network_weight": 15.0, "network_scale_ms": 120.0, "queue_weight": 5.0, "queue_cap": 10.0,
    "temperature_start_c": 60.0, "temperature_weight": 0.2, "temperature_cap": 10.0,
    "unavailable_penalty": 20.0, "failure_weight": 5.0, "failure_cap": 15.0,
    "cpu_trend_weight": 0.15, "ram_trend_weight": 0.12, "trend_cap": 10.0,
}

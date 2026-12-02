from __future__ import annotations

import random
import time
from collections import deque
from typing import Any, Deque, Dict, List

import psutil
from .config import RISK_SCORING


class DeviceMonitor:
    def __init__(self, device_profile: Dict[str, Any]):
        self.device_profile = device_profile
        self.history: Deque[Dict[str, Any]] = deque(maxlen=30)
        self.failure_count = 0
        self.simulated_overload_cpu = 0.0
        self.simulated_overload_ram = 0.0
        self.simulated_network_delay = 0.0
        self.simulated_availability = True
        self.simulated_temperature = 42.0
        self.simulated_battery = float(device_profile.get("battery_capacity", 100.0))

    def sample_telemetry(self) -> Dict[str, Any]:
        cpu = psutil.cpu_percent(interval=None)
        memory = psutil.virtual_memory()
        ram = memory.percent
        network_latency = self.device_profile.get("network_latency_ms", 20.0)
        queue_length = 0
        current_workload = "idle"
        if self.simulated_overload_cpu > 0:
            cpu = max(cpu, self.simulated_overload_cpu)
            current_workload = "overloaded"
        if self.simulated_overload_ram > 0:
            ram = max(ram, self.simulated_overload_ram)
            current_workload = "memory_stressed"
        if self.simulated_network_delay > 0:
            network_latency += self.simulated_network_delay

        hardware_temperature = self.simulated_temperature
        battery = max(0.0, self.simulated_battery)
        available = self.simulated_availability
        heartbeat = available

        sample = {
            "device_id": self.device_profile["device_id"],
            "cpu": round(max(0.0, min(100.0, cpu)), 2),
            "ram": round(max(0.0, min(100.0, ram)), 2),
            "gpu": round(self.device_profile.get("gpu_capacity", 0.0) * 0.18, 2),
            "temperature": round(hardware_temperature, 2),
            "battery": round(battery, 2),
            "network_latency": round(network_latency, 2),
            "queue_length": queue_length,
            "current_workload": current_workload,
            "available": bool(available),
            "heartbeat": bool(heartbeat),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        self.history.append(sample)
        self.simulated_battery = max(0.0, self.simulated_battery - 0.03)
        self.simulated_temperature = min(95.0, self.simulated_temperature + random.uniform(0.1, 0.8))
        return sample

    def set_cpu_overload(self, value: float) -> None:
        self.simulated_overload_cpu = max(0.0, min(100.0, value))

    def set_ram_overload(self, value: float) -> None:
        self.simulated_overload_ram = max(0.0, min(100.0, value))

    def set_network_delay(self, value: float) -> None:
        self.simulated_network_delay = max(0.0, value)

    def set_availability(self, available: bool) -> None:
        self.simulated_availability = bool(available)

    def set_failure_flag(self) -> None:
        self.failure_count += 1
        self.simulated_availability = False

    def clear_faults(self) -> None:
        self.simulated_overload_cpu = 0.0
        self.simulated_overload_ram = 0.0
        self.simulated_network_delay = 0.0
        self.simulated_temperature = 42.0
        self.simulated_availability = True


def classify_risk(score: float) -> str:
    if score >= 85:
        return "CRITICAL"
    if score >= 65:
        return "HIGH"
    if score >= 40:
        return "MEDIUM"
    return "LOW"


def compute_risk_score(telemetry: Dict[str, Any], historical_failures: int = 0) -> Dict[str, Any]:
    cpu = float(telemetry.get("cpu", 0.0))
    ram = float(telemetry.get("ram", 0.0))
    cpu_trend = float(telemetry.get("cpu_trend", 0.0))
    ram_trend = float(telemetry.get("ram_trend", 0.0))
    latency = float(telemetry.get("network_latency", 0.0))
    queue = int(telemetry.get("queue_length", 0))
    temp = float(telemetry.get("temperature", 0.0))
    available = bool(telemetry.get("available", True))

    weights = RISK_SCORING
    cpu_weight = min(weights["cpu_cap"], cpu * weights["cpu_weight"])
    ram_weight = min(weights["ram_cap"], ram * weights["ram_weight"])
    latency_weight = min(weights["network_weight"], (latency / weights["network_scale_ms"]) * weights["network_weight"])
    queue_weight = min(weights["queue_cap"], queue * weights["queue_weight"])
    thermal_weight = min(weights["temperature_cap"], max(0.0, (temp - weights["temperature_start_c"])) * weights["temperature_weight"])
    availability_penalty = 0.0 if available else weights["unavailable_penalty"]
    failure_penalty = min(weights["failure_cap"], historical_failures * weights["failure_weight"])
    trend_penalty = min(weights["trend_cap"], max(0.0, cpu_trend) * weights["cpu_trend_weight"] + max(0.0, ram_trend) * weights["ram_trend_weight"])

    score = cpu_weight + ram_weight + latency_weight + queue_weight + thermal_weight + availability_penalty + failure_penalty + trend_penalty
    score = min(100.0, score)

    contributing = []
    if cpu > 75:
        contributing.append("CPU utilization high")
    if ram > 70:
        contributing.append("RAM utilization high")
    if cpu_trend > 10:
        contributing.append("CPU utilization rising rapidly")
    if ram_trend > 10:
        contributing.append("RAM utilization rising rapidly")
    if latency > 50:
        contributing.append("Network latency elevated")
    if queue > 2:
        contributing.append("Queue pressure")
    if temp > 75:
        contributing.append("Thermal stress")
    if not available:
        contributing.append("Device unavailable")
    if historical_failures > 0:
        contributing.append("Historical failure signal")

    return {
        "risk_score": round(score, 2),
        "risk_category": classify_risk(score),
        "confidence": 0.7 if contributing else 0.5,
        "factors": contributing or ["No major anomalies observed"],
    }

"""Independent container agent: real container CPU/RAM plus labelled simulated sensors."""
from __future__ import annotations

import os
import time

import psutil
import requests
from fastapi import FastAPI
from pydantic import BaseModel

NODE_ID = os.getenv("NODE_NAME", "edge-node-1")
API = os.getenv("ORCHESTRATOR_URL", "http://orchestrator:8000")
PROFILE = os.getenv("DEVICE_PROFILE", "low_capacity")
CAPACITY = {"low_capacity": (40, 2, 0, 35, 55, 0.5), "mid_capacity": (70, 4, 30, 65, 28, 1.0), "high_capacity": (100, 8, 75, 88, 18, 2.0)}.get(PROFILE, (50, 2, 0, 50, 30, 1.0))
app = FastAPI(title=f"Edge agent {NODE_ID}")
faults = {"available": True, "cpu": 0.0, "ram": 0.0, "network": 0.0}


def sample():
    process_cpu = psutil.Process().cpu_percent(interval=0.1)
    cpu_percent = process_cpu / max(0.1, CAPACITY[5])
    memory_percent = psutil.virtual_memory().percent
    try:
        with open("/sys/fs/cgroup/memory.current", encoding="ascii") as current_file, open("/sys/fs/cgroup/memory.max", encoding="ascii") as limit_file:
            current, limit = int(current_file.read().strip()), limit_file.read().strip()
            if limit != "max": memory_percent = current / int(limit) * 100
    except (OSError, ValueError):
        pass
    return {"device_id": NODE_ID, "cpu": min(100.0, max(cpu_percent, faults["cpu"])),
            "ram": min(100.0, max(memory_percent, faults["ram"])), "gpu": 0, "temperature": 42.0,
            "battery": CAPACITY[3], "network_latency": CAPACITY[4] + faults["network"], "queue_length": 0,
            "current_workload": "fault_injected" if any(faults[k] for k in ("cpu", "ram", "network")) else "idle",
            "available": faults["available"], "heartbeat": faults["available"]}


def register_and_report():
    requests.post(f"{API}/telemetry", json=sample(), timeout=5).raise_for_status()


@app.on_event("startup")
def start_telemetry():
    import threading
    def loop():
        while True:
            try:
                requests.post(f"{API}/devices/register", json={"device_id": NODE_ID, "name": NODE_ID, "cpu_capacity": CAPACITY[0], "ram_capacity": CAPACITY[1], "gpu_capacity": CAPACITY[2], "supports_gpu": False, "battery_capacity": CAPACITY[3], "network_latency_ms": CAPACITY[4]}, timeout=5).raise_for_status()
                break
            except requests.RequestException:
                time.sleep(2)
        while True:
            try:
                register_and_report()
            except requests.RequestException:
                pass
            time.sleep(3)
    threading.Thread(target=loop, daemon=True).start()


@app.get("/health")
def health():
    return {"node_id": NODE_ID, "status": "ok", "telemetry": sample(), "sensor_mode": "CPU/RAM from psutil; battery/thermal/GPU are simulated or unavailable"}


class InferenceRequest(BaseModel):
    task: dict
    model_name: str


@app.post("/infer")
def infer(request: InferenceRequest):
    from edge_orchestrator.models import run_inference
    return run_inference(request.model_name, NODE_ID, request.task)


@app.post("/fault/{kind}/{value}")
def set_fault(kind: str, value: float):
    if kind in faults:
        faults[kind] = bool(value) if kind == "available" else value
    return sample()

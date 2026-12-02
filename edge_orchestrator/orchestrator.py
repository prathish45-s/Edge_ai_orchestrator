from __future__ import annotations

import random
import uuid
import os
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests

from .config import DEFAULT_DEVICE_PROFILES, DEFAULT_PORT
from .db import (
    fetch_all_devices,
    fetch_all_tasks,
    fetch_recent_decisions,
    fetch_recent_recoveries,
        fetch_all_tasks,
    initialize_database,
    save_decision,
    save_device,
    save_recovery,
    save_task,
    save_telemetry,
)
from .decision_engine import select_action
from .models import choose_model_for_task, get_model_catalog, run_inference
from .monitoring import DeviceMonitor, compute_risk_score


class DeviceRegistrationRequest(BaseModel):
    device_id: str
    name: str
    cpu_capacity: float
    ram_capacity: float
    gpu_capacity: float = 0.0
    supports_gpu: bool = False
    battery_capacity: float = 100.0
    network_latency_ms: float = 20.0
    queue_capacity: int = 5
    power_mode: str = "balanced"
    notes: str = ""


class TelemetryRequest(BaseModel):
    device_id: str
    cpu: float
    ram: float
    gpu: float = 0.0
    temperature: float = 42.0
    battery: float = 100.0
    network_latency: float = 20.0
    queue_length: int = 0
    current_workload: str = "idle"
    available: bool = True
    heartbeat: bool = True


class SubmitTaskRequest(BaseModel):
    task_name: str
    owner: str = "user"
    model_name: Optional[str] = None
    required_latency_ms: float = 250.0
    priority: int = 1
    deadline_seconds: float = 10.0
    replicate: bool = False
    sample_index: int = 0
    image_base64: Optional[str] = None


class FaultRequest(BaseModel):
    value: float = 90.0


class OrchestratorService:
    def __init__(self) -> None:
        self.devices: Dict[str, Dict[str, Any]] = {}
        self.monitor_map: Dict[str, DeviceMonitor] = {}
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.default_startup()

    def default_startup(self) -> None:
        initialize_database()
        for profile in DEFAULT_DEVICE_PROFILES:
            self.register_device(profile)
        for task in fetch_all_tasks():
            try:
                task["result_payload"] = json.loads(task["result_payload"]) if task.get("result_payload") else None
                self.tasks[task["task_id"]] = task
            except (TypeError, ValueError):
                continue

    def register_device(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        if hasattr(profile, "device_id"):
            profile = profile.__dict__
        elif hasattr(profile, "id"):
            profile = profile.__dict__
        if isinstance(profile, dict):
            device_id = profile.get("device_id") or profile.get("id")
        else:
            device_id = getattr(profile, "device_id", getattr(profile, "id", None))
        if not device_id:
            raise HTTPException(status_code=400, detail="Device profile requires a device_id")
        state = {
            "device_id": device_id,
            "name": profile.get("name", device_id),
            "cpu_capacity": float(profile.get("cpu_capacity", 50.0)),
            "ram_capacity": float(profile.get("ram_capacity", 16.0)),
            "gpu_capacity": float(profile.get("gpu_capacity", 0.0)),
            "supports_gpu": bool(profile.get("supports_gpu", False)),
            "battery_capacity": float(profile.get("battery_capacity", 100.0)),
            "network_latency_ms": float(profile.get("network_latency_ms", 20.0)),
            "queue_capacity": int(profile.get("queue_capacity", 5)),
            "power_mode": profile.get("power_mode", "balanced"),
            "notes": profile.get("notes", ""),
            "availability": True,
            "status": "healthy",
            "last_heartbeat": datetime.now(timezone.utc).isoformat(),
            "historical_failures": 0,
            "remote_agent": bool(profile.get("remote_agent", False)),
            "state": {
                "cpu": 18.0,
                "ram": 26.0,
                "gpu": 12.0,
                "temperature": 42.0,
                "battery": float(profile.get("battery_capacity", 100.0)),
                "network_latency": float(profile.get("network_latency_ms", 20.0)),
                "queue_length": 0,
                "current_workload": "idle",
                "available": True,
                "heartbeat": True,
            },
        }
        self.devices[device_id] = state
        self.monitor_map[device_id] = DeviceMonitor(profile)
        save_device({
            "device_id": device_id,
            "name": state["name"],
            "cpu_capacity": state["cpu_capacity"],
            "ram_capacity": state["ram_capacity"],
            "gpu_capacity": state["gpu_capacity"],
            "supports_gpu": state["supports_gpu"],
            "battery_capacity": state["battery_capacity"],
            "network_latency_ms": state["network_latency_ms"],
            "queue_capacity": state["queue_capacity"],
            "power_mode": state["power_mode"],
            "notes": state["notes"],
            "availability": 1,
            "status": "healthy",
            "last_heartbeat": state["last_heartbeat"],
        })
        return state

    def update_telemetry(self, request: TelemetryRequest) -> Dict[str, Any]:
        device = self.devices.get(request.device_id)
        if not device:
            raise HTTPException(status_code=404, detail=f"Device {request.device_id} not found")
        previous = device.get("state", {})

        state = {
            "cpu": request.cpu,
            "ram": request.ram,
            "gpu": request.gpu,
            "temperature": request.temperature,
            "battery": request.battery,
            "network_latency": request.network_latency,
            "queue_length": request.queue_length,
            "current_workload": request.current_workload,
            "available": request.available,
            "heartbeat": request.heartbeat,
        }
        monitor = self.monitor_map.get(request.device_id)
        if monitor:
            if monitor.simulated_overload_cpu:
                state["cpu"] = max(state["cpu"], monitor.simulated_overload_cpu)
            if monitor.simulated_overload_ram:
                state["ram"] = max(state["ram"], monitor.simulated_overload_ram)
            if monitor.simulated_network_delay:
                state["network_latency"] += monitor.simulated_network_delay
            if not monitor.simulated_availability:
                state["available"] = state["heartbeat"] = False
        state["cpu_trend"] = float(state["cpu"]) - float(previous.get("cpu", state["cpu"]))
        state["ram_trend"] = float(state["ram"]) - float(previous.get("ram", state["ram"]))
        device["state"] = state
        device["availability"] = request.available
        device["status"] = "healthy" if request.available and request.heartbeat else "degraded"
        device["last_heartbeat"] = datetime.now(timezone.utc).isoformat()

        risk = compute_risk_score(device["state"], historical_failures=device.get("historical_failures", 0))
        device["state"]["risk_score"] = risk["risk_score"]
        device["state"]["risk_category"] = risk["risk_category"]
        device["state"]["risk_factors"] = risk["factors"]

        save_telemetry({
            "device_id": request.device_id,
            "cpu": request.cpu,
            "ram": request.ram,
            "gpu": request.gpu,
            "temperature": request.temperature,
            "battery": request.battery,
            "network_latency": request.network_latency,
            "queue_length": request.queue_length,
            "current_workload": request.current_workload,
            "available": int(request.available),
            "heartbeat": int(request.heartbeat),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return {
            "device_id": request.device_id,
            "risk": risk,
            "state": device["state"],
        }

    def submit_task(self, payload: SubmitTaskRequest) -> Dict[str, Any]:
        task_id = uuid.uuid4().hex
        deadline_ts = (datetime.now(timezone.utc) + timedelta(seconds=max(0.1, payload.deadline_seconds))).isoformat()
        task = {
            "task_id": task_id,
            "task_name": payload.task_name,
            "owner": payload.owner,
            "model_name": payload.model_name or "mobilenet_v3_small",
            "status": "queued",
            "current_device": None,
            "required_latency_ms": payload.required_latency_ms,
            "deadline_ts": deadline_ts,
            "priority": payload.priority,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_event": "submitted",
            "result_payload": None,
            "retry_count": 0,
            "duplicate_guard": task_id,
            "replicate": payload.replicate,
            "sample_index": payload.sample_index,
            "image_base64": payload.image_base64,
        }
        self.tasks[task_id] = task
        save_task(task)
        decision = self.evaluate_task(task)
        # Synchronous research-prototype execution keeps state transitions observable and deterministic.
        # Replica candidates are both executed; the first success commits the result exactly once.
        target_ids = decision.get("replica_devices") or [decision["chosen_device"]]
        successful_result = None
        for target_id in target_ids:
            try:
                result = self._run_worker(task["model_name"], target_id, task)
                if result.get("success") and successful_result is None:
                    successful_result = result
            except Exception as exc:
                save_recovery({"task_id": task_id, "device_id": target_id, "event": "execution_failed", "details": str(exc), "created_at": datetime.now(timezone.utc).isoformat()})
        if successful_result is None and int(task.get("retry_count", 0)) < 1:
            task["retry_count"] = int(task.get("retry_count", 0)) + 1
            for failed_id in target_ids:
                if failed_id in self.devices:
                    self.devices[failed_id]["state"]["available"] = False
                    self.devices[failed_id]["state"]["heartbeat"] = False
                    self.devices[failed_id]["status"] = "offline"
            decision = self.evaluate_task(task)
            retry_target = decision["chosen_device"]
            try:
                successful_result = self._run_worker(task["model_name"], retry_target, task)
                save_recovery({"task_id": task_id, "device_id": retry_target, "event": "task_recovered", "details": f"Retried once using {decision['action']}.", "created_at": datetime.now(timezone.utc).isoformat()})
            except Exception as exc:
                save_recovery({"task_id": task_id, "device_id": retry_target, "event": "recovery_failed", "details": str(exc), "created_at": datetime.now(timezone.utc).isoformat()})
        if successful_result:
            task["status"] = "completed"
            task["last_event"] = "completed"
            task["result_payload"] = successful_result
        else:
            task["status"] = "failed"
            task["last_event"] = "failed"
            task["result_payload"] = {"success": False, "error": "All selected workers failed."}
            task["retry_count"] = int(task.get("retry_count", 0)) + 1
        save_task(task)
        return {"task": task, "decision": decision}

    @staticmethod
    def _run_worker(model_name: str, device_id: str, task: Dict[str, Any]) -> Dict[str, Any]:
        if os.getenv("EDGE_AGENT_EXECUTION", "false").lower() == "true" and device_id != "cloud-worker":
            response = requests.post(f"http://{device_id}:8100/infer", json={"model_name": model_name, "task": task}, timeout=30)
            response.raise_for_status()
            return response.json()
        # Local developer mode runs the same inference code in the orchestrator process.
        return run_inference(model_name, device_id, task)

    def evaluate_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        selected_model = task["model_name"]
        device_candidates = []
        for device in self.devices.values():
            state = device["state"]
            risk = compute_risk_score(state, historical_failures=device.get("historical_failures", 0))
            device_candidates.append({
                "device_id": device["device_id"],
                "state": {
                    **state,
                    "risk_score": risk["risk_score"],
                    "risk_category": risk["risk_category"],
                },
                "cpu_capacity": device["cpu_capacity"],
                "ram_capacity": device["ram_capacity"],
                "gpu_capacity": device["gpu_capacity"],
                "supports_gpu": device["supports_gpu"],
            })

        decision = select_action(task, device_candidates)
        if decision["action"] == "MIGRATE" and decision["chosen_device"] != "cloud-worker":
            target = self.devices[decision["chosen_device"]]
            target["state"]["queue_length"] = int(target["state"].get("queue_length", 0)) + 1
            task["current_device"] = decision["chosen_device"]
            task["model_name"] = decision["model_name"]
            task["status"] = "assigned"
        elif decision["action"] == "SWITCH_MODEL":
            task["model_name"] = decision["model_name"]
            task["current_device"] = decision["chosen_device"]
            task["status"] = "reconfigured"
        elif decision["action"] == "REPLICATE":
            task["current_device"] = decision["chosen_device"]
            task["status"] = "replicated"
        elif decision["action"] == "CLOUD_FALLBACK":
            task["current_device"] = "cloud-worker"
            task["status"] = "cloud-fallback"
        else:
            task["current_device"] = decision["chosen_device"]
            task["model_name"] = decision["model_name"]
            task["status"] = "assigned"

        task["last_event"] = decision["action"]
        save_task(task)
        save_decision({
            "task_id": task["task_id"],
            "action": decision["action"],
            "chosen_device": decision["chosen_device"],
            "model_name": decision["model_name"],
            "reason": decision["reason"],
            "score": decision["score"],
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
        return decision

    def get_overview(self) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        for device in self.devices.values():
            try:
                last_seen = datetime.fromisoformat(device["last_heartbeat"])
                if device.get("remote_agent") and (now - last_seen).total_seconds() > 10 and device["status"] != "offline":
                    device["state"]["available"] = False
                    device["state"]["heartbeat"] = False
                    device["status"] = "offline"
                    device["historical_failures"] += 1
                    save_recovery({"task_id": "system", "device_id": device["device_id"], "event": "heartbeat_timeout", "details": "No heartbeat received for more than 10 seconds.", "created_at": now.isoformat()})
            except (KeyError, ValueError):
                continue
        devices = list(self.devices.values())
        tasks = list(self.tasks.values())
        healthy = sum(1 for d in devices if d["state"].get("available", True) and d["status"] == "healthy")
        overloaded = sum(1 for d in devices if d["state"].get("cpu", 0.0) > 80 or d["state"].get("ram", 0.0) > 80)
        failed = sum(1 for d in devices if d["state"].get("available", True) is False)
        active_tasks = sum(1 for t in tasks if t["status"] in {"queued", "assigned", "reconfigured", "replicated", "cloud-fallback"})
        completed_tasks = sum(1 for t in tasks if t["status"] == "completed")
        failed_tasks = sum(1 for t in tasks if t["status"] in {"failed", "timeout"})
        created_times = []
        for task in tasks:
            try:
                created = datetime.fromisoformat(task["created_at"])
                created_times.append(created.replace(tzinfo=timezone.utc) if created.tzinfo is None else created)
            except (KeyError, TypeError, ValueError):
                continue
        completed_rows = [t for t in tasks if t["status"] == "completed" and isinstance(t.get("result_payload"), dict)]
        deadline_violations = sum(1 for t in completed_rows if float(t["result_payload"].get("latency_ms", 0)) > float(t.get("required_latency_ms", 250)))
        energy_proxy = sum(float(t["result_payload"].get("latency_ms", 0)) * float(self.devices.get(t.get("current_device"), {}).get("state", {}).get("cpu", 0)) / 1000 for t in completed_rows)

        device_rows = []
        for d in devices:
            state = d["state"]
            risk = compute_risk_score(state, historical_failures=d.get("historical_failures", 0))
            device_rows.append({
                "device_id": d["device_id"],
                "status": d["status"],
                "cpu_util": state.get("cpu", 0.0),
                "ram_util": state.get("ram", 0.0),
                "network_latency": state.get("network_latency", 0.0),
                "gpu_util": state.get("gpu", 0.0),
                "supports_gpu": d.get("supports_gpu", False),
                "temperature": state.get("temperature", 0.0),
                "battery_proxy": state.get("battery", 0.0),
                "queue_length": state.get("queue_length", 0),
                "available": state.get("available", False),
                "heartbeat": state.get("heartbeat", False),
                "last_heartbeat": d.get("last_heartbeat"),
                "risk_score": risk["risk_score"],
                "risk_category": risk["risk_category"],
                "model": d.get("selected_model", "mobilenet_v3_small"),
            })

        metrics = {"task_count": len(tasks), "completion_rate": round(completed_tasks / len(tasks), 3) if tasks else 0.0,
                   "average_inference_latency_ms": round(sum(float(t.get("result_payload", {}).get("latency_ms", 0)) for t in tasks if isinstance(t.get("result_payload"), dict) and t.get("status") == "completed") / completed_tasks, 3) if completed_tasks else 0.0,
                   "deadline_violation_rate": round(deadline_violations / completed_tasks, 3) if completed_tasks else 0.0,
                   "energy_proxy_index": round(energy_proxy / max(1, completed_tasks), 4),
                   "throughput_tasks_per_minute": round(completed_tasks / max(1.0, (datetime.now(timezone.utc) - min(created_times)).total_seconds() / 60), 3) if created_times else 0.0,
                   "energy_proxy": "CPU utilization x inference seconds (normalized index); not measured joules"}
        return {
            "total_connected_devices": len(devices),
            "healthy_devices": healthy,
            "overloaded_devices": overloaded,
            "failed_devices": failed,
            "active_tasks": active_tasks,
            "completed_tasks": completed_tasks,
            "failed_tasks": failed_tasks,
            "devices": device_rows,
            "decisions": fetch_recent_decisions(10),
            "recoveries": fetch_recent_recoveries(10),
            "tasks": tasks,
            "metrics": metrics,
        }

    def trigger_fault(self, device_id: str, fault_type: str, value: float = 90.0) -> Dict[str, Any]:
        device = self.devices.get(device_id)
        if not device:
            raise HTTPException(status_code=404, detail=f"Device {device_id} not found")

        state = device["state"]
        if fault_type == "cpu_overload":
            state["cpu"] = max(0.0, min(100.0, value))
            state["current_workload"] = "cpu_overload"
            self.monitor_map[device_id].set_cpu_overload(value)
        elif fault_type == "memory_overload":
            state["ram"] = max(0.0, min(100.0, value))
            state["current_workload"] = "memory_stressed"
            self.monitor_map[device_id].set_ram_overload(value)
        elif fault_type == "network_failure":
            state["network_latency"] = max(100.0, value)
            state["current_workload"] = "network_degraded"
            self.monitor_map[device_id].set_network_delay(max(0.0, value - float(device.get("network_latency_ms", 0))))
        elif fault_type == "stop":
            state["available"] = False
            state["heartbeat"] = False
            device["status"] = "offline"
            self.monitor_map[device_id].set_availability(False)
        elif fault_type == "restart":
            state["available"] = True
            state["heartbeat"] = True
            device["status"] = "healthy"
            self.monitor_map[device_id].clear_faults()
        elif fault_type == "task_failure":
            state["available"] = False
            device["historical_failures"] += 1
            device["status"] = "failed"
            self.monitor_map[device_id].set_failure_flag()
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported fault type: {fault_type}")

        risk = compute_risk_score(state, historical_failures=device.get("historical_failures", 0))
        state["risk_score"] = risk["risk_score"]
        state["risk_category"] = risk["risk_category"]
        save_recovery({
            "task_id": "system",
            "device_id": device_id,
            "event": fault_type,
            "details": f"Injected {fault_type} at {value}",
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
        return {"device_id": device_id, "fault_type": fault_type, "state": state, "risk": risk}

    def execute_task_result(self, task_id: str, success: bool = True) -> Dict[str, Any]:
        task = self.tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

        if task.get("status") == "completed":
            return task
        if success:
            task["status"] = "completed"
            task["last_event"] = "completed"
            task["result_payload"] = {"status": "success", "completed_at": datetime.now(timezone.utc).isoformat()}
        else:
            task["status"] = "failed"
            task["last_event"] = "failed"
            task["result_payload"] = {"status": "failed", "failed_at": datetime.now(timezone.utc).isoformat()}
        save_task(task)
        return task


service = OrchestratorService()
app = FastAPI(title="Fault-Tolerant Risk-Aware Multi-Action Orchestrator")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "edge-orchestrator"}


@app.get("/devices")
def list_devices() -> List[Dict[str, Any]]:
    return [d for d in service.devices.values()]


@app.post("/devices/register")
def register_device(request: DeviceRegistrationRequest) -> Dict[str, Any]:
    profile = request.model_dump()
    profile["remote_agent"] = True
    return service.register_device(profile)


@app.post("/telemetry")
def receive_telemetry(request: TelemetryRequest) -> Dict[str, Any]:
    return service.update_telemetry(request)


@app.post("/tasks/submit")
def submit_task(request: SubmitTaskRequest) -> Dict[str, Any]:
    return service.submit_task(request)


@app.get("/tasks")
def list_tasks() -> List[Dict[str, Any]]:
    return list(service.tasks.values())


@app.get("/tasks/{task_id}")
def get_task(task_id: str) -> Dict[str, Any]:
    task = service.tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    return task


@app.post("/tasks/{task_id}/simulate")
def simulate_task_result(task_id: str, success: bool = True) -> Dict[str, Any]:
    return service.execute_task_result(task_id, success=success)


@app.get("/overview")
def overview() -> Dict[str, Any]:
    return service.get_overview()


@app.post("/faults/{device_id}/{fault_type}")
def inject_fault(device_id: str, fault_type: str, request: FaultRequest) -> Dict[str, Any]:
    return service.trigger_fault(device_id, fault_type, request.value)


@app.get("/models")
def list_models() -> List[Dict[str, Any]]:
    return get_model_catalog()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=DEFAULT_PORT)

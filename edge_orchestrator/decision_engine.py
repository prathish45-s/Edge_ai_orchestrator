"""Transparent weighted scheduler with hard resource and availability gates."""
from __future__ import annotations

from typing import Any, Dict, List

from .models import choose_model_for_task
from .monitoring import compute_risk_score
from .config import DECISION_WEIGHTS, MODEL_LATENCY_PROXY_MS, SLA_THRESHOLDS


def score_device_for_task(device_state: Dict[str, Any], task: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    weights = DECISION_WEIGHTS
    score = (100 - float(device_state.get("cpu", 0))) * weights["cpu_available"] + (100 - float(device_state.get("ram", 0))) * weights["ram_available"]
    score += max(0, 100 - float(device_state.get("network_latency", 0))) * weights["network_available"]
    score += max(0, 100 - float(device_state.get("risk_score", 0))) * weights["risk_avoidance"]
    score -= int(device_state.get("queue_length", 0)) * weights["queue_penalty"]
    score -= weights["heavy_model_penalty"] if model_name == "resnet18" else 0
    score -= weights["low_battery_penalty"] if float(device_state.get("battery", 100)) < 15 else 0
    return {"score": round(score, 2)}


def select_action(task: Dict[str, Any], devices: List[Dict[str, Any]]) -> Dict[str, Any]:
    candidates = []
    for device in devices:
        state = device.get("state", {})
        if not state.get("available", False) or not state.get("heartbeat", True):
            continue
        if float(state.get("cpu", 0)) >= SLA_THRESHOLDS["max_cpu_percent"] or float(state.get("ram", 0)) >= SLA_THRESHOLDS["max_ram_percent"]:
            continue
        risk = compute_risk_score(state, int(device.get("historical_failures", 0)))
        enriched = {**state, "risk_score": risk["risk_score"]}
        model = choose_model_for_task(device, task)
        model_cost = MODEL_LATENCY_PROXY_MS.get(model, MODEL_LATENCY_PROXY_MS["mobilenet_v3_small"])
        compute_factor = 100.0 / max(20.0, float(device.get("cpu_capacity", 50.0)))
        estimated_latency = model_cost * compute_factor * (1 + float(state.get("cpu", 0)) / 100 + float(state.get("ram", 0)) / 200) + float(state.get("network_latency", 0))
        light_latency = MODEL_LATENCY_PROXY_MS["mobilenet_v3_small"] * compute_factor * (1 + float(state.get("cpu", 0)) / 100 + float(state.get("ram", 0)) / 200) + float(state.get("network_latency", 0))
        candidates.append({"device_id": device["device_id"], "score": score_device_for_task(enriched, task, model)["score"], "model_name": model, "risk": risk, "state": enriched, "cpu_capacity": float(device.get("cpu_capacity", 50.0)), "estimated_latency_ms": estimated_latency, "light_latency_ms": light_latency})
    if not candidates:
        return {"action": "CLOUD_FALLBACK", "chosen_device": "cloud-worker", "model_name": "mobilenet_v3_small", "reason": "No available edge device passed hard availability/resource limits; routed to the simulated cloud worker.", "score": 0.0, "replica_devices": []}
    best = max(candidates, key=lambda x: x["score"])
    original_best = best
    deadline = float(task.get("required_latency_ms", 250))
    sla_feasible = [c for c in candidates if min(c["estimated_latency_ms"], c["light_latency_ms"]) <= deadline]
    if sla_feasible:
        best = max(sla_feasible, key=lambda x: x["score"])
    else:
        return {"action": "CLOUD_FALLBACK", "chosen_device": "cloud-worker", "model_name": "mobilenet_v3_small", "reason": f"No edge model estimate meets the {deadline:.0f} ms task deadline; routed to cloud fallback.", "score": original_best["score"], "replica_devices": []}
    requested = task.get("model_name") or best["model_name"]
    action = "KEEP"
    reason = "Chosen edge node has the best weighted risk/resource score and meets the configured resource gates."
    if best["device_id"] != original_best["device_id"]:
        action, reason = "MIGRATE", f"The highest scoring node misses the {deadline:.0f} ms deadline estimate; routed to a feasible node."
    if best["estimated_latency_ms"] > deadline or (task.get("model_name") == "resnet18" and (best["state"].get("cpu", 0) > 70 or best["state"].get("ram", 0) > 75)):
        action, reason = "SWITCH_MODEL", "High CPU pressure favors the lightweight model to reduce deadline risk."
    elif float(best["state"].get("risk_score", 0)) >= 65:
        action, reason = "MIGRATE", "The selected node has elevated risk; assignment is moved to the best eligible alternative."
    if task.get("replicate") and len(candidates) > 1:
        second = max((x for x in candidates if x["device_id"] != best["device_id"]), key=lambda x: x["score"])
        action, reason = "REPLICATE", "Explicit replication request; first successful result wins and task completion is idempotent."
        replicas = [best["device_id"], second["device_id"]]
    else:
        replicas = [best["device_id"]]
    if float(task.get("required_latency_ms", 250)) < 25 and best["state"].get("network_latency", 0) > 80:
        action, reason = "CLOUD_FALLBACK", "No edge route can satisfy the configured latency constraint under current network conditions."
        return {"action": action, "chosen_device": "cloud-worker", "model_name": "mobilenet_v3_small", "reason": reason, "score": best["score"], "replica_devices": []}
    return {"action": action, "chosen_device": best["device_id"], "model_name": "mobilenet_v3_small" if action == "SWITCH_MODEL" else best["model_name"], "reason": reason, "score": best["score"], "risk": best["risk"], "replica_devices": replicas}


def build_baseline_schedulers() -> Dict[str, Any]:
    def round_robin(tasks, devices):
        return [{**t, "scheduled_device": devices[i % len(devices)]["device_id"]} for i, t in enumerate(tasks)] if devices else []
    def least_loaded(tasks, devices):
        if not devices: return []
        loads = {d["device_id"]: int(d.get("state", {}).get("queue_length", 0)) for d in devices}
        result = []
        for task in tasks:
            chosen = min(loads, key=loads.get); result.append({**task, "scheduled_device": chosen}); loads[chosen] += 1
        return result
    def fixed_threshold(tasks, devices):
        result = []
        loads = {d["device_id"]: int(d.get("state", {}).get("queue_length", 0)) for d in devices}
        for t in tasks:
            eligible = [d for d in devices if d.get("state", {}).get("available", True) and d.get("state", {}).get("cpu", 0) < 70 and d.get("state", {}).get("ram", 0) < 75]
            pool = eligible or devices
            chosen = min(pool, key=lambda d: loads[d["device_id"]])["device_id"] if pool else "cloud-worker"
            result.append({**t, "scheduled_device": chosen})
            if chosen in loads: loads[chosen] += 1
        return result
    return {"round_robin": round_robin, "least_loaded": least_loaded, "fixed_threshold": fixed_threshold}

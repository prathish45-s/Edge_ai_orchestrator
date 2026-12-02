"""Repeatable shared-host scheduling experiment; placement/faults are simulated."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict

import psutil

from edge_orchestrator.config import DEFAULT_DEVICE_PROFILES
from edge_orchestrator.decision_engine import build_baseline_schedulers, select_action
from edge_orchestrator.models import run_inference


def run_seeded_experiments(seed: int = 42, tasks_per_run: int = 20) -> Dict[str, Any]:
    rng = random.Random(seed)
    devices = []
    for profile in DEFAULT_DEVICE_PROFILES:
        devices.append({"device_id": profile.id, "cpu_capacity": profile.cpu_capacity, "ram_capacity": profile.ram_capacity,
                        "gpu_capacity": profile.gpu_capacity, "supports_gpu": profile.supports_gpu,
                        "state": {"cpu": rng.uniform(15, 65), "ram": rng.uniform(20, 60), "network_latency": profile.network_latency_ms,
                                  "temperature": rng.uniform(35, 65), "battery": profile.battery_capacity,
                                  "queue_length": 0, "available": True, "heartbeat": True}})
    tasks = [{"task_id": f"seed{seed}-{i}", "task_name": "digits-classification", "sample_index": i % 10,
              "required_latency_ms": rng.choice([80, 150, 250, 400]), "priority": rng.randint(1, 3)} for i in range(tasks_per_run)]
    strategies = build_baseline_schedulers()
    outcomes: Dict[str, Any] = {}
    for name, scheduler in strategies.items():
        assignments = scheduler(tasks, devices)
        outcomes[name] = _measure(assignments, devices, tasks)
    risk_assignments = []
    for task in tasks:
        decision = select_action(task, devices)
        risk_assignments.append({**task, "scheduled_device": decision["chosen_device"], "action": decision["action"], "reason": decision["reason"]})
    outcomes["proposed_risk_aware"] = _measure(risk_assignments, devices, tasks)
    return {"seed": seed, "tasks": tasks_per_run, "evaluation_mode": "shared-host measured inference; scheduling, device profiles, and fault-free placement are simulated",
            "results": outcomes}


def _measure(assignments, devices, tasks):
    by_id = {d["device_id"]: d for d in devices}
    latencies, completed, violations, energy, cpu_samples, ram_samples = [], 0, 0, [], [], []
    for row in assignments:
        device_id = row["scheduled_device"]
        if device_id == "cloud-worker":
            device_id = max(by_id, key=lambda key: by_id[key]["cpu_capacity"])
        before_cpu, before_ram = psutil.cpu_percent(interval=None), psutil.virtual_memory().percent
        start = time.perf_counter()
        result = run_inference("mobilenet_v3_small", device_id, row)
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)
        completed += int(bool(result["success"]))
        violations += int(elapsed_ms > float(row["required_latency_ms"]))
        energy.append(before_cpu * elapsed_ms / 1000.0)  # normalized proxy, not joules
        cpu_samples.append(before_cpu); ram_samples.append(before_ram)
    count = len(assignments)
    return {"average_inference_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0,
            "task_completion_rate": round(completed / count, 3) if count else 0,
            "task_failure_rate": round(1 - completed / count, 3) if count else 0,
            "deadline_violation_rate": round(violations / count, 3) if count else 0,
            "average_host_cpu_percent": round(statistics.mean(cpu_samples), 2) if cpu_samples else 0,
            "average_host_ram_percent": round(statistics.mean(ram_samples), 2) if ram_samples else 0,
            "throughput_tasks_per_second": round(completed / (sum(latencies) / 1000), 3) if sum(latencies) else 0,
            "energy_proxy_index": round(statistics.mean(energy), 4) if energy else 0,
            "successful_recoveries": 0, "recovery_time_ms": None, "unnecessary_migrations": None,
            "metrics_note": "Inference latency and host utilization measured on one shared host. Recovery and migration metrics are not measured in this fault-free run. Device placement is simulated."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()
    results = run_seeded_experiments(args.seed, args.tasks)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

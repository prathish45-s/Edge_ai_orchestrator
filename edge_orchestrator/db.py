from __future__ import annotations

import sqlite3
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

from .config import DB_PATH


DB_FILE = Path(DB_PATH)


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def initialize_database() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS devices (
                device_id TEXT PRIMARY KEY,
                name TEXT,
                cpu_capacity REAL,
                ram_capacity REAL,
                gpu_capacity REAL,
                supports_gpu INTEGER,
                battery_capacity REAL,
                network_latency_ms REAL,
                queue_capacity INTEGER,
                power_mode TEXT,
                notes TEXT,
                availability INTEGER,
                status TEXT,
                last_heartbeat TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT,
                cpu REAL,
                ram REAL,
                gpu REAL,
                temperature REAL,
                battery REAL,
                network_latency REAL,
                queue_length INTEGER,
                current_workload TEXT,
                available INTEGER,
                heartbeat INTEGER,
                timestamp TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                task_name TEXT,
                owner TEXT,
                model_name TEXT,
                status TEXT,
                current_device TEXT,
                required_latency_ms REAL,
                deadline_ts TEXT,
                priority INTEGER,
                created_at TEXT,
                last_event TEXT,
                result_payload TEXT,
                retry_count INTEGER,
                duplicate_guard TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT,
                action TEXT,
                chosen_device TEXT,
                model_name TEXT,
                reason TEXT,
                score REAL,
                created_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recoveries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT,
                device_id TEXT,
                event TEXT,
                details TEXT,
                created_at TEXT
            )
            """
        )
        conn.commit()


def save_device(record: Dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO devices (
                device_id, name, cpu_capacity, ram_capacity, gpu_capacity, supports_gpu,
                battery_capacity, network_latency_ms, queue_capacity, power_mode, notes,
                availability, status, last_heartbeat
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(device_id) DO UPDATE SET
                name=excluded.name,
                cpu_capacity=excluded.cpu_capacity,
                ram_capacity=excluded.ram_capacity,
                gpu_capacity=excluded.gpu_capacity,
                supports_gpu=excluded.supports_gpu,
                battery_capacity=excluded.battery_capacity,
                network_latency_ms=excluded.network_latency_ms,
                queue_capacity=excluded.queue_capacity,
                power_mode=excluded.power_mode,
                notes=excluded.notes,
                availability=excluded.availability,
                status=excluded.status,
                last_heartbeat=excluded.last_heartbeat
            """,
            (
                record["device_id"],
                record["name"],
                record["cpu_capacity"],
                record["ram_capacity"],
                record["gpu_capacity"],
                int(record.get("supports_gpu", False)),
                record["battery_capacity"],
                record["network_latency_ms"],
                record["queue_capacity"],
                record["power_mode"],
                record["notes"],
                int(record.get("availability", True)),
                record.get("status", "healthy"),
                record.get("last_heartbeat"),
            ),
        )
        conn.commit()


def save_telemetry(record: Dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO telemetry (
                device_id, cpu, ram, gpu, temperature, battery, network_latency,
                queue_length, current_workload, available, heartbeat, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["device_id"],
                record.get("cpu", 0.0),
                record.get("ram", 0.0),
                record.get("gpu", 0.0),
                record.get("temperature", 0.0),
                record.get("battery", 0.0),
                record.get("network_latency", 0.0),
                record.get("queue_length", 0),
                record.get("current_workload", "idle"),
                int(record.get("available", True)),
                int(record.get("heartbeat", True)),
                record.get("timestamp"),
            ),
        )
        conn.commit()


def save_task(task: Dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO tasks (
                task_id, task_name, owner, model_name, status, current_device,
                required_latency_ms, deadline_ts, priority, created_at, last_event,
                result_payload, retry_count, duplicate_guard
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                task_name=excluded.task_name,
                owner=excluded.owner,
                model_name=excluded.model_name,
                status=excluded.status,
                current_device=excluded.current_device,
                required_latency_ms=excluded.required_latency_ms,
                deadline_ts=excluded.deadline_ts,
                priority=excluded.priority,
                created_at=excluded.created_at,
                last_event=excluded.last_event,
                result_payload=excluded.result_payload,
                retry_count=excluded.retry_count,
                duplicate_guard=excluded.duplicate_guard
            """,
            (
                task["task_id"],
                task["task_name"],
                task.get("owner", "user"),
                task.get("model_name", "mobilenet_v3_small"),
                task.get("status", "queued"),
                task.get("current_device"),
                task.get("required_latency_ms", 250),
                task.get("deadline_ts"),
                task.get("priority", 1),
                task.get("created_at"),
                task.get("last_event"),
                json.dumps(task.get("result_payload")) if task.get("result_payload") is not None else None,
                task.get("retry_count", 0),
                task.get("duplicate_guard"),
            ),
        )
        conn.commit()


def save_decision(record: Dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO decisions (task_id, action, chosen_device, model_name, reason, score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["task_id"],
                record["action"],
                record.get("chosen_device"),
                record.get("model_name"),
                record.get("reason"),
                record.get("score", 0.0),
                record.get("created_at"),
            ),
        )
        conn.commit()


def save_recovery(record: Dict[str, Any]) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO recoveries (task_id, device_id, event, details, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                record["task_id"],
                record.get("device_id"),
                record["event"],
                record.get("details", ""),
                record.get("created_at"),
            ),
        )
        conn.commit()


def fetch_all_devices() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM devices").fetchall()
        return [dict(row) for row in rows]


def fetch_all_tasks() -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM tasks").fetchall()
        return [dict(row) for row in rows]


def fetch_recent_decisions(limit: int = 25) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM decisions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def fetch_recent_recoveries(limit: int = 10) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM recoveries ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def fetch_recent_telemetry(device_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM telemetry WHERE device_id = ? ORDER BY id DESC LIMIT ?",
            (device_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]

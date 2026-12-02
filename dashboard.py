from __future__ import annotations

import os
import json
from typing import Any, Dict

import requests
import streamlit as st

BASE_URL = os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Edge AI Orchestrator", layout="wide")
st.title("Fault tolerant edge AI orchestration")
st.caption("Live backend state · CPU/RAM from psutil in agents; battery and thermal values are simulated proxies.")


def api(method: str, path: str, **kwargs: Any) -> Any:
    response = requests.request(method, f"{BASE_URL}{path}", timeout=20, **kwargs)
    response.raise_for_status()
    return response.json()


try:
    overview: Dict[str, Any] = api("GET", "/overview")
except requests.RequestException as exc:
    st.error(f"Orchestrator API unavailable: {exc}", title="Backend connection failed")
    st.stop()

with st.container(horizontal=True):
    for label, key in [("Connected nodes", "total_connected_devices"), ("Healthy", "healthy_devices"), ("Overloaded", "overloaded_devices"), ("Failed", "failed_devices"), ("Active tasks", "active_tasks"), ("Completed", "completed_tasks"), ("Failed tasks", "failed_tasks")]:
        st.metric(label, overview.get(key, 0), border=True)

st.subheader("Submit image classification")
with st.form("submit_task", border=True):
    c1, c2, c3 = st.columns(3)
    task_name = c1.text_input("Task name", "digits_demo")
    model = c2.selectbox("Model", ["Auto", "mobilenet_v3_small", "resnet18"])
    deadline = c3.number_input("Deadline (ms)", min_value=20, max_value=10000, value=250)
    replicate = st.checkbox("Replicate on two nodes (first successful result wins)")
    uploaded = st.file_uploader("Optional image (classified as a 0–9 digit)", type=["png", "jpg", "jpeg"])
    submitted = st.form_submit_button("Submit and run", type="primary")
    if submitted:
        import base64
        body = {"task_name": task_name, "required_latency_ms": deadline, "replicate": replicate, "sample_index": 8}
        if model != "Auto":
            body["model_name"] = model
        if uploaded:
            body["image_base64"] = base64.b64encode(uploaded.getvalue()).decode("ascii")
        try:
            result = api("POST", "/tasks/submit", json=body)
            st.success(f"{result['task']['status']} · action {result['decision']['action']} · device {result['decision']['chosen_device']}")
            st.json(result["task"].get("result_payload"))
        except requests.RequestException as exc:
            st.error(str(exc))

st.subheader("Node telemetry and fault controls")
devices = api("GET", "/devices")
options = [d["device_id"] for d in devices]
if options:
    selected = st.selectbox("Target node", options)
    a, b, c = st.columns(3)
    with a:
        cpu = st.slider("Simulated CPU overload (%)", 0, 100, 95, key="cpu_value")
        if st.button("Apply CPU overload"): api("POST", f"/faults/{selected}/cpu_overload", json={"value": cpu}); st.rerun()
        ram = st.slider("Simulated memory overload (%)", 0, 100, 92, key="ram_value")
        if st.button("Apply memory overload"): api("POST", f"/faults/{selected}/memory_overload", json={"value": ram}); st.rerun()
    with b:
        latency = st.slider("Simulated network latency (ms)", 0, 500, 180)
        if st.button("Apply network degradation"): api("POST", f"/faults/{selected}/network_failure", json={"value": latency}); st.rerun()
        if st.button("Stop node"): api("POST", f"/faults/{selected}/stop", json={"value": 1}); st.rerun()
    with c:
        if st.button("Restart node"): api("POST", f"/faults/{selected}/restart", json={"value": 1}); st.rerun()
        if st.button("Trigger task failure"): api("POST", f"/faults/{selected}/task_failure", json={"value": 1}); st.rerun()

st.subheader("Current device risks")
device_rows = overview.get("devices", [])
if device_rows:
    if os.name != "nt":
        chart_data = {key: [row.get(key) for row in device_rows] for key in ("device_id", "cpu_util", "ram_util", "risk_score")}
        st.bar_chart(chart_data, x="device_id", y=["cpu_util", "ram_util", "risk_score"], alt="CPU, RAM and risk score by edge device")
    else:
        for row in device_rows:
            st.markdown(f"**{row['device_id']} · {row['status']} · risk {row['risk_score']:.1f} ({row['risk_category']})**")
            st.progress(min(100, max(0, float(row["cpu_util"]))) / 100, text=f"CPU {row['cpu_util']}%")
            st.progress(min(100, max(0, float(row["ram_util"]))) / 100, text=f"RAM {row['ram_util']}%")
            st.progress(min(100, max(0, float(row["risk_score"]))) / 100, text="Risk")
    st.json(device_rows, expanded=False)

metrics = overview.get("metrics", {})
st.subheader("Performance metrics")
with st.container(horizontal=True):
    st.metric("Completion rate", f"{metrics.get('completion_rate', 0):.1%}", border=True)
    st.metric("Mean inference latency", f"{metrics.get('average_inference_latency_ms', 0)} ms", border=True)
    st.metric("Throughput", f"{metrics.get('throughput_tasks_per_minute', 0)} tasks/min", border=True)
    st.metric("Deadline misses", f"{metrics.get('deadline_violation_rate', 0):.1%}", border=True)
    st.metric("Energy proxy index", metrics.get("energy_proxy_index", 0), border=True)
st.caption(f"{metrics.get('energy_proxy', '')} · not measured joules")

for title, key in [("Task execution history", "tasks"), ("Scheduling decisions", "decisions"), ("Recovery events", "recoveries")]:
    st.subheader(title)
    rows = overview.get(key, [])
    if rows:
        st.json(rows, expanded=False)
    else:
        st.caption("No records yet.")

st.subheader("Seeded scheduler comparison")
results_path = os.path.join(os.path.dirname(__file__), "experiments", "results", "results.json")
if os.path.exists(results_path):
    with open(results_path, encoding="utf-8") as result_file:
        experiment = json.load(result_file)
    comparison = [{"scheduler": name, **result} for name, result in experiment["results"].items()]
    st.caption(f"Seed {experiment['seed']} · {experiment['tasks']} tasks · {experiment['evaluation_mode']}")
    if os.name != "nt":
        chart_data = {"scheduler": [row["scheduler"] for row in comparison], "average_inference_latency_ms": [row["average_inference_latency_ms"] for row in comparison]}
        st.bar_chart(chart_data, x="scheduler", y="average_inference_latency_ms", alt="Measured shared-host inference latency by scheduler")
    else:
        max_latency = max([float(row["average_inference_latency_ms"]) for row in comparison] or [1])
        for row in comparison:
            st.progress(float(row["average_inference_latency_ms"]) / max_latency, text=f"{row['scheduler']}: {row['average_inference_latency_ms']} ms mean inference")
    st.markdown("| Scheduler | Mean latency (ms) | Completion | Failures | Deadline misses | Host CPU (%) | Host RAM (%) | Throughput (tasks/s) | Energy proxy |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n" + "\n".join(f"| {r['scheduler']} | {r['average_inference_latency_ms']} | {r['task_completion_rate']:.1%} | {r['task_failure_rate']:.1%} | {r['deadline_violation_rate']:.1%} | {r['average_host_cpu_percent']} | {r['average_host_ram_percent']} | {r['throughput_tasks_per_second']} | {r['energy_proxy_index']} |" for r in comparison))
else:
    st.caption("Run `py -3 experiments.py --seed 42 --tasks 20` to create measured comparison results.")

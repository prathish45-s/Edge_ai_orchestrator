# Fault tolerant risk aware edge AI orchestrator

A runnable research prototype that schedules image classification across three independent Docker edge-agent containers, monitors telemetry, scores device risk, records decisions in SQLite, and supports recovery actions. Battery and thermal values are labelled simulation proxies. CPU and RAM are collected with `psutil` inside each agent container.

## Architecture

```mermaid
flowchart LR
  UI[Streamlit dashboard] -->|REST| API[FastAPI orchestrator]
  API --> DB[(SQLite)]
  N1[Edge agent 1] -->|registration + heartbeat telemetry| API
  N2[Edge agent 2] -->|registration + heartbeat telemetry| API
  N3[Edge agent 3] -->|registration + heartbeat telemetry| API
  API -->|inference request| N1
  API -->|inference request| N2
  API -->|inference request| N3
  API -->|simulated cloud worker| CLOUD[Local fallback worker]
```

Task submission is synchronous in this prototype: the API chooses a node, executes the classifier on the selected container in Compose (or in-process in local developer mode), and returns the result. Explicit replication runs two node requests sequentially and commits the first successful result once. Agent failures trigger one re-orchestration retry. The cloud worker is a local simulated fallback, not a real cloud service.

## Start with Docker Compose

Requirements: Docker Desktop with Compose.

```powershell
docker compose up --build
```

Open the dashboard at `http://localhost:18501` and API docs at `http://localhost:18000/docs`. These host ports avoid the common local development ports; containers still communicate over port 8000 internally. Confirm nodes have registered with:

```powershell
Invoke-RestMethod http://localhost:18000/overview
```

The container nodes register themselves and send telemetry every three seconds. `docker compose stop edge-node-1` stops an actual agent container; the dashboard's Stop node control injects an orchestrator-side simulated heartbeat loss. Use `docker compose start edge-node-1` to restore the container or the dashboard Restart control to clear a simulated fault.

## Local developer mode

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m uvicorn edge_orchestrator.orchestrator:app --host 127.0.0.1 --port 18000
```

In another terminal:

```powershell
$env:ORCHESTRATOR_URL='http://127.0.0.1:18000'
py -3 -m streamlit run dashboard.py
```

Local developer mode executes the same inference function in the API process; Docker mode dispatches to the selected edge-agent container. The default service profiles allow API-only demos without containers.

## Models and evaluation

The API offers two model configurations (`mobilenet_v3_small` and `resnet18` are retained as API names). On supported Linux/Python environments these train separate scikit-learn MLP classifiers on the bundled scikit-learn Digits dataset, using a fixed stratified 75/25 train/test split and seed 42. The final container run measured 90.67% and 96.00% held-out accuracy for the light and larger MLP respectively; `/models` reports the measured value and dataset at runtime. Inference accepts an uploaded image and resizes it to 8×8 grayscale, or uses a bundled held-out sample.

Some restricted Windows installations block SciPy native DLLs. In that case, the system chooses an explicitly labelled seven-segment pixel-template fallback. Its accuracy is reported as unavailable (`null`), and it is suitable only for the synthetic digit demo. The fallback does not represent the stated MLP model's accuracy.

## Risk and decisions

The transparent baseline risk score combines CPU, RAM and their recent trend, temperature, network latency, queue length, availability, and historical failures. Its weights, decision weights, model latency proxies, and hard 95% CPU/RAM exclusion gates are configurable in `edge_orchestrator/config.py`. Model deadline costs of 80 ms (light) and 180 ms (larger) are scheduling proxies, not measured inference latency. Risk confidence is heuristic; no trained future-failure predictor is claimed. The engine can return KEEP, MIGRATE, SWITCH_MODEL, REPLICATE, or CLOUD_FALLBACK with a reason. Replication must be explicitly requested. No reinforcement learning is used.

## Fault injection and demonstration

The dashboard can submit a classification task, optionally upload a digit image, request replication, and inject simulated CPU, memory, network, stop, restart, or task-failure events. Equivalent API examples:

```powershell
Invoke-RestMethod -Method Post http://localhost:18000/tasks/submit -ContentType 'application/json' -Body '{"task_name":"digit-demo","sample_index":8,"required_latency_ms":250}'
Invoke-RestMethod -Method Post http://localhost:18000/faults/edge-node-1/cpu_overload -ContentType 'application/json' -Body '{"value":92}'
Invoke-RestMethod http://localhost:18000/overview
```

The tests cover healthy task execution, telemetry risk changes, model switching, cloud fallback, restart, and duplicate completion protection. For actual heartbeat loss, stop a Compose agent and observe telemetry age/status in `/devices`; the UI fault control injects a simulated unavailable state immediately.

## Seeded experiment

```powershell
py -3 experiments.py --seed 42 --tasks 20
```

This compares Round Robin, Least Loaded, Fixed Threshold, and the proposed risk-aware scheduler. It measures actual classifier latency and host CPU/RAM on the shared machine; placement, node capacity profiles, and the fault-free scheduling workload are simulated. The energy value is a normalized CPU×time proxy, not joules. Recovery time, successful recovery count, and unnecessary migrations are explicitly left unmeasured in this fault-free experiment. Results are written to `experiments/results/results.json` and displayed on the dashboard.

## Tests

```powershell
py -3 -m pytest -q
```

## API overview

- `GET /health`, `GET /overview`, `GET /devices`, `GET /models`
- `POST /devices/register`, `POST /telemetry`
- `POST /tasks/submit`, `GET /tasks`, `GET /tasks/{task_id}`
- `POST /faults/{device_id}/{fault_type}`
- `POST /tasks/{task_id}/simulate?success=true|false` (idempotent after completion)

SQLite database path is `edge_orchestrator.db` in the process working directory.

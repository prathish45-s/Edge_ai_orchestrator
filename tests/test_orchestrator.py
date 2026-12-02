from fastapi.testclient import TestClient

from edge_orchestrator.orchestrator import app, OrchestratorService


client = TestClient(app)


def test_health():
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok'


def test_overview_has_default_devices():
    response = client.get('/overview')
    assert response.status_code == 200
    overview = response.json()
    assert overview['total_connected_devices'] == 3


def test_submit_task_generates_decision():
    response = client.post('/tasks/submit', json={'task_name': 'inference-task', 'owner': 'demo', 'required_latency_ms': 180, 'priority': 2})
    assert response.status_code == 200
    payload = response.json()
    assert payload['task']['task_name'] == 'inference-task'
    assert payload['decision']['chosen_device'] in {'edge-node-1', 'edge-node-2', 'edge-node-3', 'cloud-worker'}
    assert payload['task']['status'] == 'completed'
    assert payload['task']['result_payload']['success'] is True
    assert isinstance(payload['task']['result_payload']['prediction'], int)
    restored = OrchestratorService()
    assert restored.tasks[payload['task']['task_id']]['status'] == 'completed'
    assert isinstance(restored.tasks[payload['task']['task_id']]['result_payload'], dict)


def test_memory_pressure_changes_risk():
    before = client.post('/telemetry', json={'device_id': 'edge-node-1', 'cpu': 20, 'ram': 20, 'network_latency': 55}).json()['risk']['risk_score']
    after = client.post('/telemetry', json={'device_id': 'edge-node-1', 'cpu': 20, 'ram': 90, 'network_latency': 55}).json()['risk']['risk_score']
    assert after > before


def test_replication_runs_and_commits_one_task():
    response = client.post('/tasks/submit', json={'task_name': 'replica-demo', 'replicate': True})
    assert response.status_code == 200
    body = response.json()
    assert body['decision']['action'] == 'REPLICATE'
    assert body['task']['status'] == 'completed'
    task_id = body['task']['task_id']
    result = client.post(f'/tasks/{task_id}/simulate?success=true').json()
    assert result['status'] == 'completed'


def test_cloud_fallback_and_restart():
    for device in ('edge-node-1', 'edge-node-2', 'edge-node-3'):
        client.post(f'/faults/{device}/stop', json={'value': 1})
    task = client.post('/tasks/submit', json={'task_name': 'cloud-demo'}).json()
    assert task['decision']['action'] == 'CLOUD_FALLBACK'
    for device in ('edge-node-1', 'edge-node-2', 'edge-node-3'):
        client.post(f'/faults/{device}/restart', json={'value': 1})
    assert client.get('/overview').json()['healthy_devices'] == 3


def test_heavy_model_switch_under_cpu_pressure():
    for device in ('edge-node-1', 'edge-node-2', 'edge-node-3'):
        client.post('/telemetry', json={'device_id': device, 'cpu': 80, 'ram': 25, 'network_latency': 20})
    body = client.post('/tasks/submit', json={'task_name': 'switch-demo', 'model_name': 'resnet18'}).json()
    assert body['decision']['action'] == 'SWITCH_MODEL'
    assert body['task']['model_name'] == 'mobilenet_v3_small'

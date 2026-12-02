"""Two measured local digits classifiers with an explicit restricted-host fallback."""
from __future__ import annotations

import base64
import io
import os
import time
from functools import lru_cache
from typing import Any, Dict

from PIL import Image, ImageDraw

MODEL_SPECS = {
    "mobilenet_v3_small": {"name": "digits_mlp_light", "version": "1.0", "hidden": (32,), "memory_requirement_mb": 32},
    "resnet18": {"name": "digits_mlp_accurate", "version": "1.0", "hidden": (64, 32), "memory_requirement_mb": 48},
}


def _template_model():
    class Classifier:
        def __init__(self):
            segments = {0:"abcdef",1:"bc",2:"abged",3:"abgcd",4:"fgbc",5:"afgcd",6:"afgecd",7:"abc",8:"abcdefg",9:"abfgcd"}
            coords = {"a":(2,1,5,1),"b":(6,2,6,4),"c":(6,5,6,7),"d":(2,8,5,8),"e":(1,5,1,7),"f":(1,2,1,4),"g":(2,4,5,4)}
            self.templates = []
            for digit in range(10):
                image = Image.new("L", (8, 10), 0); draw = ImageDraw.Draw(image)
                for segment in segments[digit]: draw.line(coords[segment], fill=255, width=1)
                self.templates.append([v / 16 for v in image.resize((8, 8)).tobytes()])
        def predict(self, rows):
            return [min(range(10), key=lambda d: sum((float(a)-b)**2 for a,b in zip(row,self.templates[d]))) for row in rows]
        def predict_proba(self, rows):
            result=[]
            for row in rows:
                scores=[1/(0.01+sum((float(a)-b)**2 for a,b in zip(row,t))) for t in self.templates]
                total=sum(scores); result.append([x/total for x in scores])
            return result
    return Classifier()


@lru_cache(maxsize=2)
def _model(alias: str):
    spec = MODEL_SPECS[alias]
    if os.name == "nt":
        return _template_model(), None, [], [], "none (restricted Windows native ML; accuracy not measured)", "template_classifier_fallback"
    try:
        from sklearn.datasets import load_digits
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        data = load_digits()
        x_train, x_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.25, random_state=42, stratify=data.target)
        model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=spec["hidden"], max_iter=500, random_state=42, early_stopping=True))
        model.fit(x_train, y_train)
        accuracy = float(accuracy_score(y_test, model.predict(x_test)))
        return model, accuracy, x_test.tolist(), y_test.tolist(), "scikit-learn Digits (25% stratified test split, seed=42)", "measured_local_ml_inference"
    except (ImportError, OSError):
        return _template_model(), None, [], [], "none (native ML unavailable; accuracy not measured)", "template_classifier_fallback"


def get_model_catalog() -> list[Dict[str, Any]]:
    catalog = []
    for alias, spec in MODEL_SPECS.items():
        _, accuracy, _, _, dataset, status = _model(alias)
        catalog.append({"name": alias, "implementation_name": spec["name"], "version": spec["version"], "model_size_mb": None,
                        "memory_requirement_mb": spec["memory_requirement_mb"], "expected_latency_ms": None,
                        "measured_accuracy": round(accuracy, 4) if accuracy is not None else None, "evaluation_dataset": dataset,
                        "runtime_mode": status, "hardware_compatibility": ["cpu"],
                        "measurement_note": "Accuracy is measured only for the bundled held-out digits split; template fallback has no validated accuracy."})
    return catalog


def choose_model_for_task(device_profile: Dict[str, Any], task: Dict[str, Any]) -> str:
    if task.get("model_name"):
        return str(task["model_name"])
    return "mobilenet_v3_small" if float(task.get("required_latency_ms", 250)) < 120 or float(device_profile.get("cpu_capacity", 100)) < 70 else "resnet18"


def run_inference(model_name: str, device_id: str, task: Dict[str, Any]) -> Dict[str, Any]:
    alias = model_name if model_name in MODEL_SPECS else "mobilenet_v3_small"
    classifier, accuracy, x_test, y_test, dataset, status = _model(alias)
    start = time.perf_counter()
    payload = task.get("image_base64")
    if payload:
        image = Image.open(io.BytesIO(base64.b64decode(payload))).convert("L").resize((8, 8))
        sample = [[float(v) / 16 for v in image.tobytes()]]
        source = "uploaded_image_resized_to_8x8"
    elif x_test:
        index = int(task.get("sample_index", 0)) % len(x_test)
        sample = [x_test[index]]
        source = "bundled_digits_held_out_sample"
    else:
        sample = [_template_model().templates[8]]
        source = "synthetic_seven_segment_digit_8"
    prediction = int(classifier.predict(sample)[0])
    confidence = float(max(classifier.predict_proba(sample)[0]))
    return {"success": True, "status": status, "model_name": alias, "device_id": device_id,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3), "prediction": prediction,
            "confidence": round(confidence, 4), "evaluation_accuracy": round(accuracy, 4) if accuracy is not None else None,
            "evaluation_dataset": dataset, "sample_source": source,
            "sample_label_for_bundled_example": int(y_test[index]) if not payload and x_test else (8 if source.startswith("synthetic") else None)}

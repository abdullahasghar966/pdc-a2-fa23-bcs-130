"""Food-101 classifier service (FA23-BCS-130).

GET  /accuracy -> values read from metrics.json (written by the training notebook)
POST /predict  -> multipart file field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from flask import Flask, jsonify, request
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
STUDENT_ID = "FA23-BCS-130"

torch.set_num_threads(max(1, os.cpu_count() or 1))

app = Flask(__name__)

# ---- load model once at start-up -------------------------------------------
_ckpt = torch.load(os.path.join(HERE, "model.pt"), map_location="cpu")
CLASSES = list(_ckpt["classes"])
MODEL = torchvision.models.resnet50(weights=None)
MODEL.fc = nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict(_ckpt["state_dict"])
MODEL.eval()
del _ckpt

TF = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def read_metrics():
    with open(os.path.join(HERE, "metrics.json")) as f:
        return json.load(f)


@app.get("/accuracy")
def accuracy():
    m = read_metrics()
    return jsonify({
        "accuracy": float(m["accuracy"]),
        "model_version": str(m["model_version"]),
        "trained_on_batch": str(m["trained_on_batch"]),
        "gpus": int(m["gpus"]),
        "train_minutes": float(m["train_minutes"]),
        "student_id": m.get("student_id", STUDENT_ID),
    })


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "send a multipart file in field 'image'"}), 400
    try:
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
    except Exception:
        return jsonify({"error": "could not read image"}), 400
    x = TF(img).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(MODEL(x), dim=1)[0]
    conf, idx = probs.max(0)
    return jsonify({"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)})


@app.get("/")
def root():
    return jsonify({"status": "ok", "endpoints": ["/accuracy", "/predict"]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)

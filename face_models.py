import json
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from config import CAMERA_DETECTOR, DISTANCE_METRIC, MODELS, THRESHOLDS_PATH


@lru_cache(maxsize=1)
def _deepface():
    try:
        from deepface import DeepFace
    except ImportError as exc:
        raise RuntimeError(
            "DeepFace não está disponível neste Python. Execute INSTALAR_SEM_VENV.bat"
        ) from exc
    return DeepFace


def deepface_name(display_name: str) -> str:
    if display_name not in MODELS:
        raise ValueError(f"Modelo inválido: {display_name}")
    return MODELS[display_name]


MODEL_NORMALIZATION = {
    "FaceNet": "Facenet",
    "VGG-Face": "VGGFace",
}


def normalize_l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v if norm == 0 else v / norm


def extract_embedding(
    image_bgr: np.ndarray,
    display_model: str,
    detector_backend: str = CAMERA_DETECTOR,
    enforce_detection: bool = True,
):
    DeepFace = _deepface()
    start = time.perf_counter()
    reps = DeepFace.represent(
        img_path=image_bgr,
        model_name=deepface_name(display_model),
        detector_backend=detector_backend,
        enforce_detection=enforce_detection,
        align=True if detector_backend != "skip" else False,
        normalization=MODEL_NORMALIZATION[display_model],
    )
    elapsed = time.perf_counter() - start
    if not reps:
        raise RuntimeError("Nenhuma representação facial foi gerada.")
    emb = normalize_l2(np.asarray(reps[0]["embedding"], dtype=np.float32))
    return emb, elapsed


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def load_threshold(display_model: str) -> float:
    path = Path(THRESHOLDS_PATH)
    if not path.exists():
        raise RuntimeError(
            "Threshold experimental ainda não foi gerado. Execute primeiro: "
            "python src/experiment_lfw.py"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if display_model not in data:
        raise RuntimeError(f"Threshold de {display_model} não encontrado em {path.name}.")
    return float(data[display_model]["threshold_medio"])

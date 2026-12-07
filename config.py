from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "resultados"
CAPTURES_DIR = ROOT / "capturas"
DB_PATH = DATA_DIR / "sistema.db"
THRESHOLDS_PATH = RESULTS_DIR / "thresholds.json"

for p in (DATA_DIR, RESULTS_DIR, CAPTURES_DIR):
    p.mkdir(parents=True, exist_ok=True)

MODELS = {
    "FaceNet": "Facenet",
    "VGG-Face": "VGG-Face",
}

# No protótipo com câmera é usado o detector OpenCV, igualmente para ambos os modelos.
CAMERA_DETECTOR = "opencv"
# No LFW carregado pelo scikit-learn as imagens já são recortes faciais padronizados.
LFW_DETECTOR = "skip"
DISTANCE_METRIC = "euclidean"

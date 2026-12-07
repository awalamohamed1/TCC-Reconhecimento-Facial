import sys
import time
import numpy as np
import cv2
from sklearn.datasets import fetch_lfw_pairs

print('Python usado:', sys.executable)

try:
    from deepface import DeepFace
    print('DeepFace: OK')
except Exception as exc:
    print('ERRO ao importar DeepFace:')
    print(repr(exc))
    raise

from config import MODELS, LFW_DETECTOR
from face_models import extract_embedding, euclidean

print('Carregando LFW para teste de fumaça...')
lfw = fetch_lfw_pairs(subset='10_folds', color=True, resize=1.0, funneled=True, slice_=None)
print(f'LFW carregado: {len(lfw.pairs)} pares')

# Apenas um par para validar inferência dos dois modelos.
pair = lfw.pairs[0]
label = int(lfw.target[0])

def to_bgr(img):
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

for model_name in MODELS:
    print(f'\n[{model_name}] carregando modelo e gerando embeddings...')
    t0 = time.perf_counter()
    a = to_bgr(pair[0])
    b = to_bgr(pair[1])
    ea, ta = extract_embedding(a, model_name, detector_backend=LFW_DETECTOR, enforce_detection=False)
    print(f'[{model_name}] primeira imagem OK | dimensão={ea.shape[0]} | {ta:.2f}s')
    eb, tb = extract_embedding(b, model_name, detector_backend=LFW_DETECTOR, enforce_detection=False)
    dist = euclidean(ea, eb)
    elapsed = time.perf_counter() - t0
    print(f'[{model_name}] segunda imagem OK | {tb:.2f}s')
    print(f'[{model_name}] distância do par={dist:.6f} | classe real={label} | total={elapsed:.2f}s')

print('\nTESTE RÁPIDO CONCLUÍDO COM SUCESSO.')
print('Agora o ambiente está pronto para o EXPERIMENTO_FINAL.bat.')

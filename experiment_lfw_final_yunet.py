import hashlib
import json
import math
import os
import platform
import sys
import time
from importlib.metadata import version as pkg_version
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_lfw_pairs

from config import MODELS, ROOT
from face_models import extract_embedding, euclidean

DETECTOR = "yunet"
RESULTS_DIR = ROOT / "resultados_final_yunet"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# IC 95% com distribuição t para 10 folds (df=9).
T95_DF9 = 2.2621571627409915


def image_hash(img: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def rgb_to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)

    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32, copy=False)
        finite = arr[np.isfinite(arr)]
        max_val = float(finite.max()) if finite.size else 0.0
        if max_val <= 1.5:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 3 and arr.shape[-1] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr


def optimal_threshold(distances: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(distances)
    d = np.asarray(distances)[order]
    y = np.asarray(labels, dtype=int)[order]

    correct = int(np.sum(y == 0))
    best_correct = correct
    best_k = -1

    for k, label in enumerate(y):
        correct += 1 if label == 1 else -1
        if correct > best_correct:
            best_correct = correct
            best_k = k

    if best_k < 0:
        return float(d[0] - 1e-6)
    if best_k >= len(d) - 1:
        return float(d[-1] + 1e-6)
    return float((d[best_k] + d[best_k + 1]) / 2.0)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "acuracia": float(accuracy),
        "fpr": float(fpr),
        "fnr": float(fnr),
    }


def safe_version(package):
    try:
        return pkg_version(package)
    except Exception:
        return None


def save_environment():
    uname = platform.uname()

    data = {
        "python": sys.version,
        "sistema_operacional": platform.platform(),
        "system": uname.system,
        "release": uname.release,
        "version_os": uname.version,
        "machine": uname.machine,
        "processor": uname.processor,
        "cpu_logical": os.cpu_count(),
    }

    try:
        import psutil
        data["cpu_fisico"] = psutil.cpu_count(logical=False)
        data["ram_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        pass

    packages = [
        "deepface",
        "opencv-python",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "tensorflow",
        "keras",
        "psutil",
    ]
    data["bibliotecas"] = {
        package: safe_version(package)
        for package in packages
        if safe_version(package) is not None
    }

    data["configuracao_experimental"] = {
        "dataset": "LFW - fetch_lfw_pairs(subset='10_folds')",
        "pares": 6000,
        "folds": 10,
        "pares_por_fold": 600,
        "positivos_totais": 3000,
        "negativos_totais": 3000,
        "funneled": True,
        "resize": 1.0,
        "slice": None,
        "detector_backend": DETECTOR,
        "alinhamento": True,
        "enforce_detection": False,
        "distancia": "Euclidiana",
        "normalizacao_embedding": "L2 manual após DeepFace.represent",
        "normalizacao_por_modelo": {
            "FaceNet": "Facenet",
            "VGG-Face": "VGGFace",
        },
        "modelos_deepface": {
            "FaceNet": MODELS["FaceNet"],
            "VGG-Face": MODELS["VGG-Face"],
        },
        "threshold": "Estimado dentro da validação cruzada: 9 folds treino, 1 fold teste",
    }

    path = RESULTS_DIR / "ambiente_experimental.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def get_embedding_cached(cache, image, model_name):
    key = image_hash(image)
    if key in cache:
        return cache[key]

    emb, elapsed = extract_embedding(
        image,
        model_name,
        detector_backend=DETECTOR,
        enforce_detection=False,
    )
    cache[key] = (emb, elapsed)
    return emb, elapsed


def summarize_folds(fold_df):
    acc = fold_df["acuracia"].to_numpy(dtype=float)
    fpr = fold_df["fpr"].to_numpy(dtype=float)
    fnr = fold_df["fnr"].to_numpy(dtype=float)

    acc_mean = float(np.mean(acc))
    acc_sd = float(np.std(acc, ddof=1))
    acc_se = float(acc_sd / math.sqrt(len(acc)))
    margin = T95_DF9 * acc_se

    return {
        "acuracia_media_folds": acc_mean,
        "acuracia_desvio_folds": acc_sd,
        "acuracia_erro_padrao": acc_se,
        "acuracia_ic95_inferior": max(0.0, acc_mean - margin),
        "acuracia_ic95_superior": min(1.0, acc_mean + margin),
        "fpr_media_folds": float(np.mean(fpr)),
        "fpr_desvio_folds": float(np.std(fpr, ddof=1)),
        "fnr_media_folds": float(np.mean(fnr)),
        "fnr_desvio_folds": float(np.std(fnr, ddof=1)),
    }


def run_model(model_name, pairs, labels, folds):
    cache = {}
    rows = []

    print(f"\n=== {model_name} + {DETECTOR}: 6000 pares ===")

    for i in range(len(pairs)):
        a = rgb_to_bgr_uint8(pairs[i, 0])
        b = rgb_to_bgr_uint8(pairs[i, 1])

        emb_a, ta = get_embedding_cached(cache, a, model_name)
        emb_b, tb = get_embedding_cached(cache, b, model_name)

        t0 = time.perf_counter()
        dist = euclidean(emb_a, emb_b)
        verification_time = time.perf_counter() - t0

        rows.append({
            "modelo": model_name,
            "detector": DETECTOR,
            "indice_par": i,
            "fold": int(folds[i]),
            "classe_real": int(labels[i]),
            "distancia": float(dist),
            "tempo_embedding_a": float(ta),
            "tempo_embedding_b": float(tb),
            "tempo_verificacao": float(verification_time),
        })

        if (i + 1) % 100 == 0 or i + 1 == len(pairs):
            print(
                f"{model_name}: {i + 1}/{len(pairs)} pares | "
                f"imagens únicas: {len(cache)}"
            )

    df = pd.DataFrame(rows)
    df["threshold"] = np.nan
    df["classe_predita"] = -1

    thresholds = []
    fold_rows = []

    for fold in range(10):
        test_mask = df["fold"] == fold
        train = df.loc[~test_mask]
        test = df.loc[test_mask]

        threshold = optimal_threshold(
            train["distancia"].to_numpy(),
            train["classe_real"].to_numpy(),
        )

        pred = (test["distancia"].to_numpy() <= threshold).astype(int)
        m = metrics(test["classe_real"].to_numpy(), pred)

        thresholds.append(float(threshold))
        df.loc[test_mask, "threshold"] = threshold
        df.loc[test_mask, "classe_predita"] = pred

        fold_rows.append({
            "modelo": model_name,
            "detector": DETECTOR,
            "fold": fold + 1,
            "threshold": float(threshold),
            "n_pares": int(test_mask.sum()),
            **m,
        })

    fold_df = pd.DataFrame(fold_rows)
    overall = metrics(df["classe_real"], df["classe_predita"])
    fold_summary = summarize_folds(fold_df)

    unique_times = np.array([t for _, t in cache.values()], dtype=float)

    pos = df.loc[df["classe_real"] == 1, "distancia"]
    neg = df.loc[df["classe_real"] == 0, "distancia"]

    summary = {
        "modelo": model_name,
        "detector": DETECTOR,
        **overall,
        **fold_summary,
        "threshold_medio": float(np.mean(thresholds)),
        "threshold_desvio": float(np.std(thresholds, ddof=1)),
        "tempo_medio_embedding": float(np.mean(unique_times)),
        "tempo_mediano_embedding": float(np.median(unique_times)),
        "tempo_desvio_embedding": float(np.std(unique_times, ddof=1)),
        "tempo_medio_verificacao": float(df["tempo_verificacao"].mean()),
        "pares": int(len(df)),
        "imagens_unicas": int(len(cache)),
        "dimensao_embedding": int(next(iter(cache.values()))[0].shape[0]),
        "distancia_media_positivos": float(pos.mean()),
        "distancia_media_negativos": float(neg.mean()),
        "separacao_media": float(neg.mean() - pos.mean()),
    }

    return df, fold_df, summary


def save_plots(summary_df):
    labels = summary_df["modelo"].tolist()

    # Acurácia média por fold com desvio-padrão.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, summary_df["acuracia_media_folds"])
    ax.errorbar(
        labels,
        summary_df["acuracia_media_folds"],
        yerr=summary_df["acuracia_desvio_folds"],
        fmt="none",
        capsize=5,
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Acurácia")
    ax.set_title("Acurácia média nos 10 folds")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "grafico_acuracia_folds.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width/2, summary_df["fpr"], width, label="FPR")
    ax.bar(x + width/2, summary_df["fnr"], width, label="FNR")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Taxa")
    ax.set_title("Taxas de falso positivo e falso negativo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "grafico_erros.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, summary_df["tempo_medio_embedding"])
    ax.set_ylabel("Segundos")
    ax.set_title("Tempo médio de geração do embedding")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "grafico_tempo_embedding.png", dpi=180)
    plt.close(fig)


def main():
    environment = save_environment()

    print("Carregando LFW oficial (10 folds)...")
    lfw = fetch_lfw_pairs(
        subset="10_folds",
        color=True,
        resize=1.0,
        funneled=True,
        slice_=None,
    )

    pairs = lfw.pairs
    labels = lfw.target.astype(int)

    if len(pairs) != 6000:
        raise RuntimeError(
            f"Esperados 6000 pares no protocolo oficial; recebido: {len(pairs)}"
        )

    if int(np.sum(labels == 1)) != 3000 or int(np.sum(labels == 0)) != 3000:
        raise RuntimeError(
            "Distribuição inesperada no LFW: esperado 3000 positivos e 3000 negativos."
        )

    sample_raw = np.asarray(pairs[0, 0])
    sample_bgr = rgb_to_bgr_uint8(sample_raw)

    print(
        "Sanidade da imagem: "
        f"dtype={sample_raw.dtype}; "
        f"original=[{float(np.nanmin(sample_raw)):.4f}, "
        f"{float(np.nanmax(sample_raw)):.4f}]; "
        f"convertida=[{int(sample_bgr.min())}, {int(sample_bgr.max())}]"
    )

    if int(sample_bgr.max()) <= 1:
        raise RuntimeError("Conversão do LFW para uint8 falhou.")

    folds = np.repeat(np.arange(10), 600)

    summaries = []

    for model_name in ["FaceNet", "VGG-Face"]:
        pair_df, fold_df, summary = run_model(
            model_name,
            pairs,
            labels,
            folds,
        )

        safe = model_name.replace("-", "_")
        pair_df.to_csv(
            RESULTS_DIR / f"resultados_pares_{safe}_yunet.csv",
            index=False,
        )
        fold_df.to_csv(
            RESULTS_DIR / f"resultados_folds_{safe}_yunet.csv",
            index=False,
        )
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(
        RESULTS_DIR / "resumo_resultados_final_yunet.csv",
        index=False,
    )

    # Tabela compacta específica para o texto do TCC.
    table_cols = [
        "modelo",
        "tp", "tn", "fp", "fn",
        "acuracia",
        "acuracia_media_folds",
        "acuracia_desvio_folds",
        "acuracia_erro_padrao",
        "acuracia_ic95_inferior",
        "acuracia_ic95_superior",
        "fpr",
        "fnr",
        "threshold_medio",
        "threshold_desvio",
        "tempo_medio_embedding",
        "tempo_mediano_embedding",
        "tempo_medio_verificacao",
        "dimensao_embedding",
    ]
    summary_df[table_cols].to_csv(
        RESULTS_DIR / "tabela_resultados_tcc.csv",
        index=False,
    )

    thresholds = {
        row["modelo"]: {
            "detector": DETECTOR,
            "threshold_medio": row["threshold_medio"],
            "threshold_desvio": row["threshold_desvio"],
        }
        for row in summaries
    }
    (RESULTS_DIR / "thresholds_yunet.json").write_text(
        json.dumps(thresholds, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_plots(summary_df)

    print("\n=== RESULTADO FINAL ===")
    display_cols = [
        "modelo",
        "acuracia_media_folds",
        "acuracia_desvio_folds",
        "fpr",
        "fnr",
        "threshold_medio",
        "tempo_medio_embedding",
        "dimensao_embedding",
    ]
    print(summary_df[display_cols].to_string(index=False))

    print("\nArquivos salvos em:")
    print(RESULTS_DIR)
    print("\nEnvie para revisão:")
    print(" - resumo_resultados_final_yunet.csv")
    print(" - resultados_folds_FaceNet_yunet.csv")
    print(" - resultados_folds_VGG_Face_yunet.csv")
    print(" - ambiente_experimental.json")


if __name__ == "__main__":
    main()

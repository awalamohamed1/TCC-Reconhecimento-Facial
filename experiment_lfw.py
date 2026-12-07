import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_lfw_pairs
from sklearn.model_selection import train_test_split

from config import LFW_DETECTOR, MODELS, RESULTS_DIR
from face_models import extract_embedding, euclidean


def image_hash(img: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def rgb_to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    """Converte imagens do scikit-learn (RGB float [0,1]) para BGR uint8 [0,255]."""
    arr = np.asarray(img)

    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32, copy=False)
        # fetch_lfw_pairs retorna pixels normalizados no intervalo [0, 1].
        # Sem esta reescala, a conversão direta para uint8 transforma quase
        # toda a imagem em valores 0 ou 1, destruindo a informação visual.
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
    d = distances[order]
    y = labels[order].astype(int)

    # threshold abaixo do mínimo => tudo classificado como negativo
    correct = int(np.sum(y == 0))
    best_correct = correct
    best_k = -1

    for k, label in enumerate(y):
        # ao atravessar este item, ele passa de negativo para positivo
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
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, acuracia=accuracy, fpr=fpr, fnr=fnr)


def get_embedding_cached(cache, image, model_name):
    key = image_hash(image)
    if key in cache:
        return cache[key]
    emb, elapsed = extract_embedding(
        image,
        model_name,
        detector_backend=LFW_DETECTOR,
        enforce_detection=False,
    )
    cache[key] = (emb, elapsed)
    return emb, elapsed


def run_model(model_name, pairs, labels, folds, limit=None):
    cache = {}
    rows = []
    n = len(pairs) if limit is None else min(limit, len(pairs))

    print(f"\n=== {model_name}: processando {n} pares ===")
    for i in range(n):
        a = rgb_to_bgr_uint8(pairs[i, 0])
        b = rgb_to_bgr_uint8(pairs[i, 1])
        emb_a, ta = get_embedding_cached(cache, a, model_name)
        emb_b, tb = get_embedding_cached(cache, b, model_name)

        t0 = time.perf_counter()
        dist = euclidean(emb_a, emb_b)
        verify_time = time.perf_counter() - t0
        rows.append(
            {
                "modelo": model_name,
                "indice_par": i,
                "fold": int(folds[i]),
                "classe_real": int(labels[i]),
                "distancia": dist,
                "tempo_embedding_a": ta,
                "tempo_embedding_b": tb,
                "tempo_verificacao": verify_time,
            }
        )
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"{model_name}: {i+1}/{n} pares | imagens únicas: {len(cache)}")

    df = pd.DataFrame(rows)
    thresholds = []
    fold_rows = []

    unique_folds = sorted(df["fold"].unique())
    # Em execução parcial, exige no mínimo 2 folds para validação cruzada.
    if len(unique_folds) < 2:
        raise RuntimeError("A execução parcial precisa conter pelo menos dois folds.")

    df["threshold"] = np.nan
    df["classe_predita"] = -1

    for fold in unique_folds:
        test_mask = df["fold"] == fold
        train = df.loc[~test_mask]
        test = df.loc[test_mask]
        th = optimal_threshold(train["distancia"].to_numpy(), train["classe_real"].to_numpy())
        pred = (test["distancia"].to_numpy() <= th).astype(int)
        m = metrics(test["classe_real"].to_numpy(), pred)
        thresholds.append(th)
        df.loc[test_mask, "threshold"] = th
        df.loc[test_mask, "classe_predita"] = pred
        fold_rows.append({"modelo": model_name, "fold": int(fold), "threshold": th, **m})

    overall = metrics(df["classe_real"], df["classe_predita"])
    unique_times = [t for _, t in cache.values()]
    summary = {
        "modelo": model_name,
        **overall,
        "threshold_medio": float(np.mean(thresholds)),
        "threshold_desvio": float(np.std(thresholds, ddof=1)) if len(thresholds) > 1 else 0.0,
        "tempo_medio_embedding": float(np.mean(unique_times)),
        "tempo_mediano_embedding": float(np.median(unique_times)),
        "tempo_medio_verificacao": float(df["tempo_verificacao"].mean()),
        "pares": int(len(df)),
        "imagens_unicas": int(len(cache)),
        "dimensao_embedding": int(next(iter(cache.values()))[0].shape[0]),
    }
    return df, pd.DataFrame(fold_rows), summary



def run_diagnostic(model_name, pairs, labels, n_pairs=200, random_state=42):
    """Diagnóstico rápido e estratificado; não substitui o protocolo oficial de 10 folds."""
    labels = np.asarray(labels, dtype=int)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)
    half = max(2, n_pairs // 2)
    n_pos = min(half, len(pos_idx))
    n_neg = min(n_pairs - n_pos, len(neg_idx))
    if n_neg < 2:
        n_neg = min(half, len(neg_idx))
    rng = np.random.default_rng(random_state)
    selected = np.concatenate([
        rng.choice(pos_idx, size=n_pos, replace=False),
        rng.choice(neg_idx, size=n_neg, replace=False),
    ])
    rng.shuffle(selected)

    cache = {}
    rows = []
    print(f"\n=== {model_name}: diagnóstico estratificado com {len(selected)} pares ===")
    for j, i in enumerate(selected, start=1):
        a = rgb_to_bgr_uint8(pairs[i, 0])
        b = rgb_to_bgr_uint8(pairs[i, 1])
        emb_a, ta = get_embedding_cached(cache, a, model_name)
        emb_b, tb = get_embedding_cached(cache, b, model_name)
        t0 = time.perf_counter()
        dist = euclidean(emb_a, emb_b)
        verify_time = time.perf_counter() - t0
        rows.append({
            "modelo": model_name,
            "indice_par_original": int(i),
            "classe_real": int(labels[i]),
            "distancia": dist,
            "tempo_embedding_a": ta,
            "tempo_embedding_b": tb,
            "tempo_verificacao": verify_time,
        })
        if j % 50 == 0 or j == len(selected):
            print(f"{model_name}: {j}/{len(selected)} pares | imagens únicas: {len(cache)}")

    df = pd.DataFrame(rows)
    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.5,
        random_state=random_state,
        stratify=df["classe_real"].to_numpy(),
    )
    train = df.iloc[train_idx]
    test = df.iloc[test_idx].copy()
    th = optimal_threshold(train["distancia"].to_numpy(), train["classe_real"].to_numpy())
    pred = (test["distancia"].to_numpy() <= th).astype(int)
    test["threshold"] = th
    test["classe_predita"] = pred
    m = metrics(test["classe_real"].to_numpy(), pred)
    unique_times = [t for _, t in cache.values()]
    summary = {
        "modelo": model_name,
        **m,
        "threshold_diagnostico": float(th),
        "tempo_medio_embedding": float(np.mean(unique_times)),
        "tempo_mediano_embedding": float(np.median(unique_times)),
        "tempo_medio_verificacao": float(df["tempo_verificacao"].mean()),
        "pares_processados": int(len(df)),
        "pares_teste": int(len(test)),
        "imagens_unicas": int(len(cache)),
        "dimensao_embedding": int(next(iter(cache.values()))[0].shape[0]),
    }
    return df, test, summary

def save_plots(summary_df):
    ax = summary_df.set_index("modelo")[["acuracia"]].plot(kind="bar", legend=False)
    ax.set_ylabel("Acurácia")
    ax.set_ylim(0, 1)
    ax.set_title("Acurácia por modelo")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "grafico_acuracia.png", dpi=180)
    plt.close()

    ax = summary_df.set_index("modelo")[["fpr", "fnr"]].plot(kind="bar")
    ax.set_ylabel("Taxa")
    ax.set_ylim(bottom=0)
    ax.set_title("Taxas de falso positivo e falso negativo")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "grafico_erros.png", dpi=180)
    plt.close()

    ax = summary_df.set_index("modelo")[["tempo_medio_embedding"]].plot(kind="bar", legend=False)
    ax.set_ylabel("Segundos")
    ax.set_title("Tempo médio de geração do embedding")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "grafico_tempo_embedding.png", dpi=180)
    plt.close()


def save_environment():
    data = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import psutil
        data["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    for package in ["deepface", "opencv-python", "numpy", "pandas", "scikit-learn"]:
        try:
            from importlib.metadata import version
            data[package] = version(package)
        except Exception:
            pass
    (RESULTS_DIR / "ambiente.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description="Avaliação FaceNet x VGG-Face no LFW")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita pares para teste rápido. Para o resultado final, não use esta opção.",
    )
    parser.add_argument(
        "--model",
        choices=["FaceNet", "VGG-Face", "ambos"],
        default="ambos",
    )
    parser.add_argument(
        "--diagnostic",
        type=int,
        default=None,
        help="Executa diagnóstico estratificado rápido; não substitui o protocolo oficial.",
    )
    args = parser.parse_args()

    save_environment()
    print("Carregando LFW 10_folds...")
    # Usa a imagem LFW completa (250x250). O valor padrão de slice_ do scikit-learn
    # recorta apenas a região central e prejudica a comparabilidade com o protocolo LFW.
    lfw = fetch_lfw_pairs(
        subset="10_folds", color=True, resize=1.0, funneled=True, slice_=None
    )
    pairs = lfw.pairs
    labels = lfw.target.astype(int)

    # Diagnóstico de sanidade da entrada. O scikit-learn normalmente entrega
    # LFW como float32 em [0,1]; a função rgb_to_bgr_uint8 faz a reescala.
    sample_raw = np.asarray(pairs[0, 0])
    sample_bgr = rgb_to_bgr_uint8(sample_raw)
    print(
        f"LFW carregado: dtype={sample_raw.dtype}, "
        f"faixa_original=[{float(np.nanmin(sample_raw)):.4f}, {float(np.nanmax(sample_raw)):.4f}], "
        f"faixa_convertida=[{int(sample_bgr.min())}, {int(sample_bgr.max())}]"
    )
    if int(sample_bgr.max()) <= 1:
        raise RuntimeError(
            "Falha na conversão das imagens do LFW: pixels permaneceram em 0/1."
        )

    if len(pairs) != 6000:
        raise RuntimeError(f"Esperados 6000 pares no protocolo 10_folds; recebido: {len(pairs)}")

    # A ordem do conjunto 10_folds corresponde aos 10 blocos oficiais de 600 pares.
    folds = np.repeat(np.arange(10), 600)

    selected = list(MODELS.keys()) if args.model == "ambos" else [args.model]

    if args.diagnostic is not None:
        diagnostic_summaries = []
        for model_name in selected:
            diag_df, diag_test, summary = run_diagnostic(
                model_name, pairs, labels, n_pairs=args.diagnostic
            )
            diagnostic_summaries.append(summary)
            safe_name = model_name.replace('-', '_')
            diag_df.to_csv(RESULTS_DIR / f"diagnostico_pares_{safe_name}.csv", index=False)
            diag_test.to_csv(RESULTS_DIR / f"diagnostico_teste_{safe_name}.csv", index=False)
        diag_summary = pd.DataFrame(diagnostic_summaries)
        diag_summary.to_csv(RESULTS_DIR / "diagnostico_resumo.csv", index=False)
        print("\nResumo do diagnóstico (NÃO usar como resultado final do TCC):")
        print(diag_summary.to_string(index=False))
        if (diag_summary["acuracia"] < 0.55).any():
            print("\nATENÇÃO: pelo menos um modelo continua próximo do acaso.")
            print("Não execute os 6000 pares ainda; envie este resumo para revisão.")
        else:
            print("\nDiagnóstico acima do acaso. Próximo passo recomendado: VALIDAR_1200.bat.")
        print(f"\nArquivos salvos em: {RESULTS_DIR}")
        return

    all_pairs = []
    all_folds = []
    summaries = []

    for model_name in selected:
        pair_df, fold_df, summary = run_model(
            model_name, pairs, labels, folds, limit=args.limit
        )
        all_pairs.append(pair_df)
        all_folds.append(fold_df)
        summaries.append(summary)
        pair_df.to_csv(RESULTS_DIR / f"resultados_pares_{model_name.replace('-', '_')}.csv", index=False)
        fold_df.to_csv(RESULTS_DIR / f"resultados_folds_{model_name.replace('-', '_')}.csv", index=False)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(RESULTS_DIR / "resumo_resultados.csv", index=False)

    # Proteção contra pipeline claramente inválido. Em uma base balanceada como o LFW,
    # acurácia próxima de 0,50 indica que as distâncias não estão separando pares
    # positivos e negativos e os resultados não devem ser usados no TCC.
    invalid = summary_df[summary_df["acuracia"] < 0.55]
    if not invalid.empty:
        print("\nATENÇÃO: resultado próximo do acaso detectado.")
        print(invalid[["modelo", "acuracia", "fpr", "fnr"]].to_string(index=False))
        print("Esses números NÃO devem ser usados como resultado final do TCC.")
        print("Verifique pré-processamento/normalização antes de interpretar os dados.")

    thresholds = {
        row["modelo"]: {
            "threshold_medio": row["threshold_medio"],
            "threshold_desvio": row["threshold_desvio"],
        }
        for row in summaries
    }
    (RESULTS_DIR / "thresholds.json").write_text(
        json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if len(summary_df):
        save_plots(summary_df)

    print("\nResumo:")
    print(summary_df.to_string(index=False))
    print(f"\nArquivos salvos em: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_lfw_pairs
from sklearn.model_selection import train_test_split

from config import RESULTS_DIR
from face_models import extract_embedding, euclidean
from experiment_lfw import metrics, optimal_threshold, rgb_to_bgr_uint8, save_environment

MODEL_NAME = "VGG-Face"
DETECTOR = "yunet"


def image_hash(img: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def select_stratified_indices(labels: np.ndarray, n_pairs: int, random_state: int) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)

    n_pairs = max(20, min(int(n_pairs), len(labels)))
    n_pos = n_pairs // 2
    n_neg = n_pairs - n_pos

    rng = np.random.default_rng(random_state)
    selected = np.concatenate([
        rng.choice(pos_idx, size=n_pos, replace=False),
        rng.choice(neg_idx, size=n_neg, replace=False),
    ])
    rng.shuffle(selected)
    return selected


def get_embedding_cached(cache, image_bgr):
    key = image_hash(image_bgr)
    if key in cache:
        return cache[key]

    emb, elapsed = extract_embedding(
        image_bgr,
        MODEL_NAME,
        detector_backend=DETECTOR,
        enforce_detection=False,
    )
    cache[key] = (emb, elapsed)
    return emb, elapsed


def main():
    parser = argparse.ArgumentParser(description="Diagnóstico VGG-Face + YuNet no LFW.")
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = RESULTS_DIR / "diagnostico_pipeline_vggface_yunet"
    out_dir.mkdir(parents=True, exist_ok=True)

    save_environment()

    print("Carregando protocolo oficial LFW 10_folds...")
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
        raise RuntimeError(f"Esperados 6000 pares; recebido: {len(pairs)}")

    selected = select_stratified_indices(labels, args.pairs, args.seed)
    selected_labels = labels[selected]

    train_pos, test_pos = train_test_split(
        np.arange(len(selected)),
        test_size=0.5,
        random_state=args.seed,
        stratify=selected_labels,
    )

    pd.DataFrame({
        "posicao_diagnostico": np.arange(len(selected)),
        "indice_par_original": selected,
        "classe_real": selected_labels,
        "conjunto": ["treino" if i in set(train_pos) else "teste" for i in range(len(selected))],
    }).to_csv(out_dir / "pares_selecionados_yunet.csv", index=False)

    cache = {}
    rows = []
    print(f"\n=== VGG-Face | detector={DETECTOR} | {len(selected)} pares ===")

    started = time.perf_counter()

    for j, original_idx in enumerate(selected, start=1):
        a = rgb_to_bgr_uint8(pairs[original_idx, 0])
        b = rgb_to_bgr_uint8(pairs[original_idx, 1])

        emb_a, ta = get_embedding_cached(cache, a)
        emb_b, tb = get_embedding_cached(cache, b)

        t0 = time.perf_counter()
        dist = euclidean(emb_a, emb_b)
        verify_time = time.perf_counter() - t0

        rows.append({
            "detector": DETECTOR,
            "indice_par_original": int(original_idx),
            "classe_real": int(labels[original_idx]),
            "distancia": float(dist),
            "tempo_embedding_a": float(ta),
            "tempo_embedding_b": float(tb),
            "tempo_verificacao": float(verify_time),
        })

        if j % 25 == 0 or j == len(selected):
            print(f"{DETECTOR}: {j}/{len(selected)} pares | imagens únicas: {len(cache)}")

    df = pd.DataFrame(rows)
    train = df.iloc[train_pos]
    test = df.iloc[test_pos].copy()

    threshold = optimal_threshold(
        train["distancia"].to_numpy(),
        train["classe_real"].to_numpy(),
    )

    pred = (test["distancia"].to_numpy() <= threshold).astype(int)
    test["threshold"] = threshold
    test["classe_predita"] = pred

    m = metrics(test["classe_real"].to_numpy(), pred)
    unique_times = [elapsed for _, elapsed in cache.values()]

    pos_dist = df.loc[df["classe_real"] == 1, "distancia"]
    neg_dist = df.loc[df["classe_real"] == 0, "distancia"]

    summary = {
        "modelo": MODEL_NAME,
        "detector": DETECTOR,
        "status": "ok",
        **m,
        "threshold_diagnostico": float(threshold),
        "distancia_media_positivos": float(pos_dist.mean()),
        "distancia_media_negativos": float(neg_dist.mean()),
        "separacao_media": float(neg_dist.mean() - pos_dist.mean()),
        "tempo_medio_embedding": float(np.mean(unique_times)),
        "tempo_mediano_embedding": float(np.median(unique_times)),
        "tempo_total_execucao": float(time.perf_counter() - started),
        "pares_processados": int(len(df)),
        "pares_teste": int(len(test)),
        "imagens_unicas": int(len(cache)),
        "dimensao_embedding": int(next(iter(cache.values()))[0].shape[0]),
    }

    df.to_csv(out_dir / "pares_yunet_vggface.csv", index=False)
    test.to_csv(out_dir / "teste_yunet_vggface.csv", index=False)
    pd.DataFrame([summary]).to_csv(out_dir / "resumo_yunet_vggface.csv", index=False)

    (out_dir / "metadata_yunet_vggface.json").write_text(
        json.dumps({
            "modelo": MODEL_NAME,
            "detector": DETECTOR,
            "pares": int(len(selected)),
            "positivos": int(np.sum(selected_labels == 1)),
            "negativos": int(np.sum(selected_labels == 0)),
            "pares_teste": int(len(test_pos)),
            "seed": int(args.seed),
            "observacao": "Diagnóstico exploratório; não substitui o protocolo final de 10 folds."
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== RESULTADO VGG-FACE + YUNET ===")
    print(pd.DataFrame([summary])[[
        "detector", "acuracia", "fpr", "fnr",
        "threshold_diagnostico", "distancia_media_positivos",
        "distancia_media_negativos", "separacao_media",
        "tempo_medio_embedding", "dimensao_embedding",
    ]].to_string(index=False))

    print(f"\nArquivos salvos em: {out_dir}")
    print("Envie o arquivo resumo_yunet_vggface.csv para comparação final.")


if __name__ == "__main__":
    main()

import argparse
import csv
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from config import RESULTS_DIR
from face_models import euclidean, extract_embedding

MODELS = ["FaceNet", "VGG-Face"]
GALLERY_SIZES = [10, 100, 1000]


def normalize_l2(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v if n == 0 else v / n


def build_gallery(probe, size, seed):
    """Cria uma galeria sintética normalizada com a mesma dimensão do embedding real.

    O custo da etapa 1:N depende da quantidade e da dimensão dos vetores comparados;
    não é necessário cadastrar 1.000 pessoas reais para medir esse custo computacional.
    """
    rng = np.random.default_rng(seed)
    dim = probe.shape[0]

    gallery = []
    # Uma correspondência próxima ao probe, simulando um usuário legítimo.
    near = normalize_l2(probe + rng.normal(0, 0.015, size=dim).astype(np.float32))
    gallery.append(near)

    # Demais usuários simulados.
    for _ in range(size - 1):
        v = rng.normal(0, 1, size=dim).astype(np.float32)
        gallery.append(normalize_l2(v))

    rng.shuffle(gallery)
    return gallery


def match_same_as_prototype(probe, gallery):
    """Replica a lógica de services.authenticate:
    calcula distância para todos e seleciona o menor valor.
    """
    scored = [(euclidean(probe, item), idx) for idx, item in enumerate(gallery)]
    return min(scored, key=lambda x: x[0])


def stats(values):
    values = list(map(float, values))
    return {
        "media": statistics.mean(values),
        "mediana": statistics.median(values),
        "desvio": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("imagem", nargs="?", help="PNG/JPG com uma face para gerar o probe real.")
    parser.add_argument("--repeticoes", type=int, default=2000,
                        help="Repetições da comparação 1:N por tamanho de galeria.")
    parser.add_argument("--repeticoes-embedding", type=int, default=5,
                        help="Repetições para medir geração do embedding.")
    args = parser.parse_args()

    image_path = args.imagem
    if not image_path:
        try:
            from tkinter import Tk, filedialog
            root = Tk()
            root.withdraw()
            image_path = filedialog.askopenfilename(
                title="Selecione uma imagem facial para o teste 1:N",
                filetypes=[
                    ("Imagens", "*.png *.jpg *.jpeg"),
                    ("Todos os arquivos", "*.*"),
                ],
            )
            root.destroy()
        except Exception:
            image_path = None

    if not image_path:
        raise RuntimeError("Nenhuma imagem foi selecionada.")

    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Não foi possível abrir a imagem: {image_path}")

    out_dir = RESULTS_DIR / "escalabilidade_1n"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "resultado_escalabilidade_1n.csv"

    rows = []

    print("=" * 72)
    print("TESTE DE ESCALABILIDADE 1:N")
    print("Lógica de comparação idêntica ao protótipo: distância para toda a galeria")
    print("e seleção da menor distância.")
    print("=" * 72)

    for model_idx, model_name in enumerate(MODELS):
        print(f"\n=== {model_name} ===")

        # Aquecimento: evita misturar carregamento inicial do modelo com inferência.
        print("Aquecendo modelo...")
        probe, _ = extract_embedding(
            img,
            model_name,
            detector_backend="opencv",
            enforce_detection=True,
        )

        emb_times = []
        for i in range(args.repeticoes_embedding):
            _, elapsed = extract_embedding(
                img,
                model_name,
                detector_backend="opencv",
                enforce_detection=True,
            )
            emb_times.append(elapsed)
            print(
                f"Embedding {i+1}/{args.repeticoes_embedding}: "
                f"{elapsed:.6f} s"
            )

        emb_stats = stats(emb_times)
        print(
            f"Tempo médio do embedding operacional ({model_name}): "
            f"{emb_stats['media']:.6f} s"
        )

        for size in GALLERY_SIZES:
            gallery = build_gallery(probe, size, seed=2026 + size + model_idx * 10000)

            # Aquecimento da etapa de comparação.
            for _ in range(30):
                match_same_as_prototype(probe, gallery)

            times = []
            best_distances = []

            for _ in range(args.repeticoes):
                t0 = time.perf_counter()
                distance, _ = match_same_as_prototype(probe, gallery)
                elapsed = time.perf_counter() - t0
                times.append(elapsed)
                best_distances.append(distance)

            comp = stats(times)
            total_est = emb_stats["media"] + comp["media"]

            rows.append({
                "modelo": model_name,
                "usuarios_galeria": size,
                "dimensao_embedding": int(probe.shape[0]),
                "repeticoes_comparacao": int(args.repeticoes),
                "repeticoes_embedding": int(args.repeticoes_embedding),
                "tempo_medio_embedding_s": emb_stats["media"],
                "tempo_mediano_embedding_s": emb_stats["mediana"],
                "tempo_medio_comparacao_1n_s": comp["media"],
                "tempo_mediano_comparacao_1n_s": comp["mediana"],
                "tempo_desvio_comparacao_1n_s": comp["desvio"],
                "tempo_min_comparacao_1n_s": comp["min"],
                "tempo_max_comparacao_1n_s": comp["max"],
                "tempo_total_estimado_autenticacao_s": total_est,
                "comparacoes_por_segundo_aprox":
                    (size / comp["media"]) if comp["media"] > 0 else math.inf,
                "observacao":
                    "Galeria sintética normalizada; probe real; lógica 1:N igual ao services.authenticate; "
                    "tempo total = embedding real + comparação em memória; não inclui acesso SQLite, GUI ou gravação de log."
            })

            print(
                f"{size:4d} usuários | "
                f"comparação 1:N média: {comp['media']*1000:.4f} ms | "
                f"total estimado: {total_est:.4f} s"
            )

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 72)
    print("RESULTADO SALVO EM:")
    print(out_csv)
    print("=" * 72)
    print("\nEnvie o arquivo resultado_escalabilidade_1n.csv ao ChatGPT.")


if __name__ == "__main__":
    main()

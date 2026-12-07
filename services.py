import time

from database import (
    list_embeddings,
    log_access,
    save_embedding,
    update_access_evaluation,
    upsert_user,
)
from face_models import euclidean, extract_embedding, load_threshold


def register_user(nome: str, identificador: str, model_name: str, image_bgr):
    nome = nome.strip()
    identificador = identificador.strip()
    if not nome or not identificador:
        raise ValueError("Nome e identificador são obrigatórios.")

    embedding, infer_time = extract_embedding(image_bgr, model_name)
    user_id = upsert_user(nome, identificador)
    save_embedding(user_id, model_name, embedding)
    return {
        "id_usuario": user_id,
        "nome": nome,
        "identificador": identificador,
        "modelo": model_name,
        "dimensao_embedding": int(embedding.shape[0]),
        "tempo_embedding": float(infer_time),
    }


def authenticate(
    model_name: str,
    image_bgr,
    caminho_imagem: str | None = None,
    origem_imagem: str = "camera",
):
    start_total = time.perf_counter()
    probe, infer_time = extract_embedding(image_bgr, model_name)
    gallery = list_embeddings(model_name)
    if not gallery:
        raise RuntimeError(f"Não há usuários cadastrados para {model_name}.")

    scored = [(euclidean(probe, item["embedding"]), item) for item in gallery]
    distance, best = min(scored, key=lambda x: x[0])
    threshold = load_threshold(model_name)
    authorized = distance <= threshold
    total_time = time.perf_counter() - start_total

    access_id = log_access(
        model_name=model_name,
        distancia=distance,
        threshold=threshold,
        tempo_processamento=total_time,
        resultado="autorizado" if authorized else "negado",
        user_id=best["id_usuario"] if authorized else None,
        caminho_imagem=caminho_imagem,
        origem_imagem=origem_imagem,
    )

    return {
        "id_registro": access_id,
        "autorizado": authorized,
        "usuario": best["nome"] if authorized else None,
        "identificador": best["identificador"] if authorized else None,
        "distancia": float(distance),
        "threshold": float(threshold),
        "tempo_embedding": float(infer_time),
        "tempo_total": float(total_time),
        "modelo": model_name,
        "origem_imagem": origem_imagem,
        "caminho_imagem": caminho_imagem,
    }


def evaluate_access(access_id: int, is_correct: bool):
    evaluation = "correto" if is_correct else "incorreto"
    update_access_evaluation(access_id, evaluation)
    return evaluation

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

import numpy as np

from config import DB_PATH, MODELS


@contextmanager
def connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _ensure_access_columns(conn):
    """Migra bancos antigos sem apagar os registros existentes."""
    columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(registro_acesso)").fetchall()
    }
    migrations = {
        "avaliacao_manual": "TEXT NULL",
        "caminho_imagem": "TEXT NULL",
        "origem_imagem": "TEXT NULL",
    }
    for column, definition in migrations.items():
        if column not in columns:
            conn.execute(
                f"ALTER TABLE registro_acesso ADD COLUMN {column} {definition}"
            )


def init_db():
    with connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS usuario (
                id_usuario INTEGER PRIMARY KEY AUTOINCREMENT,
                nome TEXT NOT NULL,
                identificador TEXT NOT NULL UNIQUE
            );

            CREATE TABLE IF NOT EXISTS modelo (
                id_modelo INTEGER PRIMARY KEY AUTOINCREMENT,
                nome_modelo TEXT NOT NULL UNIQUE
            );

            CREATE TABLE IF NOT EXISTS embedding_facial (
                id_embedding INTEGER PRIMARY KEY AUTOINCREMENT,
                id_usuario INTEGER NOT NULL,
                id_modelo INTEGER NOT NULL,
                embedding TEXT NOT NULL,
                FOREIGN KEY (id_usuario) REFERENCES usuario(id_usuario),
                FOREIGN KEY (id_modelo) REFERENCES modelo(id_modelo)
            );

            CREATE TABLE IF NOT EXISTS registro_acesso (
                id_registro INTEGER PRIMARY KEY AUTOINCREMENT,
                id_usuario INTEGER NULL,
                id_modelo INTEGER NOT NULL,
                data_hora TEXT NOT NULL,
                distancia REAL NOT NULL,
                threshold REAL NOT NULL,
                tempo_processamento REAL NOT NULL,
                resultado TEXT NOT NULL,
                avaliacao_manual TEXT NULL,
                caminho_imagem TEXT NULL,
                origem_imagem TEXT NULL,
                FOREIGN KEY (id_usuario) REFERENCES usuario(id_usuario),
                FOREIGN KEY (id_modelo) REFERENCES modelo(id_modelo)
            );
            """
        )
        _ensure_access_columns(conn)
        for display_name in MODELS:
            conn.execute(
                "INSERT OR IGNORE INTO modelo(nome_modelo) VALUES (?)",
                (display_name,),
            )


def get_model_id(model_name: str) -> int:
    with connection() as conn:
        row = conn.execute(
            "SELECT id_modelo FROM modelo WHERE nome_modelo = ?", (model_name,)
        ).fetchone()
    if not row:
        raise ValueError(f"Modelo não cadastrado: {model_name}")
    return int(row["id_modelo"])


def upsert_user(nome: str, identificador: str) -> int:
    with connection() as conn:
        row = conn.execute(
            "SELECT id_usuario FROM usuario WHERE identificador = ?", (identificador,)
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE usuario SET nome = ? WHERE id_usuario = ?",
                (nome, row["id_usuario"]),
            )
            return int(row["id_usuario"])
        cur = conn.execute(
            "INSERT INTO usuario(nome, identificador) VALUES (?, ?)",
            (nome, identificador),
        )
        return int(cur.lastrowid)


def save_embedding(user_id: int, model_name: str, embedding: np.ndarray):
    model_id = get_model_id(model_name)
    payload = json.dumps(np.asarray(embedding, dtype=float).tolist())
    with connection() as conn:
        # Mantém um embedding por usuário/modelo para o protótipo mínimo.
        conn.execute(
            "DELETE FROM embedding_facial WHERE id_usuario = ? AND id_modelo = ?",
            (user_id, model_id),
        )
        conn.execute(
            "INSERT INTO embedding_facial(id_usuario, id_modelo, embedding) VALUES (?, ?, ?)",
            (user_id, model_id, payload),
        )


def list_embeddings(model_name: str):
    model_id = get_model_id(model_name)
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT e.id_usuario, u.nome, u.identificador, e.embedding
            FROM embedding_facial e
            JOIN usuario u ON u.id_usuario = e.id_usuario
            WHERE e.id_modelo = ?
            ORDER BY u.nome
            """,
            (model_id,),
        ).fetchall()
    return [
        {
            "id_usuario": int(r["id_usuario"]),
            "nome": r["nome"],
            "identificador": r["identificador"],
            "embedding": np.asarray(json.loads(r["embedding"]), dtype=np.float32),
        }
        for r in rows
    ]


def log_access(
    model_name: str,
    distancia: float,
    threshold: float,
    tempo_processamento: float,
    resultado: str,
    user_id: Optional[int] = None,
    caminho_imagem: Optional[str] = None,
    origem_imagem: Optional[str] = None,
) -> int:
    model_id = get_model_id(model_name)
    with connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO registro_acesso(
                id_usuario, id_modelo, data_hora, distancia, threshold,
                tempo_processamento, resultado, avaliacao_manual,
                caminho_imagem, origem_imagem
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                user_id,
                model_id,
                datetime.now().isoformat(timespec="seconds"),
                float(distancia),
                float(threshold),
                float(tempo_processamento),
                resultado,
                caminho_imagem,
                origem_imagem,
            ),
        )
        return int(cur.lastrowid)


def update_access_evaluation(access_id: int, evaluation: str):
    if evaluation not in {"correto", "incorreto"}:
        raise ValueError("Avaliação manual inválida.")
    with connection() as conn:
        cur = conn.execute(
            """
            UPDATE registro_acesso
            SET avaliacao_manual = ?
            WHERE id_registro = ?
            """,
            (evaluation, int(access_id)),
        )
        if cur.rowcount != 1:
            raise ValueError(f"Registro de acesso não encontrado: {access_id}")

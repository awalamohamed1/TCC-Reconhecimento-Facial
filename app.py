from datetime import datetime
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

import cv2

from camera import capture_frame
from config import CAPTURES_DIR, MODELS, ROOT
from database import init_db
from services import authenticate, evaluate_access, register_user


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema de Controle de Acesso - Reconhecimento Facial")
        self.geometry("820x640")
        self.minsize(760, 600)
        self.current_access_id = None
        init_db()

        title = ttk.Label(
            self,
            text="SISTEMA DE CONTROLE DE ACESSO",
            font=("Segoe UI", 18, "bold"),
        )
        title.pack(pady=(20, 8))

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=22, pady=15)
        self._build_register_tab()
        self._build_auth_tab()

    def _model_combo(self, parent):
        var = tk.StringVar(value="FaceNet")
        combo = ttk.Combobox(
            parent,
            textvariable=var,
            values=list(MODELS.keys()),
            state="readonly",
            width=20,
        )
        return var, combo

    def _build_register_tab(self):
        tab = ttk.Frame(self.tabs, padding=25)
        self.tabs.add(tab, text="Cadastro")

        ttk.Label(tab, text="Cadastrar usuário", font=("Segoe UI", 15, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 20)
        )
        ttk.Label(tab, text="Nome:").grid(row=1, column=0, sticky="w", pady=8)
        self.nome = ttk.Entry(tab, width=45)
        self.nome.grid(row=1, column=1, sticky="ew", pady=8)

        ttk.Label(tab, text="Identificador:").grid(row=2, column=0, sticky="w", pady=8)
        self.identificador = ttk.Entry(tab, width=45)
        self.identificador.grid(row=2, column=1, sticky="ew", pady=8)

        ttk.Label(tab, text="Modelo:").grid(row=3, column=0, sticky="w", pady=8)
        self.reg_model, combo = self._model_combo(tab)
        combo.grid(row=3, column=1, sticky="w", pady=8)

        ttk.Button(tab, text="Capturar imagem e cadastrar", command=self.do_register).grid(
            row=4, column=0, columnspan=2, pady=30
        )
        self.reg_status = ttk.Label(tab, text="", wraplength=680, justify="left")
        self.reg_status.grid(row=5, column=0, columnspan=2, sticky="w")
        tab.columnconfigure(1, weight=1)

    def _build_auth_tab(self):
        tab = ttk.Frame(self.tabs, padding=25)
        self.tabs.add(tab, text="Autenticação")

        ttk.Label(tab, text="Autenticação facial", font=("Segoe UI", 15, "bold")).pack(
            anchor="w", pady=(0, 20)
        )

        row = ttk.Frame(tab)
        row.pack(anchor="w", pady=8)
        ttk.Label(row, text="Modelo:").pack(side="left", padx=(0, 12))
        self.auth_model, combo = self._model_combo(row)
        combo.pack(side="left")

        input_row = ttk.Frame(tab)
        input_row.pack(pady=(22, 12))
        ttk.Button(
            input_row,
            text="Usar câmera",
            command=self.do_auth_camera,
        ).pack(side="left", padx=8)
        ttk.Button(
            input_row,
            text="Selecionar imagem PNG/JPG",
            command=self.do_auth_file,
        ).pack(side="left", padx=8)

        self.auth_result = ttk.Label(
            tab,
            text="Aguardando autenticação.",
            font=("Segoe UI", 14, "bold"),
            wraplength=680,
        )
        self.auth_result.pack(pady=(22, 12))

        self.auth_details = ttk.Label(tab, text="", wraplength=680, justify="left")
        self.auth_details.pack()

        eval_box = ttk.LabelFrame(tab, text="Avaliação manual do resultado", padding=14)
        eval_box.pack(pady=(24, 8))
        ttk.Label(
            eval_box,
            text="O sistema classificou este acesso corretamente?",
        ).pack(pady=(0, 10))

        eval_buttons = ttk.Frame(eval_box)
        eval_buttons.pack()
        self.correct_button = ttk.Button(
            eval_buttons,
            text="Correto",
            command=lambda: self.save_evaluation(True),
            state="disabled",
        )
        self.correct_button.pack(side="left", padx=8)
        self.incorrect_button = ttk.Button(
            eval_buttons,
            text="Incorreto",
            command=lambda: self.save_evaluation(False),
            state="disabled",
        )
        self.incorrect_button.pack(side="left", padx=8)

        self.eval_status = ttk.Label(tab, text="", font=("Segoe UI", 10, "italic"))
        self.eval_status.pack(pady=6)

    def _new_access_image_path(self) -> Path:
        folder = CAPTURES_DIR / "registros"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return folder / f"acesso_{stamp}_{uuid4().hex[:8]}.png"

    def _relative_project_path(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        except ValueError:
            return str(path.resolve())

    def _reset_evaluation(self):
        self.current_access_id = None
        self.correct_button.config(state="disabled")
        self.incorrect_button.config(state="disabled")
        self.eval_status.config(text="")

    def _enable_evaluation(self, access_id: int):
        self.current_access_id = access_id
        self.correct_button.config(state="normal")
        self.incorrect_button.config(state="normal")
        self.eval_status.config(text="Aguardando avaliação manual.")

    def do_register(self):
        try:
            frame = capture_frame(title="Cadastro facial")
            path = CAPTURES_DIR / "ultimo_cadastro.jpg"
            cv2.imwrite(str(path), frame)
            result = register_user(
                self.nome.get(), self.identificador.get(), self.reg_model.get(), frame
            )
            self.reg_status.config(
                text=(
                    f"Cadastro realizado: {result['nome']} | {result['modelo']} | "
                    f"embedding {result['dimensao_embedding']}D | "
                    f"{result['tempo_embedding']:.3f} s"
                )
            )
            messagebox.showinfo("Cadastro", "Usuário cadastrado com sucesso.")
        except Exception as exc:
            messagebox.showerror("Erro", str(exc))

    def do_auth_camera(self):
        self._reset_evaluation()
        saved_path = None
        try:
            frame = capture_frame(title="Autenticação facial")
            saved_path = self._new_access_image_path()
            if not cv2.imwrite(str(saved_path), frame):
                raise RuntimeError("Não foi possível salvar a imagem da autenticação.")
            self._process_authentication(frame, saved_path, "camera")
        except Exception as exc:
            if saved_path and saved_path.exists() and self.current_access_id is None:
                saved_path.unlink(missing_ok=True)
            messagebox.showerror("Erro", str(exc))

    def do_auth_file(self):
        self._reset_evaluation()
        source_path = filedialog.askopenfilename(
            title="Selecionar imagem facial",
            filetypes=[
                ("Imagens", "*.png *.jpg *.jpeg *.bmp"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("Todos os arquivos", "*.*"),
            ],
        )
        if not source_path:
            return

        saved_path = None
        try:
            frame = cv2.imread(source_path, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Não foi possível abrir a imagem selecionada.")

            saved_path = self._new_access_image_path()
            if not cv2.imwrite(str(saved_path), frame):
                raise RuntimeError("Não foi possível salvar a imagem selecionada.")
            self._process_authentication(frame, saved_path, "arquivo")
        except Exception as exc:
            if saved_path and saved_path.exists() and self.current_access_id is None:
                saved_path.unlink(missing_ok=True)
            messagebox.showerror("Erro", str(exc))

    def _process_authentication(self, frame, saved_path: Path, origin: str):
        relative_path = self._relative_project_path(saved_path)
        result = authenticate(
            self.auth_model.get(),
            frame,
            caminho_imagem=relative_path,
            origem_imagem=origin,
        )

        if result["autorizado"]:
            self.auth_result.config(text=f"ACESSO AUTORIZADO — {result['usuario']}")
        else:
            self.auth_result.config(text="ACESSO NEGADO")

        origin_label = "Câmera" if origin == "camera" else "Arquivo PNG/JPG"
        self.auth_details.config(
            text=(
                f"Registro: #{result['id_registro']}\n"
                f"Modelo: {result['modelo']}\n"
                f"Origem: {origin_label}\n"
                f"Distância: {result['distancia']:.6f}\n"
                f"Threshold: {result['threshold']:.6f}\n"
                f"Tempo total: {result['tempo_total']:.3f} s\n"
                f"Imagem salva: {relative_path}"
            )
        )
        self._enable_evaluation(result["id_registro"])

    def save_evaluation(self, is_correct: bool):
        if self.current_access_id is None:
            messagebox.showwarning("Avaliação", "Realize uma autenticação primeiro.")
            return
        try:
            evaluation = evaluate_access(self.current_access_id, is_correct)
            self.eval_status.config(
                text=f"Avaliação salva no registro #{self.current_access_id}: {evaluation.upper()}."
            )
        except Exception as exc:
            messagebox.showerror("Erro", str(exc))


if __name__ == "__main__":
    App().mainloop()

import cv2


def capture_frame(camera_index: int = 0, title: str = "Captura facial"):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir a câmera.")

    captured = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Falha ao capturar imagem da câmera.")
            preview = frame.copy()
            cv2.putText(
                preview,
                "ESPACO: capturar | ESC: cancelar",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(title, preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == 32:
                captured = frame.copy()
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if captured is None:
        raise RuntimeError("Captura cancelada.")
    return captured

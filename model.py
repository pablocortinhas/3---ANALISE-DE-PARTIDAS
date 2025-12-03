# model.py
import cv2
from yolo import AnalisadorPartida

def processar_video(video_path, modelo_path="yolov8n.pt"):
    analisador = AnalisadorPartida(modelo_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Erro ao abrir vídeo:", video_path)
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        out = analisador.analisar_frame(frame)
        cv2.imshow("Teste Analisador", out)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

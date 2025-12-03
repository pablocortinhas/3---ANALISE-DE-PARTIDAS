# yolo.py
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque

class AnalisadorPartida:
    """
    Analisador com YOLOv8 para detectar jogadores e bola.
    Mantém rastros, posse, passes e chutes básicos.
    """
    def __init__(self, modelo_path="yolov8n.pt", conf=0.35):
        print("Carregando YOLO:", modelo_path)
        self.model = YOLO(modelo_path)
        self.conf = conf

        # armazenamento
        self.rastros = defaultdict(lambda: deque(maxlen=30))
        self.bola_pos = deque(maxlen=40)

        self.ultimo_id = 0
        self.ids = {}  # id -> ultimo centro

        # estatísticas simples
        self.passes = 0
        self.chutes = 0
        self.posse = {"timeA": 0, "timeB": 0}
        self.time_com_bola = None
        self.ticks = 0

    def detectar(self, frame):
        results = self.model(frame, conf=self.conf, verbose=False)
        return results[0]

    def identificar_times(self, bbox, frame):
        x1, y1, x2, y2 = map(int, bbox)
        # recorte simples para estimar cor
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "desconhecido"
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_mean = hsv[..., 0].mean()

        # FAKE team assignment (pode personalizar)
        if 0 <= h_mean <= 20:
            return "timeA"
        if 90 <= h_mean <= 130:
            return "timeB"
        return "desconhecido"

    def obter_id(self, centro, limite=45):
        # pseudo-tracker por proximidade
        for tid, ultimo in list(self.ids.items()):
            if np.linalg.norm(np.array(centro) - np.array(ultimo)) < limite:
                self.ids[tid] = centro
                return tid
        # novo ID
        self.ultimo_id += 1
        self.ids[self.ultimo_id] = centro
        return self.ultimo_id

    def detectar_passe(self):
        if len(self.bola_pos) < 8:
            return
        dx = abs(self.bola_pos[-1][0] - self.bola_pos[-4][0])
        dy = abs(self.bola_pos[-1][1] - self.bola_pos[-4][1])
        if dx + dy > 30:
            self.passes += 1

    def detectar_chute(self):
        if len(self.bola_pos) < 12:
            return
        dx = abs(self.bola_pos[-1][0] - self.bola_pos[-8][0])
        dy = abs(self.bola_pos[-1][1] - self.bola_pos[-8][1])
        if dx + dy > 120:
            self.chutes += 1

    def analisar_frame(self, frame):
        self.ticks += 1
        results = self.detectar(frame)

        bola = None

        for det in results.boxes:
            cls = int(det.cls[0])
            x1, y1, x2, y2 = map(int, det.xyxy[0].tolist())

            # bola
            if cls == 32:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                bola = (cx, cy)
                self.bola_pos.append(bola)

            # jogadores
            if cls == 0:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                centro = (cx, cy)

                tid = self.obter_id(centro)
                self.rastros[tid].append(centro)

                time = self.identificar_times((x1, y1, x2, y2), frame)

                # posse
                if bola is not None:
                    if np.linalg.norm(np.array(centro) - np.array(bola)) < 60:
                        self.time_com_bola = time

        if self.time_com_bola in self.posse:
            self.posse[self.time_com_bola] += 1

        # eventos
        self.detectar_passe()
        self.detectar_chute()

        return self.overlay(frame, bola, results)

    def overlay(self, frame, bola, results):
        out = frame.copy()

        # desenhar detecções
        for det in results.boxes:
            x1, y1, x2, y2 = map(int, det.xyxy[0].tolist())
            cls = int(det.cls[0])
            conf = float(det.conf[0])
            label = self.model.names.get(cls, str(cls))

            color = (0,255,0) if cls == 0 else (0,0,255)
            cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
            cv2.putText(out, f"{label} {conf:.2f}", (x1, y1-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # rastros
        for tid, pts in self.rastros.items():
            for i in range(1, len(pts)):
                cv2.line(out, pts[i-1], pts[i], (255,200,150), 2)
            if pts:
                cv2.putText(out, f"ID {tid}", pts[-1],
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # bola
        if bola is not None:
            cv2.circle(out, bola, 6, (0,255,255), -1)

        # HUD
        total = max(self.ticks, 1)
        pA = int((self.posse["timeA"] / total) * 100)
        pB = int((self.posse["timeB"] / total) * 100)

        cv2.putText(out, f"Posse A: {pA}%  B: {pB}%", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(out, f"Passes: {self.passes}  Chutes: {self.chutes}", (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        return out

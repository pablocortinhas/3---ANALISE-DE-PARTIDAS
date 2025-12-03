# controlador.py
import cv2

class ControladorVideo:
    def __init__(self, video_path, analisador, velocidade_inicial=1.0):
        self.video_path = video_path
        self.analisador = analisador
        self.speed = velocidade_inicial
        self.pausado = False

    def rodar(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Erro ao abrir o vídeo:", self.video_path)
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 60

        print("\nControles:")
        print("[1] Velocidade 1.0x")
        print("[2] Velocidade 1.5x")
        print("[3] Velocidade 2.0x")
        print("[4] Velocidade 3.0x")
        print("[5] Velocidade 4.0x")
        print("[+] Aumentar velocidade")
        print("[-] Diminuir velocidade")
        print("[ESPAÇO] Pausar / Retomar")
        print("[Q] Sair")
        print("----------------------------------------")

        while True:
            if not self.pausado:
                ret, frame = cap.read()
                if not ret:
                    break

                # Análise com YOLO
                frame_out = self.analisador.analisar_frame(frame)

                # Exibe velocidade atual
                cv2.putText(frame_out, f"Velocidade: {self.speed:.1f}x",
                            (10, frame_out.shape[0]-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255,255,255), 2)

                cv2.imshow("Análise FutData - YOLO", frame_out)

            # controle da velocidade
            wait = int(max(1, (1000 / (fps * self.speed))))
            key = cv2.waitKey(wait) & 0xFF

            if key == ord('q'):
                break
            elif key == ord(' '):
                self.pausado = not self.pausado

            # atalhos de velocidade 1–5
            elif key == ord('1'):
                self.speed = 1.0
            elif key == ord('2'):
                self.speed = 1.5
            elif key == ord('3'):
                self.speed = 2.0
            elif key == ord('4'):
                self.speed = 3.0
            elif key == ord('5'):
                self.speed = 4.0

            # +/- ainda funcionam
            elif key == ord('+') or key == ord('='):
                self.speed = min(self.speed + 0.1, 5.0)
            elif key == ord('-'):
                self.speed = max(self.speed - 0.1, 0.1)

        cap.release()
        cv2.destroyAllWindows()

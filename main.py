# main.py
import tkinter as tk
from tkinter import filedialog
from yolo import AnalisadorPartida
from controlador import ControladorVideo

def selecionar_video():
    root = tk.Tk()
    root.withdraw()

    caminho = filedialog.askopenfilename(
        title="Selecione o vídeo...",
        filetypes=[("Vídeos", "*.mp4 *.avi *.mov *.mkv")]
    )
    return caminho

def main():
    print("Selecione o vídeo para análise...")
    video = selecionar_video()

    if not video:
        print("Nenhum vídeo selecionado.")
        return

    print("Vídeo selecionado:", video)

    analisador = AnalisadorPartida("yolov8n.pt", conf=0.35)

    controlador = ControladorVideo(video, analisador)
    controlador.rodar()

if __name__ == "__main__":
    main()

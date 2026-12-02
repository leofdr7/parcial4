
import queue
import threading
import tkinter as tk
from tkinter import scrolledtext

import cv2
import mediapipe as mp
import ollama as kant
from PIL import Image, ImageTk

MODELO = "gemma3:1b"
NOMBRE_ROBOT = "Kant"
DESCRIPCION_ROBOT = (
    "Eres un robot educativo con servomotores y un cerebro ESP32, "
    "construido por un estudiante de ingeniería en IA y Robótica en El Salvador."
)
FRAMES_CONFIRMACION = 5  # frames seguidos con mano arriba para evitar falsos positivos

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
if not cap.isOpened():  # respaldo si V4L2 no está disponible
    cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

cola = queue.Queue()      # mensajes del hilo de Ollama hacia la interfaz
generando = False         # True mientras el modelo responde
listo_para_disparar = True  # se rearma cuando la persona baja la mano
contador_frames = 0


def mano_levantada(lm):
    """
    Una mano se considera levantada si:
      - los 4 dedos (índice, medio, anular, meñique) están extendidos
        (la punta está por encima de la articulación PIP; en imagen, y menor = más arriba)
      - la muñeca está por debajo de la base del dedo medio (mano apuntando hacia arriba)
    """
    dedos = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (punta, PIP)
    extendidos = all(lm[punta].y < lm[pip].y for punta, pip in dedos)
    hacia_arriba = lm[0].y > lm[9].y
    return extendidos and hacia_arriba


def construir_prompt(n_manos):
    if n_manos >= 2:
        gesto = "levantó ambas manos para saludarte"
    else:
        gesto = "levantó una mano para saludarte"
    return (
        f"Te llamas {NOMBRE_ROBOT}. {DESCRIPCION_ROBOT} "
        f"Una persona acaba de levantar la mano frente a tu cámara: {gesto}. "
        "Genera un texto corto (2 o 3 frases, en español) que diría un robot "
        "como tú en este momento."
    )


def hilo_ollama(prompt):
    try:
        flujo = kant.chat(
            model=MODELO,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for trozo in flujo:
            cola.put(("chunk", trozo["message"]["content"]))
        cola.put(("fin", ""))
    except Exception as e:
        cola.put(("error", f"No se pudo consultar a {MODELO}: {e}"))


def lanzar_consulta(n_manos):
    global generando
    generando = True
    texto = "Levantó las manos" if n_manos >= 2 else "Levantó la mano"
    print(texto)
    escribir(f"\n>>> {texto}\n")
    escribir(f"Robot {NOMBRE_ROBOT}: ")
    lbl_estado.config(text=f"{texto} - consultando a {MODELO}...", fg="blue")
    threading.Thread(target=hilo_ollama, args=(construir_prompt(n_manos),), daemon=True).start()


def escribir(texto):
    pantalla.config(state=tk.NORMAL)
    pantalla.insert(tk.END, texto)
    pantalla.see(tk.END)
    pantalla.config(state=tk.DISABLED)


def procesar_cola():
    """Lee lo que produce el hilo de Ollama y lo pinta en la ventana."""
    global generando
    try:
        while True:
            tipo, contenido = cola.get_nowait()
            if tipo == "chunk":
                escribir(contenido)
            elif tipo == "fin":
                escribir("\n")
                generando = False
                lbl_estado.config(text="Esperando que levantes la mano...", fg="black")
            elif tipo == "error":
                escribir(f"\n[ERROR] {contenido}\n")
                generando = False
                lbl_estado.config(text="Error con Ollama", fg="red")
    except queue.Empty:
        pass
    ventana.after(50, procesar_cola)


def actualizar_frame():
    global contador_frames, listo_para_disparar

    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        resultados = hands.process(rgb)
        rgb.flags.writeable = True

        n_levantadas = 0
        if resultados.multi_hand_landmarks:
            for mano in resultados.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, mano, mp_hands.HAND_CONNECTIONS)
                if mano_levantada(mano.landmark):
                    n_levantadas += 1

        # Antirrebote + disparo una sola vez por gesto
        if n_levantadas > 0:
            contador_frames += 1
            cv2.putText(frame, "Levanto la mano" if n_levantadas == 1 else "Levanto las manos",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            if contador_frames >= FRAMES_CONFIRMACION and listo_para_disparar and not generando:
                listo_para_disparar = False
                lanzar_consulta(n_levantadas)
        else:
            contador_frames = 0
            listo_para_disparar = True  # ya bajó la mano: se rearma

        img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        lbl_video.imgtk = img
        lbl_video.configure(image=img)

    lbl_video.after(10, actualizar_frame)


def salir():
    cap.release()
    hands.close()
    ventana.destroy()


ventana = tk.Tk()
ventana.title("Robot + Visión por Computadora + gemma3:1b")

lbl_video = tk.Label(ventana)
lbl_video.pack()

lbl_estado = tk.Label(ventana, text="Esperando que levantes la mano...", font=("Arial", 11))
lbl_estado.pack(pady=4)

pantalla = scrolledtext.ScrolledText(ventana, width=70, height=12, wrap=tk.WORD, state=tk.DISABLED)
pantalla.pack(padx=8, pady=4)

btn_salir = tk.Button(ventana, text="Salir", command=salir, bg="red", fg="white")
btn_salir.pack(pady=6)

ventana.protocol("WM_DELETE_WINDOW", salir)

actualizar_frame()
procesar_cola()
ventana.mainloop()

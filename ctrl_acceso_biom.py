import tkinter as tk
from PIL import Image, ImageTk
import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)


def evaluar_acceso(puntos_faciales):
    if puntos_faciales >= 468:
        return {
            "estado": "EXITO",
            "accion": "desbloquear_ui",
            "mensaje": "Rostro verificado",
        }
    return {
        "estado": "FALLO",
        "accion": "mantener_bloqueado",
        "mensaje": "Rostro no reconocido",
    }


def actualizar_frame():
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = face_mesh.process(rgb)
        rgb.flags.writeable = True

        puntos = 0
        if results.multi_face_landmarks:
            rostro = results.multi_face_landmarks[0]
            puntos = len(rostro.landmark)
            mp_drawing.draw_landmarks(frame, rostro, mp_face_mesh.FACEMESH_TESSELATION)

        res = evaluar_acceso(puntos)
        color_cv = (0, 255, 0) if res["accion"] == "desbloquear_ui" else (0, 0, 255)
        cv2.putText(frame, f"{res['mensaje']} ({puntos})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_cv, 2)

        lbl_estado.config(text=f"{res['estado']} | {res['mensaje']} | Pts: {puntos}", fg="green" if res["accion"] == "desbloquear_ui" else "red")
        btn_ui.config(state=tk.NORMAL if res["accion"] == "desbloquear_ui" else tk.DISABLED, text="UI Desbloqueada" if res["accion"] == "desbloquear_ui" else "UI Bloqueada")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(frame_rgb))
        lbl_video.imgtk = imgtk
        lbl_video.configure(image=imgtk)

    lbl_video.after(10, actualizar_frame)


def salir():
    cap.release()
    face_mesh.close()
    root.destroy()


root = tk.Tk()
root.title("Sistema de Control de Acceso Biométrico con Tkinter")

lbl_video = tk.Label(root)
lbl_video.pack()

lbl_estado = tk.Label(root, text="FALLO | Rostro no reconocido | Pts: 0", fg="red")
lbl_estado.pack(pady=4)

btn_ui = tk.Button(root, text="UI Bloqueada", state=tk.DISABLED)
btn_ui.pack(pady=4)

btn_salir = tk.Button(root, text="Salir", command=salir, bg="red", fg="white")
btn_salir.pack(pady=4)

actualizar_frame()
root.mainloop()

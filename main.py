import cv2
import time
import threading
import pandas as pd
import mplcursors
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import messagebox
from ultralytics import YOLO
import mediapipe as mp

# Import our custom modules
from engine import calculate_attention
from chatbot import InteractiveChatPopup, get_ai_answer

class MajorProjectApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Student Proctor v1.0")
        self.root.geometry("350x250")
        self.root.configure(bg="#2c3e50")

        # Session State
        self.is_running = False
        self.session_data = []

        # UI Elements
        tk.Label(root, text="Attention Monitor", fg="white", bg="#2c3e50", font=("Arial", 16, "bold")).pack(pady=10)
        
        self.start_btn = tk.Button(root, text="▶ START SESSION", bg="#27ae60", fg="white", width=20, height=2,
                                   font=("Arial", 10, "bold"), command=self.start_session)
        self.start_btn.pack(pady=10)

        self.end_btn = tk.Button(root, text="■ END SESSION", bg="#c0392b", fg="white", width=20, height=2,
                                 font=("Arial", 10, "bold"), command=self.stop_session, state=tk.DISABLED)
        self.end_btn.pack(pady=10)

        self.chat_btn = tk.Button(root, text="💬 OPEN CHATBOT", bg="#8e44ad", fg="white", width=20,
                                  command=lambda: InteractiveChatPopup())
        self.chat_btn.pack(pady=5)

    def start_session(self):
        self.is_running = True
        self.session_data = [] # Reset data
        self.start_btn.config(state=tk.DISABLED)
        self.end_btn.config(state=tk.NORMAL)
        
        # Start monitoring in a background thread
        threading.Thread(target=self.monitoring_loop, daemon=True).start()

    def stop_session(self):
        self.is_running = False
        self.start_btn.config(state=tk.NORMAL)
        self.end_btn.config(state=tk.DISABLED)
        
        # Save and show report
        if self.session_data:
            df = pd.DataFrame(self.session_data)
            df['Time'] = df['Time'] - df['Time'].iloc[0] # Relative time
            df.to_csv("Session_Logs.csv", index=False)
            self.show_interactive_report(df)

    def monitoring_loop(self):
        # 1. Initialize Models inside the thread
        model_yolo = YOLO('yolov8s.pt') # UPGRADED: 's' version for better phone detection
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
        
        cap = cv2.VideoCapture(0)
        phone_status = False
        
        while self.is_running:
            ret, frame = cap.read()
            if not ret: break

            # Detection Logic (Face/Gaze)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            face_present = results.multi_face_landmarks is not None
            gaze_centered = False
            
            if face_present:
                iris = results.multi_face_landmarks[0].landmark[468]
                gaze_centered = 0.4 < iris.x < 0.6

            # Phone Detection (Every 10 frames for performance)
            if int(time.time() * 10) % 10 == 0:
                yolo_results = model_yolo(frame, verbose=False, conf=0.3, imgsz=640)
                phone_status = any(model_yolo.names[int(b.cls)] == 'cell phone' for b in yolo_results[0].boxes)

            # Score & Log
            score, reason = calculate_attention(face_present, gaze_centered, phone_status)
            self.session_data.append({"Time": time.time(), "Score": score, "Reason": reason})

            # Visual HUD
            color = (0, 255, 0) if score > 0.6 else (0, 0, 255)
            cv2.putText(frame, f"STATUS: {reason}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imshow("Live Monitoring Feed", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'): break

        cap.release()
        cv2.destroyAllWindows()

    def show_interactive_report(self, df):
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, ax = plt.subplots(figsize=(10, 5))
        line = ax.plot(df['Time'], df['Score'], marker='o', color='#2980b9', label='Attention Level')
        
        plt.title("Interactive Session Report")
        plt.xlabel("Seconds into Session")
        plt.ylabel("Attention Score")
        
        # INTERACTIVE: Hover to see reason
        cursor = mplcursors.cursor(line, hover=True)
        @cursor.connect("add")
        def on_hover(sel):
            idx = int(sel.index)
            row = df.iloc[idx]
            sel.annotation.set_text(f"Score: {row['Score']}\nReason: {row['Reason']}")
            sel.annotation.get_bbox_patch().set(fc="white", alpha=0.9)

        plt.legend()
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = MajorProjectApp(root)
    root.mainloop()
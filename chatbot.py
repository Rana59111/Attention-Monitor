import os
import threading
import tkinter as tk
from tkinter import scrolledtext
from dotenv import load_dotenv
from google import genai

# 1. Initialize and Load API Key
load_dotenv()

def get_ai_answer(question):
    """The core engine to talk to Gemini 2.0 Flash."""
    try:
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        
        # System instructions set the 'Tutor' persona
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=f"You are a helpful academic tutor. Answer this concisely: {question}"
        )
        return response.text
    except Exception as e:
        return f"Connection Error: {e}"

class InteractiveChatPopup:
    """The modern UI for the chatbot."""
    def __init__(self):
        self.root = tk.Toplevel()
        self.root.title("AI Tutor Assistant")
        
        # Position at Bottom-Right Corner
        w, h = 350, 450
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        # Anchored to bottom right with 20px padding
        self.root.geometry(f"{w}x{h}+{sw-w-20}+{sh-h-80}")
        
        # UI Styling
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#f4f4f9")

        # Chat History Display
        self.display = scrolledtext.ScrolledText(self.root, state='disabled', bg="white", font=("Segoe UI", 10))
        self.display.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        # Tags for colors
        self.display.tag_config("user", foreground="#6d1b7b", font=("Segoe UI", 10, "bold"))
        self.display.tag_config("bot", foreground="#2e7d32", font=("Segoe UI", 10, "bold"))

        # User Input Field
        self.entry = tk.Entry(self.root, font=("Segoe UI", 11), bg="#ffffff", relief=tk.FLAT)
        self.entry.pack(padx=10, pady=(0, 10), fill=tk.X, ipady=8)
        self.entry.insert(0, "Type your doubt here...")
        self.entry.bind("<FocusIn>", lambda e: self.entry.delete(0, tk.END))
        self.entry.bind("<Return>", lambda e: self.send_message())

    def send_message(self):
        query = self.entry.get()
        if not query or query == "Type your doubt here...": return
        
        # Log User Message
        self.log_message("You: ", "user")
        self.log_message(f"{query}\n", "")
        self.entry.delete(0, tk.END)
        
        # Fetch AI Reply in a background thread to prevent UI lag
        threading.Thread(target=self.process_ai_reply, args=(query,), daemon=True).start()

    def process_ai_reply(self, query):
        reply = get_ai_answer(query)
        self.root.after(0, lambda: self.log_bot_reply(reply))

    def log_bot_reply(self, text):
        self.log_message("Tutor: ", "bot")
        self.log_message(f"{text}\n\n", "")

    def log_message(self, text, tag):
        self.display.config(state='normal')
        self.display.insert(tk.END, text, tag)
        self.display.config(state='disabled')
        self.display.yview(tk.END)
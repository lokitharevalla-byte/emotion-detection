import tkinter as tk
from tkinter import filedialog, messagebox
import sounddevice as sd
from scipy.io.wavfile import write

from utils import extract_features, is_female_voice, convert_to_wav
from model import predict_emotion

fs = 44100
duration = 3


# 🔹 Process Audio
def process_audio(file):
    file = convert_to_wav(file)

    # Gender check
    if not is_female_voice(file):
        messagebox.showwarning("Warning", "Please upload a female voice")
        return

    features = extract_features(file)

    if features is None:
        messagebox.showerror("Error", "Could not process audio")
        return

    emotion = predict_emotion(features)

    messagebox.showinfo("Emotion Detected", f"Emotion: {emotion}")


# 🔹 Upload Audio
def upload_audio():
    path = filedialog.askopenfilename(
        filetypes=[("Audio Files", "*.wav *.mp3")]
    )

    if not path:
        return

    process_audio(path)


# 🔹 Record Audio
def record_audio():
    messagebox.showinfo("Recording", "Recording for 3 seconds...")

    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    write("recorded.wav", fs, recording)

    process_audio("recorded.wav")


# 🔹 GUI
root = tk.Tk()
root.title("Emotion Detection System")
root.geometry("300x200")

btn1 = tk.Button(root, text="Upload Audio", command=upload_audio)
btn1.pack(pady=15)

btn2 = tk.Button(root, text="Record Voice", command=record_audio)
btn2.pack(pady=15)

root.mainloop()
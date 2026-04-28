import librosa
import numpy as np
from pydub import AudioSegment
import os

# 🔹 Convert MP3 to WAV (important)
def convert_to_wav(file_path):
    if file_path.endswith(".mp3"):
        sound = AudioSegment.from_mp3(file_path)
        wav_path = file_path.replace(".mp3", ".wav")
        sound.export(wav_path, format="wav")
        return wav_path
    return file_path


# 🔹 Feature Extraction
def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)

        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfcc = np.mean(mfcc.T, axis=0)

        return mfcc

    except Exception as e:
        print("Feature Error:", e)
        return None


# 🔹 Gender Detection (Improved)
def is_female_voice(file_path):
    try:
        audio, sr = librosa.load(file_path)

        pitches = librosa.yin(audio, fmin=50, fmax=300)
        pitches = pitches[~np.isnan(pitches)]

        if len(pitches) == 0:
            return False

        avg_pitch = np.mean(pitches)

        # 🔥 relaxed threshold (IMPORTANT)
        return avg_pitch > 140

    except Exception as e:
        print("Gender Error:", e)
        return False
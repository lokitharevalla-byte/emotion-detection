import random

emotions = ["happy", "sad", "angry", "neutral"]

def predict_emotion(features):
    return random.choice(emotions)
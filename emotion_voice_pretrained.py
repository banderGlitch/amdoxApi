"""
Phase 0: Voice emotion detection using the same Keras CNN + MFCC pipeline as Amdox app.
Same API: (emotion, confidence). Supports optional audio_array/sample_rate for API.
"""

import numpy as np
import librosa
from pathlib import Path

# Model paths: use Amdox app Models folder (sibling to phase0)
MODELS_DIR = Path(__file__).resolve().parent.parent / "Amdox-AI-Powered-Task-Optimizer" / "Models"
KERAS_PATH = MODELS_DIR / "voice_emotion_cnn.keras"
H5_PATH = MODELS_DIR / "voice_emotion_cnn.h5"

SAMPLE_RATE = 16000
DURATION = 4
EMOTIONS = ["Happy", "Angry", "Fear", "Stress", "Surprise", "Neutral"]


def _load_model():
    import tensorflow as tf
    for path in [H5_PATH, KERAS_PATH]:
        if path.exists():
            try:
                if path.suffix == ".keras":
                    return tf.keras.models.load_model(str(path), safe_mode=False)
                return tf.keras.models.load_model(str(path))
            except Exception:
                continue
    # Fallback: build model (untrained - returns Neutral-ish)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(40,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(6, activation="softmax"),
    ])
    model.build((None, 40))
    return model


_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model()
    return _MODEL


def _ensure_16k_mono(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if orig_sr != SAMPLE_RATE:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=orig_sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def extract_mfcc(audio: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=40
    )
    mfcc = np.mean(mfcc.T, axis=0)
    return mfcc.reshape(1, 40)


def record_audio(duration: float = DURATION, sr: int = SAMPLE_RATE) -> np.ndarray:
    import sounddevice as sd
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    return audio.flatten()


def detect_voice_emotion(audio_array: np.ndarray = None, sample_rate: int = None) -> tuple[str, float]:
    """
    Detect emotion from speech using Keras CNN + MFCC (same as Amdox app).
    Returns (emotion, confidence).
    """
    if audio_array is None:
        try:
            audio_array = record_audio()
        except Exception as e:
            print(f"  Mic unavailable. Error: {e}")
            return "Neutral", 0.40
        sample_rate = SAMPLE_RATE

    sr = sample_rate or SAMPLE_RATE
    audio = _ensure_16k_mono(np.asarray(audio_array, dtype=np.float32), sr)

    # Silence detection
    energy = np.mean(np.abs(audio))
    if energy < 0.008:
        return "Neutral", 0.40

    features = extract_mfcc(audio)
    model = _get_model()
    probs = model.predict(features, verbose=0)[0]

    idx = int(np.argmax(probs))
    emotion = EMOTIONS[idx]
    confidence = float(probs[idx])

    # Uncertainty handling (entropy)
    entropy = -np.sum(probs * np.log(probs + 1e-8))
    if entropy > 1.5:
        confidence *= 0.75

    return emotion, round(confidence, 2)


if __name__ == "__main__":
    print("Recording 4 seconds...")
    emo, conf = detect_voice_emotion()
    print(f"  Emotion: {emo}, Confidence: {conf}")

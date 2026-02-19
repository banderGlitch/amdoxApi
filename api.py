"""
Phase 0: Test API for emotion detection (text, voice, face).
Run: python api.py   or   flask --app api run --port 8000
"""

# Load .env or .env.example so HF_TOKEN is set before importing emotion modules
try:
    from dotenv import load_dotenv
    load_dotenv()  # .env overrides if present
except ImportError:
    pass

import io
import tempfile
from pathlib import Path

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from emotion_text_pretrained import detect_text_emotion
from emotion_voice_pretrained import detect_voice_emotion
from emotion_face_pretrained import detect_face_emotion


app = Flask(__name__)
CORS(app)


@app.route("/")
def root():
    return jsonify({
        "message": "Phase 0 Emotion API",
        "endpoints": ["/api/emotion/text", "/api/emotion/voice", "/api/emotion/face"]
    })


@app.route("/api/emotion/text", methods=["POST"])
def emotion_text():
    """POST JSON: { "text": "..." }"""
    body = request.get_json(silent=True) or {}
    text = body.get("text", "")
    emotion, confidence = detect_text_emotion(text)
    return jsonify({"emotion": emotion, "confidence": confidence})


def _load_audio_from_bytes(data: bytes, filename: str = ""):
    """Load audio from bytes (wav, webm, mp4, m4a, etc.). Returns (numpy array, sample_rate)."""
    import librosa
    suffix = (Path(filename).suffix or ".bin").lower()
    # Try in-memory first
    try:
        arr, sr = librosa.load(io.BytesIO(data), sr=16000, mono=True)
        return arr, sr
    except Exception:
        pass
    # Write to temp file so format is detected (needed for MP4/M4A)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(data)
        path = tf.name
    try:
        arr, sr = librosa.load(path, sr=16000, mono=True)
        return arr, sr
    finally:
        Path(path).unlink(missing_ok=True)


@app.route("/api/emotion/voice", methods=["POST"])
def emotion_voice():
    """POST multipart file - key 'audio'. Supports wav, webm, mp4, m4a, etc."""
    f = request.files.get("audio")
    if not f or f.filename == "":
        return jsonify({"error": "No audio file"}), 400
    data = f.read()
    if not data:
        return jsonify({"error": "Empty audio file"}), 400
    try:
        arr, sr = _load_audio_from_bytes(data, f.filename or "")
        emotion, confidence = detect_voice_emotion(audio_array=arr, sample_rate=sr)
    except Exception as e:
        try:
            arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            emotion, confidence = detect_voice_emotion(audio_array=arr, sample_rate=16000)
        except Exception:
            return jsonify({"error": f"Cannot decode audio: {e}"}), 400
    return jsonify({"emotion": emotion, "confidence": confidence})


@app.route("/api/emotion/face", methods=["POST"])
def emotion_face():
    """POST multipart file (jpg, png, etc.) - key: 'image'"""
    f = request.files.get("image")
    if not f or f.filename == "":
        return jsonify({"error": "No image file"}), 400
    data = f.read()
    if not data:
        return jsonify({"error": "Empty image file"}), 400
    suffix = Path(f.filename or "img.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(data)
        path = tf.name
    try:
        emotion, confidence = detect_face_emotion(path)
        return jsonify({"emotion": emotion, "confidence": confidence})
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    finally:
        Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    app.run(port=8000, debug=True)

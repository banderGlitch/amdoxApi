"""
Phase 0: Face emotion detection using DeepFace.
Same output as app/emotion_face: (emotion, confidence) for task_mapper compatibility.
"""

import numpy as np

# DeepFace outputs: angry, disgust, fear, happy, sad, surprise, neutral
DEEPFACE_TO_AMDOX = {
    "happy": "Happy",
    "sad": "Sad",
    "angry": "Angry",
    "fear": "Fear",
    "surprise": "Surprise",
    "neutral": "Neutral",
    "disgust": "Angry",
}


def _load_deepface():
    from deepface import DeepFace
    return DeepFace


_last_emotion = ("Neutral", 0.5)


def detect_face_emotion(image) -> tuple[str, float]:
    """
    Detect emotion from a face image using DeepFace.
    Returns (emotion, confidence) - same signature as app/emotion_face.

    Args:
        image: File path (str), numpy array (BGR or RGB), or base64 string.
    """
    global _last_emotion
    try:
        result = _load_deepface().analyze(
            image,
            actions=["emotion"],
            enforce_detection=False,
        )
        emotions = result[0]["emotion"]
        dominant = max(emotions, key=emotions.get)
        confidence = emotions[dominant] / 100.0
        label = dominant.lower().strip()
        emotion = DEEPFACE_TO_AMDOX.get(label, "Neutral")
        _last_emotion = (emotion, round(confidence, 2))
        return _last_emotion
    except Exception:
        return _last_emotion


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python emotion_face_pretrained.py <image_path>")
        print("  Example: python emotion_face_pretrained.py photo.jpg")
        sys.exit(1)
    path = sys.argv[1]
    emo, conf = detect_face_emotion(path)
    print(f"  Emotion: {emo}, Confidence: {conf}")

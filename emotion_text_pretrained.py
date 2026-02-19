"""
Phase 0: Text emotion detection using pre-trained transformer.
Model: j-hartmann/emotion-english-distilroberta-base (Hugging Face)
Replaces keyword+TextBlob with state-of-the-art NLP.
Same output as app/emotion_text: (emotion, confidence) for task_mapper compatibility.
"""

# Model outputs: anger, disgust, fear, joy, neutral, sadness, surprise
MODEL_TO_AMDOX = {
    "joy": "Happy",
    "sadness": "Sad",
    "anger": "Angry",
    "fear": "Fear",
    "surprise": "Surprise",
    "neutral": "Neutral",
    "disgust": "Angry",
}


def _load_pipeline():
    from transformers import pipeline
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=1,
    )


_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = _load_pipeline()
    return _pipeline


def detect_text_emotion(text: str) -> tuple[str, float]:
    """
    Detect emotion from text using pre-trained DistilRoBERTa.
    Returns (emotion, confidence) - same signature as app/emotion_text.
    """
    if not text or not str(text).strip():
        return "Neutral", 0.35

    pipe = _get_pipeline()
    text_truncated = str(text).strip()[:2000]
    result = pipe(text_truncated, truncation=True, max_length=512)

    if not result:
        return "Neutral", 0.35

    # Handle batch vs single output (pipeline format varies by transformers version)
    first = result[0]
    if isinstance(first, list):
        first = first[0] if first else {}
    label = (first.get("label") or first.get("label_str") or "neutral").lower()
    score = float(first.get("score", first.get("score_str", 0.35)))
    emotion = MODEL_TO_AMDOX.get(label, "Neutral")
    return emotion, round(score, 2)


if __name__ == "__main__":
    tests = [
        "I feel great today!",
        "This is so stressful, I can't keep up.",
        "I'm really sad about the news.",
    ]
    for t in tests:
        emo, conf = detect_text_emotion(t)
        print(f"  {emo} ({conf}): {t!r}")

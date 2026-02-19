# Phase 0: Pre-trained Emotion Models

Standalone folder for upgraded text and voice emotion detection.  
Located at `hr_amdox/phase0/` (outside Amdox-AI-Powered-Task-Optimizer).

## Text Emotion (`emotion_text_pretrained.py`)

- **Model:** `j-hartmann/emotion-english-distilroberta-base`
- **Function:** `detect_text_emotion(text: str) -> (emotion, confidence)`
- Compatible with `app/task_mapper` output (Happy, Sad, Angry, Stress, Fear, Surprise, Neutral)

## Face Emotion (`emotion_face_pretrained.py`)

- **Model:** DeepFace (built-in)
- **Function:** `detect_face_emotion(image) -> (emotion, confidence)`
- Accepts image path, numpy array, or base64 string

## Voice Emotion (`emotion_voice_pretrained.py`)

- **Model:** `superb/wav2vec2-base-superb-er`
- **Function:** `detect_voice_emotion(audio_array=None) -> (emotion, confidence)`
- Accepts numpy array (16 kHz) or records via `sounddevice` when `audio_array` is None

## Setup & Activate

```powershell
cd C:\Users\My-Pc\Desktop\hr_amdox\phase0

# Activate venv (PowerShell):
.\activate.ps1

# Or (Command Prompt):
activate.bat

# Or install into venv without activating:
.\venv\Scripts\pip.exe install -r requirements-phase0.txt
```

## Test

```bash
# From hr_amdox folder:
cd C:\Users\My-Pc\Desktop\hr_amdox
python -m phase0.emotion_text_pretrained
python -m phase0.emotion_voice_pretrained

# Or from inside phase0:
cd phase0
python emotion_text_pretrained.py
python emotion_voice_pretrained.py
python emotion_face_pretrained.py path/to/photo.jpg
```

## Test API (Flask)

```powershell
pip install flask flask-cors
python api.py
```

Then:

- **Text:** `curl -X POST http://localhost:8000/api/emotion/text -H "Content-Type: application/json" -d "{\"text\": \"I feel great!\"}"`
- **Voice:** `curl -X POST http://localhost:8000/api/emotion/voice -F "audio=@recording.wav"`
- **Face:** `curl -X POST http://localhost:8000/api/emotion/face -F "image=@photo.jpg"`

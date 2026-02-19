"""
Record audio and save as WAV, then POST to the voice API.
Usage: python record_and_test_voice.py [seconds]
Default: 4 seconds. Then use recording.wav in Postman or curl.
"""

import sys
import requests

try:
    import sounddevice as sd
    import scipy.io.wavfile as wavfile
except ImportError:
    print("Install: pip install sounddevice scipy")
    sys.exit(1)

SR = 16000
DURATION = int(sys.argv[1]) if len(sys.argv) > 1 else 4
OUTPUT = "recording.wav"
API_URL = "http://localhost:8000/api/emotion/voice"

def record():
    print(f"Recording {DURATION} seconds... Speak now.")
    samples = int(DURATION * SR)
    audio = sd.rec(samples, samplerate=SR, channels=1)
    sd.wait()
    wavfile.write(OUTPUT, SR, audio)
    print(f"Saved to {OUTPUT}")

def post():
    try:
        with open(OUTPUT, "rb") as f:
            r = requests.post(API_URL, files={"audio": (OUTPUT, f, "audio/wav")})
        r.raise_for_status()
        data = r.json()
        print(f"API response: {data.get('emotion')} ({data.get('confidence')})")
    except requests.exceptions.ConnectionError:
        print("Start the API first: python api.py")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    record()
    post()

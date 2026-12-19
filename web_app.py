import os
import io
import wave
import base64
import numpy as np
import sounddevice as sd
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
elevenlabs_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

SAMPLE_RATE = 16000


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/listen-and-reply", methods=["POST"])
def listen_and_reply():
    data = request.get_json() or {}
    duration = int(data.get("duration", 6))
    voice_id = data.get("voice_id", "JBFqnCBsd6RMkjVDRZzb")

    try:
        # 1. Record audio from mic using sounddevice
        audio_data = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
        )
        sd.wait()

        wav_io = io.BytesIO()
        with wave.open(wav_io, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_data.tobytes())
        wav_bytes = wav_io.getvalue()

        # 2. Gemini STT + AI Response
        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                "Transcribe what the user said, then respond concisely (1-3 sentences) "
                "as a helpful voice assistant. Format strictly as:\n"
                "User: <transcript>\nAssistant: <reply>",
            ],
        )
        text = response.text.strip()
        user_text, reply_text = "", text
        if "Assistant:" in text:
            parts = text.split("Assistant:", 1)
            user_text = parts[0].replace("User:", "").strip()
            reply_text = parts[1].strip()

        # 3. ElevenLabs TTS -> MP3 returned to browser for smooth playback
        audio_stream = elevenlabs_client.text_to_speech.convert(
            text=reply_text,
            voice_id=voice_id,
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128",
        )
        audio_bytes = b"".join(audio_stream)
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        return jsonify({
            "user_text": user_text or "(No speech detected)",
            "reply_text": reply_text,
            "audio_b64": audio_b64,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=False, port=5000)
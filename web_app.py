import os
import base64
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
elevenlabs_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/listen-and-reply", methods=["POST"])
def listen_and_reply():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file received"}), 400

    audio_file = request.files["audio"]
    voice_id = request.form.get("voice_id", "JBFqnCBsd6RMkjVDRZzb")
    mime_type = audio_file.mimetype or "audio/webm"
    audio_bytes_in = audio_file.read()

    try:
        # 1. Gemini STT + AI Response
        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=audio_bytes_in, mime_type=mime_type),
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

        # 2. ElevenLabs TTS -> MP3 returned to browser
        audio_stream = elevenlabs_client.text_to_speech.convert(
            text=reply_text,
            voice_id=voice_id,
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128",
        )
        audio_bytes_out = b"".join(audio_stream)
        audio_b64 = base64.b64encode(audio_bytes_out).decode("utf-8")

        return jsonify({
            "user_text": user_text or "(No speech detected)",
            "reply_text": reply_text,
            "audio_b64": audio_b64,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
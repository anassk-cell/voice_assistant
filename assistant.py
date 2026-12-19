import os
import numpy as np
import io
import wave
import sounddevice as sd
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from elevenlabs import play
from google import genai
from google.genai import types

# 1. Load API keys from .env file
load_dotenv()

elevenlabs_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2. Record audio with sounddevice and return WAV bytes
def record_audio(duration=5, sample_rate=16000):
    print(f"\nListening for {duration} seconds... (Speak now)")
    audio_data = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16"
    )
    sd.wait()
    print("Processing speech...")

    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data.tobytes())
    return wav_io.getvalue()

# 3. Transcribe speech AND generate a reply using Gemini
def process_audio(wav_bytes):
    print("Thinking...")
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            "Transcribe what the user said, then respond concisely (1-3 sentences) as a helpful voice assistant. "
            "Format strictly as:\nUser: <transcript>\nAssistant: <reply>",
        ],
    )
    text = response.text.strip()
    print(text)

    # Extract just the transcript and reply
    user_text = ""
    reply_text = text
    if "Assistant:" in text:
        parts = text.split("Assistant:", 1)
        user_text = parts[0].replace("User:", "").strip()
        reply_text = parts[1].strip()
    return user_text, reply_text

# 4. Convert text to speech using ElevenLabs (TTS) and play with sounddevice
def speak(text):
    audio_stream = elevenlabs_client.text_to_speech.convert(
        text=text,
        voice_id="JBFqnCBsd6RMkjVDRZzb",  # Default voice ("George")
        model_id="eleven_multilingual_v2",
        output_format="pcm_24000",  # Raw PCM plays directly with sounddevice
    )
    # Combine the audio chunks into raw bytes, then convert to numpy int16 array
    audio_bytes = b"".join(audio_stream)
    audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
    
    # Play it through your speakers
    sd.play(audio_array, samplerate=24000)
    sd.wait()

# 5. Main conversation loop
def main():
    print("=== Voice Virtual Assistant Ready ===")
    print("Say 'exit' or 'quit' to stop.")

    while True:
        wav_bytes = record_audio(duration=10)
        user_text, ai_reply = process_audio(wav_bytes)

        if any(word in user_text.lower() for word in ["exit", "quit", "bye"]):
            speak("Goodbye! Have a great day.")
            break

        speak(ai_reply)

if __name__ == "__main__":
    main()
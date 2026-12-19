import os
import io
import wave
import threading
import numpy as np
import sounddevice as sd
import customtkinter as ctk
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from google import genai
from google.genai import types

# 1. Load API keys
load_dotenv()
elevenlabs_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 2. UI Theme Settings (Dark Navy + Neon Green Accent)
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

BG_COLOR = "#0F172A"
CARD_COLOR = "#1E293B"
ACCENT_GREEN = "#10B981"
ACCENT_RED = "#EF4444"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"


class VoiceAssistantApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Voice Virtual Assistant")
        self.geometry("500x650")
        self.configure(fg_color=BG_COLOR)
        self.resizable(False, False)

        self.is_busy = False

        # --- Header ---
        self.header = ctk.CTkFrame(self, fg_color=BG_COLOR)
        self.header.pack(fill="x", padx=20, pady=(20, 10))

        self.title_label = ctk.CTkLabel(
            self.header,
            text="AI Voice Assistant",
            font=("Segoe UI", 22, "bold"),
            text_color=TEXT_PRIMARY,
        )
        self.title_label.pack(side="left")

        self.status_badge = ctk.CTkLabel(
            self.header,
            text="● Ready",
            font=("Segoe UI", 13, "bold"),
            text_color=ACCENT_GREEN,
            fg_color=CARD_COLOR,
            corner_radius=12,
            padx=12,
            pady=4,
        )
        self.status_badge.pack(side="right")

        # --- Chat Display Area ---
        self.chat_box = ctk.CTkTextbox(
            self,
            fg_color=CARD_COLOR,
            text_color=TEXT_PRIMARY,
            font=("Segoe UI", 14),
            corner_radius=14,
            wrap="word",
            border_width=1,
            border_color="#334155",
        )
        self.chat_box.pack(fill="both", expand=True, padx=20, pady=10)
        self.chat_box.insert("end", "Press the button below and speak...\n\n")
        self.chat_box.configure(state="disabled")

        # --- Duration Slider ---
        self.slider_frame = ctk.CTkFrame(self, fg_color=BG_COLOR)
        self.slider_frame.pack(fill="x", padx=24, pady=(5, 0))

        self.duration_label = ctk.CTkLabel(
            self.slider_frame,
            text="Listen time: 6 sec",
            font=("Segoe UI", 12),
            text_color=TEXT_MUTED,
        )
        self.duration_label.pack(side="left")

        self.duration_slider = ctk.CTkSlider(
            self.slider_frame,
            from_=3,
            to=15,
            number_of_steps=12,
            width=220,
            button_color=ACCENT_GREEN,
            progress_color=ACCENT_GREEN,
            command=self.update_duration_label,
        )
        self.duration_slider.set(6)
        self.duration_slider.pack(side="right")

        # --- Mic Action Button ---
        self.mic_button = ctk.CTkButton(
            self,
            text="🎙  Start Listening",
            font=("Segoe UI", 16, "bold"),
            height=54,
            corner_radius=27,
            fg_color=ACCENT_GREEN,
            hover_color="#059669",
            text_color="#0F172A",
            command=self.start_voice_thread,
        )
        self.mic_button.pack(fill="x", padx=40, pady=(18, 25))

    def update_duration_label(self, value):
        self.duration_label.configure(text=f"Listen time: {int(value)} sec")

    def set_status(self, text, color):
        self.after(0, lambda: self.status_badge.configure(text=f"● {text}", text_color=color))

    def append_chat(self, sender, message):
        def _insert():
            self.chat_box.configure(state="normal")
            self.chat_box.insert("end", f"{sender}: {message}\n\n")
            self.chat_box.see("end")
            self.chat_box.configure(state="disabled")
        self.after(0, _insert)

    def start_voice_thread(self):
        if self.is_busy:
            return
        self.is_busy = True
        self.mic_button.configure(state="disabled", text="Working...")
        # Run audio/API calls in a background thread so the UI doesn't freeze
        threading.Thread(target=self.run_voice_cycle, daemon=True).start()

    def run_voice_cycle(self):
        duration = int(self.duration_slider.get())
        sample_rate = 16000
        try:
            # 1. Record Audio
            self.set_status("Listening...", ACCENT_RED)
            audio_data = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
            )
            sd.wait()

            wav_io = io.BytesIO()
            with wave.open(wav_io, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_data.tobytes())
            wav_bytes = wav_io.getvalue()

            # 2. Gemini Speech-to-Text + Reply
            self.set_status("Thinking...", "#F59E0B")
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

            if user_text:
                self.append_chat("You", user_text)
            self.append_chat("Assistant", reply_text)

            # 3. ElevenLabs TTS + Playback
            self.set_status("Speaking...", ACCENT_GREEN)
            audio_stream = elevenlabs_client.text_to_speech.convert(
                text=reply_text,
                voice_id="JBFqnCBsd6RMkjVDRZzb",
                model_id="eleven_multilingual_v2",
                output_format="pcm_24000",
            )
            audio_bytes = b"".join(audio_stream)
            audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
            sd.play(audio_array, samplerate=24000)
            sd.wait()

        except Exception as e:
            self.append_chat("Error", str(e))
        finally:
            self.is_busy = False
            self.set_status("Ready", ACCENT_GREEN)
            self.after(0, lambda: self.mic_button.configure(state="normal", text="🎙  Start Listening"))


if __name__ == "__main__":
    app = VoiceAssistantApp()
    app.mainloop()
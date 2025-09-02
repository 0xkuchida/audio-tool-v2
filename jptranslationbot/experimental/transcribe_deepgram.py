import pyaudio
import asyncio
import websockets
import json
import threading
import tkinter as tk
from tkinter import scrolledtext
import time
import os
from datetime import datetime
from dotenv import load_dotenv
import numpy as np
import requests  # For Slack webhook
import queue
import uuid
import sys
import ssl

# Load API key and Slack webhook URL from .env file
load_dotenv()
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")

# Audio settings
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
ENCODING = "linear16"

# Language configuration for transcription
TRANSCRIPTION_LANGUAGE = "multi"  # Options: "ja" for Japanese, "en" for English, "multi" for auto-detect

DEEPGRAM_WS_URL = f"wss://api.deepgram.com/v1/listen?model=nova-3&language={TRANSCRIPTION_LANGUAGE}&sample_rate={RATE}&encoding={ENCODING}&channels={CHANNELS}&endpointing=100"

# Translation (OpenAI) settings - COMMENTED OUT FOR TRANSCRIPTION-ONLY MODE
# import openai
# client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

if sys.platform == "darwin":
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())

def post_to_slack(message):
    """Post a message to Slack using the webhook URL"""
    if not SLACK_WEBHOOK_URL:
        print("Warning: SLACK_WEBHOOK_URL not set")
        return
    try:
        response = requests.post(
            SLACK_WEBHOOK_URL,
            json={"text": message},
            timeout=5
        )
        if response.status_code != 200:
            print(f"Slack post failed with status code: {response.status_code}")
    except Exception as e:
        print(f"Error posting to Slack: {e}")

class AudioTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-time Transcription (Deepgram) - Japanese & English")
        self.root.geometry("800x450") # Reduced height as one text area is removed
        self.setup_ui()

        self.is_capturing = False
        self.p = pyaudio.PyAudio()
        # Queues and pending_translations are no longer needed with a single UI display
        # self.translation_queue = queue.Queue()
        # self.pending_translations = {}
        self.ws_thread = None
        self.audio_stream = None
        self.loop = None
        self.get_audio_devices()

    def setup_ui(self):
        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=10, fill=tk.X)

        instructions = (
            "Real-time Transcription with Deepgram (Japanese & English)\n"
            "To capture Zoom audio:\n"
            "1. Install BlackHole if not already installed\n"
            "2. Create a Multi-Output Device in Audio MIDI Setup\n"
            "3. Set Zoom's speaker to the Multi-Output Device\n"
            "4. Select BlackHole as input device below"
        )
        tk.Label(self.root, text=instructions, justify=tk.LEFT, wraplength=600).pack(pady=10)

        tk.Label(control_frame, text="Audio Input Device:").pack(side=tk.LEFT, padx=5)
        self.device_var = tk.StringVar()
        self.device_menu = tk.OptionMenu(control_frame, self.device_var, "")
        self.device_menu.pack(side=tk.LEFT, padx=5)

        self.btn_toggle = tk.Button(control_frame, text="Start Capturing", command=self.toggle_capture)
        self.btn_toggle.pack(side=tk.LEFT, padx=20)

        self.btn_clear = tk.Button(control_frame, text="Clear Output", command=self.clear_output)
        self.btn_clear.pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(value="Status: Ready")
        tk.Label(control_frame, textvariable=self.status_var).pack(side=tk.RIGHT, padx=10)

        tk.Label(self.root, text="Transcription Output").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.txt_transcription = scrolledtext.ScrolledText(self.root, height=15, wrap=tk.WORD) # Increased height
        self.txt_transcription.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    def get_audio_devices(self):
        self.device_menu['menu'].delete(0, 'end')
        devices = []
        for i in range(self.p.get_device_count()):
            info = self.p.get_device_info_by_index(i)
            if info['maxInputChannels'] > 0:
                name = f"{i}: {info['name']}"
                devices.append((i, name))
                self.device_menu['menu'].add_command(label=name, command=tk._setit(self.device_var, name))
        blackhole_index = None
        for i, (_, name) in enumerate(devices):
            if 'blackhole' in name.lower():
                blackhole_index = i
                break
        if blackhole_index is not None:
            self.device_var.set(devices[blackhole_index][1])
        elif devices:
            self.device_var.set(devices[0][1])

    def toggle_capture(self):
        self.is_capturing = not self.is_capturing
        self.btn_toggle.config(text="Stop Capturing" if self.is_capturing else "Start Capturing")
        self.status_var.set("Status: Capturing..." if self.is_capturing else "Status: Stopped")
        if self.is_capturing:
            self.ws_thread = threading.Thread(target=self.run_ws_client, daemon=True)
            self.ws_thread.start()
        else:
            if self.loop:
                async def close_connection():
                    if hasattr(self, 'ws') and self.ws:
                        await self.ws.close()
                if self.loop.is_running():
                    asyncio.run_coroutine_threadsafe(close_connection(), self.loop)
                self.loop.call_soon_threadsafe(self.loop.stop)

    def clear_output(self):
        self.txt_transcription.delete(1.0, tk.END) # Changed from txt_japanese

    def show_transcription(self, text, chunk_id): # Renamed from show_japanese
        now = datetime.now().strftime('%H:%M:%S')
        self.txt_transcription.insert(tk.END, f"[{now}] {text}\n\n", chunk_id) # Changed from txt_japanese
        self.txt_transcription.see(tk.END) # Changed from txt_japanese

    def run_ws_client(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self.deepgram_streaming())

    async def deepgram_streaming(self):
        headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}
        try:
            self.ws = await websockets.connect(
                DEEPGRAM_WS_URL,
                extra_headers=headers,
                ping_interval=5,
                ping_timeout=20
            )
            print("Deepgram WebSocket connection established.")
            
            self.audio_stream = self.p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                input_device_index=int(self.device_var.get().split(':')[0]),
                frames_per_buffer=CHUNK
            )
            
            send_task = asyncio.create_task(self.send_audio(self.ws))
            receive_task = asyncio.create_task(self.receive_transcripts(self.ws))
            
            try:
                await asyncio.gather(send_task, receive_task)
            except asyncio.CancelledError:
                print("Tasks were cancelled")
            finally:
                if self.audio_stream:
                    self.audio_stream.stop_stream()
                    self.audio_stream.close()
                if self.ws:
                    await self.ws.close()
                
        except Exception as e:
            print(f"WebSocket error: {e}")
            err_msg = str(e)
            self.root.after(0, lambda: self.status_var.set(f"Status: WebSocket Error - {err_msg}"))
            if self.audio_stream:
                self.audio_stream.stop_stream()
                self.audio_stream.close()
            if hasattr(self, 'ws') and self.ws:
                await self.ws.close()

    async def send_audio(self, ws):
        try:
            print("send_audio task started")
            while self.is_capturing:
                if not self.audio_stream:
                    print("Audio stream is None, breaking send_audio loop")
                    break
                try:
                    data = self.audio_stream.read(CHUNK, exception_on_overflow=False)
                    if data:
                        await ws.send(data)
                    else:
                        print("No audio data read from stream")
                except Exception as e:
                    print(f"Error reading from audio stream: {e}")
                    break
                await asyncio.sleep(0.01)  # Throttle to avoid flooding
            print("send_audio task finished")
        except websockets.exceptions.ConnectionClosed as e:
            print(f"send_audio: WebSocket connection closed: {e}")
        except Exception as e:
            print(f"Audio send error: {e}")
        finally:
            print("send_audio finally block")
            if self.audio_stream and not self.audio_stream.is_stopped():
                print("Stopping audio stream in send_audio")
                self.audio_stream.stop_stream()
            if self.audio_stream and self.audio_stream.is_active():
                print("Closing audio stream in send_audio")
                self.audio_stream.close()
                self.audio_stream = None

    async def receive_transcripts(self, ws):
        try:
            print("receive_transcripts task started")
            async for msg in ws:
                res = json.loads(msg)
                # Removed verbose printing of every Deepgram message
                # print(f"Parsed Deepgram WebSocket message: {res}") 
                
                transcript = ""
                is_final = res.get('is_final', False)
                
                if res.get('type') == 'Results' and is_final:
                    if 'channel' in res and 'alternatives' in res['channel'] and len(res['channel']['alternatives']) > 0:
                        transcript = res['channel']['alternatives'][0].get('transcript', '').strip()
                    elif 'results' in res and 'channels' in res['results'] and len(res['results']['channels']) > 0 and \
                         'alternatives' in res['results']['channels'][0] and len(res['results']['channels'][0]['alternatives']) > 0:
                        transcript = res['results']['channels'][0]['alternatives'][0].get('transcript', '').strip()

                if transcript:
                    text = transcript
                    chunk_id = str(uuid.uuid4())
                    # Directly update the single transcription UI area
                    self.root.after(0, self.show_transcription, text, chunk_id)
                    
                    # Post to Slack directly from here
                    if text:
                        post_to_slack(f"🗣 *Transcribed:* {text}")
                    
                    # COMMENTED OUT: Translation logic remains inactive
                    # def translate_and_queue():
                    #     try:
                    #         gpt_translation = client.chat.completions.create(
                    #             model="gpt-4.1",
                    #             messages=[
                    #                 {"role": "system", "content": (
                    #                     "You are a literal Japanese-to-English translator. Your task is to:\n"
                    #                     "1. ONLY translate what is explicitly present in the Japanese text\n"
                    #                     "2. NEVER add, infer, or hallucinate any content\n"
                    #                     "3. If the Japanese is incomplete or unclear, translate only what is certain\n"
                    #                     "4. If you're unsure about any part, mark it with [unclear]\n"
                    #                     "5. Keep the translation as close to the original as possible\n"
                    #                     "6. Do not create conversations or add context that isn't present\n"
                    #                     "7. If the input is just particles or incomplete phrases, translate them literally\n"
                    #                     "8. Do not try to make the English sound natural if it means adding content"
                    #                 )},
                    #                 {"role": "user", "content": (
                    #                     "Translate this Japanese text literally. Only translate what is explicitly present:\n\n"
                    #                     f"Japanese: {text}"
                    #                 )}
                    #             ],
                    #             temperature=0.0
                    #         )
                    #         english_text = gpt_translation.choices[0].message.content.strip()
                    #         if "未来のケンヤ" in text:
                    #             english_text = "future Kenya"
                    #         self.translation_queue.put((chunk_id, english_text))
                    #     except Exception as e:
                    #         print(f"Translation error: {e}")
                    # threading.Thread(target=translate_and_queue).start()
                elif 'error' in res:
                    error_message = res.get('error') or res.get('reason', 'Unknown Deepgram error')
                    print(f"Deepgram Error: {error_message}")
                    self.root.after(0, lambda: self.status_var.set(f"Status: Deepgram Error - {error_message}"))
            print("receive_transcripts task finished")
        except websockets.exceptions.ConnectionClosed as e:
            print(f"receive_transcripts: WebSocket connection closed: {e.code} {e.reason}")
        except Exception as e:
            print(f"Transcript receive error: {e}")
        finally:
            print("receive_transcripts finally block")

def main():
    root = tk.Tk()
    app = AudioTranslatorApp(root)
    root.mainloop()

if __name__ == "__main__":
    print("Starting Deepgram real-time Japanese-to-English translator...")
    main()

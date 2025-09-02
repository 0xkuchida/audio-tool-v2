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
import base64 # For encoding audio data
import collections
import re

# Load API key and Slack webhook URL from .env file
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") # Unified OpenAI API Key
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")

# Audio settings
CHUNK = 1024 # PyAudio chunk size
FORMAT = pyaudio.paInt16 # Should align with "pcm16" for OpenAI
CHANNELS = 1
RATE = 16000  # OpenAI Whisper models are trained on 16kHz

# Buffering settings for better context and correction
BUFFER_DURATION = 3.0  # Buffer 3 seconds of transcription segments
MIN_SEGMENTS_FOR_PROCESSING = 2  # Process when we have at least 2 segments
CORRECTION_WINDOW = 2.0  # Look back 2 seconds for corrections

OPENAI_REALTIME_WS_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
# Chosen transcription model (can be gpt-4o-transcribe, gpt-4o-mini-transcribe, or whisper-1)
OPENAI_TRANSCRIPTION_MODEL = "gpt-4o-mini-transcribe" 
# Language for transcription: "en" for English, "ja" for Japanese, or None for auto-detect
TRANSCRIPTION_LANGUAGE = "ja"  # Change this to "ja" for Japanese or None for auto-detect

# Translation (OpenAI) settings
import openai
# Ensure client for translation uses the same key, or a different one if needed
# This client is for ChatCompletions (translation), not for the STT WebSocket.
translation_openai_client = openai.OpenAI(api_key=OPENAI_API_KEY) 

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
        # Update title to reflect OpenAI usage
        self.root.title("Real-time Japanese-to-English Translator (OpenAI Realtime)") 
        self.root.geometry("800x600")
        self.setup_ui()

        self.is_capturing = False
        self.p = pyaudio.PyAudio()
        self.translation_queue = queue.Queue()
        self.pending_translations = {}
        self.ws_thread = None
        self.audio_stream = None
        self.loop = None
        # This history is for translation context, might be reset/rethought if OpenAI provides its own session context
        self.japanese_transcript_history = collections.deque(maxlen=3) 
        self.ws = None # WebSocket connection instance
        self.session_id = None  # Store session_id for OpenAI Realtime
        
        # Buffering system for better context and correction
        self.transcription_buffer = []  # List of (timestamp, text, chunk_id) tuples
        self.last_processed_time = time.time()
        self.processing_lock = threading.Lock()

        self.get_audio_devices()

    def setup_ui(self):
        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=10, fill=tk.X)

        instructions = (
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

        # Add buffering controls
        buffer_frame = tk.Frame(self.root)
        buffer_frame.pack(pady=5, fill=tk.X)
        
        tk.Label(buffer_frame, text="Buffer Duration (s):").pack(side=tk.LEFT, padx=5)
        self.buffer_duration_var = tk.StringVar(value=str(BUFFER_DURATION))
        buffer_duration_entry = tk.Entry(buffer_frame, textvariable=self.buffer_duration_var, width=5)
        buffer_duration_entry.pack(side=tk.LEFT, padx=5)
        
        tk.Label(buffer_frame, text="Min Segments:").pack(side=tk.LEFT, padx=5)
        self.min_segments_var = tk.StringVar(value=str(MIN_SEGMENTS_FOR_PROCESSING))
        min_segments_entry = tk.Entry(buffer_frame, textvariable=self.min_segments_var, width=5)
        min_segments_entry.pack(side=tk.LEFT, padx=5)
        
        self.btn_apply_settings = tk.Button(buffer_frame, text="Apply Settings", command=self.apply_buffer_settings)
        self.btn_apply_settings.pack(side=tk.LEFT, padx=10)

        self.status_var = tk.StringVar(value="Status: Ready")
        tk.Label(control_frame, textvariable=self.status_var).pack(side=tk.RIGHT, padx=10)

        tk.Label(self.root, text="Japanese Transcription").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.txt_japanese = scrolledtext.ScrolledText(self.root, height=10, wrap=tk.WORD)
        self.txt_japanese.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        tk.Label(self.root, text="English Translation").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.txt_english = scrolledtext.ScrolledText(self.root, height=10, wrap=tk.WORD)
        self.txt_english.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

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
            
    def force_process_remaining_buffer(self):
        """Force process any remaining transcription in the buffer"""
        with self.processing_lock:
            if self.transcription_buffer:
                self.process_buffered_transcription()

    def apply_buffer_settings(self):
        """Apply the buffer settings from the UI"""
        try:
            global BUFFER_DURATION, MIN_SEGMENTS_FOR_PROCESSING
            new_buffer_duration = float(self.buffer_duration_var.get())
            new_min_segments = int(self.min_segments_var.get())
            
            if new_buffer_duration > 0 and new_min_segments > 0:
                BUFFER_DURATION = new_buffer_duration
                MIN_SEGMENTS_FOR_PROCESSING = new_min_segments
                print(f"Buffer settings updated: Duration={BUFFER_DURATION}s, Min Segments={MIN_SEGMENTS_FOR_PROCESSING}")
                self.status_var.set(f"Status: Settings applied - Buffer: {BUFFER_DURATION}s, Min: {MIN_SEGMENTS_FOR_PROCESSING}")
            else:
                self.status_var.set("Status: Invalid settings - must be positive numbers")
        except ValueError:
            self.status_var.set("Status: Invalid settings - enter valid numbers")

    def toggle_capture(self):
        self.is_capturing = not self.is_capturing
        self.btn_toggle.config(text="Stop Capturing" if self.is_capturing else "Start Capturing")
        self.status_var.set("Status: Capturing..." if self.is_capturing else "Status: Stopped")
        if self.is_capturing:
            # Target function name will change to reflect OpenAI
            self.ws_thread = threading.Thread(target=self.run_openai_ws_client, daemon=True) 
            self.ws_thread.start()
            self.translation_consumer_thread = threading.Thread(target=self.consume_translations, daemon=True)
            self.translation_consumer_thread.start()
        else:
            # Force process any remaining buffer before stopping
            self.root.after(0, self.force_process_remaining_buffer)
            if self.loop and self.ws: # Check if event loop and ws exist
                async def close_connection():
                    if self.ws and self.ws.open:
                        print("Closing OpenAI WebSocket connection...")
                        # OpenAI might have a specific way to close/terminate the session
                        # For now, a standard close. We might need to send a specific message.
                        await self.ws.close(code=1000, reason="Client initiated stop")
                        print("OpenAI WebSocket connection closed.")
                if self.loop.is_running():
                    asyncio.run_coroutine_threadsafe(close_connection(), self.loop)
                else: # If loop not running, might have already stopped or not started
                    print("Event loop not running, cannot schedule WebSocket close cleanly.")
            if self.loop and not self.loop.is_running() and not self.loop.is_closed(): # ensure loop is stopped
                 self.loop.call_soon_threadsafe(self.loop.stop)


    def clear_output(self):
        self.txt_japanese.delete(1.0, tk.END)
        self.txt_english.delete(1.0, tk.END)
        self.japanese_transcript_history.clear()
        # Clear the transcription buffer as well
        with self.processing_lock:
            self.transcription_buffer = []
            self.last_processed_time = time.time()


    def show_japanese(self, japanese_text, chunk_id):
        now = datetime.now().strftime('%H:%M:%S')
        self.txt_japanese.insert(tk.END, f"[{now}] {japanese_text}\n\n", chunk_id)
        self.txt_japanese.see(tk.END)

    def show_english(self, english_text, chunk_id):
        now = datetime.now().strftime('%H:%M:%S')
        self.txt_english.insert(tk.END, f"[{now}] {english_text}\n\n", chunk_id)
        self.txt_english.see(tk.END)

    def add_to_transcription_buffer(self, text, chunk_id):
        """Add a transcription segment to the buffer for processing"""
        with self.processing_lock:
            timestamp = time.time()
            self.transcription_buffer.append((timestamp, text, chunk_id))
            self.process_buffer_if_ready()

    def process_buffer_if_ready(self):
        """Process the buffer if conditions are met for better context"""
        current_time = time.time()
        
        # Remove old segments outside the buffer window
        cutoff_time = current_time - BUFFER_DURATION
        self.transcription_buffer = [(ts, text, cid) for ts, text, cid in self.transcription_buffer if ts > cutoff_time]
        
        # Process if we have enough segments or enough time has passed
        if (len(self.transcription_buffer) >= MIN_SEGMENTS_FOR_PROCESSING or 
            (current_time - self.last_processed_time >= BUFFER_DURATION and self.transcription_buffer)):
            
            self.process_buffered_transcription()
            self.last_processed_time = current_time

    def process_buffered_transcription(self):
        """Process buffered transcription with correction and context"""
        if not self.transcription_buffer:
            return
            
        # Combine all segments in the buffer
        combined_text = " ".join([text for _, text, _ in self.transcription_buffer])
        
        # Apply correction logic
        corrected_text = self.apply_corrections(combined_text)
        
        # Use the timestamp of the most recent segment
        latest_timestamp, _, latest_chunk_id = self.transcription_buffer[-1]
        
        # Show the corrected transcription
        self.root.after(0, self.show_japanese, corrected_text, latest_chunk_id)
        
        # Update history and queue for translation
        current_history = list(self.japanese_transcript_history)
        self.japanese_transcript_history.append(corrected_text)
        self.pending_translations[latest_chunk_id] = corrected_text
        
        # Translate the corrected text
        if TRANSCRIPTION_LANGUAGE == "ja":
            def translate_and_queue_openai(text_to_translate, history_context, c_id):
                try:
                    prompt_messages = [
                        {"role": "system", "content":
                            """You are a literal Japanese-to-English translator. Your task is to:
                            1. ONLY translate what is explicitly present in the Japanese text.
                            2. NEVER add, infer, or hallucinate any content.
                            3. If the Japanese is incomplete or unclear, translate only what is certain.
                            4. If you're unsure about any part, mark it with [unclear].
                            5. Keep the translation as close to the original as possible.
                            6. Do not create conversations or add context that isn't present.
                            7. If the input is just particles or incomplete phrases, translate them literally.
                            8. Do not try to make the English sound natural if it means adding content.
                            9. Handle speech corrections and fillers naturally (um, ah, etc.).
                            Pay close attention to the provided conversation context to help disambiguate words, especially homophones or words with multiple meanings (e.g., different Kanji for the same sound), and to ensure consistent terminology and pronoun usage.
                            Ensure your translation is consistent with the preceding conversation context if provided."""
                        }
                    ]
                    
                    if history_context:
                        context_str = "\n".join(history_context)
                        prompt_messages.append({"role": "user", "content": (
                            f"Previous conversation context (Japanese):\n{context_str}\n\n"
                            f"Translate the following current Japanese text literally, ensuring it is consistent with the provided context:\n"
                            f"Current Japanese: {text_to_translate}"
                        )})
                    else:
                        prompt_messages.append({"role": "user", "content": (
                            "Translate this Japanese text literally. Only translate what is explicitly present:\n\n"
                            f"Japanese: {text_to_translate}"
                        )})
                    
                    gpt_translation = translation_openai_client.chat.completions.create(
                        model="gpt-4.1",
                        messages=prompt_messages,
                        temperature=0.0
                    )
                    english_text = gpt_translation.choices[0].message.content.strip()
                    if "未来のケンヤ" in text_to_translate:
                        english_text = "future Kenya"
                    self.translation_queue.put((c_id, english_text))
                except Exception as e_trans:
                    print(f"Translation error: {e_trans}")
            
            threading.Thread(target=translate_and_queue_openai, args=(corrected_text, current_history, latest_chunk_id)).start()
        else:
            # For English input, just copy to the English area
            self.translation_queue.put((latest_chunk_id, corrected_text))
        
        # Clear the buffer after processing
        self.transcription_buffer = []

    def apply_corrections(self, text):
        """Apply basic correction logic to improve transcription quality"""
        # Remove common filler words and repetitions
        
        # Remove excessive spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove common Japanese filler words (um, ah, etc.)
        filler_patterns = [
            r'\bあの\b',  # ano (um)
            r'\bえっと\b',  # etto (um)
            r'\bまあ\b',   # maa (well)
            r'\bなんか\b',  # nanka (like)
            r'\bあー\b',   # aa (ah)
            r'\bうーん\b',  # uun (hmm)
        ]
        
        for pattern in filler_patterns:
            text = re.sub(pattern, '', text)
        
        # Remove repeated words (simple approach)
        words = text.split()
        if len(words) > 1:
            corrected_words = [words[0]]
            for i in range(1, len(words)):
                if words[i] != words[i-1]:  # Don't repeat consecutive words
                    corrected_words.append(words[i])
            text = ' '.join(corrected_words)
        
        return text.strip()

    def consume_translations(self):
        while True: # Keep consumer running even if not capturing, to process residual items
            try:
                translation_data = self.translation_queue.get(timeout=1) # Timeout to allow thread to exit if app closes
                if translation_data is None: # Sentinel for stopping
                    break
                chunk_id, english_text = translation_data
                japanese_text = self.pending_translations.pop(chunk_id, "") # Use pop
                
                # Ensure UI updates happen on the main thread
                self.root.after(0, self.show_english, english_text, chunk_id) 
                
                if japanese_text and english_text:
                    post_to_slack(f"🗣 *Japanese:* {japanese_text}\n\n🇬🇧 *English:* {english_text}")
            except queue.Empty:
                if not self.is_capturing and self.translation_queue.empty(): # If not capturing and queue is empty, exit
                    break
                continue
            except Exception as e:
                print(f"Error consuming translation: {e}")
        print("Translation consumer thread finished.")

    def run_openai_ws_client(self): # Renamed from run_ws_client
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self.openai_realtime_streaming())
        except Exception as e:
            print(f"Error running OpenAI WebSocket client event loop: {e}")
        finally:
            if not self.loop.is_closed():
                self.loop.close()
            print("OpenAI WS client event loop closed.")


    async def openai_realtime_streaming(self):
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "OpenAI-Beta": "realtime=v1"  # Corrected based on new documentation
        }
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = True
        ssl_context.verify_mode = ssl.CERT_REQUIRED

        try:
            async with websockets.connect(
                OPENAI_REALTIME_WS_URL,
                extra_headers=headers,
                ssl=ssl_context, # Apply SSL context
                ping_interval=20, # Standard ping interval
                ping_timeout=20
            ) as ws:
                self.ws = ws # Store WebSocket connection instance
                print("OpenAI Realtime WebSocket connection established.")
                self.root.after(0, lambda: self.status_var.set("Status: Connected to OpenAI"))

                # 1. Send session configuration message
                session_config = {
                    "type": "transcription_session.update",
                    "session": {
                        "input_audio_format": "pcm16", # Matches our PyAudio FORMAT if it's paInt16
                        "input_audio_transcription": {
                            "model": OPENAI_TRANSCRIPTION_MODEL
                        },
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.2,  # Lowered from 0.5 to be more sensitive
                            "prefix_padding_ms": 300,
                            "silence_duration_ms": 500  # Reduced from 700ms
                        }
                    }
                }
                
                # Add language parameter only if specified
                if TRANSCRIPTION_LANGUAGE:
                    session_config["session"]["input_audio_transcription"]["language"] = TRANSCRIPTION_LANGUAGE

                await ws.send(json.dumps(session_config))
                print(f"Sent session configuration: {json.dumps(session_config)}")

                # Wait for session to be created and session_id to be available
                # We'll use an asyncio.Event to coordinate
                self.session_id = None
                session_created_event = asyncio.Event()

                async def receive_and_start(ws):
                    print("receive_openai_transcripts task started")
                    async for message_str in ws:
                        try:
                            res = json.loads(message_str)
                            message_type = res.get("type")
                            # Only print important message types, not every single one
                            
                            # Handle session creation and store session_id
                            if message_type == "transcription_session.updated":
                                session = res.get("session", {})
                                session_id = session.get("id")
                                if session_id:
                                    self.session_id = session_id
                                    print(f"Session created with ID: {session_id}")
                                    session_created_event.set() # Signal that session is ready
                                else:
                                    print("Session creation message received but no session_id found.")
                            elif message_type == "conversation.item.input_audio_transcription.completed":
                                transcript_text = res.get("transcript", "").strip()
                                print(f"Transcript: '{transcript_text}'")
                                if transcript_text:
                                    chunk_id = str(uuid.uuid4())
                                    # Add to buffer instead of processing immediately
                                    self.root.after(0, self.add_to_transcription_buffer, transcript_text, chunk_id)
                            elif message_type == "input_audio_buffer.committed":
                                pass  # Don't need to log this
                            elif message_type == "input_audio_buffer.speech_started":
                                pass  # Don't need to log this
                            elif message_type == "input_audio_buffer.speech_stopped":
                                pass  # Don't need to log this
                            elif message_type == "error":
                                print("OpenAI Realtime API Error (full):", json.dumps(res, indent=2))
                                error_message = res.get("message") or res.get("error", {}).get("message", "Unknown OpenAI Realtime error")
                                self.root.after(0, lambda: self.status_var.set(f"Status: OpenAI Error - {error_message[:30]}..."))
                            # Silently ignore other message types to avoid terminal flooding
                        except json.JSONDecodeError:
                            print(f"Failed to decode JSON from OpenAI: {message_str}")
                        except Exception as e_msg:
                            print(f"Error processing message from OpenAI: {e_msg}")
                    print("receive_openai_transcripts task finished or WebSocket closed.")

                # Start the receive task
                receive_task = asyncio.create_task(receive_and_start(ws))

                # Wait for session to be created before starting audio
                await session_created_event.wait()

                # Now open PyAudio and start sending audio
                selected_device_info = self.device_var.get()
                if not selected_device_info:
                    print("No audio input device selected.")
                    self.root.after(0, lambda: self.status_var.set("Status: Error - No audio device"))
                    return
                try:
                    device_idx = int(selected_device_info.split(':')[0])
                    print(f"Attempting to open audio device {device_idx}: {selected_device_info}")
                    
                    # Get device info for debugging
                    device_info = self.p.get_device_info_by_index(device_idx)
                    print(f"Device info: {device_info}")
                    
                except (ValueError, IndexError):
                    print(f"Invalid audio device string: {selected_device_info}")
                    self.root.after(0, lambda: self.status_var.set("Status: Error - Invalid audio device"))
                    return

                try:
                    self.audio_stream = self.p.open(
                        format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        input_device_index=device_idx,
                        frames_per_buffer=CHUNK 
                    )
                    print("PyAudio stream opened successfully.")
                    self.root.after(0, lambda: self.status_var.set("Status: Capturing audio..."))
                except Exception as audio_error:
                    print(f"Failed to open audio stream: {audio_error}")
                    print(f"Device index: {device_idx}, Format: {FORMAT}, Channels: {CHANNELS}, Rate: {RATE}")
                    self.root.after(0, lambda: self.status_var.set("Status: Audio device error"))
                    return

                send_task = asyncio.create_task(self.send_openai_audio(ws))

                # Wait for both tasks to finish
                done, pending = await asyncio.wait(
                    [send_task, receive_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                print("OpenAI streaming tasks finished or one of them completed/failed.")

        except websockets.exceptions.InvalidHandshake as e: 
            # Try to get more details if available
            response_body_str = ""
            if hasattr(e, 'response') and e.response and hasattr(e.response, 'body') and e.response.body:
                try:
                    response_body_str = e.response.body.decode('utf-8')
                except: # Fallback if decode fails
                    response_body_str = str(e.response.body)
            print(f"WebSocket connection failed: Invalid handshake status {e.status_code} - Body: {response_body_str}")
            self.root.after(0, lambda code=e.status_code: self.status_var.set(f"Status: WebSocket Error {code}"))
        except websockets.exceptions.ConnectionClosed as e:
            print(f"OpenAI WebSocket connection closed: Code {e.code}, Reason: {e.reason}")
            # Capture current value of e.code for the lambda
            self.root.after(0, lambda code=e.code: self.status_var.set(f"Status: Disconnected ({code})"))
        except Exception as e:
            print(f"OpenAI Realtime WebSocket error: {e}")
            import traceback
            traceback.print_exc()
            exc_type = type(e).__name__
            self.root.after(0, lambda: self.status_var.set(f"Status: OpenAI Error - {exc_type}"))
        finally:
            print("Cleaning up OpenAI streaming resources...")
            if self.audio_stream and self.audio_stream.is_active():
                self.audio_stream.stop_stream()
                self.audio_stream.close()
                self.audio_stream = None
                print("PyAudio stream closed.")
            
            current_ws_obj = self.ws # Capture self.ws for consistent checking
            if current_ws_obj:
                ws_is_definitely_open = getattr(current_ws_obj, 'open', False)
                ws_type_for_cleanup = type(current_ws_obj)

                if ws_is_definitely_open:
                    try:
                        print(f"Attempting to close self.ws (type: {ws_type_for_cleanup}) during cleanup")
                        await current_ws_obj.close()
                        print("self.ws closed successfully during cleanup.")
                    except Exception as e_close:
                        print(f"Error closing self.ws during cleanup: {e_close} (ws type: {ws_type_for_cleanup})")
                else:
                    has_open_attr = hasattr(current_ws_obj, 'open')
                    has_closed_attr = hasattr(current_ws_obj, 'closed')
                    actual_closed_val = getattr(current_ws_obj, 'closed', 'N/A')
                    print(f"self.ws (type: {ws_type_for_cleanup}) not open or attribute missing during cleanup. "
                          f"is_open_attr_val: {ws_is_definitely_open}, hasattr_open: {has_open_attr}, "
                          f"hasattr_closed: {has_closed_attr}, actual_closed_val: {actual_closed_val}.")
            else:
                print("self.ws was None during cleanup, no close attempt needed.")
            self.ws = None # Ensure self.ws is reset

            self.is_capturing = False # Ensure capturing state is reset
            self.root.after(0, lambda: self.btn_toggle.config(text="Start Capturing"))
            self.root.after(0, lambda: self.status_var.set("Status: Stopped"))


    async def send_openai_audio(self, ws):
        """Sends audio data to OpenAI Realtime API."""
        try:
            print(f"send_openai_audio task started with ws object: {type(ws)}, id: {id(ws)}")
            audio_chunks_sent = 0  # Counter for debugging
            while self.is_capturing:
                if not ws:
                    print("send_openai_audio: ws object is None, breaking loop.")
                    break

                is_open = getattr(ws, 'open', False)
                is_closed = getattr(ws, 'closed', True)

                if not is_open:
                    print(f"send_openai_audio: ws.open is not True (is_open: {is_open}, ws.closed: {is_closed}). "
                          f"ws type: {type(ws)}, hasattr 'open': {hasattr(ws, 'open')}, hasattr 'closed': {hasattr(ws, 'closed')}. Breaking loop.")
                    break

                if not self.audio_stream:
                    print("Audio stream is None in send_openai_audio, stopping.")
                    break
                try:
                    data = self.audio_stream.read(CHUNK, exception_on_overflow=False)
                    if data:
                        # Only show audio stats occasionally to avoid flooding
                        if audio_chunks_sent == 0 or audio_chunks_sent % 500 == 0:  # Much less frequent
                            import numpy as np
                            audio_array = np.frombuffer(data, dtype=np.int16)
                            if len(audio_array) > 0:
                                # Avoid NaN by checking for valid audio data
                                audio_squares = np.square(audio_array.astype(np.float64))
                                rms = np.sqrt(np.mean(audio_squares)) if not np.isnan(audio_squares).any() else 0
                            else:
                                rms = 0
                            print(f"Audio chunk {audio_chunks_sent}: RMS {rms:.1f}")
                        
                        encoded_data = base64.b64encode(data).decode('utf-8')
                        # Only send audio if session_id is available
                        if self.session_id:
                            payload = {
                                "type": "input_audio_buffer.append",
                                "audio": encoded_data
                            }
                            # Remove the frequent sending messages
                            await ws.send(json.dumps(payload))
                            audio_chunks_sent += 1
                        else:
                            if audio_chunks_sent == 0:  # Only log once
                                print("Waiting for session ID...")
                    else:
                        pass
                except pyaudio.PaError as e:
                    if e.args[0] == pyaudio.paInputOverflowed:
                        print("PyAudio Input Overflowed in send_openai_audio. Skipping a chunk.")
                        await asyncio.sleep(0.01)
                        continue
                    else:
                        print(f"PyAudio error in send_openai_audio: {e}")
                        break
                except Exception as e:
                    print(f"Error reading from audio stream or sending data in send_openai_audio: {e}")
                    break
                # Match the timing to the actual audio chunk duration
                # CHUNK frames at RATE Hz = CHUNK/RATE seconds
                chunk_duration = CHUNK / RATE  # 1024/16000 = 0.064 seconds
                await asyncio.sleep(chunk_duration)
            print(f"send_openai_audio task finished or WebSocket closed.")
        except websockets.exceptions.ConnectionClosed:
            print("send_openai_audio: WebSocket connection closed during send.")
        except asyncio.CancelledError:
            print("send_openai_audio task cancelled.")
        except Exception as e:
            print(f"Unexpected error in send_openai_audio: {e}")
        finally:
            print("send_openai_audio task finalizing.")


def main():
    # Check for API key before starting GUI
    if not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY not found in environment variables.")
        # Optionally, show a Tkinter error dialog here instead of just printing
        # For simplicity, we'll just print and exit if no key.
        root_check = tk.Tk()
        root_check.withdraw() # Hide the main window
        tk.messagebox.showerror("API Key Error", "OPENAI_API_KEY not found. Please set it in your .env file.")
        root_check.destroy()
        return

    root = tk.Tk()
    app = AudioTranslatorApp(root)
    root.mainloop()

if __name__ == "__main__":
    print("Starting OpenAI Realtime Japanese-to-English translator...")
    main()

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
RATE = 16000  

# Translation buffering for sentence completion
TRANSLATION_BUFFER_DURATION = 2.5  # Fallback delay if sentence detection fails
SENTENCE_END_PATTERNS = ['.', '。', '！', '!', '？', '?', 'です', 'ます', 'だ', 'よ', 'ね']  # Japanese sentence endings
SILENCE_THRESHOLD_FOR_COMPLETION = 1  # Seconds of silence to consider sentence complete (reduced from 1.5)

# New settings for more frequent processing
MAX_BUFFER_SEGMENTS = 1        # Process buffer when we have this many transcription segments
MAX_BUFFER_CHARACTERS = 20     # Process buffer when combined text exceeds this length (reduced from 25)
MAX_BUFFER_AGE_SECONDS = 0.3   # Process buffer if oldest segment is older than this (reduced from 0.5)
QUICK_PROCESS_DELAY = 0.6      # Shorter delay for quick processing of partial content (reduced from 1.0)

OPENAI_REALTIME_WS_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
# Chosen transcription model (can be gpt-4o-transcribe, gpt-4o-mini-transcribe, or whisper-1)
OPENAI_TRANSCRIPTION_MODEL = "gpt-4o-transcribe"
# Language for transcription: "en" for English, "ja" for Japanese, or None for auto-detect
TRANSCRIPTION_LANGUAGE = "ja"  # force Japanese transcription

# Correction Layer Toggle
USE_CORRECTION_LAYER = True  # Set to False to disable the AI correction step

# Translation (OpenAI) settings
import openai
from openai import OpenAI
# Ensure client for translation uses the same key, or a different one if needed
# This client is for ChatCompletions (translation), not for the STT WebSocket.
# For older openai library versions, we don't need to create a client instance
# client = OpenAI(api_key=OPENAI_API_KEY)  # Commented out to avoid proxy issues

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
        self.japanese_transcript_history = collections.deque(maxlen=7) 
        self.ws = None # WebSocket connection instance
        self.session_id = None  # Store session_id for OpenAI Realtime
        
        # Translation buffering for sentence completion
        self.translation_buffer = []  # Buffer transcription for translation
        self.last_transcription_time = None
        self.translation_timer = None
        self.last_speech_time = None  # Track when speech was last detected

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
        if self.translation_buffer:
            self.process_translation_buffer()

    def show_immediate_transcription(self, text, chunk_id):
        """Show transcription immediately without translation"""
        now = datetime.now().strftime('%H:%M:%S')
        self.txt_japanese.insert(tk.END, f"[{now}] {text}\n\n", chunk_id)
        self.txt_japanese.see(tk.END)
        
        # Add to translation buffer for later processing
        self.add_to_translation_buffer(text, chunk_id)

    def add_to_translation_buffer(self, text, chunk_id):
        self.translation_buffer.append((text, chunk_id, time.time()))
        self.last_transcription_time = time.time()
        self.last_speech_time = time.time()  # Update speech detection time
        self.cancel_translation_timer()

        # if we hit any immediate-send threshold, bypass the sentence check/timer
        if self.should_process_buffer_immediately():
            self.process_translation_buffer()
            return

        # otherwise, fall back to your sentence or timeout logic
        if self.is_sentence_complete(text):
            self.process_translation_buffer()
        else:
            self.schedule_translation_processing()

    def is_sentence_complete(self, text):
        """Check if text appears to be a complete sentence using multiple heuristics"""
        text = text.strip()
        if not text:
            return False
            
        # Ignore tiny one- or two-word fragments
        # If it ends with a sentence marker but is under 6 characters, don’t flush yet
        if len(text) < 6 and any(text.endswith(p) for p in SENTENCE_END_PATTERNS):
            return False

        # 1. Check for explicit sentence ending patterns
        for pattern in SENTENCE_END_PATTERNS:
            if text.endswith(pattern):
                return True
        
        # 2. Check for question patterns
        if any(q in text for q in ['か', 'ですか', 'でしょうか', 'でしょうか？']):
            return True
            
        # 3. Check for natural speech completion patterns
        completion_patterns = [
            'です', 'ます', 'だ', 'よ', 'ね', 'わ', 'さ', 'な',
            'でしょう', 'かもしれません', 'と思います', 'と言います'
        ]
        for pattern in completion_patterns:
            if text.endswith(pattern):
                return True
        
        # 4. Check for longer utterances (more likely to be complete)
        if len(text) > 60:  # Increased threshold
            return True
            
        # 5. Check for silence-based completion
        if self.last_speech_time and (time.time() - self.last_speech_time) > SILENCE_THRESHOLD_FOR_COMPLETION:
            return True
            
        # 6. Check for natural pause indicators
        pause_indicators = ['あの', 'えっと', 'まあ', 'なんか']
        if any(indicator in text for indicator in pause_indicators):
            # If we see pause indicators, it might be a complete thought
            if len(text) > 30:
                return True
            
        return False

    def schedule_translation_processing(self):
        """Schedule translation processing after delay"""
        if self.translation_timer:
            self.root.after_cancel(self.translation_timer)
        
        self.translation_timer = self.root.after(
            int(TRANSLATION_BUFFER_DURATION * 1000), 
            self.process_translation_buffer
        )

    def process_translation_buffer(self):
        """Process the translation buffer with full context, leaving the last fragment as tail if possible"""
        if not self.translation_buffer:
            return

        # If more than one segment, keep the last as tail
        to_send = self.translation_buffer[:-1] or self.translation_buffer
        tail = self.translation_buffer[-1:] if len(self.translation_buffer) > 1 else []

        combined_text = " ".join([text for text, _, _ in to_send]).strip()
        if not combined_text:
            self.translation_buffer.clear()
            self.cancel_translation_timer()
            return

        latest_chunk_id = to_send[-1][1]  # Use latest chunk ID

        if USE_CORRECTION_LAYER:
            history_context = list(self.japanese_transcript_history)
            threading.Thread(target=self.correct_transcription_with_gpt, args=(combined_text, latest_chunk_id, history_context)).start()
        else:
            print("--- Correction layer is OFF, translating raw text ---")
            threading.Thread(target=self.translate_with_context, args=(combined_text, latest_chunk_id)).start()

        # Leave the tail in the buffer
        self.translation_buffer = tail
        self.cancel_translation_timer()

    def translate_with_context(self, text, chunk_id):
        """Translate the provided text using OpenAI and considering recent history"""
        # Immediately exit if the text is empty or just whitespace
        if not text or text.isspace():
            print("--- Translation skipped for empty text ---")
            return
            
        def translate_and_queue_openai(text_to_translate, history_context, c_id):
            # Enhanced context with better translation instructions
            history_str = "\n".join([f"Previous Japanese: {h}" for h in history_context])
            prompt = f"""You are an expert Japanese-to-English translator specializing in technical and business contexts.

TRANSLATION GUIDELINES:
- Translate every word accurately while maintaining natural English flow
- Preserve technical terms, proper nouns, and English words exactly as they appear
- Maintain the appropriate level of politeness (formal/informal) in the translation
- Pay attention to context from previous translations to ensure consistency
- For ambiguous terms, choose the most contextually appropriate meaning
- Preserve the speaker's intent and tone
- Do not invent, guess, summarize, or add content not present in the original

Previous conversation context:
{history_str}

Current Japanese text to translate: {text_to_translate}

English Translation:"""

            try:
                client = OpenAI(api_key=OPENAI_API_KEY)
                response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": "You are an expert Japanese-to-English translator with deep understanding of Japanese grammar, culture, and business terminology. Provide accurate, natural translations that preserve the original meaning and tone."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=300,
                    temperature=0.2,
                )
                english_translation = response.choices[0].message.content.strip()
                
                print(f"--- Translation result: '{english_translation}' ---")
                self.translation_queue.put(('english', english_translation, c_id))

            except Exception as e_trans:
                print(f"Error during OpenAI translation: {e_trans}")
                self.translation_queue.put(('english', f"[Translation Error: {e_trans}]", c_id))

        current_history = list(self.japanese_transcript_history)
        self.japanese_transcript_history.append(text)
        self.pending_translations[chunk_id] = text
        
        # Start translation in a thread
        threading.Thread(target=translate_and_queue_openai, args=(text, current_history, chunk_id)).start()

    def correct_transcription_with_gpt(self, raw_text, chunk_id, history_context):
        """Proofread and correct raw transcription using GPT-4o, with conversation history."""
        # Immediately exit if the text is empty or just whitespace
        if not raw_text or raw_text.isspace():
            print("--- Correction layer skipped for empty text ---")
            return

        # Build the history string for the prompt
        history_str = "\n".join([f"Previous text: {h}" for h in history_context])

        # Enhanced prompt for better correction accuracy
        prompt = f"""You are an expert proofreader for Japanese transcription with deep knowledge of Japanese grammar, vocabulary, and context.\n\nINSTRUCTIONS:\n- Correct any obvious typos, misrecognized words, or grammatical errors using the conversation context.\n- Pay special attention to: 1) Particle usage (は、が、を、に、で、etc.), 2) Verb conjugations, 3) Honorific language (敬語), 4) Technical terms and proper nouns.\n- Never invent, guess, or add content that was not actually spoken.\n- If you are unsure about a word or phrase, leave it as-is (do not fill in gaps or paraphrase).\n- Use the conversation history to understand context and clarify ambiguous words, but do not add new information.\n- Preserve the original meaning and tone of the speaker.\n- If the input is ambiguous or incomplete, output it as-is.\n\nConversation history for context:\n{history_str}\n\nOnly output the corrected full text. If no correction is needed, just output the original text. Here is the text to correct: {raw_text}"""
        
        try:
            print(f"--- Sending to correction layer: '{raw_text}' ---")
            client = OpenAI(api_key=OPENAI_API_KEY)
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": prompt}],
                max_tokens=200,
                temperature=0.1, # Low temperature for factual correction
            )
            corrected_text = response.choices[0].message.content.strip()
            print(f"--- Corrected text: '{corrected_text}' ---")

            # Now, translate the *corrected* text
            self.translate_with_context(corrected_text, chunk_id)
            
        except Exception as e:
            print(f"Error during GPT-4o correction: {e}")
            # Fallback: translate the raw text if correction fails
            self.translate_with_context(raw_text, chunk_id)

    def cancel_translation_timer(self):
        """Cancel the translation timer when new speech is detected"""
        if self.translation_timer:
            self.root.after_cancel(self.translation_timer)
            self.translation_timer = None

    def check_speech_completion(self):
        """Check if speech has stopped and we should process translation"""
        if self.last_speech_time and (time.time() - self.last_speech_time) > SILENCE_THRESHOLD_FOR_COMPLETION:
            self.process_translation_buffer()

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
        # Clear the translation buffer
        self.translation_buffer = []
        self.last_transcription_time = None

    def show_japanese(self, japanese_text, chunk_id):
        now = datetime.now().strftime('%H:%M:%S')
        self.txt_japanese.insert(tk.END, f"[{now}] {japanese_text}\n\n", chunk_id)
        self.txt_japanese.see(tk.END)

    def show_english(self, english_text, chunk_id):
        now = datetime.now().strftime('%H:%M:%S')
        self.txt_english.insert(tk.END, f"[{now}] {english_text}\n\n", chunk_id)
        self.txt_english.see(tk.END)

    def consume_translations(self):
        while True: # Keep consumer running even if not capturing, to process residual items
            try:
                translation_data = self.translation_queue.get(timeout=1) # Timeout to allow thread to exit if app closes
                if translation_data is None: # Sentinel for stopping
                    break
                
                # Unpack the 3-element tuple: (type, text, id)
                msg_type, english_text, chunk_id = translation_data
                japanese_text = self.pending_translations.pop(chunk_id, "[Text not found]") # Use pop with a default
                
                # Ensure UI updates happen on the main thread
                self.root.after(0, self.show_english, english_text, chunk_id) 
                
                if japanese_text and english_text and "Translation Error" not in english_text:
                    post_to_slack(f"🗣 *Japanese:* {japanese_text}\n\n🇬🇧 *English:* {english_text}")
            except queue.Empty:
                if not self.is_capturing and self.translation_queue.empty(): # If not capturing and queue is empty, exit
                    break
                continue
            except Exception as e:
                print(f"Error consuming translation: {e}")
        print("Translation consumer thread finished.")

    def run_openai_ws_client(self):  # Renamed from run_ws_client
        # use a manager coroutine that restarts on close
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self.openai_stream_manager())
        finally:
            self.loop.close()
            print("OpenAI WS client event loop closed.")

    async def openai_stream_manager(self):
        """Keep the real-time stream alive by reconnecting on closure."""
        while self.is_capturing:
            try:
                print("Opening OpenAI stream…")
                await self.openai_realtime_streaming()
            except Exception as e:
                print(f"Stream ended with error: {e}")
            # if we’re still capturing, restart after a short pause
            if self.is_capturing:
                print("Reconnecting to OpenAI (hit time limit or disconnected)…")
                await asyncio.sleep(1)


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
                            "model": OPENAI_TRANSCRIPTION_MODEL,
                            "prompt": "以下の日本語の音声を正確に書き起こしてください。重要な指示：1) 音声が不明瞭な場合や聞き取れない場合は、推測せず、何も出力しないでください。2) 聞き取れた内容のみを正確に記述してください。3) 句読点（。、！？）を適切に使用してください。4) 敬語や丁寧語の違いを正確に聞き分けてください。5) 専門用語や固有名詞は正確に聞き取ってください。"
                        },
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.3,  # Balanced sensitivity - not too aggressive
                            "prefix_padding_ms": 250,  # Reduced padding
                            "silence_duration_ms": 500  # Wait shorter before considering speech complete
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
                                    # If there's no Japanese in it, treat as pure English
                                    if not re.search(r'[\u3040-\u30FF\u4E00-\u9FFF]', transcript_text):
                                        self.root.after(0, self.show_english, transcript_text, chunk_id)
                                        continue
                                    # Otherwise, it's Japanese: queue for translation
                                    self.root.after(0, self.show_immediate_transcription, transcript_text, chunk_id)
                            elif message_type == "input_audio_buffer.committed":
                                pass  # Don't need to log this
                            elif message_type == "input_audio_buffer.speech_started":
                                # Cancel any pending translation timer when speech starts
                                self.root.after(0, self.cancel_translation_timer)
                                print("Speech started - canceling translation timer")
                            elif message_type == "input_audio_buffer.speech_stopped":
                                # Speech stopped, check if we should process translation
                                print("Speech stopped - checking for sentence completion")
                                self.root.after(0, self.check_speech_completion)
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

            # DON'T reset is_capturing here - let the user control it via the button
            self.root.after(0, lambda: self.btn_toggle.config(text="Start Capturing"))
            self.root.after(0, lambda: self.status_var.set("Status: Reconnecting..."))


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

    def should_process_buffer_immediately(self):
        """Check if buffer should be processed immediately due to size/length constraints"""
        # Process if we have too many segments
        if len(self.translation_buffer) >= MAX_BUFFER_SEGMENTS:
            return True
        
        # Process if combined text is getting too long
        combined_text = " ".join([text for text, _, _ in self.translation_buffer])
        if len(combined_text) >= MAX_BUFFER_CHARACTERS:
            return True
        
        # Process if first item in buffer is getting old (more than MAX_BUFFER_AGE_SECONDS)
        if self.translation_buffer:
            oldest_timestamp = self.translation_buffer[0][2]
            if time.time() - oldest_timestamp > MAX_BUFFER_AGE_SECONDS:
                return True
        
        return False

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

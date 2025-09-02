import pyaudio
import openai
import io
import wave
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
import collections # Added for deque

# Load API key and Slack webhook URL from .env file
load_dotenv()
client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")

# Audio settings
CHUNK = 1024  # Increased from 512 for better audio quality
FORMAT = pyaudio.paInt16  # Whisper expects int16
CHANNELS = 1
RATE = 16000  # Whisper is trained on 16kHz
MIN_CHUNK_DURATION = 2.0  # Increased from 0.7 for better context
MAX_CHUNK_DURATION = 30.0  # Allow up to 30 seconds for long script
SILENCE_THRESHOLD = 20  # Lowered from 25 to be more sensitive to speech
SILENCE_DURATION = 0.8  # Increased from 0.4 for better sentence completion
PROCESS_INTERVAL = 8  # Reduced from 10 for more frequent processing

def post_to_slack(message):
    """Post a message to Slack using the webhook URL"""
    if not SLACK_WEBHOOK_URL:
        print("Warning: SLACK_WEBHOOK_URL not set")
        return
    try:
        response = requests.post(
            SLACK_WEBHOOK_URL,
            json={"text": message},
            timeout=5  # Add timeout to prevent hanging
        )
        if response.status_code != 200:
            print(f"Slack post failed with status code: {response.status_code}")
    except Exception as e:
        print(f"Error posting to Slack: {e}")

class AudioTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-time Japanese-to-English Translator")
        self.root.geometry("800x600")
        self.setup_ui()

        self.audio_buffer = []
        self.is_capturing = False
        self.capture_thread = None
        self.p = pyaudio.PyAudio()
        self.japanese_transcript_history = collections.deque(maxlen=3) # Context history for translation
        self.silence_frames_count = 0 # Renamed from silence_counter and will be used for CHUNK based silence counting
        self.last_process_time = time.time()
        self.last_chunk_end = 0  # Track the end of the last processed chunk
        self.translation_queue = queue.Queue()
        self.pending_translations = {}
        self.processing_lock = threading.Lock() # To prevent race conditions if process_audio_chunk is ever made non-thread-spawning
        self.get_audio_devices()

    def setup_ui(self):
        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=10, fill=tk.X)

        # Add instructions label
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

        # Add Japanese transcription area
        tk.Label(self.root, text="Japanese Transcription").pack(anchor=tk.W, padx=10, pady=(10, 0))
        self.txt_japanese = scrolledtext.ScrolledText(self.root, height=10, wrap=tk.WORD)
        self.txt_japanese.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # English translation area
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
        # Try to find and select BlackHole by default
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
            self.capture_thread = threading.Thread(target=self.capture_audio)
            self.capture_thread.daemon = True
            self.capture_thread.start()
            # Start the translation consumer thread
            self.translation_consumer_thread = threading.Thread(target=self.consume_translations)
            self.translation_consumer_thread.daemon = True
            self.translation_consumer_thread.start()

    def clear_output(self):
        self.txt_japanese.delete(1.0, tk.END)
        self.txt_english.delete(1.0, tk.END)

    def update_output(self, japanese_text="", english_text="", chunk_id=None):
        now = datetime.now().strftime('%H:%M:%S')
        if japanese_text:
            if chunk_id:
                self.txt_japanese.insert(tk.END, f"[{now}] {japanese_text}\n\n", chunk_id)
            else:
                self.txt_japanese.insert(tk.END, f"[{now}] {japanese_text}\n\n")
            self.txt_japanese.see(tk.END)
        if english_text:
            if chunk_id:
                self.txt_english.insert(tk.END, f"[{now}] {english_text}\n\n", chunk_id)
            else:
                self.txt_english.insert(tk.END, f"[{now}] {english_text}\n\n")
            self.txt_english.see(tk.END)
        if japanese_text and english_text:
            post_to_slack(f"🗣 *Japanese:* {japanese_text}\n\n🇬🇧 *English:* {english_text}")

    def show_japanese(self, japanese_text, chunk_id):
        now = datetime.now().strftime('%H:%M:%S')
        self.txt_japanese.insert(tk.END, f"[{now}] {japanese_text}\n\n", chunk_id)
        self.txt_japanese.see(tk.END)

    def show_english(self, english_text, chunk_id):
        now = datetime.now().strftime('%H:%M:%S')
        self.txt_english.insert(tk.END, f"[{now}] {english_text}\n\n", chunk_id)
        self.txt_english.see(tk.END)

    def consume_translations(self):
        while self.is_capturing:
            try:
                translation_data = self.translation_queue.get(timeout=0.5)
                if translation_data:
                    chunk_id, english_text = translation_data
                    japanese_text = self.pending_translations.get(chunk_id, "")
                    self.root.after(0, self.show_english, english_text, chunk_id)
                    if japanese_text and english_text:
                        post_to_slack(f"🗣 *Japanese:* {japanese_text}\n\n🇬🇧 *English:* {english_text}")
                    if chunk_id in self.pending_translations:
                        del self.pending_translations[chunk_id]
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error consuming translation: {e}")

    def process_audio_chunk(self, chunk_data):
        # This function is called in a new thread, so it's okay if it blocks.
        # However, ensure self.status_var updates are thread-safe via root.after
        
        # Removed self.processing flag logic as each call is in its own thread.
        # If we wanted to limit concurrent OpenAI calls, a Semaphore would be better.

        def handle_error(err): # This function is not used, consider removing or integrating
            self.root.after(0, lambda: self.status_var.set(f"Status: Error - {str(err)}"))
            print("Error:", err)
        try:
            # Check duration of actual data passed
            bytes_per_frame = CHANNELS * self.p.get_sample_size(FORMAT)
            num_frames = len(chunk_data) / bytes_per_frame
            actual_duration = num_frames / RATE
            
            if actual_duration < MIN_CHUNK_DURATION * 0.5: # Allow slightly less than min if forced by other logic
                # print(f"Chunk too short to process: {actual_duration:.2f}s")
                return

            self.root.after(0, lambda: self.status_var.set("Status: Processing..."))
            wav_io = io.BytesIO()
            with wave.open(wav_io, 'wb') as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(self.p.get_sample_size(FORMAT)) # Use get_sample_size
                wf.setframerate(RATE)
                wf.writeframes(chunk_data)
            wav_io.seek(0)
            
            # Define timestamp here, before it's used by debug code or whisper_file
            timestamp = int(time.time() * 1000)

            # Use a unique name for the file in the form data, incorporating the timestamp
            whisper_file = (f"chunk_{timestamp}.wav", wav_io, "audio/wav")

            transcription_prompt = "正確な日本語の音声を書き起こしてください。話し言葉の特徴（「あの」「えっと」などの間投詞、言い直し、不完全な文）も含めて、自然な日本語として書き起こしてください。明確に話されていない内容は追加したり推測したりしないでください。"
            transcription = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe", # Using user-specified model
                file=whisper_file,
                language="ja",
                prompt=transcription_prompt,
                response_format="text"  # Ensure we get clean text output
            )
            japanese_text = transcription.text.strip()
            chunk_id = str(uuid.uuid4())

            # More robust check to filter out the prompt
            # Check if the returned text is identical to the prompt, or if it substantially starts with the prompt
            # (e.g., if the API added some minor invisible characters at the end).
            # We use a significant leading part of the prompt for the startswith check.
            prompt_core_part = "正確な日本語の音声を書き起こしてください" 
            is_likely_prompt_output = (japanese_text == transcription_prompt or \
                                       japanese_text.startswith(prompt_core_part))

            # Check if the transcription is not just the prompt itself or empty/punctuation
            if japanese_text and not is_likely_prompt_output and japanese_text not in ["。", "、", " ", ""]:
                self.root.after(0, self.show_japanese, japanese_text, chunk_id)
                self.pending_translations[chunk_id] = japanese_text
                
                current_history = list(self.japanese_transcript_history)
                self.japanese_transcript_history.append(japanese_text)

                def translate_and_queue(text_to_translate, history_context):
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

                        gpt_translation = client.chat.completions.create(
                            model="gpt-4.1",
                            messages=prompt_messages,
                            temperature=0.0
                        )
                        english_text = gpt_translation.choices[0].message.content.strip()
                        if "未来のケンヤ" in text_to_translate: # Preserve existing specific override
                            english_text = "future Kenya"
                        self.translation_queue.put((chunk_id, english_text))
                    except Exception as e:
                        print(f"Translation error: {e}")
                
                threading.Thread(target=translate_and_queue, args=(japanese_text, current_history)).start()
            self.root.after(0, lambda: self.status_var.set("Status: Ready")) # Changed to Ready
        except Exception as exc:
            err_msg = str(exc)
            print(f"Error in process_audio_chunk: {err_msg}") # Print full error
            self.root.after(0, lambda: self.status_var.set(f"Status: Processing Error - Check Console"))

    def detect_silence(self, audio_data_chunk): # Takes a single chunk of data
        audio_array = np.frombuffer(audio_data_chunk, dtype=np.int16)
        # Prevent RuntimeWarning for mean of empty slice if audio_data_chunk is empty
        if audio_array.size == 0:
            # print("RMS: N/A (empty chunk)") # DEBUG
            return True # Treat empty chunk as silent
        rms = np.sqrt(np.mean(np.square(audio_array)))
        print(f"RMS: {rms:.2f}") # DEBUG RMS VALUE
        return rms < SILENCE_THRESHOLD

    def capture_audio(self):
        try:
            device_idx = int(self.device_var.get().split(':')[0])
            stream = self.p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                input_device_index=device_idx,
                frames_per_buffer=CHUNK
            )
            self.audio_buffer = []
            self.last_process_time = time.time()
            self.silence_frames_count = 0 # Reset silence counter
            
            frames_per_chunk = CHUNK
            # Target number of CHUNKS for SILENCE_DURATION
            target_silent_chunks = int((SILENCE_DURATION * RATE) / frames_per_chunk) 

            while self.is_capturing:
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    self.audio_buffer.append(data)
                    
                    if self.detect_silence(data):
                        self.silence_frames_count += 1
                    else:
                        self.silence_frames_count = 0 # Reset if not silent

                    current_time = time.time()
                    # Calculate current buffer duration in seconds
                    # Each element in audio_buffer is a chunk of 'CHUNK' frames.
                    # Sample width is 2 bytes for paInt16.
                    # Total bytes = len(self.audio_buffer) * CHUNK * CHANNELS * 2 (bytes/sample)
                    # This is complex. Simpler: buffer_duration_frames = len(self.audio_buffer) * CHUNK
                    buffer_duration_frames = sum(len(d) for d in self.audio_buffer) / (CHANNELS * self.p.get_sample_size(FORMAT))
                    buffer_duration = buffer_duration_frames / RATE

                    process_now = False
                    reason = ""

                    if buffer_duration >= MAX_CHUNK_DURATION:
                        process_now = True
                        reason = "Max duration reached"
                    elif buffer_duration >= MIN_CHUNK_DURATION:
                        if self.silence_frames_count >= target_silent_chunks:
                            process_now = True
                            reason = "Silence detected"
                        elif current_time - self.last_process_time >= PROCESS_INTERVAL:
                            process_now = True
                            reason = "Process interval reached"
                    
                    if process_now:
                        # print(f"Processing audio: {reason}, Buffer: {buffer_duration:.2f}s")
                        audio_to_process = b''.join(self.audio_buffer)
                        
                        if self.detect_silence(audio_to_process) and buffer_duration < (MAX_CHUNK_DURATION * 0.9):
                            # print(f"Skipping API call for effectively silent chunk of {buffer_duration:.2f}s ({reason})")
                            self.last_process_time = current_time 
                            self.audio_buffer = [] 
                            self.silence_frames_count = 0
                            continue 

                        threading.Thread(target=self.process_audio_chunk, args=(audio_to_process,)).start()
                        
                        self.last_process_time = current_time
                        # Re-introduce overlap: keep last 0.5s of audio if processing was forced by interval or max duration
                        # Only apply overlap if it wasn't a silence-triggered process, as silence implies a natural break.
                        if reason == "Max duration reached" or reason == "Process interval reached":
                            overlap_duration_seconds = 0.5  # Increased from 0.25 for better continuity
                            # Calculate how many bytes correspond to overlap_duration_seconds
                            bytes_per_sample = self.p.get_sample_size(FORMAT) * CHANNELS
                            samples_to_keep = int(overlap_duration_seconds * RATE)
                            bytes_to_keep = samples_to_keep * bytes_per_sample
                            
                            # Combine all data, then slice from the end
                            full_buffer_data = audio_to_process # This already has all current audio_buffer data
                            if len(full_buffer_data) > bytes_to_keep:
                                # Slice the raw bytes to keep the tail end
                                overlap_data_bytes = full_buffer_data[-bytes_to_keep:]
                                # Since audio_buffer stores chunks, we can't directly re-slice it into original CHUNK sizes easily.
                                # For simplicity, we'll just make the new buffer start with this overlap_data_bytes directly.
                                # This might mean the first element of audio_buffer is not a perfect CHUNK size, but subsequent appends will be.
                                self.audio_buffer = [overlap_data_bytes] 
                            else:
                                # If buffer is shorter than overlap, keep it all (effectively what audio_to_process was)
                                self.audio_buffer = [full_buffer_data] # or simply self.audio_buffer = list(self.audio_buffer) if no modification to audio_to_process
                        else:
                            # If processing was triggered by silence, clear buffer completely
                            self.audio_buffer = [] 

                        self.silence_frames_count = 0 

                except IOError as e:
                    if e.errno == pyaudio.paInputOverflowed:
                        print("Input overflowed. Consider increasing CHUNK size or reducing processing load.")
                        # Potentially clear buffer or handle overflow
                        self.audio_buffer = [] # Clear buffer on overflow to prevent stale data
                    else:
                        print(f"Stream read error: {e}")
                    continue # Continue capturing
                except Exception as e:
                    print(f"Error in capture loop: {e}")
                    time.sleep(0.01) # Avoid tight loop on continuous error
                    continue
            
            stream.stop_stream()
            stream.close()
            print("Audio capture stopped.")
        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"Status: Capture Error - {str(e)}"))
            print(f"Critical Capture Error: {e}")

def main():
    if not client.api_key:
        print("ERROR: OpenAI API key not found!")
        return
    root = tk.Tk()
    app = AudioTranslatorApp(root)
    root.mainloop()

if __name__ == "__main__":
    print("Starting improved Japanese-to-English real-time translator...")
    main() 
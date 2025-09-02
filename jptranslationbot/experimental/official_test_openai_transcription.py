import os
import json
import websocket # pip install websocket-client
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    print("Error: OPENAI_API_KEY not found. Please set it in your .env file.")
    exit()

url = "wss://api.openai.com/v1/realtime?intent=transcription"
# websocket-client expects headers as a list of tuples or a dictionary.
# The documentation example shows a list of strings, which is also accepted
# but can sometimes be ambiguous. A dictionary is often clearer.
headers = {
    "Authorization": "Bearer " + OPENAI_API_KEY,
    "OpenAI-Beta": "realtime=v1"
}
# Or, to strictly follow the doc's string list format if needed:
# headers = [
#     "Authorization: Bearer " + OPENAI_API_KEY,
#     "OpenAI-Beta: realtime=v1"
# ]


def on_open(ws_app): # ws_app is passed by WebSocketApp
    print("Connected to server.")
    # According to OpenAI docs, for transcription, we need to send session config.
    # Let's add it here as it's crucial for the transcription intent.
    # If this still fails, the issue might be the config content or server expecting audio first.
    session_config = {
        "type": "transcription_session.update",
        "input_audio_format": "pcm16",
        "input_audio_transcription": {
            "model": "gpt-4o-mini-transcribe",
            "language": "ja"
        },
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 300,
            "silence_duration_ms": 700
        }
    }
    print("Sending session configuration...")
    try:
        ws_app.send(json.dumps(session_config))
        print("Session configuration sent.")
    except Exception as e:
        print(f"Error sending session configuration: {e}")
        ws_app.close()


def on_message(ws_app, message): # ws_app is passed by WebSocketApp
    print("Received message (raw):", message)
    try:
        data = json.loads(message)
        print("Received event (JSON):", json.dumps(data, indent=2))
    except json.JSONDecodeError:
        print("Received non-JSON message.")

def on_error(ws_app, error): # ws_app is passed by WebSocketApp
    print(f"Error: {error}")

def on_close(ws_app, close_status_code, close_msg): # ws_app is passed by WebSocketApp
    print(f"Connection closed. Status: {close_status_code}, Message: {close_msg}")

# Enable detailed tracing for websocket-client
# websocket.enableTrace(True) # Uncomment for very verbose debugging output

ws_app = websocket.WebSocketApp(
    url,
    header=headers, # Pass as dict or list of strings
    on_open=on_open,
    on_message=on_message,
    on_error=on_error,
    on_close=on_close
)

print(f"Attempting to connect to {url} using official example structure...")
try:
    # run_forever() is blocking, so typically run in a thread if main program needs to do other things.
    # For this test, running directly is fine.
    ws_app.run_forever(ping_interval=20, ping_timeout=10) 
except KeyboardInterrupt:
    print("\nKeyboard interrupt received. Closing...")
except Exception as e:
    print(f"Exception in run_forever: {e}")
finally:
    if ws_app.sock and ws_app.sock.connected:
        ws_app.close()
    print("Exiting official test script.") 
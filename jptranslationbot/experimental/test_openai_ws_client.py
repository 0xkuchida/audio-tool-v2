# test_openai_ws_client.py
print("Test script starting...") # Added for immediate feedback
import os
import json
import websocket # pip install websocket-client
import threading
import time
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    print("Error: OPENAI_API_KEY not found in .env file")
    exit()

# For Transcription
url = "wss://api.openai.com/v1/realtime?intent=transcription"
headers = [
    "Authorization: Bearer " + OPENAI_API_KEY,
    "OpenAI-Beta: realtime=v1"
]

# Session configuration to send after opening
session_config = {
    "type": "transcription_session.update",
    "input_audio_format": "pcm16",
    "input_audio_transcription": {
        "model": "gpt-4o-mini-transcribe", # Or your preferred model
        "language": "ja"
    },
    "turn_detection": {
        "type": "server_vad",
        "threshold": 0.5,
        "prefix_padding_ms": 300,
        "silence_duration_ms": 700
    }
}

# Global flag to indicate if connection was successful for a short period
connection_stayed_open = False
connection_opened_event = threading.Event()

def on_open(ws_app):
    global connection_stayed_open
    print("Connection opened.")
    connection_opened_event.set() # Signal that on_open has been called
    print("Sending session configuration...")
    try:
        ws_app.send(json.dumps(session_config))
        print("Session configuration sent.")
        # Assume connection is good for a moment if config sends
        connection_stayed_open = True 
    except Exception as e:
        print(f"Error sending session configuration: {e}")
        connection_stayed_open = False
        ws_app.close() # Close if send fails

def on_message(ws_app, message):
    print(f"Received message: {message}")
    # Any message received also implies connection is good
    global connection_stayed_open
    connection_stayed_open = True 

def on_error(ws_app, error):
    global connection_stayed_open
    print(f"WebSocket Error: {error}")
    connection_stayed_open = False
    connection_opened_event.set() # Also signal if error occurs before/during open

def on_close(ws_app, close_status_code, close_msg):
    global connection_stayed_open
    print(f"Connection closed: Status {close_status_code} - Message: {close_msg}")
    # If it closes very fast after opening, it might not be stable
    # This flag will be checked after a short delay in the main thread

ws_app = websocket.WebSocketApp(
    url,
    header=headers,
    on_open=on_open,
    on_message=on_message,
    on_error=on_error,
    on_close=on_close
)

print(f"Attempting to connect to {url} using websocket-client...")
wst = threading.Thread(target=ws_app.run_forever, kwargs={'ping_interval': 20, 'ping_timeout': 10})
wst.daemon = True
wst.start()

# Wait a few seconds to see if the connection establishes and stays open
# Wait for on_open to be called or an error to occur
if connection_opened_event.wait(timeout=10): # Wait up to 10s for open/error
    if connection_stayed_open:
        print("Connection seems to have opened successfully initially.")
        print("Waiting a few more seconds to check stability...")
        time.sleep(5) # Keep it open for 5 more seconds
        if not ws_app.sock or not ws_app.sock.connected: # Check socket status
             print("Connection lost after initial success.")
             connection_stayed_open = False
        else:
             print("Connection appears stable with websocket-client.")
    else:
        print("Connection failed to open or failed immediately after opening.")
else:
    print("on_open was not called within the timeout period. Connection likely failed.")
    connection_stayed_open = False


print("\n--- Test Summary ---")
if connection_stayed_open and ws_app.sock and ws_app.sock.connected:
    print("RESULT: SUCCESS - websocket-client connected and stayed open.")
else:
    print("RESULT: FAILURE - websocket-client did not connect or stay open.")
print("--------------------")

print("Closing WebSocket...")
ws_app.close() # Ensure it's closed if not already
wst.join(timeout=2) # Wait for thread to finish
print("Exiting test script.") 
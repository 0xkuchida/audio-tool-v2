# Real-time Japanese-to-English Audio Translator

This application provides real-time transcription and translation from Japanese to English using OpenAI's Realtime API (gpt-4o-transcribe) and GPT models. It is designed for business meetings and technical discussions, with context-aware correction and Slack integration.

## Features

- **Real-time Audio Capture:** Captures audio from the selected input device (e.g., BlackHole for Zoom calls).
- **Japanese Transcription:** Uses OpenAI's Realtime API for fast, streaming transcription.
- **Correction Layer:** Optionally proofreads and corrects transcriptions using GPT-4o before translation.
- **Context-Aware English Translation:** Translates Japanese text to natural English, using recent context for accuracy.
- **Intelligent Sentence Detection:** Delays translation until a sentence is likely complete, using speech patterns and silence detection.
- **User-Friendly Interface:** Displays both Japanese and English text in a simple GUI.
- **Slack Integration:** Posts translations to a Slack channel for easy sharing.

## Setup

1. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```
2. **Create a `.env` file** in the project root with the following variables:
   ```env
   OPENAI_API_KEY=your_openai_api_key
   SLACK_WEBHOOK_URL=your_slack_webhook_url
   ```
3. **(Optional) Install BlackHole** for capturing Zoom or system audio on macOS. Set up a Multi-Output Device in Audio MIDI Setup and select BlackHole as the input device in the app.

## Usage

- Select your audio input device from the dropdown menu.
- Click **"Start Capturing"** to begin audio capture and translation.
- The application will display the Japanese transcription and English translation in real-time.
- Translations will also be posted to the specified Slack channel.

## Advanced

- The correction layer (proofreading with GPT-4o) can be toggled in the code with the `USE_CORRECTION_LAYER` flag.
- Custom vocabulary and context are included in prompts to improve recognition of technical terms and names.
- Sentence completion is detected using both punctuation and silence, for more natural translation flow.

---

For more details, see comments in `transcribe.py`.

from dotenv import load_dotenv
import os
import openai

# Load environment variables
load_dotenv()

# Get API key
api_key = os.environ.get("OPENAI_API_KEY")
print(f"API Key loaded: {api_key[:10]}...")

# Set API key
openai.api_key = api_key

try:
    # Make a simple API call
    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello"}]
    )
    print("API connection successful!")
except Exception as e:
    print(f"API Error: {e}") 
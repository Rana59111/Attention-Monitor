import os
from dotenv import load_dotenv
from google import genai

# 1. Load the key from .env
load_dotenv()
api_key = os.getenv("AIzaSyCTeZ9NG-Q9ZHYNe-_XZd5klTBpii4mZDM")

# 2. Use the NEW Client (2026 Standard)
client = genai.Client(api_key=api_key)

try:
    # We use 'gemini-2.0-flash' as it replaced 1.5 for new projects
    response = client.models.generate_content(
        model='gemini-2.0-flash', 
        contents="Say 'API Connection Successful with Gemini 2.0!'"
    )
    print(response.text)
except Exception as e:
    print(f"Error: {e}")
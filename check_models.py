import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

# Configure the API key from your .env file
genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))

print("Available Gemini models:")
try:
    for model in genai.list_models():
        # Only show models that can generate content (text)
        if 'generateContent' in model.supported_generation_methods:
            print(f"- {model.name}")
except Exception as e:
    print(f"Error listing models: {e}")
    print("Please check your GOOGLE_API_KEY and internet connection.")
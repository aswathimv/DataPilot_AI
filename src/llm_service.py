
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")


def get_gemini_client():

    if not API_KEY or API_KEY == "your_api_key_here":
        raise ValueError(
            "Gemini API key is missing. Check your .env file."
        )

    return genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            timeout=60000  # 60 seconds (milliseconds)
        )
    )


def generate_response(prompt):

    client = get_gemini_client()

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(
                    thinking_level="low"
                ),
                max_output_tokens=1500
            )
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text
    except Exception as e:
        raise RuntimeError(
            f"Gemini request failed: {type(e).__name__}: {e}"
        ) from e

    finally:
        client.close()

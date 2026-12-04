from src.llm_service import generate_response

try:
    response = generate_response(
        "What is the meaning of the name Krithika."
    )

    print("\n========== GEMINI RESPONSE ==========")
    print(response)

except Exception as e:
    print("Gemini connection failed:", e)
"""
PART 1 — Script 01: Basic Chat with a Local LLM
================================================
What you'll learn:
  - How to send a prompt to a locally-running Qwen model via Ollama
  - What the response object looks like
  - The basic request/response cycle

Prerequisites:
  1. Install Ollama: https://ollama.com
  2. Pull the model:  ollama pull qwen2.5:3b
  3. Install deps:    pip install -r requirements.txt
"""

import sys
import ollama

# --- CONFIGURATION ---
# This is the model name as it appears in Ollama.
# "qwen2.5:3b" means: Qwen 2.5 model, 3-billion parameter version.
# Smaller = faster, larger = smarter. 3b runs well on a laptop.
MODEL = "qwen2.5:3b"

SYSTEM_MESSAGE = "You are a concise, helpful assistant. Keep your answers brief and to the point."


def chat_stream(user_message: str) -> None:
    """
    Send a message to the model and print the response token-by-token as it streams in.

    ollama.chat() with stream=True returns a generator that yields chunks.
    Each chunk has a .message.content field with the next piece of text.
    """
    stream = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": user_message},
        ],
        stream=True,
    )

    for chunk in stream:
        print(chunk.message.content, end="", flush=True)
    print()  # newline after the stream ends


def main():
    print("=" * 50)
    print("Part 1 — Basic Chat with Qwen2.5:3b via Ollama")
    print("=" * 50)

    question = input("\nAsk a question: ").strip()
    if not question:
        print("No question provided. Exiting.")
        sys.exit(0)

    print("\nAnswer: ", end="", flush=True)
    chat_stream(question)


if __name__ == "__main__":
    main()

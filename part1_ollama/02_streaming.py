"""
PART 1 — Script 02: Blocking vs. Streaming
===========================================
What you'll learn:
  - How LLMs generate text token-by-token (not all at once)
  - The difference between blocking (wait for everything) and streaming (show as it arrives)
  - Why streaming matters for user experience in real apps

Key concept:
  LLMs don't "think" and then speak — they generate one token at a time.
  With blocking mode you wait until the full response is ready, then display it all at once.
  With streaming mode you display each token the moment it's generated.

  This script runs YOUR prompt both ways so you can feel the difference.

Prerequisites:
  Same as 01_basic_chat.py
"""

import sys
import time
import ollama

MODEL = "qwen2.5:3b"


def chat_blocking(user_message: str) -> str:
    """
    Send a message and wait for the COMPLETE response before returning.
    No output is shown until the model finishes generating.
    """
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": user_message}],
        # stream=False is the default — we're explicit here for clarity
        stream=False,
    )
    return response.message.content


def chat_streaming(user_message: str) -> None:
    """
    Send a message and print each token as it arrives.

    stream=True turns the response into a generator of chunks.
    Each chunk.message.content holds the next piece of text.
    This is exactly how ChatGPT shows text appearing word-by-word.
    """
    stream = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": user_message}],
        stream=True,  # <-- the only difference from blocking mode
    )

    for chunk in stream:
        # end="" prevents a newline after each token
        # flush=True forces immediate printing (bypasses output buffering)
        print(chunk.message.content, end="", flush=True)
    print()  # newline when done


def main():
    print("=" * 50)
    print("Part 1 — Blocking vs. Streaming")
    print("=" * 50)

    prompt = input("\nEnter a prompt (e.g. 'Explain recursion in 3 sentences'): ").strip()
    if not prompt:
        print("No prompt provided. Exiting.")
        sys.exit(0)

    # ── MODE 1: Blocking ───────────────────────────────────────
    print("\n" + "─" * 50)
    print("MODE 1 — Blocking (waiting for full response...)")
    print("─" * 50)

    start = time.time()
    result = chat_blocking(prompt)
    elapsed = time.time() - start

    print(result)
    print(f"\n  ↳ Response appeared after {elapsed:.1f}s")

    # ── MODE 2: Streaming ──────────────────────────────────────
    print("\n" + "─" * 50)
    print("MODE 2 — Streaming (tokens appear as they're generated)")
    print("─" * 50 + "\n")

    chat_streaming(prompt)

    print("\n  ↳ Notice how the text appeared gradually, not all at once.")
    print("  ↳ In a web app, you'd push these chunks via SSE or WebSockets.")


if __name__ == "__main__":
    main()

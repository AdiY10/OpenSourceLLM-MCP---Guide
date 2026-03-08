"""
PART 1 — Script 03: Function / Tool Calling
============================================
What you'll learn:
  - How to give the LLM access to Python functions ("tools")
  - How the LLM decides when to call a tool vs. answer from memory
  - What the tool-call flow looks like: prompt → tool call → result → final answer

Key concept — Tool Calling:
  You describe a function to the LLM (name, what it does, its parameters).
  When the LLM receives a user message, it decides:
    A) Answer directly from its own knowledge, OR
    B) Call one of the available tools to get information it needs

  The LLM doesn't execute the function itself — it just says "I want to call
  get_weather with city='Paris'". YOUR code actually runs the function, then
  sends the result back to the LLM so it can form the final answer.

  This is the foundation of how AI "agents" work.

Prerequisites:
  Same as 01_basic_chat.py
"""

import json
import ollama

MODEL = "qwen2.5:3b"


# ─────────────────────────────────────────────
# STEP 1: Define the actual Python functions
# ─────────────────────────────────────────────

def get_weather(city: str) -> str:
    """
    Returns fake weather data for a city.
    In a real app, this would call a weather API like OpenWeatherMap.
    """
    # Hardcoded fake data — good enough to demonstrate the concept
    fake_data = {
        "paris":  "Sunny, 22°C",
        "london": "Cloudy, 15°C",
        "tokyo":  "Rainy, 18°C",
    }
    result = fake_data.get(city.lower(), f"No weather data available for {city}")
    print(f"  [Tool executed] get_weather(city='{city}') → '{result}'")
    return result


def get_time(timezone: str) -> str:
    """
    Returns a fake current time for a timezone.
    In a real app, you'd use the `pytz` or `zoneinfo` library.
    """
    fake_times = {
        "utc":    "14:30 UTC",
        "est":    "09:30 EST",
        "paris":  "15:30 CET",
        "tokyo":  "23:30 JST",
    }
    result = fake_times.get(timezone.lower(), f"Unknown timezone: {timezone}")
    print(f"  [Tool executed] get_time(timezone='{timezone}') → '{result}'")
    return result


# ─────────────────────────────────────────────
# STEP 2: Describe the functions to the LLM
#
# This is the "tool schema" — a JSON description that tells the LLM:
#   - The tool's name (must match the actual function name)
#   - What it does (description — the LLM reads this to decide when to use it)
#   - What parameters it accepts (type, description, which are required)
# ─────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city, e.g. 'Paris'",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current time for a given timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "Timezone name, e.g. 'UTC', 'EST', 'Paris', 'Tokyo'",
                    }
                },
                "required": ["timezone"],
            },
        },
    },
]

# A lookup table so we can call the right Python function by name
AVAILABLE_FUNCTIONS = {
    "get_weather": get_weather,
    "get_time": get_time,
}


# ─────────────────────────────────────────────
# STEP 3: The tool-calling loop
# ─────────────────────────────────────────────

def chat_with_tools(user_message: str) -> str:
    """
    Full tool-calling conversation loop:
      1. Send user message + available tools to the LLM
      2. If the LLM wants to call a tool, execute it and send the result back
      3. The LLM uses the tool result to produce a final answer
    """
    print(f"\nUser: {user_message}")

    # Start the conversation. The LLM sees the user message AND the tool schemas.
    messages = [{"role": "user", "content": user_message}]

    # Keep looping until the LLM produces a final text response
    # (the loop handles cases where the LLM calls multiple tools in sequence)
    while True:
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            tools=TOOLS,  # <-- Pass the tool schemas here
        )

        assistant_message = response.message

        # Check if the LLM wants to call any tools
        if assistant_message.tool_calls:
            print(f"\n  [LLM decided to call {len(assistant_message.tool_calls)} tool(s)]")

            # Add the LLM's "I want to call these tools" message to the history
            messages.append({"role": "assistant", "content": assistant_message.content or "", "tool_calls": assistant_message.tool_calls})

            # Execute each tool the LLM requested
            for tool_call in assistant_message.tool_calls:
                function_name = tool_call.function.name
                function_args = tool_call.function.arguments  # dict of param name → value

                print(f"  [LLM requested] {function_name}({function_args})")

                # Look up the actual Python function and call it
                if function_name in AVAILABLE_FUNCTIONS:
                    result = AVAILABLE_FUNCTIONS[function_name](**function_args)
                else:
                    result = f"Error: unknown tool '{function_name}'"

                # Add the tool result to the conversation history.
                # The role "tool" tells the LLM "this is the result of a tool call".
                messages.append({
                    "role": "tool",
                    "content": str(result),
                })

            # Loop again — let the LLM produce its final answer now that
            # it has the tool results in the conversation history.

        else:
            # No tool calls — the LLM produced a final text answer
            final_answer = assistant_message.content
            print(f"\nAssistant: {final_answer}")
            return final_answer


def main():
    print("=" * 50)
    print("Part 1 — Function / Tool Calling with Qwen2.5:3b")
    print("=" * 50)

    # ── Built-in demos ────────────────────────────────────────
    print("\nRunning 3 built-in demos...\n")

    # Should trigger get_weather
    chat_with_tools("What's the weather like in Paris right now?")
    print()

    # Should trigger get_time
    chat_with_tools("What time is it in Tokyo?")
    print()

    # Should NOT trigger any tool (LLM answers from knowledge)
    chat_with_tools("What is the capital of Germany?")

    print("\n" + "─" * 50)
    print("Notice: demo 3 triggered no tool — the LLM answered")
    print("from its own knowledge. Tools are only called when")
    print("the LLM needs information it can't have on its own.")
    print("─" * 50)

    # ── Interactive loop ──────────────────────────────────────
    print("\nNow try it yourself. Type 'quit' to exit.")
    print("Hint: ask about weather in London, or time in EST.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        chat_with_tools(user_input)
        print()


if __name__ == "__main__":
    main()

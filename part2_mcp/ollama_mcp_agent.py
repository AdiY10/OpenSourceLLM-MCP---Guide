"""
PART 2 — Ollama + MCP Agent
=============================
What you'll learn:
  - How an MCP client connects to an MCP server
  - How to discover tools from an MCP server programmatically
  - How to bridge Ollama (the LLM) with MCP (the tool protocol)
  - The full loop: user → LLM → MCP tool call → LLM → user

How this script works, step by step:
  1. Start mcp_server.py as a child process (stdio transport)
  2. Connect to it using the MCP client SDK
  3. Ask the server: "what tools do you have?" → get back tool schemas
  4. Convert MCP tool schemas → Ollama tool format
  5. Enter a chat loop:
       a. User types a message
       b. We send it to Qwen (via Ollama), including the tool schemas
       c. If Qwen wants to call a tool, we call it via the MCP client
       d. We send the tool result back to Qwen
       e. Qwen produces a final answer

Prerequisites:
  Same as Part 1, plus the MCP server file: part2_mcp/mcp_server.py
  Make sure you run this from the project ROOT directory:
    python part2_mcp/ollama_mcp_agent.py
"""

import asyncio
import json
import sys
from pathlib import Path

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = "qwen2.5:3b"

# Path to the MCP server script.
# We use Path(__file__) to find it relative to this file's location,
# so the script works regardless of where you run it from.
SERVER_SCRIPT = Path(__file__).parent / "mcp_server.py"


# ─────────────────────────────────────────────
# STEP 1: Convert MCP tool schemas → Ollama format
#
# MCP and Ollama both use JSON schemas to describe tools,
# but the outer wrapper is slightly different.
#
# MCP tool object looks like:
#   Tool(name="add_note", description="...", inputSchema={...})
#
# Ollama expects:
#   {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
# ─────────────────────────────────────────────

def mcp_tools_to_ollama_format(mcp_tools) -> list[dict]:
    """Convert a list of MCP Tool objects to Ollama's tool schema format."""
    ollama_tools = []
    for tool in mcp_tools:
        ollama_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                # inputSchema is already a JSON schema dict — use it directly
                "parameters": tool.inputSchema,
            },
        })
    return ollama_tools


# ─────────────────────────────────────────────
# STEP 2: The main agent loop
# ─────────────────────────────────────────────

async def run_agent():
    """
    Connect to the MCP server and run an interactive chat loop.

    This function is async because the MCP client SDK is async.
    asyncio is Python's way of doing concurrent I/O without threads.
    """

    print("=" * 55)
    print("Part 2 — Ollama + MCP Agent")
    print("=" * 55)

    # ── Connect to the MCP server ──────────────────────────
    # StdioServerParameters tells the MCP client HOW to start the server:
    #   command: the executable to run ("python")
    #   args:    arguments passed to it (the server script path)
    server_params = StdioServerParameters(
        command=sys.executable,   # the current Python interpreter (same venv)
        args=[str(SERVER_SCRIPT)],
    )

    print(f"\nStarting MCP server: {SERVER_SCRIPT.name}")

    # stdio_client() starts the server process and gives us read/write streams.
    # ClientSession() wraps those streams with the MCP protocol.
    # The "async with" blocks ensure everything is cleaned up on exit.
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:

            # ── Initialize the MCP session ─────────────────
            # This performs the MCP handshake:
            #   Client → Server: "initialize" (I'm connecting, here's my version)
            #   Server → Client: "initialized" (OK, here's my capabilities)
            await session.initialize()
            print("MCP session initialized.")

            # ── Discover available tools ───────────────────
            # Ask the server: "what tools do you have?"
            # Returns a ListToolsResult with a .tools list of Tool objects.
            tools_result = await session.list_tools()
            mcp_tools = tools_result.tools

            print(f"\nDiscovered {len(mcp_tools)} tools from MCP server:")
            for tool in mcp_tools:
                # Show only the first line of the description (the rest is LLM guidance)
                first_line = tool.description.strip().splitlines()[0]
                print(f"  - {tool.name}: {first_line}")

            # Convert to Ollama's expected format
            ollama_tools = mcp_tools_to_ollama_format(mcp_tools)

            # ── Chat loop ──────────────────────────────────
            print("\n" + "─" * 55)
            print("Chat started! Type 'quit' to exit.")
            print("Try: 'add a note: buy milk'")
            print("Try: 'list my notes'")
            print("Try: 'what is 25 * 4?'")
            print("─" * 55 + "\n")

            # conversation_history keeps all messages so the LLM has context
            conversation_history: list[dict] = []

            while True:
                # Get input from the user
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

                # Add user message to history
                conversation_history.append({
                    "role": "user",
                    "content": user_input,
                })

                # ── LLM + MCP tool calling loop ───────────
                # We loop because the LLM might call multiple tools in sequence
                while True:
                    # Send the full conversation + tools to Qwen
                    response = ollama.chat(
                        model=MODEL,
                        messages=conversation_history,
                        tools=ollama_tools,
                    )

                    assistant_msg = response.message

                    if assistant_msg.tool_calls:
                        # ── LLM wants to call tool(s) ──────
                        print(f"\n  [Qwen is calling {len(assistant_msg.tool_calls)} tool(s)]")

                        # Record LLM's tool-call request in history
                        conversation_history.append({
                            "role": "assistant",
                            "content": assistant_msg.content or "",
                            "tool_calls": assistant_msg.tool_calls,
                        })

                        # Execute each requested tool via MCP
                        for tool_call in assistant_msg.tool_calls:
                            tool_name = tool_call.function.name
                            tool_args = tool_call.function.arguments  # dict

                            print(f"  [Calling MCP tool] {tool_name}({json.dumps(tool_args)})")

                            # session.call_tool() sends a JSON-RPC "tools/call"
                            # message to the MCP server and waits for the result.
                            result = await session.call_tool(tool_name, tool_args)

                            # result.content is a list of content blocks.
                            # For simple text tools, it's one TextContent block.
                            tool_output = result.content[0].text if result.content else ""

                            print(f"  [MCP result] {tool_output}")

                            # Add the tool result to history so the LLM sees it
                            conversation_history.append({
                                "role": "tool",
                                "content": tool_output,
                            })

                        # Loop again — let LLM produce its final answer

                    else:
                        # ── LLM produced a final text answer ──
                        final_answer = assistant_msg.content
                        conversation_history.append({
                            "role": "assistant",
                            "content": final_answer,
                        })
                        print(f"\nAssistant: {final_answer}\n")
                        break  # Exit the inner while loop, wait for next user input


# ─────────────────────────────────────────────
# Entry point
#
# asyncio.run() is the standard way to run an async function
# from regular (synchronous) Python code.
# ─────────────────────────────────────────────
if __name__ == "__main__":
    asyncio.run(run_agent())

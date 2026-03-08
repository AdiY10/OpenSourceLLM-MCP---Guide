"""
PART 2 — MCP Server
====================
What you'll learn:
  - What an MCP server is and how to build one
  - How to define "tools" that an LLM can call via MCP
  - How the server exposes tools over the stdio transport

What is MCP?
  MCP (Model Context Protocol) is an open standard created by Anthropic.
  It defines a standard way for LLMs to interact with external tools and data.

  Think of it like USB — USB standardized how devices connect to computers.
  MCP standardizes how LLMs connect to tools (databases, APIs, file systems, etc.)

  Without MCP: every LLM integration is custom-built (lots of repeated work).
  With MCP:    any MCP-compatible LLM can use any MCP server automatically.

MCP Architecture:
  ┌──────────────┐       MCP Protocol        ┌──────────────┐
  │  MCP Client  │ ◄────────────────────────► │  MCP Server  │
  │  (your LLM   │    (JSON-RPC over stdio)   │  (this file) │
  │   agent)     │                            │              │
  └──────────────┘                            └──────────────┘

  - The SERVER (this file) exposes tools.
  - The CLIENT (ollama_mcp_agent.py) discovers and calls those tools.
  - They communicate via JSON-RPC 2.0 messages.

Transport types:
  - stdio:  Client runs the server as a subprocess, communicates via stdin/stdout.
            Simplest — great for learning and local development.
  - SSE:    Server-Sent Events over HTTP — for remote servers.
  - HTTP:   Streamable HTTP — the newest transport.

  We use stdio here because it requires zero network setup.

How to run this server:
  You don't run this file directly for Part 2.
  ollama_mcp_agent.py will start it automatically as a subprocess.

  But you CAN test it with the MCP Inspector:
    npx @modelcontextprotocol/inspector python part2_mcp/mcp_server.py
"""

from fastmcp import FastMCP

# ─────────────────────────────────────────────
# Create the MCP server instance
#
# FastMCP is a high-level wrapper around the official `mcp` SDK.
# It uses Python type hints and docstrings to automatically generate
# the tool schemas that clients need — no manual JSON schema writing.
#
# The string "NotepadServer" is the server's name (shown to clients).
# ─────────────────────────────────────────────
mcp = FastMCP("NotepadServer")

# In-memory storage for notes.
# In a real app, this would be a database or file system.
# Because it's just a list in memory, notes are lost when the server stops.
_notes: list[str] = []


# ─────────────────────────────────────────────
# TOOL 1: add_note
#
# The @mcp.tool() decorator registers this function as an MCP tool.
# FastMCP reads:
#   - The function name        → tool name ("add_note")
#   - The docstring            → tool description (shown to the LLM)
#   - The type hints           → parameter types in the JSON schema
#   - The parameter names      → parameter names in the JSON schema
#
# This is all the LLM sees about this tool — so write good docstrings!
# ─────────────────────────────────────────────
@mcp.tool()
def add_note(text: str) -> str:
    """
    Save a new note to the notepad.
    Use this when the user wants to remember something or add a note.
    Returns a confirmation message.
    """
    _notes.append(text)
    # Return a human-readable confirmation that the LLM will relay to the user
    return f"Note saved: '{text}'"


# ─────────────────────────────────────────────
# TOOL 2: list_notes
# ─────────────────────────────────────────────
@mcp.tool()
def list_notes() -> str:
    """
    Return all saved notes from the notepad.
    Use this when the user wants to see their notes or asks what they've saved.
    Returns a formatted list of notes, or a message if there are none.
    """
    if not _notes:
        return "No notes saved yet."

    # Format the notes as a numbered list
    formatted = "\n".join(f"{i+1}. {note}" for i, note in enumerate(_notes))
    return f"Your notes:\n{formatted}"


# ─────────────────────────────────────────────
# TOOL 3: calculate
# ─────────────────────────────────────────────
@mcp.tool()
def calculate(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    Use this for arithmetic calculations.
    Examples: '2 + 2', '10 * 5', '100 / 4', '2 ** 10'
    Returns the numeric result, or an error message if the expression is invalid.
    """
    try:
        # SECURITY NOTE: eval() is dangerous with untrusted input in production.
        # Here we restrict it to only math operations using a safe subset.
        # We pass empty __builtins__ to prevent access to Python built-ins.
        allowed_names = {"__builtins__": {}}
        result = eval(expression, allowed_names)  # noqa: S307
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


# ─────────────────────────────────────────────
# Start the server
#
# mcp.run() starts the server and listens for MCP messages.
# transport="stdio" means: read from stdin, write to stdout.
#
# When ollama_mcp_agent.py starts this file as a subprocess,
# it will communicate with it via its stdin/stdout pipes.
# ─────────────────────────────────────────────
if __name__ == "__main__":
    mcp.run(transport="stdio")

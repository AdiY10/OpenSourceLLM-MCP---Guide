# Local LLMs + MCP — A Hands-On Guide

> Run open-source LLMs entirely on your machine, then connect them to real tools using the Model Context Protocol (MCP).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-black?logo=ollama)
![License](https://img.shields.io/badge/License-MIT-green)

---

## What You'll Build

**Part 1** — Learn to run a local LLM (Qwen2.5 via Ollama): send prompts, stream tokens in real time, and give the model access to Python functions it can call on its own.

**Part 2** — Build an MCP server that exposes tools (notes, calculator) and connect it to the LLM. The model discovers the tools at runtime and decides when to use them — no hardcoding required.

Everything runs **100% locally**. No API keys, no cloud, no cost.

---

## How It All Fits Together

```
┌─────────────────────────────────────────────────────────┐
│                        Part 2                           │
│                                                         │
│   You                                                   │
│    │                                                    │
│    ▼                                                    │
│  Ollama LLM (Qwen2.5:3b)                               │
│    │  decides to call a tool                            │
│    ▼                                                    │
│  MCP Client  ──── JSON-RPC over stdio ────  MCP Server  │
│                                               │         │
│                                        ┌──────┴──────┐  │
│                                        │  add_note   │  │
│                                        │  list_notes │  │
│                                        │  calculate  │  │
│                                        └─────────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com)** installed and running

```bash
# Pull the model (one-time, ~2 GB)
ollama pull qwen2.5:3b
```

---

## Setup

```bash
# Clone the repo
git clone <your-repo-url>
cd OpensourceLLM_MCP

# Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Part 1 — Local LLMs with Ollama

Three progressive scripts, each teaching one concept:

| Script | Concept | Run |
|--------|---------|-----|
| `01_basic_chat.py` | Send a prompt, get a response | `python part1_ollama/01_basic_chat.py` |
| `02_streaming.py` | Blocking vs. streaming side-by-side | `python part1_ollama/02_streaming.py` |
| `03_function_calling.py` | LLM decides when to call Python functions | `python part1_ollama/03_function_calling.py` |

### Script 01 — Basic Chat
Interactive prompt → streamed response. The simplest possible LLM interaction.

```
Ask a question: What is a transformer model?

Answer: A transformer model is a neural network architecture...
```

### Script 02 — Blocking vs. Streaming
Same prompt, run twice. First it waits silently for the full response, then it streams tokens live — so you can feel the difference.

```
Enter a prompt: Explain recursion in 3 sentences

── MODE 1 — Blocking (waiting for full response...) ──
Recursion is a programming technique where a function calls itself...
  ↳ Response appeared after 4.2s

── MODE 2 — Streaming (tokens appear as they're generated) ──
Recursion is a programming technique where a function calls itself...
  ↳ Notice how the text appeared gradually, not all at once.
```

### Script 03 — Function Calling
The model decides on its own when to call a tool and when to answer from memory. Runs 3 built-in demos, then lets you try your own questions.

```
User: What's the weather like in Paris right now?
  [LLM is calling 1 tool(s)]
  [Tool executed] get_weather(city='Paris') → 'Sunny, 22°C'
Assistant: The weather in Paris is sunny with a temperature of 22°C.

User: What is the capital of Germany?
Assistant: The capital of Germany is Berlin.
  # ↑ No tool call — answered from training knowledge
```

---

## Part 2 — MCP (Model Context Protocol)

**MCP is an open standard** (created by Anthropic) that defines how LLMs talk to external tools. Think of it like USB — USB standardized how devices connect to computers; MCP standardizes how LLMs connect to tools, databases, and APIs.

Without MCP, every integration is custom-built from scratch. With MCP, any compatible LLM can use any MCP server automatically.

```bash
# Run from the project root
python part2_mcp/ollama_mcp_agent.py
```

The agent starts the MCP server automatically, discovers its tools, then enters a chat loop:

```
Starting MCP server: mcp_server.py
MCP session initialized.

Discovered 3 tools from MCP server:
  - add_note: Save a new note to the notepad.
  - list_notes: Return all saved notes from the notepad.
  - calculate: Evaluate a mathematical expression and return the result.

──────────────────────────────────────────────────
Chat started! Type 'quit' to exit.

You: add a note: call dentist on Monday
  [Qwen is calling 1 tool(s)]
  [Calling MCP tool] add_note({"text": "call dentist on Monday"})
  [MCP result] Note saved: 'call dentist on Monday'
Assistant: Done! I've saved the note: "call dentist on Monday".

You: what is 2 to the power of 10?
  [Qwen is calling 1 tool(s)]
  [Calling MCP tool] calculate({"expression": "2 ** 10"})
  [MCP result] 2 ** 10 = 1024
Assistant: 2 to the power of 10 is 1024.
```

---

## Project Structure

```
OpensourceLLM_MCP/
├── requirements.txt
├── part1_ollama/
│   ├── 01_basic_chat.py        # Prompt → streamed response
│   ├── 02_streaming.py         # Blocking vs. streaming comparison
│   └── 03_function_calling.py  # LLM-driven tool calling
└── part2_mcp/
    ├── mcp_server.py           # MCP server: add_note, list_notes, calculate
    └── ollama_mcp_agent.py     # MCP client + Ollama integration
```

---

## Key Concepts

| Concept | Where to see it |
|---------|-----------------|
| Local LLM inference | `part1_ollama/01_basic_chat.py` |
| Token streaming | `part1_ollama/02_streaming.py` |
| Tool / function calling | `part1_ollama/03_function_calling.py` |
| Building an MCP server | `part2_mcp/mcp_server.py` |
| MCP client + tool discovery | `part2_mcp/ollama_mcp_agent.py` |
| Full LLM ↔ MCP agent loop | `part2_mcp/ollama_mcp_agent.py` |

---

## License

MIT — see [LICENSE](LICENSE).

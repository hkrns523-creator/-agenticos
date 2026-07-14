"""
Central configuration for AgenticOS.

Reads settings from environment variables (optionally loaded from a local
.env file via python-dotenv) so the model backend can be swapped without
touching application code.
"""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # python-dotenv is optional; if it's not installed, we just rely on
    # whatever environment variables are already set.
    pass

# The local Ollama model used by the planner and all specialist agents.
# Override by setting OLLAMA_MODEL in your environment or .env file.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")

# Base URL for the Ollama server. Only needed if Ollama isn't running on
# its default local port.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

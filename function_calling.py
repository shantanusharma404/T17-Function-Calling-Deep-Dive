"""
function_calling.py

Core agent logic for the AI Function Calling Assistant.

This module wires together the Google Gemini API with three local tools
(calculator, search, database_query) using Gemini's automatic function
calling feature: Python functions are passed directly as `tools`, and the
SDK takes care of generating the schema, calling the function when the
model requests it, and sending the result back to the model.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import calculator, search, database_query

# Load GEMINI_API_KEY from .env
load_dotenv()

MODEL_NAME = "gemini-2.5-flash"

# Resolve the system prompt relative to this file so the app works
# no matter what directory it is launched from.
_PROMPT_PATH = Path(__file__).parent / "prompts" / "system_prompt.txt"


def _load_system_prompt() -> str:
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return (
            "You are a helpful assistant with access to a calculator, "
            "a document search tool, and an employee database tool. "
            "Use them whenever they are relevant to the user's request."
        )


class FunctionCaller:
    """
    Wraps a Gemini chat session configured with the calculator, search,
    and database tools, so the caller can just do:

        agent = FunctionCaller()
        agent.chat("What's 25 * (10 + 5)?")
    """

    def __init__(self, model: str = MODEL_NAME):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Create a .env file with:\n"
                "GEMINI_API_KEY=YOUR_API_KEY"
            )

        self.client = genai.Client(api_key=api_key)

        self.tools = [calculator, search, database_query]

        self.config = types.GenerateContentConfig(
            system_instruction=_load_system_prompt(),
            tools=self.tools,
            # Let the SDK automatically execute the Python tool functions
            # and feed the results back to the model.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=5
            ),
        )

        # A chat session keeps conversation history across turns, and is
        # what makes automatic function calling work seamlessly.
        self.chat_session = self.client.chats.create(
            model=model,
            config=self.config,
        )

    def chat(self, user_message: str) -> str:
        """
        Sends a message to Gemini. If the model decides a tool is needed,
        the SDK calls the matching Python function automatically and the
        final, tool-informed response text is returned.
        """

        response = self.chat_session.send_message(user_message)

        return response.text

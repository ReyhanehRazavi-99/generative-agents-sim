# pip install openai>=1.30.0
import os
from openai import OpenAI

def _get_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        # Fall back to a dummy client if not set
        return None
    return OpenAI(api_key=api_key)

_CLIENT = _get_client()

DUMMY_REPLY = (
    "Okay—sounds good. I’ll keep it brief and focused on what we need next."
)






# sim/convo/llm.py
from openai import OpenAI
import os

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY is not set in this shell/process.")

_client = OpenAI(api_key=api_key)

def llm_reply_openai(
    messages,
    model: str = "gpt-4o-mini",
    temperature: float = 2,
    top_p: float = 0.95,
    presence_penalty: float = 0.7,
    frequency_penalty: float = 0.4,
    max_tokens: int = 80,
):
    """
    Single helper for all LLM calls from the sim.

    - temperature: higher = more creative / random
    - top_p: nucleus sampling
    - presence_penalty: encourages introducing new topics
    - frequency_penalty: discourages repeating the same phrases
    """
    resp = _client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
    )
    return resp.choices[0].message.content.strip()

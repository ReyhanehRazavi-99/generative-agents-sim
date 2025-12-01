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
import os
from openai import OpenAI

_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def llm_reply_openai(messages_or_system, user_prompt=None, model="gpt-4o-mini"):
    """
    Flexible wrapper that supports two call styles:

    1) Single-arg (messages list):
       llm_reply_openai(messages=[{"role":"system","content":"..."}, {"role":"user","content":"..."}])

    2) Two-arg (system/history + user prompt):
       llm_reply_openai(system_or_history, user_prompt)
       - system_or_history can be:
         * str  -> treated as a single system prompt
         * list -> list of prior messages (system and/or history)
    """
    # Build messages based on how we're called
    if user_prompt is None:
        # messages_or_system should already be a full messages list
        if not isinstance(messages_or_system, list):
            raise TypeError("Single-argument form expects a list of messages.")
        messages = messages_or_system
    else:
        # Two-argument form: append the user prompt
        if isinstance(messages_or_system, str):
            messages = [
                {"role": "system", "content": messages_or_system},
                {"role": "user", "content": user_prompt},
            ]
        elif isinstance(messages_or_system, list):
            messages = messages_or_system + [{"role": "user", "content": user_prompt}]
        else:
            raise TypeError("First argument must be str or list when using two-argument form.")

    resp = _client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=120,
        temperature=0.7,
    )
    return resp.choices[0].message.content.strip()


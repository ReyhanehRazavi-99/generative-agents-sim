# sim/reflection.py
from sim.convo.llm import llm_reply_openai

def reflect_on_memories(agent_name: str, memories: list[str]) -> str:
    """
    Generates a reflection summary from important events.
    """
    if not memories:
        return ""

    prompt = [
        {"role": "system", "content": f"You are {agent_name}, reflecting on your recent experiences."},
        {"role": "user", "content": (
            "Summarize the following memories into a high-level personal insight.\n"
            "Memories:\n" + "\n".join(f"- {m}" for m in memories)
        )}
    ]

    summary = llm_reply_openai(prompt)
    return summary

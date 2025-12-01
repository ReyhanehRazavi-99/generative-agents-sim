from dataclasses import dataclass
from typing import List
from .memory import Memory

PERSONA_SYSTEM_TEMPLATE = """You are {name}, the {role}.
Traits: {traits}
Goals for this 7-minute family video call:
- {goals}

Rules:
- Speak ONLY as yourself (no prefixes like “Mom:” or “Dad:”).
- Reply with ONE short, natural sentence.
- Keep conversation practical, supportive, and specific to morning plans.
- Do not summarize, end the call, or judge others.
"""

USER_PROMPT_TEMPLATE = """Conversation so far (most recent last):
{transcript}

Your turn. Reply with ONE short sentence as {name} only:
"""

@dataclass
class Persona:
    name: str
    role: str
    traits: str
    goals: List[str]

    def build_system_prompt(self) -> str:
        return PERSONA_SYSTEM_TEMPLATE.format(
            name=self.name,
            role=self.role,
            traits=self.traits,
            goals="\n- ".join(self.goals)
        )

class Agent:
    def __init__(self, persona: Persona):
        self.persona = persona
        self.memory = Memory(persona.name)

    def see(self, line: str):
        self.memory.observe(line)

    def plan_reply(self, transcript_lines: List[str]) -> dict:
        """
        Returns {"speaker": name, "text": message} for this agent.
        """
        from .convo.llm import llm_reply_openai

        system_prompt = self.persona.build_system_prompt()

        # Build transcript block without speaker colons; keep them readable.
        transcript = ""
        for ln in transcript_lines[-12:]:
            transcript += f"- {ln}\n"

        user_prompt = USER_PROMPT_TEMPLATE.format(
            transcript=transcript.strip(),
            name=self.persona.name
        )

        text = llm_reply_openai(system_prompt, user_prompt)
        text = text.replace("\n", " ").strip()
        return {"speaker": self.persona.name, "text": text}

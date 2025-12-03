# sim/server.py

import os
import json
import time
import random
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from dateutil import parser as dtparse
import yaml

from sim.convo.llm import llm_reply_openai
from sim.convo.prompts import SYSTEM_TEMPLATE
from sim.memory import MemoryStore
from sim.reflection import reflect_on_memories


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def system_for(agent: dict) -> str:
    """
    Build system prompt for one agent.
    """
    return SYSTEM_TEMPLATE.format(
        name=agent["name"],
        role=agent["role"],
        traits=agent["traits"],
        bio=agent.get("bio", ""),
    )


def render_context_for_speaker(
    speaker: str,
    recent_history: list[str],
    memory_context: list[str]
) -> str:
    """
    Build contextual prompt including:
    - last transcript lines
    - retrieved memories
    """
    transcript = "\n".join(recent_history)
    mem_text = "\n".join(f"* {m}" for m in memory_context)

    return (
        "Family conversation.\n"
        "Recent transcript (latest lines last):\n"
        f"{transcript}\n\n"
        "Relevant past memories:\n"
        f"{mem_text}\n\n"
        f"Continue as {speaker}. Keep it to 1–2 sentences. "
        "Avoid meta-talk. Stay natural, emotional, concrete, in-scene."
    )


def choose_next_speaker(
    names: List[str],
    history_lines: List[str],
    last_speaker: Optional[str]
) -> str:
    """
    Soft probabilistic next-speaker choice.
    """
    weights = {n: 1.0 for n in names}

    # Downweight whoever just spoke
    if last_speaker in weights:
        weights[last_speaker] *= 0.35

    # Look at last line to infer targets
    tail = history_lines[-1].lower() if history_lines else ""
    for n in names:
        if n.lower() in tail:
            weights[n] *= 1.8

    # Questions encourage someone else responding
    if "?" in tail:
        for n in names:
            if n != last_speaker:
                weights[n] *= 1.3

    # Normalize & sample
    items = list(weights.items())
    total = sum(w for _, w in items)
    probs = [w / total for _, w in items]

    return random.choices([k for k, _ in items], probs, k=1)[0]


# ---------------------------------------------------------
# Main Simulation
# ---------------------------------------------------------

def run_sim(config_path: str = "config/agents.yml") -> str:

    # ------------------------
    # Load config
    # ------------------------
    cfg = _load_config(config_path)

    agents_cfg = cfg["agents"]
    names = [a["name"] for a in agents_cfg]

    sim_cfg = cfg["simulation"]
    start_dt = dtparse.parse(sim_cfg["start_datetime"])
    step_seconds = int(sim_cfg["step_seconds"])
    duration_seconds = int(sim_cfg["duration_seconds"])
    out_dir = sim_cfg["out_dir"]

    seed_speaker = sim_cfg.get("seed_speaker", names[0])
    kickoff = sim_cfg.get(
        "kickoff",
        "Let's talk openly about how we each feel about household chores and fairness."
    )

    _ensure_dir(out_dir)
    out_file = os.path.join(out_dir, f"family_call_{int(time.time())}.jsonl")

    # ------------------------
    # Initialize memory stores
    # ------------------------
    memory_stores = {a["name"]: MemoryStore(a["name"]) for a in agents_cfg}

    # ------------------------
    # Per-agent system prompts
    # ------------------------
    systems = {
        a["name"]: [{"role": "system", "content": system_for(a)}]
        for a in agents_cfg
    }

    # ------------------------
    # Transcript
    # ------------------------
    transcript_lines: list[str] = []

    # ------------------------
    # Simulation clock
    # ------------------------
    sim_time = start_dt
    sim_end = start_dt + timedelta(seconds=duration_seconds)

    # ------------------------
    # Kickoff first line
    # ------------------------
    first_messages = systems[seed_speaker] + [
        {"role": "user", "content": kickoff}
    ]
    first_text = llm_reply_openai(first_messages)
    first_line = f"{seed_speaker}: {first_text}"
    transcript_lines.append(first_line)

    # Store first memory
    memory_stores[seed_speaker].add_memory(first_text, importance=0.8)

    # Log
    with open(out_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "t": _utc_now_iso(),
            "sim_time": sim_time.isoformat(timespec="seconds"),
            "speaker": seed_speaker,
            "text": first_text,
        }, ensure_ascii=False) + "\n")

    last_speaker = seed_speaker
    sim_time += timedelta(seconds=step_seconds)

    turn = 1

    # ------------------------
    # Conversation Loop
    # ------------------------
    while sim_time <= sim_end:

        speaker = choose_next_speaker(names, transcript_lines, last_speaker)
        last_speaker = speaker

        # Retrieve top memory items for this moment
        memories = memory_stores[speaker].retrieve(
            query="\n".join(transcript_lines[-5:]),
            k=5
        )

        # Build user prompt
        user_prompt = render_context_for_speaker(
            speaker,
            transcript_lines[-10:],
            memories
        )

        # Generate message
        text = llm_reply_openai(
            systems[speaker] + [{"role": "user", "content": user_prompt}]
        )

        # Add to transcript
        line_str = f"{speaker}: {text}"
        transcript_lines.append(line_str)

        # Store memory
        memory_stores[speaker].add_memory(text, importance=0.6)

        # Occasional reflection → generates long-term beliefs
        if turn % 10 == 0:
            recent_mems = [m.text for m in memory_stores[speaker].memories[-12:]]
            summary = reflect_on_memories(speaker, recent_mems)
            if summary:
                memory_stores[speaker].add_memory(
                    "Reflection: " + summary,
                    importance=1.0
                )

        # Log
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "t": _utc_now_iso(),
                "sim_time": sim_time.isoformat(timespec="seconds"),
                "speaker": speaker,
                "text": text,
            }, ensure_ascii=False) + "\n")

        # Step clock
        sim_time += timedelta(seconds=step_seconds)
        turn += 1

    return out_file

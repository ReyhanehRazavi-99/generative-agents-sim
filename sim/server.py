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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def system_for(agent: dict) -> str:
    """
    Build a role-priming system prompt for a specific agent.
    Requires keys: name, role, traits, bio.
    """
    return SYSTEM_TEMPLATE.format(
        name=agent["name"],
        role=agent["role"],
        traits=agent["traits"],
        bio=agent.get("bio", ""),
    )


def render_context_for_speaker(speaker: str, recent_history: list[str]) -> str:
    """
    Give the speaker the last few turns as plain "Name: text" lines,
    then ask them to continue in-scene with 1–2 sentences.
    """
    transcript = "\n".join(recent_history)
    return (
        "Family morning video call.\n"
        "Recent transcript (latest lines last):\n"
        f"{transcript}\n\n"
        f"Continue as {speaker}. Keep it to 1–2 sentences. Be concrete and in-scene. "
        "Avoid praise/meta summaries. If asked a question, answer directly. "
        "If you ask something, make it specific (time, task, responsibility)."
    )


def choose_next_speaker(names: List[str], history_lines: List[str], last_speaker: Optional[str]) -> str:

    """
    Soft, probabilistic next-speaker chooser:
      - Downweight whoever just spoke
      - Upweight whoever was mentioned or likely addressed
      - Slightly prefer someone other than last speaker when a question is asked
    """
    weights = {n: 1.0 for n in names}

    # Downweight last speaker so we don't ping-pong the same person
    if last_speaker in weights:
        weights[last_speaker] *= 0.35

    # Look at last line to infer mentions/questions
    tail = history_lines[-1].lower() if history_lines else ""
    for n in names:
        if n.lower() in tail:
            weights[n] *= 1.8

    if "?" in tail:
        # Encourage someone else to answer a question
        for n in names:
            if n != last_speaker:
                weights[n] *= 1.3

    # Normalize and draw
    items = list(weights.items())
    total = sum(w for _, w in items)
    probs = [w / total for _, w in items]
    return random.choices([k for k, _ in items], probs, k=1)[0]


def run_sim(config_path: str = "config/agents.yaml") -> str:
    """
    Main simulation loop. Writes a JSONL transcript to <out_dir>.
    Config file must contain:
      agents: [{name, role, traits, bio, goals?}, ...]
      simulation:
        start_datetime: ISO or human date (e.g., "2025-02-13T07:00:00")
        step_seconds: 10
        duration_seconds: 420
        out_dir: "storage"
        seed_speaker: "Mom"   # optional; defaults to first agent
    """
    cfg = _load_config(config_path)

    agents_cfg = cfg["agents"]
    names = [a["name"] for a in agents_cfg]

    sim_cfg = cfg["simulation"]
    start_dt = dtparse.parse(sim_cfg["start_datetime"])
    step_seconds = int(sim_cfg["step_seconds"])
    duration_seconds = int(sim_cfg["duration_seconds"])
    out_dir = sim_cfg["out_dir"]
    seed_speaker = sim_cfg.get("seed_speaker", names[0])

    _ensure_dir(out_dir)
    out_file = os.path.join(out_dir, f"family_call_{int(time.time())}.jsonl")

    # Per-agent system prompts
    systems = {
        a["name"]: [{"role": "system", "content": system_for(a)}]
        for a in agents_cfg
    }

    # Rolling transcript as simple strings "Name: text"
    transcript_lines: list[str] = []

    # Sim clock
    sim_time = start_dt
    sim_end = start_dt + timedelta(seconds=duration_seconds)

    topic = sim_cfg.get("topic", "")
    kickoff = sim_cfg.get(
        "kickoff",
        "Let's talk about how household chores feel in terms of fairness and workload."
    )

    # Build the first turn: use the seed speaker’s system prompt + kickoff as user
    messages = systems[seed_speaker] + [
        {"role": "user", "content": kickoff}
    ]
    first_text = llm_reply_openai(messages)
    first_line = f"{seed_speaker}: {first_text}"
    transcript_lines.append(first_line)

    with open(out_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "t": _utc_now_iso(),
            "sim_time": sim_time.isoformat(timespec="seconds"),
            "speaker": seed_speaker,
            "text": first_text,
        }, ensure_ascii=False) + "\n")

    last_speaker = seed_speaker
    sim_time = sim_time + timedelta(seconds=step_seconds)

    # Loop
    while sim_time <= sim_end:
        # Speaker selection with soft randomness
        speaker = choose_next_speaker(names, transcript_lines, last_speaker)
        last_speaker = speaker

        # Build prompt from recent context (keep last ~12 lines)
        recent = transcript_lines[-12:]
        user_prompt = render_context_for_speaker(speaker, recent)

        # Call LLM
        text = llm_reply_openai(
            systems[speaker] + [{"role": "user", "content": user_prompt}]
        )

        # Append to transcript
        line_str = f"{speaker}: {text}"
        transcript_lines.append(line_str)

        # Log JSONL
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "t": _utc_now_iso(),
                "sim_time": sim_time.isoformat(timespec="seconds"),
                "speaker": speaker,
                "text": text,
            }, ensure_ascii=False) + "\n")

        # Advance time
        sim_time = sim_time + timedelta(seconds=step_seconds)

    return out_file

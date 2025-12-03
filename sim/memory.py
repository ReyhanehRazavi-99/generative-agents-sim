# sim/memory.py
import datetime
import json
import os
from typing import List, Dict

class MemoryItem:
    def __init__(self, text: str, importance: float, created: datetime.datetime):
        self.text = text
        self.importance = importance
        self.created = created

    def to_dict(self):
        return {
            "text": self.text,
            "importance": self.importance,
            "created": self.created.isoformat(),
        }


class MemoryStore:
    """
    Each agent gets a MemoryStore: a list of episodic memories.
    """

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.memories: List[MemoryItem] = []

    def add_memory(self, text: str, importance: float = 0.5):
        item = MemoryItem(
            text=text,
            importance=importance,
            created=datetime.datetime.utcnow()
        )
        self.memories.append(item)

    def retrieve(self, query: str, k: int = 5) -> List[str]:
        """
        Scores memories by recency, relevance, importance.
        Returns k best.
        """

        scored = []
        for m in self.memories:
            recency = 1 / (1 + (datetime.datetime.utcnow() - m.created).seconds)

            # naive relevance: keyword overlap
            relevance = len(set(query.lower().split()) & set(m.text.lower().split()))

            score = 0.4 * recency + 0.4 * relevance + 0.2 * m.importance
            scored.append((score, m))

        scored.sort(reverse=True, key=lambda x: x[0])
        return [m.text for _, m in scored[:k]]

    def save(self, path: str):
        data = [m.to_dict() for m in self.memories]
        with open(path, "w", encoding="utf8") as f:
            json.dump(data, f, indent=2)

    def load(self, path: str):
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf8") as f:
            data = json.load(f)
            self.memories = [
                MemoryItem(
                    d["text"],
                    d["importance"],
                    datetime.datetime.fromisoformat(d["created"])
                )
                for d in data
            ]

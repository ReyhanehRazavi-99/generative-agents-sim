from typing import List, Dict

class Memory:
    """
    Minimal per-agent memory (just stores recent utterances).
    """
    def __init__(self, name: str):
        self.name = name
        self.lines: List[str] = []  # each line is plain text from others/you

    def observe(self, text: str):
        if text:
            self.lines.append(text)

    def recent(self, n:int=10) -> List[str]:
        return self.lines[-n:]

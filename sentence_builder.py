import time
from collections import deque


class SentenceBuilder:
    """
    Accumulates stable gestures into a sentence.

    Logic:
      - Keeps a rolling buffer of the last `buffer_size` predictions.
      - If one gesture dominates >= `stability_threshold` of the buffer,
        and confidence is above `min_confidence`,
        and it's different from the last added word,
        and cooldown has passed,
        → add it to the sentence.
      - "none" gesture resets the current gesture lock (allows re-adding same gesture
        after a pause).
    """

    def __init__(
        self,
        buffer_size: int = 25,
        stability_threshold: float = 0.72,
        cooldown: float = 2.0,
        min_confidence: float = 0.60,
    ):
        self.buffer = deque(maxlen=buffer_size)
        self.stability_threshold = stability_threshold
        self.cooldown = cooldown
        self.min_confidence = min_confidence

        self.sentence: list[str] = []
        self.last_added_time: float = 0.0
        self.last_added_gesture: str | None = None
        self._lock_released: bool = True

    def update(self, prediction: str, confidence: float) -> bool:
        """
        Feed a new frame prediction.
        Returns True if a new word was added to the sentence.
        """
        # Low confidence → treat as noise, append "none"
        effective = prediction if confidence >= self.min_confidence else "none"
        self.buffer.append(effective)

        # Reset gesture lock on "none"
        if effective == "none":
            self.last_added_gesture = None
            return False

        # Not enough frames yet
        if len(self.buffer) < self.buffer.maxlen:
            return False

        # Count dominant gesture in buffer
        counts: dict[str, int] = {}
        for g in self.buffer:
            counts[g] = counts.get(g, 0) + 1

        dominant = max(counts, key=counts.get)
        stability = counts[dominant] / len(self.buffer)

        now = time.time()

        if (
            stability >= self.stability_threshold
            and dominant != "none"
            and dominant != self.last_added_gesture
            and (now - self.last_added_time) >= self.cooldown
        ):
            self.sentence.append(dominant.upper())
            self.last_added_gesture = dominant
            self.last_added_time = now
            return True

        return False

    def get_sentence(self) -> str:
        return " ".join(self.sentence)

    def get_word_count(self) -> int:
        return len(self.sentence)

    def remove_last(self) -> bool:
        if self.sentence:
            self.sentence.pop()
            self.last_added_gesture = self.sentence[-1].lower() if self.sentence else None
            return True
        return False

    def clear(self):
        self.sentence.clear()
        self.buffer.clear()
        self.last_added_gesture = None
        self.last_added_time = 0.0

    def status(self) -> str:
        """Short status string for UI display."""
        if not self.sentence:
            return "Show a gesture to start building a sentence..."
        last = self.sentence[-1]
        return f"Last added: {last}  ({len(self.sentence)} word{'s' if len(self.sentence) != 1 else ''})"

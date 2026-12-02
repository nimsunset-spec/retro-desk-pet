"""Small offline reminder parser and stoppable countdown scheduler."""

from __future__ import annotations

import heapq
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable


_REMINDER_PATTERN = re.compile(
    r"^\s*(?:remind(?:\s+me)?(?:\s+in)?|timer)\s+"
    r"(\d+)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\b"
    r"(?:\s+(?:to\s+)?(.+?))?\s*[.!]?\s*$",
    re.IGNORECASE,
)
_UNIT_SECONDS = {
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
}


@dataclass(frozen=True)
class ReminderRequest:
    seconds: int
    message: str


def parse_reminder_request(text: str) -> ReminderRequest | None:
    """Parse short reminder commands without interpreting arbitrary prose."""
    match = _REMINDER_PATTERN.fullmatch(text)
    if match is None:
        return None
    amount = int(match.group(1))
    seconds = amount * _UNIT_SECONDS[match.group(2).casefold()]
    if seconds < 1 or seconds > 7 * 24 * 60 * 60:
        raise ValueError("Reminder duration must be between 1 second and 7 days.")
    message = " ".join((match.group(3) or "your timer").split()).strip(" .!")
    return ReminderRequest(seconds=seconds, message=message or "your timer")


class ReminderScheduler:
    """Deliver countdown events from one daemon thread using monotonic time."""

    def __init__(self, callback: Callable[[str], None]) -> None:
        self._callback = callback
        self._condition = threading.Condition()
        self._queue: list[tuple[float, int, str]] = []
        self._sequence = 0
        self._stopping = False
        self._thread = threading.Thread(
            target=self._run,
            name="retro-pet-reminders",
            daemon=True,
        )
        self._thread.start()

    def schedule(self, request: ReminderRequest) -> None:
        with self._condition:
            if self._stopping:
                raise RuntimeError("The reminder scheduler has been stopped.")
            self._sequence += 1
            heapq.heappush(
                self._queue,
                (time.monotonic() + request.seconds, self._sequence, request.message),
            )
            self._condition.notify()

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._stopping and not self._queue:
                    self._condition.wait()
                if self._stopping:
                    return
                deadline, _, message = self._queue[0]
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    self._condition.wait(remaining)
                    continue
                heapq.heappop(self._queue)
            self._callback(message)

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._queue.clear()
            self._condition.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)

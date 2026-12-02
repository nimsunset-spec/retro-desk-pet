"""Watch a small user-editable JSON file for additional local dialogue."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QObject, QTimer, pyqtSignal


class CustomLines(QObject):
    """Create and periodically reload validated custom reactions."""

    data_changed = pyqtSignal(object)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        path: str | Path | None = None,
        poll_interval_ms: int = 1500,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        if path is None:
            base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME")
            root = Path(base).expanduser() if base else Path.home() / ".config"
            path = root / "RetroDeskPet" / "custom_lines.json"
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(
                json.dumps(self._starter_data(), indent=2) + "\n",
                encoding="utf-8",
            )
        self._lines: dict[str, Any] = {"keyword_triggers": [], "extra_reactions": {}}
        self._signature: tuple[int, int] | None = None
        self.reload()
        self._timer = QTimer(self)
        self._timer.setInterval(poll_interval_ms)
        self._timer.timeout.connect(self._reload_if_changed)
        self._timer.start()

    @staticmethod
    def _starter_data() -> dict[str, Any]:
        return {
            "keyword_triggers": [
                {
                    "keywords": ["example phrase"],
                    "responses": ["I noticed your example phrase. Do not look so surprised."],
                }
            ],
            "extra_reactions": {
                "coding": [
                    "Still coding? Fine, I will keep the bugs company.",
                ]
            },
        }

    @staticmethod
    def _validate(data: Any) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("Custom lines must be a JSON object.")
        triggers = data.get("keyword_triggers", [])
        reactions = data.get("extra_reactions", {})
        if not isinstance(triggers, list) or not isinstance(reactions, dict):
            raise ValueError(
                "keyword_triggers must be a list and extra_reactions must be an object."
            )
        normalized_triggers: list[dict[str, list[str]]] = []
        for index, trigger in enumerate(triggers):
            if not isinstance(trigger, dict):
                raise ValueError(f"keyword_triggers[{index}] must be an object.")
            keywords = trigger.get("keywords")
            responses = trigger.get("responses")
            if (
                not isinstance(keywords, list)
                or not keywords
                or not all(isinstance(item, str) and item.strip() for item in keywords)
                or not isinstance(responses, list)
                or not responses
                or not all(isinstance(item, str) and item.strip() for item in responses)
            ):
                raise ValueError(
                    f"keyword_triggers[{index}] needs non-empty keyword and response strings."
                )
            normalized_triggers.append(
                {
                    "keywords": [" ".join(item.split()) for item in keywords],
                    "responses": [" ".join(item.split()) for item in responses],
                }
            )
        normalized_reactions: dict[str, list[str]] = {}
        for category, responses in reactions.items():
            if (
                not isinstance(category, str)
                or not category.strip()
                or not isinstance(responses, list)
                or not all(isinstance(item, str) and item.strip() for item in responses)
            ):
                raise ValueError(
                    "Each extra_reactions category must map to a list of non-empty strings."
                )
            normalized_reactions[category.strip()] = [
                " ".join(item.split()) for item in responses
            ]
        return {
            "keyword_triggers": normalized_triggers,
            "extra_reactions": normalized_reactions,
        }

    def reload(self) -> bool:
        try:
            stat = self.path.stat()
            self._signature = (stat.st_mtime_ns, stat.st_size)
            raw = self.path.read_text(encoding="utf-8")
            data = self._validate(json.loads(raw))
        except (OSError, json.JSONDecodeError, ValueError) as error:
            self.error_occurred.emit(
                f"Could not load custom lines from {self.path}: {error}"
            )
            return False
        self._lines = data
        self.data_changed.emit(dict(data))
        return True

    @property
    def lines(self) -> dict[str, Any]:
        return {
            "keyword_triggers": list(self._lines["keyword_triggers"]),
            "extra_reactions": dict(self._lines["extra_reactions"]),
        }

    def _reload_if_changed(self) -> None:
        try:
            stat = self.path.stat()
        except OSError as error:
            self.error_occurred.emit(
                f"Could not inspect custom lines at {self.path}: {error}"
            )
            return
        signature = (stat.st_mtime_ns, stat.st_size)
        if signature != self._signature:
            self.reload()

    def close(self) -> None:
        self._timer.stop()

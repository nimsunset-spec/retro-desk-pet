"""SQLite-backed pet stats, actions, and chat history."""

from __future__ import annotations

import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import date, datetime, time as datetime_time, timedelta
from pathlib import Path
from typing import Any, Iterator


ACTIVITY_DISPLAY_NAMES = {
    "idle_desktop": "the desktop",
    "youtube_video": "YouTube",
    "youtube_music": "YouTube Music",
    "study_work": "studying/docs",
    "github_work": "GitHub",
    "creative_work": "creative work",
    "ai_chat": "AI chat",
    "file_explorer": "File Explorer",
    "social_media": "social media",
    "streaming_media": "streaming",
    "messaging_call": "messaging/calls",
    "system_tools": "system tools",
    "zen_browser": "Zen Browser",
    "zen": "Zen Browser",
    "helium": "Helium",
    "web_search": "web searching",
    "idle_browsing": "your browser",
    "youtube": "YouTube",
    "github": "GitHub",
    "arc": "Arc",
    "tor_browser": "Tor Browser",
    "tor": "Tor Browser",
    "waterfox": "Waterfox",
    "floorp": "Floorp",
    "brave": "Brave",
    "opera": "Opera",
    "vivaldi": "Vivaldi",
    "chrome": "Chrome",
    "chromium": "Chromium",
    "msedge": "Microsoft Edge",
    "edge": "Microsoft Edge",
    "firefox": "Firefox",
    "spotify": "Spotify",
    "code": "Visual Studio Code",
    "vs code": "VS Code",
    "explorer": "File Explorer",
    "spotify_browsing": "Spotify",
    "coding": "coding",
    "gaming": "gaming",
    "pinterest": "Pinterest",
}
GENERIC_TRACK_NAMES = frozenset(
    {
        "spotify",
        "spotify free",
        "spotify premium",
        "youtube",
        "youtube music",
        "vlc",
        "media player",
    }
)


def humanize_activity_name(value: str) -> str:
    """Convert a stored activity category into a recap-friendly label."""
    normalized = re.sub(r"\.exe$", "", " ".join(value.casefold().split()))
    if normalized in ACTIVITY_DISPLAY_NAMES:
        return ACTIVITY_DISPLAY_NAMES[normalized]
    return " ".join(
        word.capitalize()
        for word in re.split(r"[_\s.-]+", re.sub(r"\.exe$", "", value.strip(), flags=re.IGNORECASE))
        if word
    ) or "the foreground app"


def is_generic_track_name(value: str) -> bool:
    """Identify player/site labels that are not actual song titles."""
    normalized = " ".join(value.casefold().split())
    normalized = re.sub(r"\.exe$", "", normalized)
    return not normalized or normalized in GENERIC_TRACK_NAMES


class PetMemory:
    """Persist pet state and apply elapsed-time stat decay."""

    _DECAY_PER_HOUR = {
        "hunger": -2.0,
        "energy": -1.5,
        "happiness": -1.0,
    }
    _ACTION_CHANGES = {
        "feed": (25.0, 2.0, 5.0, 3),
        "pet": (0.0, 0.0, 12.0, 5),
        "head_rub": (0.0, 0.0, 12.0, 5),
        "play": (-5.0, -12.0, 18.0, 8),
    }
    _SCHEMA_VERSION = 7

    def __init__(self, database_path: str | Path | None = None, pet_name: str = "Pixel") -> None:
        migrate_legacy_database = database_path is None
        if database_path is None:
            database_path = self._default_database_path()
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        if migrate_legacy_database:
            self._migrate_legacy_database()
        self._initialize(pet_name)

    @staticmethod
    def _default_database_path() -> Path:
        if os.name == "nt":
            data_home = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA")
            root = Path(data_home) if data_home else Path.home() / "AppData" / "Roaming"
            return root / "RetroDeskPet" / "pet.sqlite3"
        data_home = os.environ.get("XDG_DATA_HOME")
        root = Path(data_home).expanduser() if data_home else Path.home() / ".local" / "share"
        return root / "retro-desk-pet" / "pet.sqlite3"

    def _migrate_legacy_database(self) -> None:
        legacy_path = Path(__file__).resolve().parent.parent / "data" / "pet.sqlite3"
        if self.database_path.exists() or not legacy_path.is_file():
            return
        try:
            with closing(sqlite3.connect(str(legacy_path), timeout=10.0)) as source:
                with closing(sqlite3.connect(str(self.database_path), timeout=10.0)) as target:
                    source.backup(target)
        except sqlite3.DatabaseError as error:
            raise RuntimeError(
                f"Could not migrate existing pet data from {legacy_path} "
                f"to {self.database_path}: {error}"
            ) from error

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.database_path), timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self, pet_name: str) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            previous_version = int(
                connection.execute("PRAGMA user_version").fetchone()[0]
            )
            had_pet_stats = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'pet_stats'"
            ).fetchone() is not None
            had_hunger_column = (
                "hunger" in self._table_columns(connection, "pet_stats")
                if had_pet_stats
                else False
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS pet_stats (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    name TEXT NOT NULL,
                    hunger REAL NOT NULL DEFAULT 80 CHECK (hunger BETWEEN 0 AND 100),
                    energy REAL NOT NULL DEFAULT 80 CHECK (energy BETWEEN 0 AND 100),
                    happiness REAL NOT NULL DEFAULT 80 CHECK (happiness BETWEEN 0 AND 100),
                    friendship_xp INTEGER NOT NULL DEFAULT 0 CHECK (friendship_xp >= 0),
                    last_updated REAL NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS daily_activity (
                    day TEXT NOT NULL,
                    category TEXT NOT NULL,
                    app TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    is_song INTEGER NOT NULL DEFAULT 0,
                    seconds REAL NOT NULL DEFAULT 0 CHECK (seconds >= 0),
                    PRIMARY KEY (day, category, app, detail, is_song)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS activity_clock (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    category TEXT NOT NULL,
                    app TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    is_song INTEGER NOT NULL DEFAULT 0,
                    last_at REAL NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS companion_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    mode TEXT NOT NULL DEFAULT 'chill',
                    manual_override INTEGER NOT NULL DEFAULT 0,
                    current_goal TEXT NOT NULL DEFAULT '',
                    goal_completed INTEGER NOT NULL DEFAULT 0,
                    sprint_started_at REAL,
                    sprint_duration_seconds INTEGER,
                    work_started_at REAL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS focus_sprints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at REAL NOT NULL,
                    ended_at REAL NOT NULL,
                    duration_seconds REAL NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0,
                    goal TEXT NOT NULL DEFAULT ''
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    speaker TEXT NOT NULL,
                    message TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS activity_notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    source TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK (
                        kind IN ('activity_change', 'window_change', 'hardware', 'idle', 'alert')
                    )
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS system_notifications (
                    notification_key TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    source TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS spoken_lines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    normalized_line TEXT NOT NULL,
                    message TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS response_phrases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    phrase_type TEXT NOT NULL CHECK (phrase_type IN ('opener', 'closer')),
                    normalized_phrase TEXT NOT NULL,
                    phrase TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS spoken_template_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    template_id TEXT NOT NULL,
                    normalized_line TEXT NOT NULL,
                    message TEXT NOT NULL,
                    opener_prefix TEXT NOT NULL DEFAULT ''
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS activity_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    activity TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL,
                    ended_at REAL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS care_interactions (
                    day TEXT NOT NULL,
                    action TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0 CHECK (count >= 0),
                    PRIMARY KEY (day, action)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS launch_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_launch_day TEXT NOT NULL
                )"""
            )
            self._ensure_columns(
                connection,
                "pet_stats",
                {
                    "name": "TEXT NOT NULL DEFAULT 'Pixel'",
                    "hunger": "REAL NOT NULL DEFAULT 80",
                    "energy": "REAL NOT NULL DEFAULT 80",
                    "happiness": "REAL NOT NULL DEFAULT 80",
                    "friendship_xp": "INTEGER NOT NULL DEFAULT 0",
                    "last_updated": "REAL NOT NULL DEFAULT 0",
                },
            )
            self._ensure_columns(
                connection,
                "chat_logs",
                {
                    "timestamp": "REAL NOT NULL DEFAULT 0",
                    "speaker": "TEXT NOT NULL DEFAULT 'system'",
                    "message": "TEXT NOT NULL DEFAULT ''",
                },
            )
            self._ensure_columns(
                connection,
                "activity_notifications",
                {
                    "timestamp": "REAL NOT NULL DEFAULT 0",
                    "source": "TEXT NOT NULL DEFAULT 'unknown'",
                    "kind": "TEXT NOT NULL DEFAULT 'activity_change'",
                },
            )
            self._ensure_columns(
                connection,
                "system_notifications",
                {
                    "timestamp": "REAL NOT NULL DEFAULT 0",
                    "source": "TEXT NOT NULL DEFAULT 'unknown'",
                },
            )
            stats_columns = self._table_columns(connection, "pet_stats")
            if "id" not in stats_columns:
                raise RuntimeError(
                    "The pet_stats table is missing its required id column; "
                    "the existing database was left unchanged."
                )
            if had_pet_stats and had_hunger_column and previous_version < 7:
                connection.execute(
                    "UPDATE pet_stats SET hunger = 100.0 - hunger "
                    "WHERE id = 1"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_spoken_lines_timestamp "
                "ON spoken_lines(timestamp DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_response_phrases_type_timestamp "
                "ON response_phrases(phrase_type, timestamp DESC, id DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_spoken_template_history_timestamp "
                "ON spoken_template_history(timestamp DESC, id DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_activity_sessions_activity "
                "ON activity_sessions(activity, started_at)"
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO pet_stats
                    (id, name, hunger, energy, happiness, friendship_xp, last_updated)
                VALUES (1, ?, 80, 80, 80, 0, ?)
                """,
                (pet_name.strip() or "Pixel", time.time()),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO companion_state (id, mode)
                VALUES (1, 'chill')
                """
            )
            connection.execute(f"PRAGMA user_version = {self._SCHEMA_VERSION}")

    @staticmethod
    def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
        if table not in {
            "pet_stats",
            "chat_logs",
            "activity_notifications",
            "system_notifications",
            "daily_activity",
            "activity_clock",
            "companion_state",
            "focus_sprints",
            "care_interactions",
            "launch_state",
        }:
            raise ValueError(f"Unsupported migration table: {table}")
        return {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }

    @classmethod
    def _ensure_columns(
        cls,
        connection: sqlite3.Connection,
        table: str,
        columns: dict[str, str],
    ) -> None:
        existing = cls._table_columns(connection, table)
        for column, definition in columns.items():
            if column not in existing:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @staticmethod
    def _bounded(value: float) -> float:
        return max(0.0, min(100.0, value))

    def _apply_decay(self, connection: sqlite3.Connection, now: float) -> None:
        row = connection.execute(
            "SELECT hunger, energy, happiness, last_updated FROM pet_stats WHERE id = 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("Pet stats were not initialized.")
        elapsed_hours = max(0.0, now - float(row["last_updated"])) / 3600.0
        values = {
            stat: self._bounded(float(row[stat]) + rate * elapsed_hours)
            for stat, rate in self._DECAY_PER_HOUR.items()
        }
        connection.execute(
            """
            UPDATE pet_stats
            SET hunger = ?, energy = ?, happiness = ?, last_updated = ?
            WHERE id = 1
            """,
            (values["hunger"], values["energy"], values["happiness"], now),
        )

    def get_stats(self, persist_decay: bool = True) -> dict[str, Any]:
        """Return current stats, optionally leaving decay persistence to the next action."""
        now = time.time()
        with self._connection() as connection:
            if persist_decay:
                self._apply_decay(connection, now)
            row = connection.execute("SELECT * FROM pet_stats WHERE id = 1").fetchone()
            if row is None:
                raise RuntimeError("Pet stats were not initialized.")
            stats = dict(row)
        if not persist_decay:
            elapsed_hours = max(0.0, now - float(stats["last_updated"])) / 3600.0
            stats.update(
                {
                    stat: self._bounded(float(stats[stat]) + rate * elapsed_hours)
                    for stat, rate in self._DECAY_PER_HOUR.items()
                }
            )
            stats["last_updated"] = now
        stats["level"] = 1 + stats["friendship_xp"] // 100
        return stats

    def set_name(self, name: str) -> None:
        """Set the pet's display name."""
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Pet name cannot be empty.")
        with self._connection() as connection:
            connection.execute("UPDATE pet_stats SET name = ? WHERE id = 1", (cleaned_name,))

    def perform_action(self, action: str) -> dict[str, Any]:
        """Apply a supported care action and return the updated stats."""
        if action not in self._ACTION_CHANGES:
            raise ValueError(f"Unsupported pet action: {action}")
        hunger, energy, happiness, xp = self._ACTION_CHANGES[action]
        now = time.time()
        with self._connection() as connection:
            self._apply_decay(connection, now)
            connection.execute(
                """
                UPDATE pet_stats
                SET hunger = ?, energy = ?, happiness = ?,
                    friendship_xp = friendship_xp + ?
                WHERE id = 1
                """,
                (
                    self._bounded(self._read_stat(connection, "hunger") + hunger),
                    self._bounded(self._read_stat(connection, "energy") + energy),
                    self._bounded(self._read_stat(connection, "happiness") + happiness),
                    xp,
                ),
            )
            care_action = "pet" if action == "head_rub" else action
            if care_action in {"feed", "pet"}:
                day = datetime.fromtimestamp(now).date().isoformat()
                connection.execute(
                    """
                    INSERT INTO care_interactions(day, action, count)
                    VALUES (?, ?, 1)
                    ON CONFLICT(day, action) DO UPDATE SET count = count + 1
                    """,
                    (day, care_action),
                )
        return self.get_stats()

    def record_launch_ritual(self, timestamp: float | None = None) -> dict[str, Any]:
        """Return a once-per-day greeting or multi-day comeback, if due."""
        now = time.time() if timestamp is None else float(timestamp)
        launch_day = datetime.fromtimestamp(now).date()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT last_launch_day FROM launch_state WHERE id = 1"
            ).fetchone()
            previous_day = (
                date.fromisoformat(str(row["last_launch_day"]))
                if row is not None
                else None
            )
            connection.execute(
                """
                INSERT INTO launch_state(id, last_launch_day) VALUES (1, ?)
                ON CONFLICT(id) DO UPDATE SET last_launch_day = excluded.last_launch_day
                """,
                (launch_day.isoformat(),),
            )
        if previous_day == launch_day:
            return {"kind": "", "days_absent": 0}
        days_absent = (launch_day - previous_day).days if previous_day else 0
        return {
            "kind": "comeback" if days_absent >= 2 else "daily_greeting",
            "days_absent": days_absent,
        }

    def preview_action(
        self,
        stats: dict[str, Any],
        action: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Predict an action's visible stat changes without reading or writing SQLite."""
        if action not in self._ACTION_CHANGES:
            raise ValueError(f"Unsupported pet action: {action}")
        timestamp = time.time() if now is None else now
        preview = dict(stats)
        elapsed_hours = max(
            0.0,
            timestamp - float(preview.get("last_updated", timestamp)),
        ) / 3600.0
        for stat, rate in self._DECAY_PER_HOUR.items():
            preview[stat] = self._bounded(
                float(preview[stat]) + rate * elapsed_hours
            )
        hunger, energy, happiness, xp = self._ACTION_CHANGES[action]
        preview["hunger"] = self._bounded(float(preview["hunger"]) + hunger)
        preview["energy"] = self._bounded(float(preview["energy"]) + energy)
        preview["happiness"] = self._bounded(float(preview["happiness"]) + happiness)
        preview["friendship_xp"] = int(preview["friendship_xp"]) + xp
        preview["level"] = 1 + preview["friendship_xp"] // 100
        preview["last_updated"] = timestamp
        return preview

    @staticmethod
    def _read_stat(connection: sqlite3.Connection, stat: str) -> float:
        row = connection.execute(f"SELECT {stat} FROM pet_stats WHERE id = 1").fetchone()
        if row is None:
            raise RuntimeError("Pet stats were not initialized.")
        return float(row[stat])

    def add_chat_log(self, speaker: str, message: str) -> None:
        """Append one message to the conversation history."""
        if speaker not in {"user", "pet", "system"}:
            raise ValueError("Speaker must be 'user', 'pet', or 'system'.")
        if not message.strip():
            raise ValueError("Chat message cannot be empty.")
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO chat_logs (timestamp, speaker, message) VALUES (?, ?, ?)",
                (time.time(), speaker, message.strip()),
            )
            if speaker == "pet":
                cleaned_message = message.strip()
                normalized = " ".join(cleaned_message.casefold().split())
                connection.execute(
                    """
                    INSERT INTO spoken_lines (timestamp, normalized_line, message)
                    VALUES (?, ?, ?)
                    """,
                    (time.time(), normalized, cleaned_message),
                )

    def recent_spoken_lines(self, limit: int = 30) -> list[str]:
        """Return recent pet dialogue for local response anti-repetition checks."""
        if limit < 1:
            raise ValueError("Spoken-line limit must be positive.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT message FROM spoken_lines
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [str(row["message"]) for row in rows]

    def record_spoken_template(
        self,
        template_id: str,
        message: str,
        opener_prefix: str = "",
    ) -> None:
        """Persist the template and rendered line that were actually spoken."""
        cleaned_id = template_id.strip()
        cleaned_message = " ".join(message.split())
        if not cleaned_id:
            raise ValueError("Template ID cannot be empty.")
        if not cleaned_message:
            raise ValueError("Spoken message cannot be empty.")
        normalized = cleaned_message.casefold()
        cleaned_prefix = " ".join(opener_prefix.casefold().split())[:100]
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO spoken_template_history
                    (timestamp, template_id, normalized_line, message, opener_prefix)
                VALUES (?, ?, ?, ?, ?)
                """,
                (time.time(), cleaned_id, normalized, cleaned_message, cleaned_prefix),
            )
            connection.execute(
                """
                DELETE FROM spoken_template_history
                WHERE id NOT IN (
                    SELECT id FROM spoken_template_history
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 30
                )
                """
            )

    def recent_spoken_templates(self, limit: int = 30) -> list[dict[str, str]]:
        """Return recent template IDs, rendered lines, and opening prefixes."""
        if limit < 1:
            raise ValueError("Spoken-template limit must be positive.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT template_id, normalized_line, message, opener_prefix
                FROM spoken_template_history
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (min(limit, 30),),
            ).fetchall()
        return [
            {
                "template_id": str(row["template_id"]),
                "normalized_line": str(row["normalized_line"]),
                "message": str(row["message"]),
                "opener_prefix": str(row["opener_prefix"]),
            }
            for row in rows
        ]

    def recent_opener_prefixes(self, limit: int = 30) -> list[str]:
        """Return opening three-word prefixes from the newest spoken turns."""
        if limit < 1:
            raise ValueError("Opener-prefix limit must be positive.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT opener_prefix FROM spoken_template_history
                WHERE opener_prefix != ''
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (min(limit, 30),),
            ).fetchall()
        return [str(row["opener_prefix"]) for row in rows]

    def recent_response_phrases(
        self,
        phrase_type: str,
        limit: int = 10,
    ) -> list[str]:
        """Return recently spoken opener or closer clauses for anti-repetition."""
        if phrase_type not in {"opener", "closer"}:
            raise ValueError("Phrase type must be 'opener' or 'closer'.")
        if limit < 1:
            raise ValueError("Phrase limit must be positive.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT phrase FROM response_phrases
                WHERE phrase_type = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (phrase_type, limit),
            ).fetchall()
        return [str(row["phrase"]) for row in rows]

    def record_response_phrases(self, opener: str = "", closer: str = "") -> None:
        """Persist the opener and closer from a response that was actually shown."""
        phrases = [
            (phrase_type, " ".join(phrase.split()).strip())
            for phrase_type, phrase in (("opener", opener), ("closer", closer))
            if phrase.strip()
        ]
        if not phrases:
            return
        now = time.time()
        with self._connection() as connection:
            connection.executemany(
                """
                INSERT INTO response_phrases
                    (timestamp, phrase_type, normalized_phrase, phrase)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (now, phrase_type, phrase.casefold(), phrase)
                    for phrase_type, phrase in phrases
                ],
            )

    def record_activity_switch(
        self,
        activity: str,
        detail: str = "",
        timestamp: float | None = None,
    ) -> None:
        """Close the current activity session and start a durable new one."""
        normalized_activity = activity.strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{1,48}", normalized_activity):
            raise ValueError("Activity must be a short normalized category.")
        now = time.time() if timestamp is None else float(timestamp)
        cleaned_detail = " ".join(detail.split())[:220]
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE activity_sessions
                SET ended_at = ?
                WHERE ended_at IS NULL
                """,
                (now,),
            )
            connection.execute(
                """
                INSERT INTO activity_sessions (activity, detail, started_at)
                VALUES (?, ?, ?)
                """,
                (normalized_activity, cleaned_detail, now),
            )

    @staticmethod
    def _activity_category(activity: str) -> str:
        normalized = activity.casefold()
        if normalized in {
            "coding",
            "terminal",
            "ai_chat",
            "productivity",
            "github_work",
            "study_work",
            "creative_work",
        }:
            return "focus_work"
        if normalized == "gaming":
            return "gaming"
        if normalized in {
            "youtube_music",
            "youtube_video",
            "spotify",
            "spotify_browsing",
            "pinterest",
            "social_media",
            "browsing",
        }:
            return "entertainment_browsing"
        return "idle"

    @staticmethod
    def _local_day(timestamp: float) -> date:
        return datetime.fromtimestamp(timestamp).date()

    def record_activity_time(
        self,
        activity: str,
        detail: str = "",
        app: str = "",
        timestamp: float | None = None,
    ) -> None:
        """Accumulate sampled foreground time into local daily category/app totals."""
        normalized_activity = activity.strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{1,48}", normalized_activity):
            raise ValueError("Activity must be a short normalized category.")
        now = time.time() if timestamp is None else float(timestamp)
        category = self._activity_category(normalized_activity)
        cleaned_app = " ".join((app or normalized_activity.replace("_", " ")).split())[:100]
        cleaned_detail = " ".join(detail.split())[:220]
        is_song = (
            normalized_activity in {"spotify", "youtube_music"}
            and not is_generic_track_name(cleaned_detail)
        )

        with self._connection() as connection:
            previous = connection.execute(
                "SELECT * FROM activity_clock WHERE id = 1"
            ).fetchone()
            if previous is None:
                connection.execute(
                    """
                    INSERT INTO activity_clock
                        (id, category, app, detail, is_song, last_at)
                    VALUES (1, ?, ?, ?, ?, ?)
                    """,
                    (category, cleaned_app, cleaned_detail, int(is_song), now),
                )
                return

            last_at = float(previous["last_at"])
            if now <= last_at:
                return
            start_at = max(last_at, now - 60.0)
            cursor = start_at
            while cursor < now:
                current_day = self._local_day(cursor)
                midnight = datetime.combine(
                    current_day + timedelta(days=1),
                    datetime_time.min,
                ).timestamp()
                segment_end = min(now, midnight)
                seconds = segment_end - cursor
                connection.execute(
                    """
                    INSERT INTO daily_activity
                        (day, category, app, detail, is_song, seconds)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(day, category, app, detail, is_song)
                    DO UPDATE SET seconds = seconds + excluded.seconds
                    """,
                    (
                        current_day.isoformat(),
                        str(previous["category"]),
                        str(previous["app"]),
                        str(previous["detail"]),
                        int(previous["is_song"]),
                        seconds,
                    ),
                )
                cursor = segment_end
            connection.execute(
                """
                UPDATE activity_clock
                SET category = ?, app = ?, detail = ?, is_song = ?, last_at = ?
                WHERE id = 1
                """,
                (category, cleaned_app, cleaned_detail, int(is_song), now),
            )

    def daily_activity_summary(self, day: date | str | None = None) -> dict[str, Any]:
        """Return today's local activity totals and ranked app/song details."""
        target_day = (
            date.today()
            if day is None
            else date.fromisoformat(day) if isinstance(day, str) else day
        )
        with self._connection() as connection:
            category_rows = connection.execute(
                """
                SELECT category, SUM(seconds) AS seconds
                FROM daily_activity
                WHERE day = ?
                GROUP BY category
                """,
                (target_day.isoformat(),),
            ).fetchall()
            app_rows = connection.execute(
                """
                SELECT app, SUM(seconds) AS seconds
                FROM daily_activity
                WHERE day = ?
                GROUP BY app
                ORDER BY seconds DESC, app
                LIMIT 5
                """,
                (target_day.isoformat(),),
            ).fetchall()
            song_rows = connection.execute(
                """
                SELECT detail AS song, SUM(seconds) AS seconds
                FROM daily_activity
                WHERE day = ? AND is_song = 1 AND detail != ''
                    AND lower(trim(detail)) NOT IN (
                        'spotify',
                        'spotify free',
                        'spotify premium',
                        'youtube',
                        'youtube music',
                        'vlc',
                        'media player'
                    )
                GROUP BY detail
                ORDER BY seconds DESC, detail
                LIMIT 5
                """,
                (target_day.isoformat(),),
            ).fetchall()
        categories = {
            "focus_work": 0.0,
            "entertainment_browsing": 0.0,
            "gaming": 0.0,
            "idle": 0.0,
        }
        categories.update(
            {str(row["category"]): float(row["seconds"]) for row in category_rows}
        )
        top_songs = [
            dict(row)
            for row in song_rows
            if not is_generic_track_name(str(row["song"]))
        ]
        top_apps = [
            {
                **dict(row),
                "app": humanize_activity_name(str(row["app"])),
            }
            for row in app_rows
        ]
        return {
            "day": target_day.isoformat(),
            "category_seconds": categories,
            "total_seconds": sum(categories.values()),
            "top_apps": top_apps,
            "top_songs": top_songs,
        }

    def get_companion_state(self) -> dict[str, Any]:
        """Read the persisted mode, sprint, and one-line goal state."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM companion_state WHERE id = 1"
            ).fetchone()
        if row is None:
            raise RuntimeError("Companion state was not initialized.")
        state = dict(row)
        state["manual_override"] = bool(state["manual_override"])
        state["goal_completed"] = bool(state["goal_completed"])
        return state

    def set_companion_mode(
        self,
        mode: str,
        manual_override: bool,
        sprint_seconds: int | None = None,
        timestamp: float | None = None,
    ) -> None:
        """Persist a mode change and record an interrupted sprint if needed."""
        if mode not in {"work", "chill"}:
            raise ValueError("Companion mode must be 'work' or 'chill'.")
        if sprint_seconds is not None and sprint_seconds <= 0:
            raise ValueError("Sprint duration must be positive.")
        now = time.time() if timestamp is None else float(timestamp)
        with self._connection() as connection:
            current = connection.execute(
                "SELECT * FROM companion_state WHERE id = 1"
            ).fetchone()
            if current is None:
                raise RuntimeError("Companion state was not initialized.")
            started_at = current["sprint_started_at"]
            if started_at is not None and mode == "chill":
                started = float(started_at)
                connection.execute(
                    """
                    INSERT INTO focus_sprints
                        (started_at, ended_at, duration_seconds, completed, goal)
                    VALUES (?, ?, ?, 0, ?)
                    """,
                    (
                        started,
                        now,
                        max(0.0, now - started),
                        str(current["current_goal"]),
                    ),
                )
            sprint_started_at = now if mode == "work" else None
            work_started_at = (
                float(current["work_started_at"])
                if mode == "work" and current["work_started_at"] is not None
                else now if mode == "work" else None
            )
            connection.execute(
                """
                UPDATE companion_state
                SET mode = ?, manual_override = ?, sprint_started_at = ?,
                    sprint_duration_seconds = ?, work_started_at = ?
                WHERE id = 1
                """,
                (
                    mode,
                    int(manual_override),
                    sprint_started_at,
                    sprint_seconds if sprint_started_at is not None else None,
                    work_started_at,
                ),
            )

    def set_current_goal(self, goal: str, timestamp: float | None = None) -> None:
        """Set a short current task and mark it unfinished."""
        cleaned = " ".join(goal.split())
        if not cleaned:
            raise ValueError("Current goal cannot be empty.")
        if len(cleaned) > 160:
            raise ValueError("Current goal must be 160 characters or fewer.")
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE companion_state
                SET current_goal = ?, goal_completed = 0
                WHERE id = 1
                """,
                (cleaned,),
            )

    def complete_current_goal(self, timestamp: float | None = None) -> dict[str, Any]:
        """Mark the current goal complete and close any running sprint as completed."""
        now = time.time() if timestamp is None else float(timestamp)
        with self._connection() as connection:
            state = connection.execute(
                "SELECT * FROM companion_state WHERE id = 1"
            ).fetchone()
            if state is None:
                raise RuntimeError("Companion state was not initialized.")
            started_at = state["sprint_started_at"]
            if not bool(state["goal_completed"]) and started_at is not None:
                started = float(started_at)
                connection.execute(
                    """
                    INSERT INTO focus_sprints
                        (started_at, ended_at, duration_seconds, completed, goal)
                    VALUES (?, ?, ?, 1, ?)
                    """,
                    (
                        started,
                        now,
                        max(0.0, now - started),
                        str(state["current_goal"]),
                    ),
                )
            connection.execute(
                """
                UPDATE companion_state
                SET goal_completed = 1, sprint_started_at = NULL,
                    sprint_duration_seconds = NULL, work_started_at = NULL
                WHERE id = 1
                """
            )
            return dict(state)

    def finish_focus_sprint(self, completed: bool = False, timestamp: float | None = None) -> None:
        """Close the current timed or open-ended sprint once."""
        now = time.time() if timestamp is None else float(timestamp)
        with self._connection() as connection:
            state = connection.execute(
                "SELECT * FROM companion_state WHERE id = 1"
            ).fetchone()
            if state is None:
                raise RuntimeError("Companion state was not initialized.")
            started_at = state["sprint_started_at"]
            if started_at is not None:
                started = float(started_at)
                connection.execute(
                    """
                    INSERT INTO focus_sprints
                        (started_at, ended_at, duration_seconds, completed, goal)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        started,
                        now,
                        max(0.0, now - started),
                        int(completed),
                        str(state["current_goal"]),
                    ),
                )
            connection.execute(
                """
                UPDATE companion_state
                SET sprint_started_at = NULL, sprint_duration_seconds = NULL
                WHERE id = 1
                """
            )

    def familiarity_summary(self, today: date | None = None) -> dict[str, Any]:
        """Derive familiarity from distinct active days and completed focus sprints."""
        current_day = today or date.today()
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT day,
                       SUM(CASE WHEN category != 'idle'
                                THEN seconds ELSE 0 END) AS active_seconds,
                       SUM(CASE WHEN category = 'focus_work'
                                THEN seconds ELSE 0 END) AS focus_seconds
                FROM daily_activity
                GROUP BY day
                ORDER BY day
                """
            ).fetchall()
            sprint_row = connection.execute(
                "SELECT COUNT(*) AS count FROM focus_sprints WHERE completed = 1"
            ).fetchone()
            care_row = connection.execute(
                "SELECT COALESCE(SUM(count), 0) AS count FROM care_interactions"
            ).fetchone()
        active_days = {
            date.fromisoformat(str(row["day"]))
            for row in rows
            if float(row["active_seconds"]) >= 600.0
        }
        focus_days = sorted(
            date.fromisoformat(str(row["day"]))
            for row in rows
            if float(row["focus_seconds"]) >= 600.0
        )
        focus_streak = 0
        check_day = current_day
        while check_day in set(focus_days):
            focus_streak += 1
            check_day -= timedelta(days=1)
        completed_sprints = int(sprint_row["count"]) if sprint_row else 0
        care_interactions = int(care_row["count"]) if care_row else 0
        active_day_count = len(active_days)
        if (
            active_day_count >= 10
            and completed_sprints >= 5
            and care_interactions >= 20
        ):
            bond_tier = "Trusted"
        elif (
            active_day_count >= 5
            and completed_sprints >= 2
            and care_interactions >= 10
        ):
            bond_tier = "Tsundere Partner"
        elif active_day_count >= 2 and care_interactions >= 3:
            bond_tier = "Acquaintance"
        else:
            bond_tier = "Stranger"
        if len(active_days) >= 10 and completed_sprints >= 5:
            level = "trusted"
        elif len(active_days) >= 3 or completed_sprints >= 2:
            level = "acquainted"
        else:
            level = "new"
        first_day = min(active_days) if active_days else None
        days_known = (current_day - first_day).days + 1 if first_day else 0
        return {
            "familiarity_level": level,
            "days_known": days_known,
            "active_days": len(active_days),
            "focus_streak": focus_streak,
            "completed_focus_sprints": completed_sprints,
            "care_interactions": care_interactions,
            "bond_tier": bond_tier,
        }

    def activity_time_summary(self, limit: int = 10) -> list[dict[str, Any]]:
        """Aggregate recorded duration by activity without exposing window titles."""
        if limit < 1:
            raise ValueError("Activity summary limit must be positive.")
        now = time.time()
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT activity,
                       SUM(MAX(0, COALESCE(ended_at, ?) - started_at)) AS seconds,
                       COUNT(*) AS sessions
                FROM activity_sessions
                GROUP BY activity
                ORDER BY seconds DESC
                LIMIT ?
                """,
                (now, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_activity_switches(self, window_seconds: float = 7200.0) -> dict[str, int]:
        """Count local activity sessions started within the requested recent window."""
        if window_seconds <= 0:
            raise ValueError("Activity-history window must be positive.")
        cutoff = time.time() - window_seconds
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT activity, COUNT(*) AS sessions
                FROM activity_sessions
                WHERE started_at >= ?
                GROUP BY activity
                """,
                (cutoff,),
            ).fetchall()
        return {str(row["activity"]): int(row["sessions"]) for row in rows}

    def get_chat_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return the most recent messages in chronological order."""
        if limit < 1:
            raise ValueError("Chat log limit must be positive.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT timestamp, speaker, message FROM chat_logs
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def record_notification(self, source: str, kind: str) -> None:
        """Store only a normalized app category and event count, never window text."""
        normalized_source = source.strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{1,40}", normalized_source):
            raise ValueError("Notification source must be a short category name.")
        if kind not in {"activity_change", "window_change", "hardware", "idle", "alert"}:
            raise ValueError(f"Unsupported notification kind: {kind}")
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO activity_notifications (timestamp, source, kind)
                VALUES (?, ?, ?)
                """,
                (time.time(), normalized_source, kind),
            )

    def get_notification_summary(self, limit: int = 12) -> list[dict[str, Any]]:
        """Return persisted notification counts grouped by app category and event type."""
        if limit < 1:
            raise ValueError("Notification summary limit must be positive.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT source, kind, COUNT(*) AS count, MAX(timestamp) AS last_seen
                FROM (
                    SELECT source, kind, timestamp FROM activity_notifications
                    UNION ALL
                    SELECT source, 'system_notification' AS kind, timestamp
                    FROM system_notifications
                )
                GROUP BY source, kind
                ORDER BY last_seen DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_system_notification(self, notification_key: str, source: str) -> bool:
        """Persist a notification ID once without storing its title or contents."""
        key = notification_key.strip()
        normalized_source = source.strip().lower()
        if not key or len(key) > 512:
            raise ValueError("Notification key must contain between 1 and 512 characters.")
        if not re.fullmatch(r"[a-z0-9_]{1,40}", normalized_source):
            raise ValueError("Notification source must be a short category name.")
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO system_notifications
                    (notification_key, timestamp, source)
                VALUES (?, ?, ?)
                """,
                (key, time.time(), normalized_source),
            )
            return cursor.rowcount == 1

    def get_notification_count(self) -> int:
        """Return the lifetime number of tracked activity and system notifications."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM activity_notifications) +
                    (SELECT COUNT(*) FROM system_notifications) AS count
                """
            ).fetchone()
        if row is None:
            raise RuntimeError("Notification count query returned no result.")
        return int(row["count"])

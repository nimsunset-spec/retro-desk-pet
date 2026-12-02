"""Launch the fully offline retro desktop pet."""

from __future__ import annotations

import itertools
import math
import queue
import random
import sys
import threading
import time
from datetime import date
from typing import Any

from PyQt6.QtCore import QObject, QPoint, QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QCursor, QDesktopServices
from PyQt6.QtCore import QUrl
from PyQt6.QtWidgets import QApplication

from brain.engine import BrainEngine
from core.autostart import (
    disable_autostart,
    enable_autostart,
    sync_autostart_path,
)
from core.custom_lines import CustomLines
from core.memory import PetMemory
from core.reminders import ReminderScheduler, parse_reminder_request
from core.resources import resource_path
from core.sound import SoundEffects
from core.sensors import (
    ActivitySnapshot,
    SystemMonitor,
    SystemNotification,
    Telemetry,
    WindowChangeEvent,
    WindowsNotificationListener,
)
from core.window_tracker import compute_perch_target
from ui.chat_bubble import ChatBubble
from ui.pet_window import PetWindow
from ui.tray import TrayController


class SensorEventBridge(QObject):
    """Deliver worker-thread sensor events safely to the Qt UI thread."""

    window_changed = pyqtSignal(object)
    telemetry_updated = pyqtSignal(object)
    notification_received = pyqtSignal(object)
    notification_summary = pyqtSignal(int, object)


class ReminderEventBridge(QObject):
    """Marshal timer expirations from the reminder thread to the UI thread."""

    expired = pyqtSignal(str)


class ReactionWorker:
    """Run dialogue generation and all conversation/history writes off the UI thread."""

    @staticmethod
    def _format_recap_stats(stats: dict[str, Any]) -> str:
        hunger = round(float(stats["hunger"]))
        energy = round(float(stats["energy"]))
        joy = round(float(stats["happiness"]))
        return f"Hunger {hunger}% • Energy {energy}% • Joy {joy}%"

    def __init__(
        self,
        brain: BrainEngine,
        memory: PetMemory,
        result_callback: Any,
        error_callback: Any,
        is_activity_current: Any,
    ) -> None:
        self._brain = brain
        self._memory = memory
        self._result_callback = result_callback
        self._error_callback = error_callback
        self._is_activity_current = is_activity_current
        self._last_alert_at: dict[str, float] = {}
        self._tasks: queue.PriorityQueue[
            tuple[int, int, tuple[str, int, Any] | None]
        ] = queue.PriorityQueue()
        self._task_sequence = itertools.count()
        self._thread = threading.Thread(
            target=self._run,
            name="retro-pet-reaction-worker",
            daemon=True,
        )
        self._thread.start()

    def submit(self, kind: str, token: int, payload: Any = None) -> None:
        priority = 0 if kind in {
            "action",
            "stats",
            "chat_persist",
            "persist_reaction",
            "set_mode",
            "set_goal",
            "complete_goal",
            "finish_sprint",
            "reminder_expired",
        } else 5 if kind == "activity" else 10
        if kind == "chat":
            priority = 1
        self._tasks.put((priority, next(self._task_sequence), (kind, token, payload)))
        if priority == 0:
            print(
                f"[PET-DEBUG] Queued priority persistence: {kind}; "
                f"backlog={self._tasks.qsize()}.",
                flush=True,
            )

    def _run(self) -> None:
        while True:
            _, _, task = self._tasks.get()
            if task is None:
                return
            kind, token, payload = task
            if kind in {"activity", "ambient", "idle"}:
                print(f"[PET-DEBUG] Worker started background task: {kind}", flush=True)
            try:
                result = self._execute(kind, token, payload)
            except Exception as error:
                self._report_error(
                    f"Background {kind} task failed: {type(error).__name__}: {error}"
                )
                continue
            if (
                kind == "activity"
                and result is not None
                and not self._is_activity_current(token)
            ):
                print("[PET-DEBUG] Skipped activity result superseded in worker.", flush=True)
                continue
            try:
                self._result_callback(token, kind, result)
            except Exception as error:
                self._report_error(
                    f"Delivering {kind} result failed: {type(error).__name__}: {error}"
                )
            if kind == "activity":
                try:
                    self._persist_activity(token, payload, result)
                except Exception as error:
                    self._report_error(
                        f"Persisting activity result failed: "
                        f"{type(error).__name__}: {error}"
                    )

    def _persist_activity(
        self,
        token: int,
        payload: dict[str, Any],
        reaction: dict[str, str] | None,
    ) -> None:
        if not self._is_activity_current(token):
            return
        telemetry = payload["telemetry"]
        if payload["record_switch"]:
            self._memory.record_activity_switch(
                telemetry.activity,
                telemetry.detail,
                telemetry.sampled_at,
            )
        self._memory.record_activity_time(
            telemetry.activity,
            telemetry.detail,
            telemetry.app_source or telemetry.process_name,
            telemetry.sampled_at,
        )
        for notification_kind in payload["notifications"]:
            self._memory.record_notification(
                telemetry.app_source or telemetry.activity,
                notification_kind,
            )
        if reaction is not None:
            self._persist_pet_reaction(reaction)

    def _report_error(self, message: str) -> None:
        try:
            self._error_callback(message)
        except Exception as callback_error:
            print(
                f"[PET-DEBUG] Error-signal delivery failed: "
                f"{type(callback_error).__name__}: {callback_error}",
                file=sys.stderr,
                flush=True,
            )

    def _execute(self, kind: str, token: int, payload: Any) -> Any:
        if kind == "activity":
            if not self._is_activity_current(token):
                return None
            if payload.get("focus_distraction"):
                reaction = self._brain.focus_distraction_reaction(
                    payload["telemetry"],
                    payload["goal"],
                    payload["remaining_seconds"],
                )
                reaction["_sound_effect"] = "timer_alert"
                return reaction
            if payload.get("chill_mode"):
                chill_reaction = self._brain.chill_activity_reaction(
                    payload["telemetry"],
                    self._memory,
                )
                if chill_reaction is not None:
                    return chill_reaction
            return self._brain.context_reaction(payload["telemetry"], self._memory)

        if kind == "notification":
            event: SystemNotification = payload
            if not self._memory.record_system_notification(
                event.notification_id,
                event.source,
            ):
                return None
            reaction = self._brain.notification_reaction(event.app_name)
            reaction["mood"] = "annoyed"
            self._persist_pet_reaction(reaction)
            return reaction

        if kind == "hardware":
            event, telemetry = payload
            reaction = self._brain.hardware_reaction(event, telemetry)
            if reaction is not None:
                if event == "low_battery":
                    reaction["_sound_effect"] = "timer_alert"
                self._memory.record_notification(event, "hardware")
                self._persist_pet_reaction(reaction)
            return reaction

        if kind == "idle":
            self._memory.record_notification("desktop", "idle")
            reaction = self._brain.idle_daydream()
            self._persist_pet_reaction(reaction)
            return reaction

        if kind in {"ambient", "poke"}:
            telemetry = payload
            reaction = (
                self._brain.ambient_reaction(telemetry, self._memory)
                if kind == "ambient"
                else self._brain.poke_reaction(telemetry, self._memory)
            )
            if reaction is not None:
                reaction["_context_signature"] = repr(telemetry.activity_signature)
                self._persist_pet_reaction(reaction)
            return reaction

        if kind == "notification_count":
            reaction = self._brain.notification_count_reaction(
                int(payload),
                self._memory,
            )
            self._persist_pet_reaction(reaction)
            return reaction

        if kind == "chat":
            text, telemetry = payload
            stats = self._memory.get_stats()
            self._memory.add_chat_log("user", text)
            result = self._brain.respond(
                text,
                telemetry=telemetry,
                pet_stats=stats,
                memory=self._memory,
            )
            result["pet_stats"] = stats
            self._memory.add_chat_log("pet", str(result["response"]))
            self._memory.record_response_phrases(
                str(result.get("opener", "")),
                str(result.get("closer", "")),
            )
            self._persist_spoken_template(
                str(result["response"]),
                result,
            )
            return result

        if kind == "reminder_expired":
            reaction = self._brain.reminder_reaction(str(payload))
            self._persist_pet_reaction(reaction)
            return reaction

        if kind == "action":
            action, reaction = payload
            stats = self._memory.perform_action(action)
            self._persist_pet_reaction(reaction)
            return {"stats": stats}

        if kind == "stats":
            message = str(payload)
            stats = self._memory.get_stats()
            self._memory.add_chat_log("system", message)
            return {"stats": stats}

        if kind == "persist_reaction":
            self._persist_pet_reaction(payload)
            return None

        if kind == "chat_persist":
            text, response = payload
            self._memory.add_chat_log("user", text)
            self._memory.add_chat_log("pet", str(response["response"]))
            self._memory.record_response_phrases(
                str(response.get("opener", "")),
                str(response.get("closer", "")),
            )
            self._persist_spoken_template(str(response["response"]), response)
            return None

        if kind == "alerts":
            telemetry = payload
            stats = self._memory.get_stats()
            if (
                float(stats.get("hunger", 100.0)) < 15.0
                and time.time() - self._last_alert_at.get("pet_hungry", 0.0) >= 30 * 60
            ):
                self._last_alert_at["pet_hungry"] = time.time()
                reaction = self._brain.hunger_complaint_reaction()
                self._memory.add_chat_log("system", reaction["message"])
                self._memory.record_notification("pet_hungry", "care")
                return reaction["message"]
            for alert in self._brain.proactive_alerts(telemetry, stats):
                if time.time() - self._last_alert_at.get(alert, 0.0) < 15 * 60:
                    continue
                self._last_alert_at[alert] = time.time()
                self._memory.add_chat_log("system", alert)
                self._memory.record_notification("pet", "alert")
                return alert
            return None

        if kind == "initial_activity":
            telemetry = payload
            self._memory.record_activity_switch(
                telemetry.activity,
                telemetry.detail,
                telemetry.sampled_at,
            )
            self._memory.record_activity_time(
                telemetry.activity,
                telemetry.detail,
                telemetry.app_source or telemetry.process_name,
                telemetry.sampled_at,
            )
            ritual = self._memory.record_launch_ritual(telemetry.sampled_at)
            if not ritual["kind"]:
                return None
            familiarity = self._memory.familiarity_summary()
            reaction = self._brain.startup_ritual_reaction(
                str(ritual["kind"]),
                int(ritual["days_absent"]),
                str(familiarity["bond_tier"]),
            )
            self._persist_pet_reaction(reaction)
            return reaction

        if kind == "track_activity":
            telemetry = payload
            self._memory.record_activity_time(
                telemetry.activity,
                telemetry.detail,
                telemetry.app_source or telemetry.process_name,
                telemetry.sampled_at,
            )
            return None

        if kind == "set_mode":
            mode, manual_override, sprint_seconds = payload
            self._memory.set_companion_mode(
                mode,
                manual_override,
                sprint_seconds,
            )
            return None

        if kind == "set_goal":
            self._memory.set_current_goal(str(payload))
            return None

        if kind == "complete_goal":
            self._memory.complete_current_goal()
            return None

        if kind == "finish_sprint":
            self._memory.finish_focus_sprint(completed=True)
            familiarity = self._memory.familiarity_summary()
            reaction = self._brain.focus_praise_reaction(
                str(payload.get("goal", "")),
                familiarity["familiarity_level"],
                familiarity["focus_streak"],
            )
            reaction["_familiarity_level"] = str(familiarity["familiarity_level"])
            reaction["_focus_streak"] = str(familiarity["focus_streak"])
            reaction["_days_known"] = str(familiarity["days_known"])
            self._persist_pet_reaction(reaction)
            return reaction

        if kind == "break_reminder":
            reaction = self._brain.break_reminder_reaction()
            self._persist_pet_reaction(reaction)
            return reaction

        if kind == "late_night_care":
            hour, activity = payload
            reaction = self._brain.late_night_care_reaction(hour, activity)
            self._persist_pet_reaction(reaction)
            return reaction

        if kind == "daily_recap_stats":
            summary = self._memory.daily_activity_summary()
            summary["bond_tier"] = self._memory.familiarity_summary()["bond_tier"]
            reaction = self._brain.daily_recap_reaction(summary)
            stats = self._memory.get_stats(persist_decay=False)
            reaction["message"] = (
                f'{reaction["message"]} | {self._format_recap_stats(stats)}'
            )
            self._persist_pet_reaction(reaction)
            return reaction

        raise ValueError(f"Unknown background task: {kind}")

    def _persist_pet_reaction(self, reaction: dict[str, str]) -> None:
        self._memory.add_chat_log("pet", reaction["message"])
        self._memory.record_response_phrases(
            reaction.get("opener", ""),
            reaction.get("closer", ""),
        )
        self._persist_spoken_template(reaction["message"], reaction)

    def _persist_spoken_template(
        self,
        message: str,
        metadata: dict[str, Any],
    ) -> None:
        record_history = getattr(self._memory, "record_spoken_template", None)
        if not callable(record_history):
            return
        template_id = str(metadata.get("_template_id") or "")
        if not template_id:
            template_id = BrainEngine._template_identifier("rendered", message)
        opener_prefix = str(
            metadata.get("_opener_prefix")
            or BrainEngine._opening_prefix(message)
        )
        record_history(template_id, message, opener_prefix)

    def stop(self) -> None:
        self._tasks.put((100, next(self._task_sequence), None))


class PetApp(QObject):
    """Connect UI, SQLite care state, local brain, and PC telemetry."""

    worker_result = pyqtSignal(int, str, object)
    worker_error = pyqtSignal(str)
    ALERT_COOLDOWN_SECONDS = 15 * 60
    HARDWARE_COOLDOWN_SECONDS = 3 * 60
    ACTIVITY_DEBOUNCE_SECONDS = 1.2
    ACTIVITY_ANTI_SPAM_SECONDS = 3.5
    CODING_HINT_STABILITY_SECONDS = 3.5
    REACTIVE_ALERT_COOLDOWN_SECONDS = 60.0
    LOW_BATTERY_ALERT_COOLDOWN_SECONDS = 15 * 60
    TAB_HOARDER_ALERT_COOLDOWN_SECONDS = 15 * 60
    TAB_HOARDER_TAB_THRESHOLD = 20
    TAB_HOARDER_BROWSER_MEMORY_MB = 2500.0
    AMBIENT_COMMENTARY_DELAYS = (25.0, 45.0, 75.0)
    NOTIFICATION_SPEECH_GAP_SECONDS = 12.0
    NOTIFICATION_APP_COOLDOWN_SECONDS = 45.0

    def __init__(self, application: QApplication) -> None:
        super().__init__()
        self.application = application
        self.pet_window = PetWindow("Pixel")
        self.tray_controller = TrayController(
            self.pet_window,
            resource_path("assets", "sprites", "idle.png"),
        )
        self.chat_bubble = ChatBubble(self.pet_window)
        self.pet_window.move(40, 100)
        self.pet_window.show()
        self.application.processEvents()

        self.memory = PetMemory()
        self._pet_stats = self.memory.get_stats(persist_decay=False)
        self._familiarity = self.memory.familiarity_summary()
        companion_state = self.memory.get_companion_state()
        self._mode = str(companion_state["mode"])
        self._mode_manual_override = bool(companion_state["manual_override"])
        self._current_goal = str(companion_state["current_goal"])
        self._goal_completed = bool(companion_state["goal_completed"])
        self._sprint_started_at = companion_state["sprint_started_at"]
        self._sprint_duration_seconds = companion_state["sprint_duration_seconds"]
        sprint_remaining = self._restored_sprint_remaining()
        self._sprint_deadline = (
            time.monotonic() + sprint_remaining
            if sprint_remaining is not None
            else None
        )
        self._mode_candidate_since: float | None = None
        self._coding_hint_shown = False
        self._chill_candidate_since: float | None = None
        self._perch_paused = False
        self._perching_enabled = False
        self._last_perch_signature: tuple[str, str, str, str] | None = None
        self._idle_since: float | None = None
        self._sleepy_wake_until = 0.0
        self._last_cursor_position = QCursor.pos()
        self._work_activity_since: float | None = None
        self._break_reminded = False
        self._last_late_night_date: date | None = None
        self._last_activity_tracking_at = 0.0
        self.pet_window.set_companion_status(
            self._mode,
            self._current_goal if not self._goal_completed else "",
            sprint_remaining,
        )
        self.pet_window.set_name(self._pet_stats["name"])
        self.monitor = SystemMonitor(interval_seconds=0.5, window_poll_interval_seconds=0.5)
        self.brain = BrainEngine()
        self.custom_lines = CustomLines(parent=self)
        self._apply_custom_lines(self.custom_lines.lines)
        self.custom_lines.data_changed.connect(self._apply_custom_lines)
        self.custom_lines.error_occurred.connect(self._handle_custom_lines_error)
        self.sound_effects = SoundEffects()
        self.pet_window.set_sound_effects_enabled(self.sound_effects.enabled)
        self.reminder_events = ReminderEventBridge()
        self.reminder_scheduler = ReminderScheduler(self.reminder_events.expired.emit)
        self.sensor_events = SensorEventBridge()
        self.notification_listener = WindowsNotificationListener(
            self.sensor_events.notification_received.emit,
            summary_callback=self.sensor_events.notification_summary.emit,
        )
        self._last_alert_at: dict[str, float] = {}
        self._pending_activity_reactions: list[tuple[str, dict[str, str]]] = []
        self._activity_debounce_deadline = 0.0
        self._reaction_generation = 0
        self._activity_request_signature: tuple[str, str, str, str] | None = None
        self._pending_activity_signature: tuple[str, str, str, str] | None = None
        self._last_activity_reaction_at = 0.0
        self._last_activity_cooldown_log_at = 0.0
        self._activity_waiting_for_bubble_logged = False
        self._last_reactive_alert_at: dict[str, float] = {}
        self._resource_alert_states = {"high_cpu": False, "high_ram": False}
        self._chat_generation = 0
        self._last_hardware_reaction_at: dict[str, float] = {}
        self._last_notification_reaction_at: dict[str, float] = {}
        self._last_notification_speech_at = 0.0
        self._pending_notifications: list[SystemNotification] = []
        self._activity_sprite_state: str | None = None
        self._current_mood = "bored"
        self._temporary_sprite_state: str | None = None
        self._pending_hardware_events: list[tuple[str, dict[str, Any]]] = []
        self._random = random.Random()

        queued = Qt.ConnectionType.QueuedConnection
        self.sensor_events.window_changed.connect(
            self._handle_window_change,
            queued,
        )
        self.sensor_events.telemetry_updated.connect(
            self._handle_telemetry_update,
            queued,
        )
        self.sensor_events.notification_received.connect(
            self._handle_system_notification,
            queued,
        )
        self.sensor_events.notification_summary.connect(
            self._handle_notification_summary,
            queued,
        )
        self.worker_result.connect(self._handle_worker_result, queued)
        self.worker_error.connect(self._handle_worker_error, queued)
        self.reminder_events.expired.connect(
            self._handle_reminder_expired,
            queued,
        )
        self.pet_window.action_requested.connect(self._perform_action)
        self.pet_window.autostart_requested.connect(
            self._handle_autostart_toggled
        )
        self.pet_window.mode_toggle_requested.connect(self._toggle_companion_mode)
        self.pet_window.goal_requested.connect(self._begin_goal_entry)
        self.pet_window.perching_requested.connect(self._set_perching_enabled)
        self.pet_window.dragged.connect(self._pause_auto_perching)
        self.pet_window.dodge_requested.connect(self.pet_window.dodge_bounce)
        self.pet_window.recap_requested.connect(self._request_daily_recap)
        self.pet_window.reset_position_requested.connect(self._reset_pet_position)
        self.pet_window.custom_lines_requested.connect(self._edit_custom_lines)
        self.pet_window.sound_effects_requested.connect(
            self._set_sound_effects_enabled
        )
        self.pet_window.ghost_mode_requested.connect(self._set_ghost_mode_enabled)
        self.pet_window.clicked.connect(self._handle_poke)
        self.pet_window.double_clicked.connect(self._toggle_chat)
        self.pet_window.position_changed.connect(self._reposition_bubble_if_visible)
        self.chat_bubble.message_submitted.connect(self._handle_chat)
        self.chat_bubble.goal_submitted.connect(self._set_goal_from_menu)

        self.reaction_worker = ReactionWorker(
            self.brain,
            self.memory,
            self.worker_result.emit,
            self.worker_error.emit,
            lambda token: (
                token == self._reaction_generation
                and self._activity_signature(self.monitor.latest_snapshot)
                == self._activity_request_signature
            ),
        )

        self.activity_debounce_timer = QTimer(self.pet_window)
        self.activity_debounce_timer.setSingleShot(True)
        self.activity_debounce_timer.timeout.connect(self._flush_activity_reactions)

        self.monitor.start(
            callback=self.sensor_events.telemetry_updated.emit,
            window_callback=self.sensor_events.window_changed.emit,
        )
        initial_telemetry = self.monitor.get_snapshot()
        self.pet_window.set_fullscreen_stealth(initial_telemetry.fullscreen)
        self._last_observed_activity = initial_telemetry.activity
        self._last_activity_signature = self._activity_signature(initial_telemetry)
        self._ambient_activity_signature = self._last_activity_signature
        self._ambient_commentary_count = 0
        self._last_perch_signature = self._activity_signature(initial_telemetry)
        self.reaction_worker.submit("initial_activity", 0, initial_telemetry)
        self._last_observed_late_night = initial_telemetry.late_night
        self._last_is_charging = initial_telemetry.is_charging
        self._last_unread_count = initial_telemetry.unread_notification_count
        self._resource_alert_states = {
            "high_cpu": initial_telemetry.cpu_percent > 80.0,
            "high_ram": initial_telemetry.ram_percent > 85.0,
        }
        initial_temperature = (
            initial_telemetry.cpu_temperature_c
            if initial_telemetry.cpu_temperature_c is not None
            else initial_telemetry.system_temperature_c
        )
        self._temperature_was_hot = (
            initial_temperature is not None and initial_temperature > 80.0
        )
        now = time.monotonic()
        self._last_activity_tracking_at = now
        if self._mode == "work" and initial_telemetry.broad_category == "focus_work":
            prior_work_start = companion_state["work_started_at"]
            elapsed_work = (
                max(0.0, time.time() - float(prior_work_start))
                if prior_work_start is not None
                else 0.0
            )
            self._work_activity_since = now - min(elapsed_work, 24 * 60 * 60)
        self._next_idle_daydream_at = now + self._random.uniform(360.0, 480.0)
        self._next_active_commentary_at = (
            now + self.AMBIENT_COMMENTARY_DELAYS[0]
        )
        self._position_bubble()
        self._sync_pet_state()

        self.state_timer = QTimer(self.pet_window)
        self.state_timer.setInterval(5000)
        self.state_timer.timeout.connect(self._refresh_state)
        self.state_timer.start()

        self.activity_timer = QTimer(self.pet_window)
        self.activity_timer.setInterval(500)
        self.activity_timer.timeout.connect(self._poll_reactive_events)
        self.activity_timer.start()

        self.alert_timer = QTimer(self.pet_window)
        self.alert_timer.setInterval(60_000)
        self.alert_timer.timeout.connect(self._check_alerts)
        self.alert_timer.start()
        if sys.platform == "win32":
            self.notification_listener.start()
        self.application.aboutToQuit.connect(self._stop_sensors)

        if self.brain.backend_error:
            print(f"Brain status: {self.brain.backend_error}", file=sys.stderr)

    def _stop_sensors(self) -> None:
        try:
            self.reminder_scheduler.stop()
            self.custom_lines.close()
            self.tray_controller.close()
            self.reaction_worker.stop()
            self.notification_listener.stop()
        finally:
            self.monitor.stop()

    def _position_bubble(self) -> None:
        sprite_position = self.pet_window.mapToGlobal(QPoint(56, 4))
        self.chat_bubble.position_near(sprite_position)

    def _reposition_bubble_if_visible(self) -> None:
        if self.chat_bubble.isVisible():
            self._position_bubble()

    def _current_telemetry(self) -> ActivitySnapshot:
        return self.monitor.get_snapshot()

    def _restored_sprint_remaining(self) -> int | None:
        if self._sprint_started_at is None or self._sprint_duration_seconds is None:
            return None
        elapsed = max(0.0, time.time() - float(self._sprint_started_at))
        return max(0, int(self._sprint_duration_seconds - elapsed))

    def _remaining_sprint_seconds(self) -> int | None:
        if self._sprint_deadline is None:
            return None
        return max(0, math.ceil(self._sprint_deadline - time.monotonic()))

    def _update_companion_status(self) -> None:
        self.pet_window.set_companion_status(
            self._mode,
            self._current_goal if not self._goal_completed else "",
            self._remaining_sprint_seconds(),
        )

    def _toggle_companion_mode(self) -> None:
        mode = "chill" if self._mode == "work" else "work"
        self._change_companion_mode(
            mode,
            manual_override=True,
            sprint_seconds=25 * 60 if mode == "work" else None,
        )

    def _change_companion_mode(
        self,
        mode: str,
        manual_override: bool,
        sprint_seconds: int | None,
        reaction: dict[str, str] | None = None,
    ) -> None:
        self._mode = mode
        self._mode_manual_override = manual_override
        self._sprint_started_at = time.time() if mode == "work" else None
        self._sprint_duration_seconds = sprint_seconds
        self._sprint_deadline = (
            time.monotonic() + sprint_seconds if sprint_seconds else None
        )
        self._mode_candidate_since = None
        self._coding_hint_shown = False
        self._chill_candidate_since = None
        if mode == "work":
            telemetry = self.monitor.latest_snapshot
            self._work_activity_since = (
                time.monotonic()
                if telemetry.broad_category == "focus_work"
                else None
            )
            self._break_reminded = False
        else:
            self._work_activity_since = None
            self._break_reminded = False
        self._update_companion_status()
        reaction = reaction or self.brain.mode_reaction(mode, self._current_goal)
        self._show_reaction(
            reaction,
            immediate=True,
            sound_effect="work_start" if mode == "work" else "bubble_pop",
        )
        self.reaction_worker.submit(
            "set_mode",
            0,
            (mode, manual_override, sprint_seconds),
        )
        self.reaction_worker.submit("persist_reaction", 0, reaction)

    def _set_goal_from_menu(self, goal: str) -> None:
        cleaned_goal = " ".join(goal.split())
        if len(cleaned_goal) > 160:
            self._show_reaction(
                {
                    "sprite": "sassy",
                    "mood": "annoyed",
                    "message": "Keep that goal to one short line—160 characters max. I have limited screen space.",
                },
                immediate=True,
            )
            return
        if cleaned_goal:
            self._current_goal = cleaned_goal
            self._goal_completed = False
            self._update_companion_status()
            reaction = {
                "sprite": "happy",
                "mood": "flustered",
                "message": f"Goal noted: “{cleaned_goal}.” I will not nag. Much.",
            }
            self.reaction_worker.submit("set_goal", 0, cleaned_goal)
            sound_effect = "bubble_pop"
        elif self._current_goal and not self._goal_completed:
            self._goal_completed = True
            self._sprint_started_at = None
            self._sprint_duration_seconds = None
            self._sprint_deadline = None
            reaction = self.brain.focus_praise_reaction(
                self._current_goal,
                self._familiarity["familiarity_level"],
                self._familiarity["focus_streak"],
                completed_goal=True,
            )
            self.reaction_worker.submit("complete_goal", 0)
            sound_effect = "goal_complete"
        else:
            return
        self._update_companion_status()
        self._show_reaction(
            reaction,
            immediate=True,
            sound_effect=sound_effect,
        )
        self.reaction_worker.submit("persist_reaction", 0, reaction)

    def _begin_goal_entry(self) -> None:
        self.chat_bubble.begin_goal_entry(self._current_goal)
        self._position_bubble()

    def _request_daily_recap(self) -> None:
        self.reaction_worker.submit("daily_recap_stats", 0)

    def _reset_pet_position(self) -> None:
        self._perch_paused = True
        self.pet_window.reset_position()

    def _update_companion_logic(
        self,
        telemetry: ActivitySnapshot,
        now: float,
    ) -> None:
        category = telemetry.broad_category
        if self._mode == "work" and category == "focus_work":
            if self._work_activity_since is None:
                self._work_activity_since = now
            if not self._break_reminded and now - self._work_activity_since >= 90 * 60:
                self._break_reminded = True
                self.reaction_worker.submit("break_reminder", 0)
        elif category == "idle":
            self._work_activity_since = None
            self._break_reminded = False

        remaining = self._remaining_sprint_seconds()
        if self._mode == "work" and remaining is not None and remaining <= 0:
            goal = self._current_goal
            self._sprint_started_at = None
            self._sprint_duration_seconds = None
            self._sprint_deadline = None
            self._update_companion_status()
            self.reaction_worker.submit(
                "finish_sprint",
                0,
                {"goal": goal},
            )

        today = date.today()
        if (
            self._mode == "chill"
            and telemetry.hour < 4
            and self._last_late_night_date != today
        ):
            self._last_late_night_date = today
            self.reaction_worker.submit(
                "late_night_care",
                0,
                (telemetry.hour, telemetry.activity.replace("_", " ")),
            )

        if self._mode_manual_override:
            self._mode_candidate_since = None
            self._coding_hint_shown = False
            self._chill_candidate_since = None
            self._update_companion_status()
            return

        focus_activities = {
            "coding",
            "terminal",
            "productivity",
            "github_work",
            "study_work",
            "creative_work",
        }
        if self._mode == "chill" and telemetry.activity in focus_activities:
            if self._mode_candidate_since is None:
                self._mode_candidate_since = now
            if self.monitor.latest_snapshot.activity not in focus_activities:
                self._mode_candidate_since = None
                self._coding_hint_shown = False
            elif (
                not self._coding_hint_shown
                and now - self._mode_candidate_since >= self.CODING_HINT_STABILITY_SECONDS
                and not self.chat_bubble.isVisible()
            ):
                hint = (
                    "Coding already? If you go on for 3 minutes I may switch to Work Mode. Purely for efficiency."
                    if telemetry.activity in {"coding", "terminal", "github_work"}
                    else "Working already? Stay focused for 3 minutes and I may switch to Work Mode. Purely for efficiency."
                )
                reaction = {
                    "sprite": "sassy",
                    "mood": "smug",
                    "message": hint,
                }
                self._coding_hint_shown = True
                self._show_reaction(reaction, immediate=True)
                self.reaction_worker.submit("persist_reaction", 0, reaction)
            if (
                self._mode_candidate_since is not None
                and now - self._mode_candidate_since >= 3 * 60
            ):
                auto_reaction = {
                    "sprite": "sassy",
                    "mood": "smug",
                    "message": "Three minutes on the job? Fine, switching to open-ended Work Mode. I was not impressed or anything.",
                }
                self._change_companion_mode(
                    "work",
                    manual_override=False,
                    sprint_seconds=None,
                    reaction=auto_reaction,
                )
        else:
            self._mode_candidate_since = None
            self._coding_hint_shown = False

        if (
            self._mode == "work"
            and self._sprint_deadline is None
            and category in {"entertainment_browsing", "gaming", "idle"}
        ):
            self._chill_candidate_since = self._chill_candidate_since or now
            if now - self._chill_candidate_since >= 10 * 60:
                self._change_companion_mode(
                    "chill",
                    manual_override=False,
                    sprint_seconds=None,
                )
                return
        else:
            self._chill_candidate_since = None

        self._update_companion_status()

    def _track_activity_if_due(self, telemetry: ActivitySnapshot, now: float) -> None:
        if now - self._last_activity_tracking_at < 15.0:
            return
        self._last_activity_tracking_at = now
        self.reaction_worker.submit("track_activity", 0, telemetry)

    def _toggle_chat(self) -> None:
        if self.chat_bubble.isVisible() and self.chat_bubble.is_chat_mode:
            self.chat_bubble.hide_immediately()
            return
        self._position_bubble()
        self.chat_bubble.show_for_chat()

    def _show_reaction(
        self,
        reaction: dict[str, str],
        transient: bool = False,
        immediate: bool = False,
        sound_effect: str | None = "bubble_pop",
        sound_mood: str | None = None,
    ) -> None:
        mood = reaction.get("mood", self._current_mood)
        if mood in self.pet_window.MOOD_STATES:
            self._current_mood = mood
            self.pet_window.set_mood(mood)
            self.chat_bubble.set_mood(mood)
        if transient:
            self._set_temporary_sprite(reaction["sprite"])
        else:
            self.pet_window.set_state(reaction["sprite"])
        message = reaction["message"]
        print(
            f"[PET-DEBUG] Displayed: {message[:100]!r} "
            f"(immediate={immediate})",
            flush=True,
        )
        self.chat_bubble.show_message(message, immediate=immediate)
        self._position_bubble()
        if sound_effect is not None:
            self.sound_effects.play(sound_effect, mood=sound_mood)

    def _set_temporary_sprite(self, state: str) -> None:
        self._temporary_sprite_state = state
        self.pet_window.set_state(state)
        QTimer.singleShot(2500, lambda expected=state: self._clear_temporary_sprite(expected))

    def _clear_temporary_sprite(self, expected_state: str) -> None:
        if self._temporary_sprite_state == expected_state:
            self._temporary_sprite_state = None
            self._sync_pet_state()

    def _sync_pet_state(self) -> None:
        stats = self._pet_stats
        self.pet_window.set_name(stats["name"])
        if self._temporary_sprite_state is not None:
            state = self._temporary_sprite_state
        elif self._activity_sprite_state is not None:
            state = self._activity_sprite_state
        elif stats["hunger"] < 15:
            state = "hungry"
        elif stats["energy"] <= 25:
            state = "sleepy"
        elif self._current_mood in self.pet_window.MOOD_STATES:
            self.pet_window.set_mood(self._current_mood)
            return
        elif stats["happiness"] < 30:
            state = "sassy"
        elif stats["happiness"] >= 70:
            state = "happy"
        else:
            state = "idle"
        self.pet_window.set_state(state)

    @staticmethod
    def _activity_key(telemetry: Telemetry) -> str:
        if telemetry.activity == "coding" and telemetry.late_night:
            return "coding_late_night"
        return telemetry.activity

    def _poll_reactive_events(self) -> None:
        telemetry = self.monitor.get_snapshot()
        now = time.monotonic()
        self._update_animation_context(telemetry, now)
        self._update_perching(telemetry)
        self._track_activity_if_due(telemetry, now)
        self._update_companion_logic(telemetry, now)
        if self._activity_signature(telemetry) != self._last_activity_signature:
            self._check_activity(telemetry)
        if self._check_late_night_transition():
            return
        if self._flush_activity_reactions():
            return
        if self._flush_notification_reactions():
            return
        if self._check_hardware_events():
            return
        self._check_idle_daydream(telemetry)

    def _handle_window_change(self, _event: WindowChangeEvent) -> None:
        self._handle_telemetry_update(self.monitor.get_snapshot())

    @pyqtSlot(object)
    def _handle_telemetry_update(self, telemetry: ActivitySnapshot) -> None:
        self.pet_window.set_fullscreen_stealth(telemetry.fullscreen)
        if self._activity_signature(telemetry) != self._last_activity_signature:
            self._check_activity(telemetry)
        self._check_reactive_alerts(telemetry)

    @pyqtSlot(int, object)
    def _handle_notification_summary(
        self,
        unread_count: int,
        notification_apps: tuple[str, ...],
    ) -> None:
        self.monitor.update_notification_summary(
            unread_count,
            notification_apps,
        )

    def _check_reactive_alerts(self, telemetry: ActivitySnapshot) -> None:
        now = time.monotonic()
        unread = telemetry.unread_notification_count
        if unread > self._last_unread_count:
            self.pet_window.sprite.pop_alert()
            if now - self._last_reactive_alert_at.get("notifications", 0.0) >= (
                self.REACTIVE_ALERT_COOLDOWN_SECONDS
            ):
                self._last_reactive_alert_at["notifications"] = now
                self.reaction_worker.submit("notification_count", 0, unread)
        self._last_unread_count = unread

        thresholds = {
            "high_cpu": telemetry.cpu_percent > 80.0,
            "high_ram": telemetry.ram_percent > 85.0,
        }
        for event, is_high in thresholds.items():
            crossed = is_high and not self._resource_alert_states[event]
            self._resource_alert_states[event] = is_high
            if crossed and now - self._last_reactive_alert_at.get(event, 0.0) >= (
                self.REACTIVE_ALERT_COOLDOWN_SECONDS
            ):
                self._last_reactive_alert_at[event] = now
                self.reaction_worker.submit(
                    "hardware",
                    0,
                    (event, telemetry.as_dict()),
                )

        if (
            telemetry.battery_percent is not None
            and telemetry.battery_percent < 20.0
            and telemetry.is_charging is False
            and now - self._last_reactive_alert_at.get("low_battery", 0.0)
            >= self.LOW_BATTERY_ALERT_COOLDOWN_SECONDS
        ):
            self._last_reactive_alert_at["low_battery"] = now
            self.reaction_worker.submit(
                "hardware",
                0,
                ("low_battery", telemetry.as_dict()),
            )

        idle_or_distracted = telemetry.broad_category in {
            "idle",
            "entertainment_browsing",
            "gaming",
        }
        has_excessive_tabs = telemetry.tab_count >= self.TAB_HOARDER_TAB_THRESHOLD
        has_excessive_browser_memory = (
            telemetry.browser_memory_mb >= self.TAB_HOARDER_BROWSER_MEMORY_MB
        )
        if (
            idle_or_distracted
            and (has_excessive_tabs or has_excessive_browser_memory)
            and now - self._last_reactive_alert_at.get("tab_hoarder", 0.0)
            >= self.TAB_HOARDER_ALERT_COOLDOWN_SECONDS
        ):
            self._last_reactive_alert_at["tab_hoarder"] = now
            self.reaction_worker.submit(
                "hardware",
                0,
                ("tab_hoarder", telemetry.as_dict()),
            )

    @staticmethod
    def _activity_signature(
        telemetry: ActivitySnapshot,
    ) -> tuple[str, str, str, str]:
        return telemetry.activity_signature

    def _check_activity(self, telemetry: ActivitySnapshot) -> bool:
        activity_changed = telemetry.activity != self._last_observed_activity
        activity_signature = self._activity_signature(telemetry)
        content_changed = activity_signature != self._last_activity_signature
        if not content_changed:
            return False
        print(
            f"[PET-DEBUG] Activity changed: {activity_signature!r}; "
            f"debounce={self.ACTIVITY_DEBOUNCE_SECONDS:.1f}s",
            flush=True,
        )
        entered_late_night_coding = (
            telemetry.activity == "coding"
            and telemetry.late_night
            and not self._last_observed_late_night
        )
        self._last_observed_activity = telemetry.activity
        self._last_activity_signature = activity_signature
        self._ambient_activity_signature = activity_signature
        self._ambient_commentary_count = 0
        self._last_observed_late_night = telemetry.late_night
        notifications: list[str] = []
        if entered_late_night_coding:
            notifications.append("alert")
        if activity_changed and telemetry.activity != "other":
            notifications.append("activity_change")
        elif telemetry.activity != "other":
            notifications.append("window_change")

        self._activity_sprite_state = None
        self._pending_activity_signature = activity_signature
        self._next_active_commentary_at = (
            time.monotonic() + self.AMBIENT_COMMENTARY_DELAYS[0]
        )
        self._queue_activity_reaction(
            f"{self._activity_key(telemetry)}:{telemetry.detail[:48]}",
            {},
            record_switch=True,
            notifications=notifications,
        )

        return self._flush_activity_reactions()

    def _check_late_night_transition(self) -> bool:
        telemetry = self.monitor.get_snapshot()
        entered_late_night_coding = (
            telemetry.activity == "coding"
            and telemetry.late_night
            and not self._last_observed_late_night
        )
        left_late_night_coding = (
            telemetry.activity == "coding"
            and not telemetry.late_night
            and self._last_observed_late_night
        )
        self._last_observed_late_night = telemetry.late_night
        if entered_late_night_coding:
            self._queue_activity_reaction(
                "coding_late_night",
                {},
                notifications=["alert"],
            )
        elif left_late_night_coding:
            self._queue_activity_reaction("coding_daytime", {})
        return self._flush_activity_reactions()

    def _handle_system_notification(self, event: SystemNotification) -> None:
        if time.monotonic() - self._last_notification_reaction_at.get(event.source, 0.0) < (
            self.NOTIFICATION_APP_COOLDOWN_SECONDS
        ):
            return
        if any(item.source == event.source for item in self._pending_notifications):
            return
        if len(self._pending_notifications) >= 12:
            self._pending_notifications.pop(0)
        self._pending_notifications.append(event)

    def _flush_notification_reactions(self) -> bool:
        if not self._pending_notifications or self.chat_bubble.isVisible():
            return False
        now = time.monotonic()
        if now - self._last_notification_speech_at < self.NOTIFICATION_SPEECH_GAP_SECONDS:
            return False
        event = self._pending_notifications.pop(0)
        self._last_notification_speech_at = now
        self._last_notification_reaction_at[event.source] = now
        self.reaction_worker.submit("notification", 0, event)
        return True

    @pyqtSlot(int, str, object)
    def _handle_worker_result(self, token: int, kind: str, result: object) -> None:
        if result is None:
            if kind in {"activity", "ambient", "poke"}:
                print(f"[PET-DEBUG] Skipped {kind} reaction: generator returned no result.")
            return
        if kind == "initial_activity":
            self._show_reaction(result, immediate=True)
            return
        if kind == "activity":
            if (
                token != self._reaction_generation
                or self._activity_signature(self.monitor.get_snapshot())
                != self._activity_request_signature
            ):
                print(
                    "[PET-DEBUG] Skipped stale activity reaction "
                    f"(token={token}, current={self._reaction_generation}).",
                    flush=True,
                )
                return
            print("[PET-DEBUG] Activity reaction generated.", flush=True)
            self._activity_sprite_state = result["sprite"]
            sound_effect = result.pop("_sound_effect", "bubble_pop")
            if (
                self._mode == "work"
                and self.monitor.latest_snapshot.activity
                in {"youtube_video", "pinterest", "social_media", "gaming"}
            ):
                self.pet_window.sprite.pop_alert()
            self._show_reaction(result, sound_effect=sound_effect)
            return
        if kind in {
            "notification",
            "hardware",
            "idle",
            "ambient",
            "poke",
            "notification_count",
            "finish_sprint",
            "break_reminder",
            "late_night_care",
            "daily_recap_stats",
            "reminder_expired",
        }:
            print(f"[PET-DEBUG] Generated background reaction: {kind}.", flush=True)
            if kind == "notification_count":
                self.pet_window.sprite.pop_alert()
            sound_effect = result.pop("_sound_effect", "bubble_pop")
            if kind in {"finish_sprint", "reminder_expired"}:
                sound_effect = "timer_alert"
            if kind == "finish_sprint":
                self._familiarity.update(
                    {
                        "familiarity_level": result.get("_familiarity_level", "new"),
                        "focus_streak": int(result.get("_focus_streak", "0")),
                        "days_known": int(result.get("_days_known", "0")),
                    }
                )
            if kind in {"ambient", "poke"}:
                context_signature = result.pop("_context_signature", "")
                live_signature = repr(
                    self._activity_signature(self.monitor.latest_snapshot)
                )
                if context_signature != live_signature:
                    if kind == "poke":
                        self.reaction_worker.submit(
                            "poke",
                            0,
                            self.monitor.latest_snapshot,
                        )
                    return
            self._show_reaction(
                result,
                transient=kind != "activity",
                sound_effect=sound_effect,
            )
            return
        if kind == "chat":
            if token != self._chat_generation:
                return
            self._pet_stats = result["pet_stats"]
            mood = result.get("mood", "bored")
            if mood in self.pet_window.MOOD_STATES:
                self._current_mood = str(mood)
                self.pet_window.set_mood(str(mood))
                self.chat_bubble.set_mood(str(mood))
            if result.get("sprite") in {"happy", "sleepy", "hungry", "sassy", "idle"}:
                self._set_temporary_sprite(str(result["sprite"]))
            reaction = {
                "message": str(result["response"]),
                "mood": str(mood),
                "sprite": str(result.get("sprite", "idle")),
            }
            self._show_reaction(reaction, immediate=True)
            self._sync_pet_state()
            return
        if kind == "action":
            self._pet_stats = result["stats"]
            self._sync_pet_state()
            return
        if kind == "stats":
            self._pet_stats = result["stats"]
            self._sync_pet_state()
            return
        if kind == "alerts":
            self.chat_bubble.show_message(str(result))
            self._position_bubble()

    @pyqtSlot(str)
    def _handle_worker_error(self, message: str) -> None:
        print(f"[PET-DEBUG] {message}", file=sys.stderr, flush=True)

    def _queue_activity_reaction(
        self,
        key: str,
        reaction: dict[str, str],
        record_switch: bool = False,
        notifications: list[str] | None = None,
    ) -> None:
        self._pending_activity_reactions[:] = [(key, reaction)]
        self._pending_activity_record_switch = record_switch
        self._pending_activity_notifications = list(notifications or ())
        self._reaction_generation += 1
        self._activity_debounce_deadline = time.monotonic() + self.ACTIVITY_DEBOUNCE_SECONDS
        timer = getattr(self, "activity_debounce_timer", None)
        if timer is not None:
            timer.start(round(self.ACTIVITY_DEBOUNCE_SECONDS * 1000))

    def _flush_activity_reactions(self) -> bool:
        if not self._pending_activity_reactions:
            return False
        if self.chat_bubble.isVisible():
            if not self._activity_waiting_for_bubble_logged:
                print(
                    "[PET-DEBUG] Activity reaction pending until the current bubble closes.",
                    flush=True,
                )
                self._activity_waiting_for_bubble_logged = True
            return False
        self._activity_waiting_for_bubble_logged = False
        now = time.monotonic()
        if now < self._activity_debounce_deadline:
            return False
        anti_spam_remaining = self.ACTIVITY_ANTI_SPAM_SECONDS - (
            now - self._last_activity_reaction_at
        )
        if anti_spam_remaining > 0:
            last_log_at = getattr(self, "_last_activity_cooldown_log_at", 0.0)
            if now - last_log_at >= 1.0:
                print(
                    f"[PET-DEBUG] Delaying activity reaction for "
                    f"{anti_spam_remaining:.2f}s anti-spam cooldown.",
                    flush=True,
                )
                self._last_activity_cooldown_log_at = now
            self._activity_debounce_deadline = now + anti_spam_remaining
            timer = getattr(self, "activity_debounce_timer", None)
            if timer is not None:
                timer.start(max(1, math.ceil(anti_spam_remaining * 1000)))
            return False
        telemetry = self.monitor.get_snapshot()
        live_signature = self._activity_signature(telemetry)
        if live_signature != self._pending_activity_signature:
            print(
                "[PET-DEBUG] Skipped activity reaction: live signature changed "
                "before dispatch.",
                flush=True,
            )
            return False

        key, _ = self._pending_activity_reactions[-1]
        focus_distraction = (
            self._mode == "work"
            and telemetry.activity
            in {"youtube_video", "pinterest", "social_media", "gaming"}
        )
        self._pending_activity_reactions.clear()
        self._last_observed_activity = telemetry.activity
        self._last_activity_signature = live_signature
        self._last_observed_late_night = telemetry.late_night
        self._activity_request_signature = live_signature
        self._last_activity_reaction_at = now
        print(
            f"[PET-DEBUG] Dispatching activity reaction: {key!r}.",
            flush=True,
        )
        self.reaction_worker.submit(
            "activity",
            self._reaction_generation,
            {
                "key": key,
                "telemetry": telemetry,
                "record_switch": self._pending_activity_record_switch,
                "notifications": tuple(self._pending_activity_notifications),
                "focus_distraction": focus_distraction,
                "chill_mode": self._mode == "chill",
                "goal": self._current_goal,
                "remaining_seconds": self._remaining_sprint_seconds(),
            },
        )
        self._pending_activity_record_switch = False
        self._pending_activity_notifications = []
        return True

    def _check_hardware_events(self) -> bool:
        telemetry = self.monitor.get_snapshot()
        values = telemetry.as_dict()
        current_temperature = (
            telemetry.cpu_temperature_c
            if telemetry.cpu_temperature_c is not None
            else telemetry.system_temperature_c
        )
        current_temperature_hot = (
            current_temperature is not None and current_temperature > 80.0
        )
        events: list[str] = []
        if current_temperature_hot and not self._temperature_was_hot:
            events.append("hot_temperature")
        self._temperature_was_hot = current_temperature_hot

        if telemetry.is_charging is not None:
            if self._last_is_charging is not None and telemetry.is_charging != self._last_is_charging:
                events.append("charger_plugged" if telemetry.is_charging else "charger_unplugged")
            self._last_is_charging = telemetry.is_charging

        for event in events:
            if not any(
                pending_event == event
                for pending_event, _ in self._pending_hardware_events
            ):
                self._pending_hardware_events.append((event, values))
        if self.chat_bubble.isVisible():
            return False

        now = time.time()
        for index, (event, event_telemetry) in enumerate(self._pending_hardware_events):
            last_seen = self._last_hardware_reaction_at.get(event, 0.0)
            if now - last_seen < self.HARDWARE_COOLDOWN_SECONDS:
                continue
            worker_telemetry: Any = event_telemetry
            self._pending_hardware_events.pop(index)
            self._last_hardware_reaction_at[event] = now
            self.reaction_worker.submit(
                "hardware",
                0,
                (event, worker_telemetry),
            )
            return True
        return False

    def _check_idle_daydream(self, telemetry: ActivitySnapshot) -> None:
        if telemetry.fullscreen is True:
            return
        now = time.monotonic()
        if telemetry.activity != "other":
            signature = self._activity_signature(telemetry)
            if getattr(self, "_ambient_activity_signature", None) != signature:
                self._ambient_activity_signature = signature
                self._ambient_commentary_count = 0
                self._next_active_commentary_at = (
                    now + self.AMBIENT_COMMENTARY_DELAYS[0]
                )
            if now < self._next_active_commentary_at:
                return
            if self.chat_bubble.isVisible() or self._pending_activity_reactions:
                return
            self.reaction_worker.submit("ambient", 0, telemetry)
            self._ambient_commentary_count += 1
            delay_index = min(
                self._ambient_commentary_count,
                len(self.AMBIENT_COMMENTARY_DELAYS) - 1,
            )
            self._next_active_commentary_at = (
                now + self.AMBIENT_COMMENTARY_DELAYS[delay_index]
            )
            return
        if now < self._next_idle_daydream_at:
            return
        self._next_idle_daydream_at = now + self._random.uniform(360.0, 480.0)
        if self._random.random() >= 0.25:
            return
        if self.chat_bubble.isVisible() or self._pending_activity_reactions:
            return
        self.reaction_worker.submit("idle", 0)

    def _refresh_state(self) -> None:
        self._sync_pet_state()
        if self.chat_bubble.isVisible():
            self._position_bubble()

    def _perform_action(self, action: str) -> None:
        self._reaction_generation += 1
        self._pending_activity_reactions.clear()
        self.activity_debounce_timer.stop()
        started = time.perf_counter()
        reaction = self.brain.action_reaction(action)
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(
            f"[PET-DEBUG] Triggered: {action}; generated synchronously "
            f"in {elapsed_ms:.2f}ms.",
            flush=True,
        )
        previous_level = int(self._pet_stats["level"])
        self._pet_stats = self.memory.preview_action(self._pet_stats, action)
        if self._pet_stats["level"] > previous_level:
            reaction["message"] += f" Level up! I am now level {self._pet_stats['level']}."
        self._sync_pet_state()
        sound_effect = {
            "feed": "feed",
            "pet": "pet",
            "head_rub": "pet",
            "play": "pet",
        }.get(action, "bubble_pop")
        if action == "feed":
            self.pet_window.sprite.start_snack_animation()
        self._show_reaction(
            reaction,
            immediate=True,
            sound_effect=sound_effect,
        )
        self.reaction_worker.submit(
            "action",
            0,
            (action, reaction),
        )

    def _handle_poke(self) -> None:
        self._reaction_generation += 1
        self._pending_activity_reactions.clear()
        self.activity_debounce_timer.stop()
        snapshot = self.monitor.latest_snapshot
        self.pet_window.wake()
        started = time.perf_counter()
        reaction = self.brain.poke_reaction(snapshot)
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(
            f"[PET-DEBUG] Triggered: poke; generated synchronously "
            f"in {elapsed_ms:.2f}ms.",
            flush=True,
        )
        self._show_reaction(
            reaction,
            transient=True,
            immediate=True,
            sound_effect="poke",
            sound_mood=reaction.get("mood"),
        )
        self.reaction_worker.submit("persist_reaction", 0, reaction)

    def _pause_auto_perching(self) -> None:
        self._perch_paused = True

    def _set_perching_enabled(self, enabled: bool) -> None:
        self._perching_enabled = enabled
        self.pet_window.set_perching_enabled(enabled)
        if enabled:
            self._perch_paused = False
            self._update_perching(self.monitor.latest_snapshot)

    def _update_animation_context(
        self,
        telemetry: ActivitySnapshot,
        now: float,
    ) -> None:
        if telemetry.activity == "idle_desktop":
            if self._idle_since is None:
                self._idle_since = now
        else:
            self._idle_since = None

        cursor_position = QCursor.pos()
        if cursor_position != self._last_cursor_position:
            self._last_cursor_position = cursor_position
            self._sleepy_wake_until = now + 20.0
            if self.pet_window.sprite._sleepy_idle:
                self.pet_window.wake()

        late_night_chill = self._mode == "chill" and telemetry.late_night
        idle_chill = (
            self._mode == "chill"
            and self._idle_since is not None
            and now - self._idle_since >= 180.0
        )
        sleepy_idle = (
            (late_night_chill or idle_chill)
            and now >= self._sleepy_wake_until
        )
        media_state = telemetry.media_state.casefold()
        music_playing = (
            telemetry.activity in {"youtube_music", "spotify"}
            and media_state == "playing"
        )
        stress_warning = (
            telemetry.ram_percent > 85.0
            or (
                telemetry.battery_percent is not None
                and telemetry.battery_percent < 20.0
            )
        )
        self.pet_window.set_animation_context(
            telemetry.activity,
            music_playing,
            sleepy_idle,
            stress_warning,
            self._mode == "chill",
        )

    def _update_perching(self, telemetry: ActivitySnapshot) -> None:
        signature = self._activity_signature(telemetry)
        if self._last_perch_signature is not None and signature != self._last_perch_signature:
            self._perch_paused = False
        self._last_perch_signature = signature
        self.pet_window.ensure_on_screen()
        if not self._perching_enabled or self._perch_paused:
            return

        bounds = telemetry.foreground_bounds
        screen_point = (
            QPoint((bounds[0] + bounds[2]) // 2, (bounds[1] + bounds[3]) // 2)
            if bounds is not None
            else self.pet_window.frameGeometry().center()
        )
        screen = QApplication.screenAt(screen_point) or QApplication.primaryScreen()
        if screen is None:
            return
        geometry = screen.geometry()
        screen_rect = (
            geometry.left(),
            geometry.top(),
            geometry.left() + geometry.width(),
            geometry.top() + geometry.height(),
        )
        target = compute_perch_target(
            telemetry.activity,
            bounds,
            telemetry.taskbar_bounds,
            screen_rect,
            self.pet_window.width(),
            self.pet_window.height(),
            telemetry.fullscreen,
        )
        if target is not None:
            self.pet_window.glide_to(QPoint(*target))

    def _handle_autostart_toggled(self, enabled: bool) -> None:
        try:
            changed = enable_autostart() if enabled else disable_autostart()
        except OSError as error:
            print(
                f"[PET-DEBUG] Could not update Windows startup setting: {error}",
                file=sys.stderr,
                flush=True,
            )
            self.pet_window.set_autostart_enabled(not enabled)
            reaction = {
                "sprite": "sassy",
                "mood": "annoyed",
                "message": "I couldn't change the Windows startup setting. Check the registry, okay?",
            }
        else:
            if not changed:
                self.pet_window.set_autostart_enabled(False)
                reaction = {
                    "sprite": "sassy",
                    "mood": "annoyed",
                    "message": "That startup switch only works on Windows. Obviously.",
                }
            elif enabled:
                reaction = {
                    "sprite": "sassy",
                    "mood": "smug",
                    "message": "I'll start with Windows. Not because I missed you; I'm just keeping an eye on you.",
                }
            else:
                reaction = {
                    "sprite": "sassy",
                    "mood": "annoyed",
                    "message": "Fine, I won't start with Windows. I wasn't waiting for you anyway.",
                }

        self._show_reaction(reaction, immediate=True)
        self.reaction_worker.submit("persist_reaction", 0, reaction)

    def _handle_chat(self, text: str) -> None:
        self._reaction_generation += 1
        self._pending_activity_reactions.clear()
        self.activity_debounce_timer.stop()
        self._chat_generation += 1
        try:
            reminder = parse_reminder_request(text)
        except ValueError:
            self._show_reaction(
                {
                    "message": "That timer is too long. Pick something within a week, human.",
                    "mood": "annoyed",
                    "sprite": "sassy",
                },
                immediate=True,
            )
            return
        if reminder is not None:
            self.reminder_scheduler.schedule(reminder)
        telemetry = self.monitor.latest_snapshot.as_dict()
        self.reaction_worker.submit("chat", self._chat_generation, (text, telemetry))

    def _handle_reminder_expired(self, message: str) -> None:
        self.reaction_worker.submit("reminder_expired", 0, message)

    def _set_sound_effects_enabled(self, enabled: bool) -> None:
        self.sound_effects.set_enabled(enabled)
        self.pet_window.set_sound_effects_enabled(enabled)

    def _set_ghost_mode_enabled(self, enabled: bool) -> None:
        self.pet_window.set_ghost_mode_enabled(enabled)

    def _apply_custom_lines(self, data: dict[str, Any]) -> None:
        self.brain.set_custom_lines(data)
        self.monitor.set_site_categories(data.get("site_categories", {}))

    def _edit_custom_lines(self) -> None:
        opened = QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self.custom_lines.path))
        )
        if not opened:
            print(
                f"[PET-DEBUG] Could not open custom lines file: {self.custom_lines.path}",
                file=sys.stderr,
                flush=True,
            )

    @staticmethod
    def _handle_custom_lines_error(message: str) -> None:
        print(f"[PET-DEBUG] {message}", file=sys.stderr, flush=True)

    def _check_alerts(self) -> None:
        self.reaction_worker.submit("alerts", 0, self.monitor.get_snapshot().as_dict())


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("Retro Desktop Pet")
    application.setQuitOnLastWindowClosed(False)
    try:
        sync_autostart_path()
    except OSError as error:
        print(
            f"[PET-DEBUG] Could not synchronize Windows startup path: {error}",
            file=sys.stderr,
            flush=True,
        )
    assets = resource_path("assets", "sprites")
    if not assets.is_dir():
        raise FileNotFoundError(
            f"Sprites not found at {assets}. Run assets/generate_sprites.py first."
        )
    controller = PetApp(application)
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())

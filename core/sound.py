"""Cached, procedural retro sound profiles with non-blocking Windows playback."""

from __future__ import annotations

import math
import queue
import random
import struct
import sys
import threading
import time
import wave
from io import BytesIO

from PyQt6.QtCore import QSettings

_PLAYBACK_QUEUE: queue.Queue[tuple[bytes, float]] = queue.Queue(maxsize=8)
_PLAYBACK_THREAD: threading.Thread | None = None
_PLAYBACK_LOCK = threading.Lock()


class SoundEffects:
    """Pre-render seven expressive 8-bit profiles and play them asynchronously."""

    SAMPLE_RATE = 22050
    EFFECTS = (
        "bubble_pop",
        "feed",
        "pet",
        "poke",
        "work_start",
        "goal_complete",
        "timer_alert",
    )
    _ALIASES = {"pet_chirp": "pet"}
    _NOTE_FREQUENCIES = {
        "C5": 523.25,
        "E5": 659.25,
        "G5": 783.99,
        "A5": 880.0,
        "C6": 1046.5,
    }

    def __init__(self, settings: QSettings | None = None) -> None:
        self._settings = settings or QSettings("RetroDeskPet", "RetroDeskPet")
        rendered = {
            "bubble_pop": self._render_profile("bubble_pop", self.SAMPLE_RATE),
            "feed": self._render_profile("feed", self.SAMPLE_RATE),
            "pet": self._render_profile("pet", self.SAMPLE_RATE),
            "poke": self._render_profile("poke", self.SAMPLE_RATE),
            "poke_annoyed": self._render_profile(
                "poke_annoyed",
                self.SAMPLE_RATE,
            ),
            "work_start": self._render_profile("work_start", self.SAMPLE_RATE),
            "goal_complete": self._render_profile(
                "goal_complete",
                self.SAMPLE_RATE,
            ),
            "timer_alert": self._render_profile("timer_alert", self.SAMPLE_RATE),
        }
        self._buffers = {
            name: self._to_wav(samples, self.SAMPLE_RATE)
            for name, samples in rendered.items()
        }
        self._durations = {
            name: len(samples) / self.SAMPLE_RATE
            for name, samples in rendered.items()
        }

    @property
    def enabled(self) -> bool:
        return self._settings.value("sound_effects_enabled", True, type=bool)

    @property
    def cached_effects(self) -> tuple[str, ...]:
        return self.EFFECTS

    def set_enabled(self, enabled: bool) -> None:
        self._settings.setValue("sound_effects_enabled", bool(enabled))
        self._settings.sync()

    def buffer(self, effect: str, mood: str | None = None) -> bytes:
        """Return a cached profile buffer without synthesizing during playback."""
        name = self._buffer_name(effect, mood)
        try:
            return self._buffers[name]
        except KeyError as error:
            raise ValueError(f"Unknown sound effect: {effect}") from error

    @classmethod
    def synthesize(
        cls,
        effect: str,
        sample_rate: int = SAMPLE_RATE,
        mood: str | None = None,
    ) -> bytes:
        """Render a WAV profile on demand, primarily for tools and tests."""
        if sample_rate < 8000 or sample_rate > 96000:
            raise ValueError("sample_rate must be between 8000 and 96000 Hz.")
        name = cls._buffer_name(effect, mood)
        return cls._to_wav(cls._render_profile(name, sample_rate), sample_rate)

    @classmethod
    def _buffer_name(cls, effect: str, mood: str | None = None) -> str:
        name = cls._ALIASES.get(effect, effect)
        if name == "poke" and mood in {"annoyed", "judging"}:
            return "poke_annoyed"
        return name

    @classmethod
    def _render_profile(cls, effect: str, sample_rate: int) -> list[float]:
        def tone(
            start_hz: float,
            end_hz: float,
            duration: float,
            waveform: str = "pulse",
            amplitude: float = 0.16,
            attack: float = 0.006,
            decay: str = "exponential",
        ) -> list[float]:
            return cls._tone_samples(
                start_hz,
                end_hz,
                duration,
                sample_rate,
                waveform,
                amplitude,
                attack,
                decay,
            )

        def noise(duration: float, amplitude: float, seed: int) -> list[float]:
            return cls._noise_samples(
                duration,
                sample_rate,
                amplitude,
                seed,
            )

        def mixed(*voices: list[float]) -> list[float]:
            return cls._mix(voices)

        def sequence(
            parts: list[tuple[list[float], float]],
        ) -> list[float]:
            return cls._sequence(parts, sample_rate)

        if effect == "bubble_pop":
            # A quiet, hollow pop: warm triangle underneath a brighter pulse.
            return mixed(
                tone(480, 820, 0.045, "triangle", 0.075, 0.004),
                tone(480, 820, 0.045, "pulse", 0.026, 0.004),
            )
        if effect == "feed":
            crunch_one = mixed(
                noise(0.034, 0.17, 143),
                tone(145, 105, 0.034, "pulse", 0.09, 0.002, "linear"),
            )
            crunch_two = mixed(
                noise(0.032, 0.14, 287),
                tone(205, 150, 0.032, "pulse", 0.08, 0.002, "linear"),
            )
            return sequence(
                [
                    (crunch_one, 0.018),
                    (crunch_two, 0.025),
                    (tone(523.25, 523.25, 0.075, "pulse", 0.13), 0.018),
                    (tone(783.99, 783.99, 0.095, "pulse", 0.13), 0.0),
                ]
            )
        if effect == "pet":
            notes = (329.63, 415.30, 493.88, 659.25)
            return sequence(
                [
                    (tone(note, note, 0.075, "triangle", 0.13, 0.009), 0.009)
                    for note in notes
                ]
            )
        if effect == "poke":
            return mixed(
                tone(300, 660, 0.12, "triangle", 0.17, 0.004),
                tone(300, 660, 0.12, "pulse", 0.055, 0.004),
            )
        if effect == "poke_annoyed":
            first = mixed(
                tone(520, 520, 0.068, "pulse", 0.16, 0.003, "linear"),
                noise(0.018, 0.035, 520),
            )
            second = tone(390, 310, 0.105, "pulse", 0.15, 0.003, "linear")
            return sequence([(first, 0.012), (second, 0.0)])
        if effect == "work_start":
            notes = tuple(cls._NOTE_FREQUENCIES[note] for note in ("C5", "E5", "G5"))
            return sequence(
                [
                    (tone(note, note, 0.075, "pulse", 0.15, 0.004), 0.012)
                    for note in notes
                ]
            )
        if effect == "goal_complete":
            notes = tuple(
                cls._NOTE_FREQUENCIES[note]
                for note in ("C5", "E5", "G5", "C6")
            )
            return sequence(
                [
                    (tone(note, note, 0.095, "pulse", 0.17, 0.004), 0.014)
                    for note in notes
                ]
            )
        if effect == "timer_alert":
            a5 = cls._NOTE_FREQUENCIES["A5"]
            urgent_note = mixed(
                tone(a5, a5, 0.068, "pulse", 0.19, 0.003, "linear"),
                tone(a5 / 2, a5 / 2, 0.068, "triangle", 0.045, 0.003),
            )
            return sequence(
                [
                    (urgent_note, 0.035),
                    (urgent_note, 0.16),
                    (urgent_note, 0.035),
                    (urgent_note, 0.0),
                ]
            )
        raise ValueError(f"Unknown sound effect: {effect}")

    @staticmethod
    def _envelope(
        index: int,
        sample_count: int,
        attack_seconds: float,
        sample_rate: int,
        decay: str,
    ) -> float:
        progress = index / max(1, sample_count - 1)
        attack_fraction = min(
            0.45,
            max(1.0 / sample_count, attack_seconds * sample_rate / sample_count),
        )
        if progress < attack_fraction:
            attack_progress = progress / attack_fraction
            if decay == "exponential":
                normalization = 1.0 - math.exp(-5.0)
                return (1.0 - math.exp(-5.0 * attack_progress)) / normalization
            return attack_progress
        decay_progress = (progress - attack_fraction) / (1.0 - attack_fraction)
        if decay == "exponential":
            return math.exp(-5.0 * decay_progress)
        return max(0.0, 1.0 - decay_progress)

    @classmethod
    def _tone_samples(
        cls,
        start_hz: float,
        end_hz: float,
        duration: float,
        sample_rate: int,
        waveform: str,
        amplitude: float,
        attack: float,
        decay: str,
    ) -> list[float]:
        if waveform not in {"triangle", "pulse", "square", "sine"}:
            raise ValueError(f"Unsupported waveform: {waveform}")
        if decay not in {"linear", "exponential"}:
            raise ValueError(f"Unsupported envelope: {decay}")
        sample_count = max(2, round(duration * sample_rate))
        samples: list[float] = []
        phase = 0.0
        for index in range(sample_count):
            position = index / (sample_count - 1)
            frequency = start_hz + (end_hz - start_hz) * position
            phase += 2.0 * math.pi * frequency / sample_rate
            sine_value = math.sin(phase)
            if waveform == "triangle":
                wave_value = (2.0 / math.pi) * math.asin(sine_value)
            elif waveform in {"pulse", "square"}:
                wave_value = 1.0 if sine_value >= 0.0 else -1.0
            else:
                wave_value = sine_value
            envelope = cls._envelope(index, sample_count, attack, sample_rate, decay)
            samples.append(wave_value * amplitude * envelope)
        return samples

    @classmethod
    def _noise_samples(
        cls,
        duration: float,
        sample_rate: int,
        amplitude: float,
        seed: int,
    ) -> list[float]:
        sample_count = max(2, round(duration * sample_rate))
        generator = random.Random(seed)
        return [
            generator.uniform(-1.0, 1.0)
            * amplitude
            * cls._envelope(index, sample_count, 0.002, sample_rate, "exponential")
            for index in range(sample_count)
        ]

    @staticmethod
    def _mix(voices: tuple[list[float], ...] | list[list[float]]) -> list[float]:
        if not voices:
            return []
        length = max(len(voice) for voice in voices)
        result: list[float] = []
        for index in range(length):
            value = sum(
                voice[index] if index < len(voice) else 0.0
                for voice in voices
            )
            result.append(max(-1.0, min(1.0, value)))
        return result

    @staticmethod
    def _sequence(
        parts: list[tuple[list[float], float]],
        sample_rate: int,
    ) -> list[float]:
        output: list[float] = []
        for samples, gap_after in parts:
            output.extend(samples)
            output.extend([0.0] * max(0, round(gap_after * sample_rate)))
        return output

    @staticmethod
    def _to_wav(samples: list[float], sample_rate: int) -> bytes:
        pcm = bytearray(len(samples) * 2)
        for index, sample in enumerate(samples):
            value = int(max(-1.0, min(1.0, sample)) * 32767)
            struct.pack_into("<h", pcm, index * 2, value)
        output = BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm)
        return output.getvalue()

    def play(self, effect: str, mood: str | None = None) -> bool:
        """Queue a pre-rendered sound without doing synthesis on the UI thread."""
        if not self.enabled:
            return False
        name = self._buffer_name(effect, mood)
        try:
            audio = self._buffers[name]
            duration = self._durations[name]
        except KeyError as error:
            raise ValueError(f"Unknown sound effect: {effect}") from error
        if sys.platform != "win32":
            return False
        return self._queue_playback(audio, duration)

    @staticmethod
    def _queue_playback(audio: bytes, duration: float) -> bool:
        global _PLAYBACK_THREAD
        with _PLAYBACK_LOCK:
            if _PLAYBACK_THREAD is None or not _PLAYBACK_THREAD.is_alive():
                _PLAYBACK_THREAD = threading.Thread(
                    target=SoundEffects._play_queued_audio,
                    name="retro-pet-sound-effects",
                    daemon=True,
                )
                _PLAYBACK_THREAD.start()
            try:
                _PLAYBACK_QUEUE.put_nowait((audio, duration))
            except queue.Full:
                return False
        return True

    @staticmethod
    def _play_queued_audio() -> None:
        import winsound

        while True:
            audio, duration = _PLAYBACK_QUEUE.get()
            try:
                winsound.PlaySound(
                    audio,
                    winsound.SND_MEMORY | winsound.SND_ASYNC,
                )
            except RuntimeError:
                # Windows documents SND_MEMORY and SND_ASYNC as incompatible on
                # some versions; the dedicated worker keeps the fallback off-UI.
                winsound.PlaySound(audio, winsound.SND_MEMORY)
            else:
                time.sleep(duration)

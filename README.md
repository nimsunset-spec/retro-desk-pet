# Retro 90s Desktop Pet

A tiny, fully offline desktop companion built with Python and PyQt6. The pet floats above your desktop, reacts to chat and care actions, remembers its stats in SQLite, and offers local system-awareness without calling an online service.

## Features

- Frameless, transparent, always-on-top sprite window with drag-to-move behavior.
- Gentle mood-specific sprite animations and click-to-chat access.
- Head-rub petting with rising pixel hearts, tossed-snack catches, cursor-aware eyes, and occasional idle tea/book props in Chill Mode.
- Original 64x64 pixel-art states generated locally with Pillow.
- Right-click and system-tray menus for Feed, Pet, Stats, and Quit.
- Hidden-by-default typewriter speech bubble with a built-in chat field and timed fade-out.
- SQLite persistence for name, fullness, energy, happiness, friendship XP, care interactions, relationship tier, and chat history.
- Local CPU, RAM, battery, clock, active-window, and coding-session telemetry.
- Fast foreground-window switch detection, including window open/focus/close changes; Windows toast notifications are tracked only when the user grants listener access.
- Dynamic browser and site recognition, including user-defined site categories in `custom_lines.json`.
- Everyday activity awareness for File Explorer, streaming services, calls and chats, shopping, system tools, study, creative work, and development.
- Notification history stores normalized app categories and notification IDs, never notification titles or contents.
- Offline dialogue built from original compositional response templates and a locally trained interpolated four-gram scorer plus word/character TF-IDF intent classifier; it does not load PyTorch or download a language model at runtime.
- App mentions and detected app/window changes use matching activity-specific response pools; uncertain chat input receives an in-character, activity-aware reply.
- Intent-aware emotional dialogue with supportive, playful, sleepy, and sarcastic tones plus anti-repeat response history.
- Periodic, rate-limited proactive alerts for system and pet status.
- Chat quick-tools for safe arithmetic and natural-language countdown reminders.
- Compact tray quick controls, editable/reloadable local custom reactions, and optional synthesized 8-bit sound effects.
- Optional **Start with Windows** setting in the pet's right-click menu.
- Optional **Ghost Mode (Full-Screen Stealth)** fades the pet during full-screen apps and pauses ambient remarks.
- A calm **Work Mode / Chill Mode** switch with a 25-minute focus sprint, an open-ended focus option, and gentle distraction callouts only during Work Mode.
- A one-line current goal and sprint timer, persistent daily work/entertainment/game/idle summaries, and an on-demand end-of-day recap.
- Four persistent bond tiers (Stranger to Trusted) earned through active days, completed focus sprints, and care; daily greetings and multi-day comeback reactions make the relationship feel continuous.

## Privacy and offline operation

The application makes no API calls and downloads no language model. Dialogue scoring and the TF-IDF intent model are trained locally from `brain/dataset.json` and the generated corpus. Conversations and pet stats remain in a local SQLite database on the user's device.

The expanded original dialogue corpus can be regenerated with `python brain\generate_dataset.py`; it emits at least 60,000 contextual examples to `brain\dataset.jsonl`. Run `python brain\train.py` to regenerate the four-gram scorer and offline intent model. Custom reactions and optional `site_categories` rules are stored in `%APPDATA%\RetroDeskPet\custom_lines.json` on Windows and reload automatically. Sound effects are synthesized in memory and can be muted from **Settings**.

## Setup

### Windows: standalone app (no Python required)

Download and run the latest Windows bundle from [GitHub Releases](https://github.com/nimsunset-spec/retro-desk-pet/releases/latest). Extract the ZIP, then double-click `RetroDeskPet.exe`.

To install it from PowerShell and launch it immediately:

```powershell
$install = Join-Path $env:LOCALAPPDATA "Programs\RetroDeskPet"
$zip = Join-Path $env:TEMP "RetroDeskPet-windows-x64.zip"
Invoke-WebRequest "https://github.com/nimsunset-spec/retro-desk-pet/releases/latest/download/RetroDeskPet-windows-x64.zip" -OutFile $zip
Expand-Archive -LiteralPath $zip -DestinationPath $install -Force
Start-Process (Join-Path $install "RetroDeskPet.exe")
```

For later launches, run:

```powershell
& "$env:LOCALAPPDATA\Programs\RetroDeskPet\RetroDeskPet.exe"
```

This bundle includes its Python runtime, sprites, and offline dialogue data. The executable is unsigned, so Windows may show a publisher warning. Use the right-click menu's **Start with Windows** option to enable or disable automatic startup for the current Windows user.

### Install from GitHub with pipx

This alternative installs the Python app into an isolated environment. It needs Python and Git:

```powershell
pipx install https://github.com/nimsunset-spec/retro-desk-pet/archive/refs/heads/main.zip
retro-pet
```

### Run from a development checkout

Use Python 3.10 or newer from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

On Linux, activate with `source .venv/bin/activate` and use the same Python commands. To regenerate sprites or retrain the local trigram scorer, run `python assets\generate_sprites.py` or `python brain\train.py` on Windows, and use `/` separators on Linux. For the optional expanded dialogue corpus, run `python brain\generate_dataset.py` before training.

A desktop session is required for the transparent overlay. Some Linux window managers do not expose active-window titles; the monitor reports that telemetry as unavailable when the platform does not provide it.

## Architecture

```text
main.py                 Application wiring, background workers, modes, and focus timers
ui/pet_window.py        Animated pet, one-line focus status, and context menu
ui/tray.py              Compact system-tray controls
ui/chat_bubble.py       Auto-hiding pixel speech panel and chat input
core/memory.py          SQLite state, daily activity totals, goals, sprints, and familiarity
core/sensors.py         Fast foreground events, periodic telemetry, Windows toast listener
core/reminders.py       Natural timer parser and background countdown scheduler
core/custom_lines.py    Validated, live-reloadable user dialogue
core/sound.py           Procedural 8-bit WAV synthesis and optional playback
core/resources.py       Source and PyInstaller resource path resolution
brain/dataset.json      Intent examples, response pools, and alert templates
brain/train.py          Local trigram scorer training
brain/generate_dataset.py  Optional expanded dialogue corpus generator
brain/engine.py         Activity-aware dialogue selection and response generation
brain/intent.py         Offline word- and character-TF-IDF conversational intent model
assets/generate_sprites.py  Local transparent pixel-art sprite generation
```

The installed app stores its SQLite database in the current user's application-data folder (`%APPDATA%\RetroDeskPet` on Windows, or `$XDG_DATA_HOME/retro-desk-pet` on Linux; the default Linux base is `~/.local/share`). If an older `data/pet.sqlite3` exists, it is backed up into the new location on first launch.

## Notes

- PyGetWindow may not be able to read active-window titles in every Linux desktop session; CPU, RAM, battery, and clock telemetry continue independently.
- On Linux, X11 active-window detection can use `xdotool`; Wayland may restrict window-title access. Browser tracking uses visible active-window titles only and does not read page contents or search text.
- A system tray is shown when the desktop environment provides one.
- On Windows, toast tracking uses the system notification listener and requires permission in Windows Settings. If access is unavailable or denied, app and window reactions continue to work.

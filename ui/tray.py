"""Compact system-tray controls separate from the pet's right-click menu."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtGui import QAction, QIcon
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from ui.pet_window import PetWindow


class TrayController:
    """Own the optional tray icon and connect its quick controls to the pet."""

    def __init__(self, pet_window: PetWindow, sprite_path: Path) -> None:
        self.pet_window = pet_window
        self.menu = QMenu()
        self.menu.setStyleSheet(
            "QMenu { background: #fff6d8; color: #26334a; "
            "font-family: Consolas, monospace; border: 2px solid #26334a; }"
            "QMenu::item:selected { background: #ffd166; }"
        )
        self.show_hide_action = QAction("Show / Hide Pet", self.menu)
        self.mode_action = QAction("Work Mode / Chill Mode", self.menu)
        self.recap_action = QAction("Today's Recap & Stats", self.menu)
        self.reset_action = QAction("Reset Position", self.menu)
        self.quit_action = QAction("Quit", self.menu)
        self.show_hide_action.triggered.connect(self.toggle_visibility)
        self.mode_action.triggered.connect(pet_window.mode_toggle_requested.emit)
        self.recap_action.triggered.connect(pet_window.recap_requested.emit)
        self.reset_action.triggered.connect(pet_window.reset_position_requested.emit)
        self.quit_action.triggered.connect(QApplication.quit)
        for action in (
            self.show_hide_action,
            self.mode_action,
            self.recap_action,
            self.reset_action,
            self.quit_action,
        ):
            self.menu.addAction(action)
        self.icon: QSystemTrayIcon | None = None
        if QSystemTrayIcon.isSystemTrayAvailable() and sprite_path.is_file():
            self.icon = QSystemTrayIcon(QIcon(str(sprite_path)), pet_window)
            self.icon.setToolTip("Retro Desktop Pet")
            self.icon.setContextMenu(self.menu)
            self.icon.activated.connect(self._activated)
            self.icon.show()

    def toggle_visibility(self) -> None:
        if self.pet_window.isVisible():
            self.pet_window.hide()
        else:
            self.pet_window.show()
            self.pet_window.raise_()
            self.pet_window.activateWindow()

    def _activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.pet_window.show()
            self.pet_window.raise_()
            self.pet_window.activateWindow()

    def close(self) -> None:
        if self.icon is not None:
            self.icon.hide()

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtCore import QRect
from PyQt6.QtGui import QFontMetrics, QKeyEvent
from PyQt6.QtWidgets import QApplication

from ui.chat_bubble import ChatBubble


class ChatBubbleGoalEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.bubble = ChatBubble()

    def tearDown(self) -> None:
        self.bubble.hide_immediately()
        self.bubble.deleteLater()
        self.application.processEvents()

    def test_goal_submission_returns_input_to_chat_mode(self) -> None:
        submitted: list[str] = []
        self.bubble.goal_submitted.connect(submitted.append)
        self.bubble.begin_goal_entry("Finish the report")

        self.assertEqual(self.bubble.input.placeholderText(), self.bubble.GOAL_PLACEHOLDER)
        self.assertEqual(self.bubble.input.text(), "Finish the report")
        self.bubble.input.setText("Finish the report draft")
        self.bubble._submit()

        self.assertEqual(submitted, ["Finish the report draft"])
        self.assertEqual(self.bubble.input.placeholderText(), self.bubble.CHAT_PLACEHOLDER)
        self.assertFalse(self.bubble.is_chat_mode)

    def test_escape_cancels_goal_entry_and_restores_chat_placeholder(self) -> None:
        self.bubble.begin_goal_entry("A goal to cancel")
        event = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(self.bubble.input, event)

        self.assertEqual(self.bubble.input.placeholderText(), self.bubble.CHAT_PLACEHOLDER)
        self.assertTrue(self.bubble.isVisible())
        self.assertTrue(self.bubble.is_chat_mode)

    def test_long_message_resizes_wrapped_text_and_stays_on_screen(self) -> None:
        message = (
            "Hmph. You opened a tiny retro speech bubble, and now I have several "
            "carefully phrased things to say about your questionable desktop habits."
        )
        self.bubble.show_message(message, immediate=True)
        self.bubble.position_near(self.bubble.mapToGlobal(self.bubble.rect().center()))

        measured_height = QFontMetrics(self.bubble.message_label.font()).boundingRect(
            QRect(0, 0, self.bubble.message_label.width(), 1000),
            Qt.TextFlag.TextWordWrap,
            message,
        ).height()
        self.assertGreater(self.bubble.height(), 144)
        self.assertGreaterEqual(self.bubble.message_label.height(), measured_height)
        screen = QApplication.primaryScreen().availableGeometry()
        self.assertGreaterEqual(self.bubble.geometry().top(), screen.top())
        self.assertLessEqual(self.bubble.geometry().bottom(), screen.bottom())


if __name__ == "__main__":
    unittest.main()

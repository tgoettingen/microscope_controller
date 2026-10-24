from __future__ import annotations

import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui.mainwindow import MainWindow


class SignalRecorder:
    def __init__(self):
        self.messages = []

    def emit(self, message, timeout):
        self.messages.append((message, timeout))


class SaveErrorReportingTests(unittest.TestCase):
    def test_camera_save_error_is_reported_once_per_measurement(self):
        state = SimpleNamespace(
            _image_save_error_reported=False,
            live_tab=SimpleNamespace(status_message=SignalRecorder()),
        )
        report_error = MainWindow._report_image_save_error.__get__(state, MainWindow)

        report_error("Failed to write frame", OSError("disk full"))
        report_error("Failed to write frame", OSError("disk full"))

        self.assertEqual(
            state.live_tab.status_message.messages,
            [("Camera saving failed: disk full", 10000)],
        )
        self.assertTrue(state._image_save_error_reported)


if __name__ == "__main__":
    unittest.main()

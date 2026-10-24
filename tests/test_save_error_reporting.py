from __future__ import annotations

import os
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui.mainwindow import MainWindow
from gui.tabs.multiview_camera_tab import MultiViewCameraTab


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

    def test_multiview_frame_is_both_displayed_and_saved(self):
        displayed = []
        saved = []
        state = SimpleNamespace(
            _multiview_save_enabled=True,
            _post_multiview_image=lambda image, meta: displayed.append((image, meta)),
            _save_image=lambda image, meta: saved.append((image, meta)),
        )

        MainWindow._post_and_save_multiview_image(state, "frame", {"source": "multiview"})

        self.assertEqual(displayed, [("frame", {"source": "multiview"})])
        self.assertEqual(saved, [("frame", {"source": "multiview"})])

    def test_multiview_save_toggle_can_disable_persistence(self):
        displayed = []
        saved = []
        state = SimpleNamespace(
            _multiview_save_enabled=False,
            _post_multiview_image=lambda image, meta: displayed.append((image, meta)),
            _save_image=lambda image, meta: saved.append((image, meta)),
        )

        MainWindow._post_and_save_multiview_image(
            state, "frame", {"source": "multiview"}
        )

        self.assertEqual(displayed, [("frame", {"source": "multiview"})])
        self.assertEqual(saved, [])

    def test_multiview_panel_exposes_save_frames_toggle_disabled_by_default(self):
        from PyQt6 import QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        tab = MultiViewCameraTab()
        try:
            self.assertFalse(tab.is_save_enabled())
            emitted = []
            tab.save_enabled_changed.connect(emitted.append)
            tab.save_check.setChecked(True)
            self.assertEqual(emitted, [True])
        finally:
            tab.close()

    def test_capture_for_multiview_uses_shared_display_and_save_path(self):
        camera = Mock()
        camera.snap.return_value = "frame"
        saved_frames = []
        displayed_frames = []
        state = SimpleNamespace(
            _multiview_capture_enabled=True,
            _multiview_save_enabled=True,
            _webcam=None,
            _camera_exposure_ms=20.0,
            _post_and_save_multiview_image=lambda image, meta: (
                displayed_frames.append((image, meta)),
                saved_frames.append((image, meta)),
            ),
        )

        MainWindow._capture_and_post_multiview(
            state,
            {"X": 1.0},
            camera,
            output_dir="/tmp/measurement-output",
        )

        self.assertEqual(len(saved_frames), 1)
        self.assertEqual(len(displayed_frames), 1)
        self.assertIs(saved_frames[0][0], "frame")
        self.assertEqual(saved_frames[0][1]["source"], "multiview")
        self.assertEqual(
            saved_frames[0][1]["output_dir"],
            "/tmp/measurement-output",
        )

    def test_multiview_image_save_creates_hdf5_in_requested_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state = SimpleNamespace(
                _multi_sequence_active=False,
                _multi_sequence_saver=None,
                _image_saver_out_dir=None,
                _image_save_error_reported=False,
                image_saver=None,
                live_tab=SimpleNamespace(status_message=SignalRecorder()),
                _resolve_output_dir=lambda value: Path(value),
                _close_image_saver=lambda: MainWindow._close_image_saver(state),
                _report_image_save_error=lambda context, error: self.fail(
                    f"{context}: {error}"
                ),
            )
            image = np.arange(12, dtype=np.uint8).reshape(3, 4)
            MainWindow._save_image(
                state,
                image,
                {
                    "experiment": "multiview",
                    "source": "multiview",
                    "output_dir": temp_dir,
                    "timestamp": 10.0,
                },
            )
            saver = state.image_saver
            self.assertIsNotNone(saver)
            saver.close()

            with h5py.File(saver.h5_path, "r") as h5_file:
                np.testing.assert_array_equal(h5_file["images"][0], image)
                metadata = json.loads(h5_file["meta_json"].asstr()[0])
            self.assertEqual(metadata["source"], "multiview")
            self.assertEqual(metadata["timestamp"], 10.0)


if __name__ == "__main__":
    unittest.main()

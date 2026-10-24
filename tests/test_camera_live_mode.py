from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtTest, QtWidgets

from gui.mainwindow import MainWindow
from gui.tabs.camera_control_tab import CameraControlTab
from gui.tabs.camera_panel import CameraPanel
from gui.tabs.live_tab import LiveTab


class CameraLiveModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_start_webcam_timer_starts_and_uses_requested_frame_rate(self):
        state = SimpleNamespace(
            _webcam_timer=QtCore.QTimer(),
            _on_webcam_timer=lambda: None,
            camctl_tab=SimpleNamespace(
                fps_spin=SimpleNamespace(value=lambda: 10.0)
            ),
        )

        MainWindow._start_webcam_timer(state, 25.0)

        self.assertTrue(state._webcam_timer.isActive())
        self.assertEqual(state._webcam_timer.interval(), 40)
        state._webcam_timer.stop()

    def test_start_webcam_timer_uses_control_rate_when_not_specified(self):
        state = SimpleNamespace(
            _webcam_timer=QtCore.QTimer(),
            _on_webcam_timer=lambda: None,
            camctl_tab=SimpleNamespace(
                fps_spin=SimpleNamespace(value=lambda: 20.0)
            ),
        )

        MainWindow._start_webcam_timer(state)

        self.assertTrue(state._webcam_timer.isActive())
        self.assertEqual(state._webcam_timer.interval(), 50)
        state._webcam_timer.stop()

    def test_camera_control_emits_selected_device_index(self):
        tab = CameraControlTab()
        selected = []
        tab.camera_index_changed.connect(selected.append)

        tab.camera_combo.setCurrentIndex(tab.camera_combo.findData(2))

        self.assertEqual(selected, [2])
        tab.close()

    def test_changing_camera_while_live_releases_old_device_and_restarts(self):
        old_camera = Mock()
        new_camera = Mock()
        restarted = []
        state = SimpleNamespace(
            _webcam_index=0,
            _webcam_live=True,
            _webcam=old_camera,
            _stop_webcam_timer=lambda: None,
            _ensure_webcam=lambda: setattr(state, "_webcam", new_camera) or new_camera,
            _show_camera_view=lambda: None,
            _start_webcam_timer=lambda: restarted.append(True),
            camctl_tab=SimpleNamespace(set_live_checked=lambda _checked: None),
        )

        MainWindow._on_camera_index_changed(state, 2)

        old_camera.disconnect.assert_called_once()
        self.assertEqual(state._webcam_index, 2)
        self.assertIs(state._webcam, new_camera)
        self.assertTrue(state._webcam_live)
        self.assertEqual(restarted, [True])

    def test_live_frame_updates_preserve_zoom_and_rgb_dimensions(self):
        tab = LiveTab()
        try:
            tab._apply_view_mode("camera", emit_signal=False)
            tab.update_image(np.zeros((20, 30, 3), dtype=np.uint8), {})
            view_box = tab.image_view.getView()
            view_box.setRange(xRange=(-5, 15), yRange=(-7, 13), padding=0)
            expected_range = view_box.viewRange()

            tab.update_image(np.ones((20, 30, 3), dtype=np.uint8), {})

            self.assertEqual(view_box.viewRange(), expected_range)
            self.assertEqual(tab.image_view.getImageItem().image.shape, (30, 20, 3))
        finally:
            tab.close()

    def test_original_size_action_and_zero_shortcut_reset_camera_view(self):
        panel = CameraPanel()
        try:
            panel.resize(600, 400)
            panel.show()
            panel.image_view.setImage(
                np.zeros((40, 60), dtype=np.uint8),
                autoRange=False,
            )
            self.app.processEvents()
            view_box = panel.image_view.getView()
            view_box.setRange(xRange=(10, 20), yRange=(12, 22), padding=0)

            panel.original_size_action.trigger()

            bounds = panel.image_view.getImageItem().boundingRect()
            actual = view_box.viewRange()
            self.assertLessEqual(actual[0][0], bounds.left())
            self.assertGreaterEqual(actual[0][1], bounds.right())
            self.assertLessEqual(actual[1][0], bounds.top())
            self.assertGreaterEqual(actual[1][1], bounds.bottom())
            self.assertEqual(panel.original_size_action.shortcut().toString(), "0")
            self.assertEqual(
                panel.original_size_action.shortcutContext(),
                QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut,
            )

            view_box.setRange(xRange=(10, 20), yRange=(12, 22), padding=0)
            QtTest.QTest.keyClick(panel.image_view, QtCore.Qt.Key.Key_0)
            actual = view_box.viewRange()
            self.assertLessEqual(actual[0][0], bounds.left())
            self.assertGreaterEqual(actual[0][1], bounds.right())
            self.assertLessEqual(actual[1][0], bounds.top())
            self.assertGreaterEqual(actual[1][1], bounds.bottom())
        finally:
            panel.close()


if __name__ == "__main__":
    unittest.main()

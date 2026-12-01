from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtTest, QtWidgets
from PyQt6.QtGui import QAction

from core.device_session import DeviceSession
from core.factory import load_config, save_config
from gui.mainwindow import MainWindow


class HardwareConfigActivationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _wait_for_devices(self, window):
        deadline = time.monotonic() + 4
        while not window.devices_built and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(window.devices_built)

    def test_startup_device_build_does_not_block_the_gui_event_loop(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            profile = str(Path(temp_dir) / "simulated.json")
            load_config(profile)
            release_build = threading.Event()
            build_started = threading.Event()
            original_build = DeviceSession.build

            def delayed_build(session, path, builder=None):
                build_started.set()
                release_build.wait(timeout=2)
                return original_build(session, path, builder)

            window = None
            try:
                with patch.object(DeviceSession, "build", delayed_build):
                    window = MainWindow(profile)

                self.assertTrue(build_started.wait(timeout=1))
                self.assertIsNotNone(window._hardware_build_thread)
                self.assertTrue(window._hardware_build_thread.is_alive())
                self.assertFalse(window.devices_built)

                event_loop_ran = []
                QtCore.QTimer.singleShot(0, lambda: event_loop_ran.append(True))
                self.app.processEvents()
                self.assertEqual(event_loop_ran, [True])
            finally:
                release_build.set()
                if window is not None:
                    worker = window._hardware_build_thread
                    if worker is not None:
                        worker.join(timeout=3)
                    self.app.processEvents()
                    if window.device_session.has_devices:
                        window._release_current_devices()
                    window.hide()
                    window.deleteLater()
                    self.app.processEvents()

    def test_file_menu_opens_from_a_mouse_click(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            profile = str(Path(temp_dir) / "simulated.json")
            load_config(profile)
            window = MainWindow(profile)
            try:
                self._wait_for_devices(window)
                window.show()
                self.app.processEvents()

                menubar = window.menuBar()
                file_menu = menubar.actions()[0].menu()
                configure_action = next(
                    item
                    for item in file_menu.actions()
                    if item.text() == "Configure Hardware…"
                )
                self.assertEqual(configure_action.menuRole(), QAction.MenuRole.NoRole)
                for action in menubar.actions():
                    menu = action.menu()
                    click_position = menubar.actionGeometry(action).center()
                    QtTest.QTest.mouseClick(
                        menubar,
                        QtCore.Qt.MouseButton.LeftButton,
                        pos=click_position,
                    )
                    self.app.processEvents()

                    self.assertTrue(menu.isVisible(), action.text())
                    menu.close()
            finally:
                if window.device_session.has_devices:
                    window._release_current_devices()
                window.hide()
                window.deleteLater()
                self.app.processEvents()

    @unittest.skipUnless(sys.platform == "darwin", "macOS menu fallback only")
    def test_window_menu_fallback_can_be_enabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            profile = str(Path(temp_dir) / "simulated.json")
            load_config(profile)
            window = None
            try:
                with patch.dict(os.environ, {"MICROSCOPE_IN_WINDOW_MENU": "1"}):
                    window = MainWindow(profile)

                self.assertFalse(window.menuBar().isNativeMenuBar())
                self.assertEqual(
                    window.menuBar().styleSheet(),
                    "QMenuBar { padding-left: 72px; }",
                )
            finally:
                if window is not None:
                    worker = window._hardware_build_thread
                    if worker is not None:
                        worker.join(timeout=3)
                    if window.device_session.has_devices:
                        window._release_current_devices()
                    window.hide()
                    window.deleteLater()
                    self.app.processEvents()

    def test_device_build_does_not_block_the_gui_event_loop(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            profile = str(Path(temp_dir) / "simulated.json")
            load_config(profile)
            window = MainWindow(profile)
            release_build = threading.Event()
            build_started = threading.Event()
            build_finished = threading.Event()
            try:
                self._wait_for_devices(window)
                self.assertTrue(window.devices_built)
                self.assertTrue(window._release_current_devices())
                original_build = window.device_session.build

                def delayed_build(path):
                    build_started.set()
                    release_build.wait(timeout=1)
                    result = original_build(path)
                    build_finished.set()
                    return result

                window.device_session.build = delayed_build
                window._activate_hardware_config(profile, devices_released=True)

                loop = QtCore.QEventLoop()
                QtCore.QTimer.singleShot(0, loop.quit)
                loop.exec()

                self.assertTrue(build_started.wait(timeout=1))
                self.assertFalse(build_finished.is_set())

                release_build.set()
                deadline = time.monotonic() + 4
                while not window.devices_built and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.01)

                self.assertTrue(window.devices_built)
                self.assertTrue(build_finished.is_set())
            finally:
                release_build.set()
                worker = window._hardware_build_thread
                if worker is not None:
                    worker.join(timeout=3)
                self.app.processEvents()
                if window.device_session.has_devices:
                    window._release_current_devices()
                window.hide()
                window.deleteLater()
                self.app.processEvents()

    def test_camera_preview_uses_the_profiled_webcam_identity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            profile = str(Path(temp_dir) / "webcam.json")
            config = load_config(profile)
            config["camera"] = {
                "type": "WebcamCamera",
                "device_id": "selected-webcam-id",
                "camera_name": "Selected Webcam",
            }
            save_config(config, profile)
            window = MainWindow(profile)
            try:
                self._wait_for_devices(window)
                with patch("devices.webcam_camera.WebcamCamera.connect") as connect:
                    camera = window._ensure_webcam()

                self.assertIs(camera, window.cam)
                self.assertEqual(camera.device_id, "selected-webcam-id")
                connect.assert_called_once_with()
            finally:
                if window.device_session.has_devices:
                    window._release_current_devices()
                window.hide()
                window.deleteLater()
                self.app.processEvents()

    def test_live_camera_toggle_starts_timer_and_pushes_frames(self):
        class FakeCamera:
            def snap(self):
                return "new camera frame"

        with tempfile.TemporaryDirectory() as temp_dir:
            profile = str(Path(temp_dir) / "simulated.json")
            load_config(profile)
            window = MainWindow(profile)
            camera = FakeCamera()
            pushed_frames = []
            try:
                self._wait_for_devices(window)
                window._ensure_webcam = lambda: camera
                window._push_camera_frame_to_ui = pushed_frames.append
                window.camctl_tab.fps_spin.setValue(100.0)

                window._on_camera_live_toggled(True)

                self.assertTrue(window._webcam_live)
                self.assertTrue(window._webcam_timer.isActive())
                self.assertEqual(window._webcam_timer.interval(), 10)

                deadline = time.monotonic() + 1
                while not pushed_frames and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(0.005)

                self.assertEqual(pushed_frames, ["new camera frame"])
            finally:
                window._on_camera_live_toggled(False)
                if window.device_session.has_devices:
                    window._release_current_devices()
                window.hide()
                window.deleteLater()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()

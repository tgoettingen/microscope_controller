from __future__ import annotations

import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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

    def test_gui_import_does_not_load_hdf5_stack(self):
        repository_root = Path(__file__).resolve().parents[1]
        environment = os.environ.copy()
        environment["QT_QPA_PLATFORM"] = "offscreen"

        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import gui.mainwindow; "
                "assert 'h5py' not in sys.modules",
            ],
            cwd=repository_root,
            env=environment,
            check=True,
            timeout=30,
        )

    def test_savers_load_without_default_hdf5_plugin_discovery(self):
        repository_root = Path(__file__).resolve().parents[1]
        environment = os.environ.copy()
        environment.pop("HDF5_PLUGIN_PATH", None)

        subprocess.run(
            [
                sys.executable,
                "-c",
                "from gui.mainwindow import _load_saver_classes; "
                "_load_saver_classes()",
            ],
            cwd=repository_root,
            env=environment,
            check=True,
            timeout=30,
        )

    def test_explicit_hdf5_plugin_path_is_preserved(self):
        from gui.mainwindow import _configure_hdf5_plugin_path

        configured_path = r"C:\custom\hdf5-plugins"
        with patch.dict(os.environ, {"HDF5_PLUGIN_PATH": configured_path}):
            _configure_hdf5_plugin_path()
            self.assertEqual(os.environ.get("HDF5_PLUGIN_PATH"), configured_path)

    def test_strip_chart_defers_while_savers_load(self):
        config = {"output_dir": "data"}
        state = SimpleNamespace(
            _emergency_stop_latched=False,
            orch_thread=None,
            _ensure_acquisition_savers=Mock(return_value=False),
        )

        MainWindow._start_experiment(state, config)

        state._ensure_acquisition_savers.assert_called_once_with(
            "strip_chart", config
        )

    def test_multi_axis_start_defers_before_sequence_saver_check(self):
        state = SimpleNamespace(
            _emergency_stop_latched=False,
            multi_thread=None,
            _ensure_acquisition_savers=Mock(return_value=False),
        )

        MainWindow._start_multiaxis(state)

        state._ensure_acquisition_savers.assert_called_once_with("multiaxis_ui")

    def test_acquisition_savers_load_on_background_thread(self):
        started = threading.Event()
        release = threading.Event()
        loader_thread_ids = []
        signal = Mock()
        state = SimpleNamespace(
            _saver_classes_loading=False,
            _saver_load_error=None,
            _pending_saver_start=None,
            acquisition_savers_loaded=signal,
            statusBar=lambda: SimpleNamespace(showMessage=Mock()),
        )
        state._load_acquisition_savers = (
            lambda: MainWindow._load_acquisition_savers(state)
        )

        def delayed_loader():
            loader_thread_ids.append(threading.get_ident())
            started.set()
            release.wait(timeout=2)

        with (
            patch("gui.mainwindow.StreamSaver", None),
            patch("gui.mainwindow.ImageH5Saver", None),
            patch("gui.mainwindow._load_saver_classes", side_effect=delayed_loader),
        ):
            self.assertFalse(
                MainWindow._ensure_acquisition_savers(state, "strip_chart", {})
            )
            self.assertTrue(started.wait(timeout=2))
            self.assertNotEqual(loader_thread_ids[0], threading.get_ident())
            release.set()
            state._saver_load_thread.join(timeout=2)

        self.assertFalse(state._saver_load_thread.is_alive())
        signal.emit.assert_called_once_with(None)

    def test_strip_chart_starts_after_saver_loading_completes(self):
        config = {"output_dir": "data"}
        state = SimpleNamespace(
            _saver_classes_loading=True,
            _saver_load_thread=None,
            _saver_load_error=None,
            _pending_saver_start=("strip_chart", (config,)),
            statusBar=lambda: SimpleNamespace(showMessage=Mock()),
            _start_experiment=Mock(),
        )

        MainWindow._on_acquisition_savers_loaded(state, None)
        self.app.processEvents()

        state._start_experiment.assert_called_once_with(config)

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
        tab.set_available_cameras([
            ("Camera A", 0),
            ("Camera B", 1),
            ("Camera C", 2),
        ])

        tab.camera_combo.setCurrentIndex(tab.camera_combo.findData(2))

        self.assertEqual(selected, [2])
        self.assertEqual(
            [tab.camera_combo.itemText(index) for index in range(tab.camera_combo.count())],
            ["Camera A", "Camera B", "Camera C"],
        )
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

    def test_preview_uses_the_selected_camera_from_the_hardware_profile(self):
        class ProfileCamera:
            def __init__(self, name):
                self.name = name
                self.connected = False

            def connect(self):
                self.connected = True

        first = ProfileCamera("Left")
        second = ProfileCamera("Right")
        tab = CameraControlTab()
        state = SimpleNamespace(
            cameras=[first, second],
            camctl_tab=tab,
            _webcam_index=0,
            _webcam_live=False,
            _webcam=None,
            _stop_webcam_timer=lambda: None,
        )

        MainWindow._update_camera_control_choices(state)

        self.assertEqual(
            [tab.camera_combo.itemText(index) for index in range(tab.camera_combo.count())],
            ["Left", "Right"],
        )
        tab.camera_combo.setCurrentIndex(1)
        MainWindow._on_camera_index_changed(state, 1)

        self.assertIs(MainWindow._ensure_webcam(state), second)
        self.assertTrue(second.connected)
        tab.close()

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

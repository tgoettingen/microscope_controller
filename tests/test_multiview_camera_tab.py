from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyqtgraph as pg

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtWidgets

from core.multiaxis import (
    AxisConfig,
    CameraAxis,
    MultiAxisExperiment,
    MultiAxisRunner,
)
from gui.dialogs.camera_axis_dialog import CameraAxisDialog
from gui.mainwindow import MainWindow
from gui.tabs.multiview_camera_tab import MultiViewCameraTab
from gui.tabs.multiview_control_tab import MultiViewControlTab


class _CaptureCamera:
    def __init__(self, name, image):
        self.name = name
        self.image = image
        self.exposure = None
        self.snap_count = 0
        self.snap_exposures = []

    def set_exposure(self, exposure):
        self.exposure = exposure
        return True, "ok"

    def snap(self):
        self.snap_count += 1
        self.snap_exposures.append(self.exposure)
        return self.image


class MultiViewCameraTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_each_camera_axis_has_its_own_display_and_synced_history(self):
        tab = MultiViewCameraTab(n_views=2)
        try:
            frame_a1 = np.full((2, 3), 1, dtype=np.uint8)
            frame_b1 = np.full((2, 3), 2, dtype=np.uint8)
            frame_a2 = np.full((2, 3), 3, dtype=np.uint8)
            frame_b2 = np.full((2, 3), 4, dtype=np.uint8)

            tab.add_images(
                [("Camera A", frame_a1), ("Camera B", frame_b1)],
                {"timestamp": 1.0},
            )
            tab.add_images(
                [("Camera A", frame_a2), ("Camera B", frame_b2)],
                {"timestamp": 2.0},
            )

            self.assertEqual(len(tab._tiles), 2)
            self.assertEqual(set(tab._view_widgets), {"Camera A", "Camera B"})
            self.assertEqual(tab._view_widgets["Camera A"].scroll_bar.maximum(), 1)
            np.testing.assert_array_equal(
                tab._view_widgets["Camera A"].image_tile.img_item.image,
                frame_a2.T,
            )
            np.testing.assert_array_equal(
                tab._view_widgets["Camera B"].image_tile.img_item.image,
                frame_b2.T,
            )

            tab._view_widgets["Camera A"].scroll_bar.setValue(0)
            np.testing.assert_array_equal(
                tab._view_widgets["Camera A"].image_tile.img_item.image,
                frame_a1.T,
            )
            np.testing.assert_array_equal(
                tab._view_widgets["Camera B"].image_tile.img_item.image,
                frame_b1.T,
            )
        finally:
            tab.close()

    def test_camera_history_can_scroll_independently(self):
        tab = MultiViewCameraTab(n_views=4)
        try:
            for value in (1, 2, 3):
                tab.add_images(
                    [
                        ("Camera A", np.full((2, 3), value, dtype=np.uint8)),
                        ("Camera B", np.full((2, 3), value + 10, dtype=np.uint8)),
                    ],
                    {"timestamp": float(value)},
                )

            tab.sync_scroll_check.setChecked(False)
            tab._view_widgets["Camera A"].scroll_bar.setValue(0)
            tab._view_widgets["Camera B"].scroll_bar.setValue(2)
            np.testing.assert_array_equal(
                tab._view_widgets["Camera B"].image_tile.img_item.image,
                np.full((3, 2), 13, dtype=np.uint8),
            )
            np.testing.assert_array_equal(
                tab._view_widgets["Camera A"].image_tile.img_item.image,
                np.full((3, 2), 1, dtype=np.uint8),
            )
        finally:
            tab.close()

    def test_transposes_rgb_frames_like_camera_view(self):
        tab = MultiViewCameraTab(n_views=1)
        frame = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
        try:
            tab.add_images([("Camera A", frame)], {})
            np.testing.assert_array_equal(
                tab._tiles[0].img_item.image,
                frame.transpose((1, 0, 2)),
            )
        finally:
            tab.close()

    def test_default_y_axis_matches_camera_view(self):
        tab = MultiViewCameraTab(n_views=1)
        camera_view = pg.ImageView()
        try:
            tab.add_images([("Camera A", np.zeros((2, 3), dtype=np.uint8))], {})
            self.assertEqual(
                tab._tiles[0].view.state["yInverted"],
                camera_view.getView().state["yInverted"],
            )
        finally:
            tab.close()
            camera_view.close()

    def test_axis_direction_selection_transposes_and_flips_frames(self):
        tab = MultiViewCameraTab(n_views=1)
        frame = np.arange(6, dtype=np.uint8).reshape((2, 3))
        try:
            tab.add_images(
                [("Camera A", frame), ("Camera B", frame + 10)],
                {},
            )
            view_a = tab._view_widgets["Camera A"]
            view_b = tab._view_widgets["Camera B"]
            view_a.horizontal_axis_combo.setCurrentText("Y →")
            np.testing.assert_array_equal(view_a.image_tile.img_item.image, frame)
            np.testing.assert_array_equal(view_b.image_tile.img_item.image, (frame + 10).T)

            view_a.horizontal_axis_combo.setCurrentText("X ←")
            np.testing.assert_array_equal(
                view_a.image_tile.img_item.image,
                np.flip(frame.T, axis=0),
            )
            view_a.vertical_axis_combo.setCurrentText("Y ↑")
            np.testing.assert_array_equal(
                view_a.image_tile.img_item.image,
                np.flip(np.flip(frame.T, axis=0), axis=1),
            )
            np.testing.assert_array_equal(
                view_b.image_tile.img_item.image,
                (frame + 10).T,
            )
        finally:
            tab.close()

    def test_multiview_captures_every_configured_camera(self):
        image_a = np.zeros((2, 2), dtype=np.uint8)
        image_b = np.ones((2, 2), dtype=np.uint8)
        camera_a = _CaptureCamera("Camera A", image_a)
        camera_b = _CaptureCamera("Camera B", image_b)

        images = MainWindow._capture_multiview_frames(
            SimpleNamespace(_camera_exposure_ms=15.0),
            [camera_a, camera_b],
            {},
        )

        self.assertEqual([name for name, _image in images], ["Camera A", "Camera B"])
        np.testing.assert_array_equal(images[0][1], image_a)
        np.testing.assert_array_equal(images[1][1], image_b)
        self.assertEqual(camera_a.snap_count, 1)
        self.assertEqual(camera_b.snap_count, 1)
        self.assertEqual(camera_a.exposure, 15.0)
        self.assertEqual(camera_b.exposure, 15.0)

    def test_camera_axis_dialog_configures_exposure_and_unique_series(self):
        dialog = CameraAxisDialog("Camera A", axis_number=1)
        other_dialog = CameraAxisDialog("Camera A", axis_number=2)
        try:
            dialog.exposure_spin.setValue(25.0)
            config = dialog.get_config()
            self.assertEqual(config.params["camera"], "Camera A")
            self.assertEqual(config.params["exposure_ms"], 25.0)
            self.assertEqual(config.params["axis_number"], 1)
            self.assertNotEqual(
                config.params["axis_id"],
                other_dialog.get_config().params["axis_id"],
            )
            camera = _CaptureCamera("Camera A", np.zeros((2, 2)))
            axis = CameraAxis(
                camera,
                "Camera A",
                25.0,
                config.params["axis_id"],
                1,
            )
            position = next(axis.positions())
            axis.apply(position)
            self.assertEqual(camera.exposure, 25.0)
        finally:
            dialog.close()
            other_dialog.close()

    def test_camera_axis_captures_only_the_selected_camera(self):
        camera_a = _CaptureCamera("Camera A", np.zeros((2, 2), dtype=np.uint8))
        camera_b = _CaptureCamera("Camera B", np.ones((2, 2), dtype=np.uint8))

        images = MainWindow._capture_multiview_frames(
            SimpleNamespace(_camera_exposure_ms=15.0),
            [camera_a, camera_b],
            {
                "Camera axis: selected-b": {
                    "camera": "Camera B",
                    "exposure_ms": 35.0,
                    "axis_id": "selected-b",
                    "axis_number": 1,
                }
            },
        )

        self.assertEqual([name for name, _image in images], ["Camera B (35 ms) #1"])
        self.assertEqual(camera_a.snap_count, 0)
        self.assertEqual(camera_b.snap_count, 1)
        self.assertEqual(camera_b.snap_exposures, [35.0])

    def test_multiple_camera_axes_capture_their_individual_cameras(self):
        camera_a = _CaptureCamera("Camera A", np.zeros((2, 2), dtype=np.uint8))
        camera_b = _CaptureCamera("Camera B", np.ones((2, 2), dtype=np.uint8))
        captured_images = []

        runner = MultiAxisRunner(
            MultiAxisExperiment(
                axes=[
                    CameraAxis(camera_a, "Camera A", 10.0, "a1", 1),
                    CameraAxis(camera_a, "Camera A", 100.0, "a2", 2),
                ],
                measure=lambda state: captured_images.extend(
                    MainWindow._capture_multiview_frames(
                        SimpleNamespace(_camera_exposure_ms=15.0),
                        [camera_a, camera_b],
                        state,
                    )
                ),
            )
        )
        runner.run()

        self.assertEqual(
            [name for name, _image in captured_images],
            ["Camera A (10 ms) #1", "Camera A (100 ms) #2"],
        )
        self.assertEqual(camera_a.snap_count, 2)
        self.assertEqual(camera_a.snap_exposures, [10.0, 100.0])
        self.assertEqual(camera_b.snap_count, 0)

    def test_camera_can_be_added_as_repeated_multiview_axes(self):
        tab = MultiViewControlTab()
        shown_axis_types = []

        class FakeInputDialog:
            def __init__(self, _parent):
                pass

            def setComboBoxItems(self, axis_types):
                shown_axis_types.extend(axis_types)

            def setLabelText(self, _text):
                pass

            def setWindowTitle(self, _title):
                pass

            def exec(self):
                return QtWidgets.QDialog.DialogCode.Rejected

        try:
            tab.set_available_cameras(["Camera A", "Camera B"])
            with patch(
                "gui.tabs.multiview_control_tab.QtWidgets.QInputDialog",
                FakeInputDialog,
            ):
                tab._add_axis_dialog()
            self.assertIn("Camera: Camera A", shown_axis_types)
            self.assertIn("Camera: Camera B", shown_axis_types)

            camera_cfg = AxisConfig(
                "Camera",
                {"camera": "Camera A", "wait": 0.0},
            )
            item = QtWidgets.QListWidgetItem(camera_cfg.label())
            item.setData(QtCore.Qt.ItemDataRole.UserRole, camera_cfg)
            tab.axis_list.addItem(item)
            shown_axis_types.clear()
            with patch(
                "gui.tabs.multiview_control_tab.QtWidgets.QInputDialog",
                FakeInputDialog,
            ):
                tab._add_axis_dialog()
            self.assertIn("Camera: Camera A", shown_axis_types)
            self.assertIn("Camera: Camera B", shown_axis_types)
        finally:
            tab.close()


if __name__ == "__main__":
    unittest.main()

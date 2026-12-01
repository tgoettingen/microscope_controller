import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets

from gui.dialogs.hardware_config_dialog import (
    CAMERA_DEVICE_ID_ROLE,
    CAMERA_INDEX_ROLE,
    HardwareConfigDialog,
)
from devices.camera_discovery import CameraInfo


class HardwareConfigDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_round_trips_supported_serial_detector_settings(self):
        config = {
            "stage": {"type": "simulated"},
            "focus": {"type": "simulated"},
            "camera": {"type": "simulated"},
            "light": {"type": "simulated"},
            "filter_wheel": {"type": "simulated"},
            "detector": [{
                "type": "ComPort",
                "name": "sample",
                "port": "COM7",
                "baudrate": 230400,
                "format": "int32",
                "scale": 12.5,
                "offset": -1.0,
                "frame_header": "ABCD",
            }],
            "excitation": [{
                "type": "ExcitationDevice",
                "name": "blue",
                "port": "COM8",
                "channel": 2,
            }],
        }
        dialog = HardwareConfigDialog(config, "profile.json")

        result = dialog.device_config()

        self.assertEqual(result["detector"][0]["port"], "COM7")
        self.assertEqual(result["detector"][0]["baudrate"], 230400)
        self.assertEqual(result["detector"][0]["format"], "int32")
        self.assertEqual(result["detector"][0]["scale"], 12.5)
        self.assertEqual(result["detector"][0]["frame_header"], "ABCD")
        self.assertEqual(result["excitation"][0]["port"], "COM8")
        self.assertEqual(result["excitation"][0]["channel"], 2)
        dialog.close()

    def test_camera_dropdown_lists_and_distinguishes_detected_cameras(self):
        cameras = (
            CameraInfo(
                0, "USB Webcam", "usb#vid_1234&pid_5678#device-one",
                "USB Webcam — USB 1234:5678 · ID device-one · up to 1920x1080",
            ),
            CameraInfo(
                1, "USB Webcam", "usb#vid_1234&pid_5678#device-two",
                "USB Webcam — USB 1234:5678 · ID device-two · up to 1920x1080",
            ),
        )
        with patch("gui.dialogs.hardware_config_dialog.enumerate_cameras", return_value=cameras):
            dialog = HardwareConfigDialog(
                {"camera": {"type": "simulated"}},
                "profile.json",
            )
        camera_fields = dialog.fields["camera"]
        combo = camera_fields["type"]

        camera_entries = [
            index for index in range(combo.count())
            if combo.itemData(index) == "WebcamCamera"
        ]
        self.assertEqual(len(camera_entries), 2)
        self.assertIn("device-one", combo.itemText(camera_entries[0]))
        self.assertIn("device-two", combo.itemText(camera_entries[1]))
        self.assertIn("1920x1080", combo.itemText(camera_entries[0]))
        self.assertEqual(camera_fields["_camera_list_status"].text(), "2 cameras detected")

        combo.setCurrentIndex(camera_entries[1])
        config = dialog.device_config()["camera"]
        dialog._refresh_hardware_summary()

        self.assertEqual(config["type"], "WebcamCamera")
        self.assertEqual(config["device_id"], "usb#vid_1234&pid_5678#device-two")
        self.assertEqual(config["camera_name"], "USB Webcam")
        self.assertEqual(config["display_name"], "USB Webcam")
        self.assertEqual(combo.currentData(CAMERA_INDEX_ROLE), 1)
        self.assertEqual(combo.currentData(CAMERA_DEVICE_ID_ROLE), "usb#vid_1234&pid_5678#device-two")
        self.assertIn("USB Webcam: WebcamCamera", dialog.hardware_summary.text())
        dialog.close()

    def test_adds_and_removes_cameras_as_a_profile_list(self):
        first = CameraInfo(0, "Webcam A", "device-a", "Webcam A — ID device-a")
        second = CameraInfo(1, "Webcam B", "device-b", "Webcam B — ID device-b")
        with patch(
            "gui.dialogs.hardware_config_dialog.enumerate_cameras",
            return_value=(first, second),
        ):
            dialog = HardwareConfigDialog(
                {"camera": {"type": "simulated"}},
                "profile.json",
            )
            dialog.add_camera_button.click()
        second_row = dialog._camera_rows[1]
        self.assertTrue(dialog._camera_rows[0]["_remove_button"].isEnabled())
        selected_camera = second_row["type"].findData(
            "device-a", CAMERA_DEVICE_ID_ROLE
        )
        self.assertGreaterEqual(selected_camera, 0)
        second_row["type"].setCurrentIndex(selected_camera)
        second_row["display_name"].setText("Side camera")
        second_config = dialog.device_config()["camera"]

        self.assertIsInstance(second_config, list)
        self.assertEqual(len(second_config), 2)
        self.assertEqual(second_config[0]["display_name"], "Camera 1")
        self.assertEqual(second_config[1]["device_id"], "device-a")
        self.assertEqual(second_config[1]["display_name"], "Side camera")

        second_row["_remove_button"].click()
        self.assertEqual(
            dialog.device_config()["camera"],
            {"type": "simulated", "display_name": "Camera 1"},
        )
        dialog.close()

    def test_refresh_camera_list_preserves_selected_device_id(self):
        first = CameraInfo(0, "Webcam A", "device-a", "Webcam A — ID device-a")
        second = CameraInfo(1, "Webcam B", "device-b", "Webcam B — ID device-b")
        with patch(
            "gui.dialogs.hardware_config_dialog.enumerate_cameras",
            side_effect=[(first,), (first, second)],
        ):
            dialog = HardwareConfigDialog(
                {"camera": {"type": "simulated"}},
                "profile.json",
            )
            combo = dialog.fields["camera"]["type"]
            camera_index = combo.findText(first.label)
            combo.setCurrentIndex(camera_index)
            dialog.fields["camera"]["_refresh_button"].click()

        self.assertEqual(combo.count(), 3)
        self.assertEqual(combo.currentData(CAMERA_DEVICE_ID_ROLE), "device-a")
        self.assertEqual(
            dialog.fields["camera"]["_camera_list_status"].text(),
            "2 cameras detected",
        )
        dialog.close()

    def test_missing_saved_camera_is_not_replaced_by_same_index_device(self):
        connected_camera = CameraInfo(
            0, "Other Webcam", "other-device", "Other Webcam — ID other-device"
        )
        with patch(
            "gui.dialogs.hardware_config_dialog.enumerate_cameras",
            return_value=(connected_camera,),
        ):
            dialog = HardwareConfigDialog(
                {
                    "camera": {
                        "type": "WebcamCamera",
                        "index": 0,
                        "device_id": "saved-device",
                        "camera_name": "Saved Webcam",
                    }
                },
                "profile.json",
            )

        combo = dialog.fields["camera"]["type"]
        self.assertIn("not currently detected", combo.currentText())
        self.assertEqual(combo.currentData(CAMERA_DEVICE_ID_ROLE), "saved-device")
        self.assertNotEqual(combo.currentData(CAMERA_DEVICE_ID_ROLE), "other-device")
        dialog.close()

    def test_standa_stage_form_produces_factory_config(self):
        dialog = HardwareConfigDialog({"stage": {"type": "simulated"}}, "profile.json")
        stage_fields = dialog.fields["stage"]
        stage_fields["type"].setCurrentText("StandaStageXY")
        stage_fields["com_x"].setCurrentText("COM4")
        stage_fields["com_y"].setCurrentText("COM5")
        stage_fields["x_scale"].setValue(50.0)
        stage_fields["x_min"]._check.setChecked(True)
        stage_fields["x_min"]._spin.setValue(-10.0)
        stage_fields["x_max_velocity"]._check.setChecked(True)
        stage_fields["x_max_velocity"]._spin.setValue(1000.0)

        result = dialog.device_config()

        self.assertEqual(result["stage"]["type"], "StandaStageXY")
        self.assertEqual(result["stage"]["com_x"], "COM4")
        self.assertEqual(result["stage"]["com_y"], "COM5")
        self.assertEqual(result["stage"]["scaling"]["x_scale"], 50.0)
        self.assertEqual(result["stage"]["range"]["x_min"], -10.0)
        self.assertEqual(result["stage"]["motors"]["x"]["max_velocity"], 1000.0)
        dialog.close()

    def test_requires_ports_for_real_serial_devices(self):
        dialog = HardwareConfigDialog(
            {
                "stage": {"type": "simulated"},
                "detector": [{"type": "ComPort", "port": "", "name": "detector"}],
            },
            "profile.json",
        )

        dialog._accept_if_valid()

        self.assertIn("serial port", dialog.validation_label.text())
        self.assertNotEqual(dialog.result(), QtWidgets.QDialog.DialogCode.Accepted)
        dialog.close()

    def test_detector_setup_area_expands_with_resizable_dialog(self):
        dialog = HardwareConfigDialog({"detector": []}, "profile.json")

        detector_tab = dialog.tabs.widget(
            next(
                index
                for index in range(dialog.tabs.count())
                if dialog.tabs.tabText(index) == "Detectors"
            )
        )
        detector_page = detector_tab.widget()

        self.assertTrue(dialog.isSizeGripEnabled())
        self.assertIs(
            detector_page.layout().itemAt(1).widget(),
            dialog.detector_container,
        )
        self.assertEqual(
            dialog.detector_container.sizePolicy().verticalPolicy(),
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        dialog.close()

    def test_long_detector_probe_result_does_not_widen_input_form(self):
        dialog = HardwareConfigDialog(
            {"detector": [{"type": "ComPort", "port": "COM7", "name": "sample"}]},
            "profile.json",
        )
        row = dialog._detector_rows[0]
        status = row["_status_label"]
        width_before = dialog.minimumSizeHint().width()

        dialog._show_probe_result(
            "detector",
            row["_test_button"],
            status,
            False,
            "Connection failed: " + ("device response unavailable " * 30),
        )

        self.assertTrue(status.wordWrap())
        self.assertEqual(
            status.sizePolicy().horizontalPolicy(),
            QtWidgets.QSizePolicy.Policy.Ignored,
        )
        self.assertLessEqual(dialog.minimumSizeHint().width(), width_before)
        dialog.close()


if __name__ == "__main__":
    unittest.main()

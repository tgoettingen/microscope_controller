import json
import os
import tempfile
import unittest
from PyQt6 import QtCore
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets

from core.device_registry import (
    DeviceField,
    DeviceType,
    register_device_type,
    unregister_device_type,
)
from core.factory import build_devices
from gui.dialogs.hardware_config_dialog import HardwareConfigDialog


class RegisteredCamera:
    def __init__(self, config):
        self.config = config

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False


def test_registered_camera_connection(config):
    if config.get("endpoint") == "offline":
        raise ConnectionError("Camera did not answer.")
    return "Camera answered its health check."


class DeviceRegistryTests(unittest.TestCase):
    registration = DeviceType(
        role="camera",
        device_type="registry_test_camera",
        label="Registry test camera",
        fields=(
            DeviceField("endpoint", "Camera endpoint", kind="text", required=True),
            DeviceField(
                "pixel_format", "Pixel format", kind="choice",
                default="Mono8", choices=("Mono8", "Mono16"),
            ),
        ),
        builder=RegisteredCamera,
        test_connection=test_registered_camera_connection,
    )

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        register_device_type(self.registration)

    def tearDown(self):
        unregister_device_type("camera", self.registration.device_type)

    def test_registered_device_appears_in_editor_and_serializes_declared_fields(self):
        dialog = HardwareConfigDialog(
            {"camera": {"type": "registry_test_camera", "endpoint": "usb:1"}},
            "profile.json",
        )

        self.assertEqual(
            dialog._selected_device_type(dialog.fields["camera"]["type"]),
            "registry_test_camera",
        )
        self.assertEqual(
            dialog.fields["camera"]["type"].currentText(),
            "Registry test camera",
        )
        self.assertEqual(
            dialog.device_config()["camera"],
            {
                "type": "registry_test_camera",
                "endpoint": "usb:1",
                "pixel_format": "Mono8",
                "display_name": "Camera 1",
            },
        )
        dialog.close()

    def test_factory_uses_registered_device_builder(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "devices.json"
            path.write_text(json.dumps({
                "stage": {"type": "simulated"},
                "focus": {"type": "simulated"},
                "camera": {
                    "type": "registry_test_camera",
                    "endpoint": "usb:1",
                    "pixel_format": "Mono16",
                },
                "light": {"type": "simulated"},
                "filter_wheel": {"type": "simulated"},
                "detector": {"type": "simulated"},
            }), encoding="utf-8")

            camera, *_ = build_devices(str(path))

        self.assertIsInstance(camera, RegisteredCamera)
        self.assertEqual(camera.config["endpoint"], "usb:1")
        self.assertEqual(camera.config["pixel_format"], "Mono16")

    def test_factory_builds_selected_webcam_index(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "devices.json"
            path.write_text(json.dumps({
                "camera": {
                    "type": "WebcamCamera",
                    "device_id": "usb-camera-id",
                },
            }), encoding="utf-8")

            camera, *_ = build_devices(str(path))

        self.assertEqual(type(camera).__name__, "WebcamCamera")
        self.assertEqual(camera.index, 0)
        self.assertEqual(camera.device_id, "usb-camera-id")
        camera.disconnect()

    def test_factory_validates_registered_fields_before_building(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "devices.json"
            path.write_text(json.dumps({
                "camera": {"type": "registry_test_camera"},
            }), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "camera.endpoint is required"):
                build_devices(str(path))

    def test_required_registered_fields_are_validated(self):
        dialog = HardwareConfigDialog(
            {"camera": {"type": "registry_test_camera", "endpoint": ""}},
            "profile.json",
        )

        with self.assertRaisesRegex(ValueError, "Camera endpoint is required"):
            dialog.device_config()
        dialog.close()

    def test_device_tabs_show_added_hardware_summary_and_test_result(self):
        dialog = HardwareConfigDialog(
            {
                "camera": {
                    "type": "registry_test_camera",
                    "endpoint": "usb:1",
                },
                "detector": [{"type": "ComPort", "port": "COM7", "name": "sensor"}],
            },
            "profile.json",
        )
        self.assertIn("Camera 1: Registry test camera (in profile)", dialog.hardware_summary.text())
        self.assertIn("Detector sensor: ComPort (in profile)", dialog.hardware_summary.text())
        for role in ("stage", "focus", "camera", "light", "filter_wheel"):
            self.assertTrue(dialog.fields[role]["_probe_button"].isVisible() or not dialog.isVisible())

        dialog.fields["camera"]["_probe_button"].click()
        deadline = QtCore.QDeadlineTimer(3000)
        while "Camera answered its health check." not in dialog.fields["camera"]["_status_label"].text():
            self.app.processEvents()
            if deadline.hasExpired():
                self.fail("Asynchronous connection test did not complete")

        self.assertIn("Responsive", dialog.fields["camera"]["_status_label"].text())
        self.assertIn("Added to current profile", dialog.fields["camera"]["_status_label"].text())
        self.assertIn("Camera: responsive", dialog.hardware_summary.text())
        dialog.close()

    def test_new_detector_is_marked_pending_save_and_included_in_summary(self):
        dialog = HardwareConfigDialog({}, "profile.json")
        dialog.add_detector_button.click()
        row = dialog._detector_rows[0]
        row["type"].setCurrentText("ComPort")

        self.assertIn("New device · pending save", row["_status_label"].text())
        self.assertIn("Detector detector1: ComPort (pending save)", dialog.hardware_summary.text())
        dialog.close()

    def test_connection_failure_is_visible_in_tab_and_summary(self):
        dialog = HardwareConfigDialog(
            {"camera": {"type": "registry_test_camera", "endpoint": "offline"}},
            "profile.json",
        )
        dialog.fields["camera"]["_probe_button"].click()
        deadline = QtCore.QDeadlineTimer(3000)
        while "Camera did not answer." not in dialog.fields["camera"]["_status_label"].text():
            self.app.processEvents()
            if deadline.hasExpired():
                self.fail("Failed connection test did not complete")

        self.assertIn("Not responsive", dialog.fields["camera"]["_status_label"].text())
        self.assertIn("Camera: not responsive", dialog.hardware_summary.text())
        dialog.close()


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from devices.camera_discovery import CameraInfo, enumerate_cameras
from devices.webcam_camera import WebcamCamera
from core.hardware_probe import test_device_connection


class _Resolution:
    def __init__(self, width: int, height: int):
        self._width = width
        self._height = height

    def width(self) -> int:
        return self._width

    def height(self) -> int:
        return self._height


class _VideoFormat:
    def __init__(self, width: int, height: int):
        self._resolution = _Resolution(width, height)

    def resolution(self) -> _Resolution:
        return self._resolution


class _CameraDevice:
    def __init__(self, description: str, device_id: str, formats):
        self._description = description
        self._device_id = device_id
        self._formats = formats

    def description(self) -> str:
        return self._description

    def id(self) -> bytes:
        return self._device_id.encode()

    def videoFormats(self):
        return self._formats


class CameraDiscoveryTests(unittest.TestCase):
    def test_includes_usb_identity_and_highest_resolution_in_camera_labels(self):
        devices = [
            _CameraDevice(
                "Identical Webcam",
                r"\\?\usb#vid_1234&pid_5678#device-one#{camera}",
                [_VideoFormat(640, 480), _VideoFormat(1920, 1080)],
            ),
            _CameraDevice(
                "Identical Webcam",
                r"\\?\usb#vid_1234&pid_5678#device-two#{camera}",
                [_VideoFormat(1280, 720)],
            ),
        ]
        with patch("devices.camera_discovery.QMediaDevices.videoInputs", return_value=devices):
            cameras = enumerate_cameras()

        self.assertEqual(len(cameras), 2)
        self.assertIn("USB 1234:5678", cameras[0].label)
        self.assertIn("device-one", cameras[0].label)
        self.assertIn("1920x1080", cameras[0].label)
        self.assertIn("device-two", cameras[1].label)
        self.assertNotEqual(cameras[0].label, cameras[1].label)

    def test_webcam_resolves_saved_device_id_to_current_camera(self):
        cameras = (
            CameraInfo(0, "Webcam A", "device-a", "Webcam A"),
            CameraInfo(1, "Webcam B", "device-b", "Webcam B"),
        )
        opened = []

        class Capture:
            def __init__(self, index, *_args):
                opened.append(index)

            def isOpened(self):
                return True

            def release(self):
                pass

        cv2 = SimpleNamespace(
            VideoCapture=Capture,
            CAP_DSHOW=700,
        )
        camera = WebcamCamera(index=0, device_id="device-b")
        with (
            patch("devices.camera_discovery.enumerate_cameras", return_value=cameras),
            patch.dict(sys.modules, {"cv2": cv2}),
        ):
            camera.connect()

        self.assertEqual(opened, [1])
        self.assertEqual(camera.index, 1)
        camera.disconnect()

    def test_webcam_connection_probe_uses_selected_device_id(self):
        state = {}

        class ProbeCamera:
            def __init__(self, index, device_id):
                state["index"] = index
                state["device_id"] = device_id
                state["disconnected"] = False

            def snap(self):
                return SimpleNamespace(shape=(720, 1280, 3))

            def disconnect(self):
                state["disconnected"] = True

        with patch("devices.webcam_camera.WebcamCamera", ProbeCamera):
            message = test_device_connection(
                "camera",
                {
                    "type": "WebcamCamera",
                    "device_id": "selected-device",
                    "camera_name": "USB Webcam",
                },
            )

        self.assertEqual(state["device_id"], "selected-device")
        self.assertTrue(state["disconnected"])
        self.assertIn("USB Webcam responded with a 1280x720 frame", message)

    def test_exposure_uses_log2_seconds_and_reports_driver_readback(self):
        state = {"values": {}}

        class Capture:
            def getBackendName(self):
                return "DSHOW"

            def set(self, property_id, value):
                state["values"][property_id] = value
                return True

            def get(self, property_id):
                return state["values"][property_id]

        cv2 = SimpleNamespace(
            CAP_PROP_AUTO_EXPOSURE=100,
            CAP_PROP_EXPOSURE=101,
        )
        camera = WebcamCamera()
        camera.connected = True
        camera._cap = Capture()

        with patch.dict(sys.modules, {"cv2": cv2}):
            success, message = camera.set_exposure(20.0)

        self.assertTrue(success)
        self.assertAlmostEqual(state["values"][100], 0.25)
        self.assertAlmostEqual(state["values"][101], 5.643856, places=5)
        self.assertIn("Camera reports 20.0 ms exposure", message)

    def test_exposure_reports_when_camera_driver_rejects_manual_exposure(self):
        class Capture:
            def getBackendName(self):
                return "DSHOW"

            def set(self, _property_id, _value):
                return False

            def get(self, _property_id):
                return -1

        cv2 = SimpleNamespace(
            CAP_PROP_AUTO_EXPOSURE=100,
            CAP_PROP_EXPOSURE=101,
        )
        camera = WebcamCamera()
        camera.connected = True
        camera._cap = Capture()

        with patch.dict(sys.modules, {"cv2": cv2}):
            success, message = camera.set_exposure(20.0)

        self.assertFalse(success)
        self.assertIn("driver rejected the exposure setting", message)


if __name__ == "__main__":
    unittest.main()

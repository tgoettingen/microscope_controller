from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import factory


class _TrackedDevice:
    instances = []

    def __init__(self, *args, **kwargs):
        self.disconnected = False
        self.instances.append(self)

    def disconnect(self):
        self.disconnected = True


class DeviceFactoryRecoveryTests(unittest.TestCase):
    def setUp(self):
        _TrackedDevice.instances = []

    def test_partial_build_releases_every_constructed_device(self):
        config = {
            "stage": {"type": "simulated"},
            "focus": {"type": "simulated"},
            "camera": {"type": "simulated"},
            "light": {"type": "simulated"},
            "filter_wheel": {"type": "simulated"},
            "detector": {"type": "unknown"},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "devices.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with (
                patch.object(factory, "SimulatedStageXY", _TrackedDevice),
                patch.object(factory, "SimulatedFocus", _TrackedDevice),
                patch.object(factory, "SimulatedCamera", _TrackedDevice),
                patch.object(factory, "SimulatedLight", _TrackedDevice),
                patch.object(factory, "SimulatedFilterWheel", _TrackedDevice),
                self.assertRaisesRegex(ValueError, "Unknown detector type"),
            ):
                factory.build_devices(str(config_path))

        self.assertEqual(len(_TrackedDevice.instances), 5)
        self.assertTrue(all(device.disconnected for device in _TrackedDevice.instances))

    def test_builds_every_camera_in_a_multi_camera_profile(self):
        config = {
            "stage": {"type": "simulated"},
            "focus": {"type": "simulated"},
            "camera": [
                {"type": "simulated", "display_name": "Left"},
                {"type": "simulated", "display_name": "Right"},
            ],
            "light": {"type": "simulated"},
            "filter_wheel": {"type": "simulated"},
            "detector": {"type": "simulated"},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "devices.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            devices = factory.build_devices(str(config_path))

        cameras = devices[0]
        self.assertIsInstance(cameras, list)
        self.assertEqual(len(cameras), 2)
        self.assertIsNot(cameras[0], cameras[1])
        self.assertEqual([camera.name for camera in cameras], ["Left", "Right"])
        for device in (cameras, *devices[1:]):
            device_group = device if isinstance(device, list) else [device]
            for item in device_group:
                disconnect = getattr(item, "disconnect", None)
                if callable(disconnect):
                    disconnect()


if __name__ == "__main__":
    unittest.main()

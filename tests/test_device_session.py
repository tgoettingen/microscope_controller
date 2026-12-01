from __future__ import annotations

import unittest

from core.device_session import DeviceSession


class _Device:
    def __init__(self, fail_once=False):
        self.fail_once = fail_once
        self.disconnect_count = 0

    def disconnect(self):
        self.disconnect_count += 1
        if self.fail_once and self.disconnect_count == 1:
            raise OSError("port remains open")


class DeviceSessionTests(unittest.TestCase):
    def test_build_and_release_manage_the_device_bundle(self):
        devices = tuple(_Device() for _ in range(7))
        session = DeviceSession()

        bundle = session.build("devices.json", builder=lambda _path: devices)

        self.assertTrue(session.has_devices)
        self.assertEqual(bundle.as_factory_result(), devices)
        self.assertEqual(session.release(), [])
        self.assertFalse(session.has_devices)
        self.assertTrue(all(device.disconnect_count == 1 for device in devices))

    def test_failed_release_retains_bundle_for_a_retry(self):
        devices = tuple(_Device(fail_once=index == 0) for index in range(7))
        session = DeviceSession()
        session.build("devices.json", builder=lambda _path: devices)

        errors = session.release()

        self.assertTrue(any("port remains open" in error for error in errors))
        self.assertTrue(session.has_devices)
        self.assertEqual(session.release(), [])
        self.assertFalse(session.has_devices)

    def test_duplicate_device_references_are_disconnected_once(self):
        shared = _Device()
        devices = (shared, shared, None, None, None, [], [])
        session = DeviceSession()
        session.build("devices.json", builder=lambda _path: devices)

        self.assertEqual(session.release(), [])
        self.assertEqual(shared.disconnect_count, 1)

    def test_bundle_exposes_all_cameras_and_releases_them(self):
        cameras = [_Device(), _Device()]
        other_devices = tuple(_Device() for _ in range(6))
        devices = (cameras, *other_devices)
        session = DeviceSession()

        bundle = session.build("devices.json", builder=lambda _path: devices)

        self.assertIs(bundle.camera, cameras[0])
        self.assertEqual(bundle.cameras, cameras)
        self.assertEqual(session.release(), [])
        self.assertTrue(all(camera.disconnect_count == 1 for camera in cameras))


if __name__ == "__main__":
    unittest.main()

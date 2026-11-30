from __future__ import annotations

import unittest

from core.orchestrator import Orchestrator


class _Device:
    def __init__(self, fail_on_start=False):
        self.fail_on_start = fail_on_start
        self.connected = False
        self.disconnected = False
        self.sample_received = _Signal()

    def connect(self):
        self.connected = True

    def reset(self):
        pass

    def disconnect(self):
        self.disconnected = True
        self.connected = False

    def start(self):
        if self.fail_on_start:
            raise RuntimeError("reader failed to start")


class _Signal:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)

    def disconnect(self, callback):
        self.callbacks.remove(callback)


class OrchestratorRecoveryTests(unittest.TestCase):
    def test_partial_initialization_disconnects_devices_and_callbacks(self):
        camera, stage, focus, light, filter_wheel = (_Device() for _ in range(5))
        detector = _Device(fail_on_start=True)
        orchestrator = Orchestrator(
            camera=camera,
            stage=stage,
            focus=focus,
            light=light,
            filter_wheel=filter_wheel,
            detector=detector,
        )

        with self.assertRaisesRegex(RuntimeError, "reader failed to start"):
            orchestrator.initialize()

        for device in (camera, stage, focus, light, filter_wheel, detector):
            self.assertTrue(device.disconnected)
        self.assertEqual(detector.sample_received.callbacks, [])


if __name__ == "__main__":
    unittest.main()

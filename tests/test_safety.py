from __future__ import annotations

import logging
import threading
import unittest

from core.safety import send_emergency_commands


class _CommandDevice:
    def __init__(self):
        self.stop_called = threading.Event()
        self.off_called = threading.Event()

    def stop(self):
        self.stop_called.set()

    def off(self):
        self.off_called.set()


class _UnsupportedDevice:
    name = "unsupported"


class EmergencyCommandTests(unittest.TestCase):
    def test_commands_run_for_motion_and_illumination_devices(self):
        stage = _CommandDevice()
        light = _CommandDevice()

        threads = send_emergency_commands([stage], [light])
        for thread in threads:
            thread.join(timeout=1)

        self.assertTrue(stage.stop_called.is_set())
        self.assertTrue(light.off_called.is_set())
        self.assertEqual(len(threads), 2)

    def test_unsupported_stop_command_is_reported_without_blocking_others(self):
        light = _CommandDevice()

        with self.assertLogs("core.safety", level=logging.ERROR) as captured:
            threads = send_emergency_commands([_UnsupportedDevice()], [light])
            for thread in threads:
                thread.join(timeout=1)

        self.assertTrue(light.off_called.is_set())
        self.assertTrue(any("no stop command is available" in line for line in captured.output))
        self.assertEqual(len(threads), 1)


if __name__ == "__main__":
    unittest.main()

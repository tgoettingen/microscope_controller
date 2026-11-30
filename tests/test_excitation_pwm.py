from __future__ import annotations

import os
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets

from core.multiaxis import AxisConfig, ExcitationAxis
from devices.excitation_device import ExcitationDevice, SimulatedExcitationDevice
from gui.dialogs.excitation_axis_dialog import ExcitationAxisDialog
from gui.tabs.excitation_control_tab import ExcitationControlTab


class ExcitationPwmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_device_sends_pwm_command_and_tracks_output(self):
        device = ExcitationDevice("test", channel=3)
        link = Mock()
        link.is_open = True
        device._link = link
        device.connected = True

        device.set_pwm(1200, 25)

        link.send.assert_called_once_with("PWM 3 1200 25")
        self.assertEqual(device.get_pwm_settings(), (1200, 25))
        self.assertTrue(device.is_on())

    def test_device_sends_fractional_pwm_duty_without_truncating(self):
        device = ExcitationDevice("test", channel=3)
        link = Mock()
        link.is_open = True
        device._link = link
        device.connected = True

        device.set_pwm(1000, 0.1)

        link.send.assert_called_once_with("PWM 3 1000 0.1")
        self.assertEqual(device.get_pwm_settings(), (1000, 0.1))
        self.assertTrue(device.is_on())

    def test_invalid_pwm_values_are_rejected(self):
        device = SimulatedExcitationDevice()

        with self.assertRaises(ValueError):
            device.set_pwm(0, 25)
        with self.assertRaises(ValueError):
            device.set_pwm(1000, 101)

    def test_simulated_device_tracks_pwm_state(self):
        device = SimulatedExcitationDevice()
        device.set_pwm(1000, 15)

        self.assertEqual(device.get_pwm_settings(), (1000, 15))
        self.assertTrue(device.is_on())
        device.off()
        self.assertIsNone(device.get_pwm_settings())
        self.assertFalse(device.is_on())

    def test_control_panel_applies_selected_frequency_and_duty(self):
        device = SimulatedExcitationDevice("test")
        panel = ExcitationControlTab([device])
        self.assertEqual(
            panel.pwm_frequency_spin.buttonSymbols(),
            QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons,
        )
        self.assertEqual(
            panel.pwm_duty_spin.buttonSymbols(),
            QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons,
        )
        panel.pwm_frequency_spin.setValue(1500)
        panel.pwm_duty_spin.setValue(20)

        panel._apply_pwm()

        self.assertEqual(device.get_pwm_settings(), (1500, 20))
        self.assertEqual(panel.device_state_label.text(), "PWM 20% @ 1500 Hz")
        panel.close()

    def test_control_panel_accepts_and_applies_point_one_percent_pwm(self):
        device = SimulatedExcitationDevice("test")
        panel = ExcitationControlTab([device])
        panel.pwm_frequency_spin.setValue(1000)
        panel.pwm_duty_spin.setValue(0.1)

        panel._apply_pwm()

        self.assertEqual(panel.pwm_duty_slider.value(), 1)
        self.assertEqual(device.get_pwm_settings(), (1000, 0.1))
        self.assertEqual(panel.device_state_label.text(), "PWM 0.1% @ 1000 Hz")
        panel.close()

    def test_multi_axis_pwm_sequence_applies_each_duty(self):
        device = SimulatedExcitationDevice()
        axis = ExcitationAxis(
            device,
            wait_s=0,
            pwm_duties=[10, 25, 50],
            pwm_frequency_hz=1200,
            channel=2,
        )

        axis.prepare()
        self.assertEqual(device.get_channel(), 2)
        positions = list(axis.positions())
        self.assertEqual([position["duty_percent"] for position in positions], [10, 25, 50])
        for position in positions:
            axis.apply(position)

        self.assertEqual(device.get_pwm_settings(), (1200, 50))
        self.assertEqual(
            axis.state_updates(positions[-1]),
            {
                "excitation_on": True,
                "excitation_pwm_frequency_hz": 1200,
                "excitation_pwm_duty_percent": 50,
            },
        )

    def test_multi_axis_dialog_round_trips_pwm_sequence(self):
        dialog = ExcitationAxisDialog(
            config=AxisConfig(
                "Excitation",
                {"pwm_duties": [5, 20, 40], "pwm_frequency_hz": 1500, "wait": 0.1},
            )
        )

        config = dialog.get_config()
        self.assertEqual(config.params["pwm_duties"], [5, 20, 40])
        self.assertEqual(config.params["pwm_frequency_hz"], 1500)
        self.assertEqual(config.params["wait"], 0.1)
        dialog.close()


if __name__ == "__main__":
    unittest.main()

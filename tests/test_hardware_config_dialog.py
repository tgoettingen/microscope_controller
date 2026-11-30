import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets

from gui.dialogs.hardware_config_dialog import HardwareConfigDialog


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

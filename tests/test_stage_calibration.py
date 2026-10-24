from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets

from gui.tabs.stage_calibration_tab import StageCalibrationTab


class FakeScaledStage:
    def __init__(self, x_scale: float, y_scale: float):
        self.x_scale = x_scale
        self.y_scale = y_scale
        self.position = (0.0, 0.0)

    def get_position(self):
        return self.position


class StageCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_calculated_scales_include_existing_per_axis_scale(self):
        stage = FakeScaledStage(x_scale=250.0, y_scale=400.0)
        tab = StageCalibrationTab(stage=stage)
        try:
            tab._set_reference()
            stage.position = (4.0, 3.0)
            tab.phys_x_spin.setValue(2.0)
            tab.phys_y_spin.setValue(3.0)

            tab._calculate_scale()

            self.assertEqual(tab.scale_x_label.text(), "500.00 steps/mm")
            self.assertEqual(tab.scale_y_label.text(), "400.00 steps/mm")
        finally:
            tab.close()

    def test_save_persists_effective_calibration_without_losing_other_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "devices.json"
            config = {
                "stage": {
                    "scaling": {
                        "x_scale": 250.0,
                        "x_offset": 12.0,
                        "y_scale": 400.0,
                        "y_offset": -3.0,
                    }
                },
                "other": "preserved",
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            stage = FakeScaledStage(x_scale=250.0, y_scale=400.0)
            tab = StageCalibrationTab(stage=stage, config_path=str(config_path))
            try:
                tab._set_reference()
                stage.position = (4.0, 3.0)
                tab.phys_x_spin.setValue(2.0)
                tab.phys_y_spin.setValue(3.0)
                tab._calculate_scale()

                tab._save_calibration()

                saved = json.loads(config_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["stage"]["scaling"]["x_scale"], 500.0)
                self.assertEqual(saved["stage"]["scaling"]["y_scale"], 400.0)
                self.assertEqual(saved["stage"]["scaling"]["x_offset"], 12.0)
                self.assertEqual(saved["stage"]["scaling"]["y_offset"], -3.0)
                self.assertEqual(saved["other"], "preserved")
            finally:
                tab.close()


if __name__ == "__main__":
    unittest.main()
